"""Shared alpha-pool signal coverage: how persisted signal parquet relates to
``[window_start, window_end]``.

One owner for every caller (the signal repair paths, the ML-training
pre-flight) so their coverage logic cannot drift. The result is tagged rather than a single
boolean because span, endpoint and calendar-grid evidence differ: an endpoint check passes an
artifact with interior holes, and holes that a recorded evaluation PRODUCED cannot be repaired
by re-running (a replan loop).

``signal_store.save_signal_scores`` only ever grows coverage, but older artifacts may hold one
arbitrary campaign window, so "accepted" does not imply "covers my window".

Also the SINGLE owner of declared-window-END semantics (:func:`resolve_declared_window_end`),
consistent by construction with :func:`_expected_bar_bounds`; every dispatch, admission and
span stamp routes through it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Optional, Sequence, Union

import pandas as pd

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    resolve_universe_market_calendar,
)
from rivus.core.research.analysis.signal_store import RecordedEvaluation, load_signal_score_frame
from rivus.core.research.analysis.signal_warmup import WarmupAssessment, assess_warmup
from rivus.core.research.analysis.types import ExtentWindow
from rivus.core.research.features.bar.grid import BarGrid

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


class SignalCoverageUnavailableError(Exception):
    """An alpha's persisted signal parquet cannot be loaded at all. Distinct from "does not
    cover the window": a missing parquet must never read as zero coverage.
    """

    def __init__(self, alpha_id: str, key: str) -> None:
        self.alpha_id = alpha_id
        self.key = key
        super().__init__(
            f"No persisted signal parquet found for alpha_id={alpha_id!r} (key={key!r})"
        )


class WindowHasNoExpectedBarsError(ValueError):
    """The requested window contains zero expected bars.

    Distinct so HTTP paths map only this to 422; an unregistered venue prefix or two
    calendars stay loud config errors. Subclasses ``ValueError``.
    """


@dataclass(frozen=True)
class _SignalCoverage:
    """Persisted signal coverage for one alpha, compared against a window. Do not conflate:

    - ``covers_window``: every BAR the window expects on the universe's calendar (a window
      opening Saturday expects Monday first), not the raw instants.
    - ``covers_window_end``: the END half only. Where coverage ends is a fact about the request;
      where it starts may legitimately be late (no early bars, fewer than ``MIN_INSTRUMENTS``).
    - ``n_bars``: persisted row count (``RecordedEvaluation.describes`` needs it).
    - ``overlaps_window``: any intersection (the ML pool preflight: only "zero usable data").
    - ``n_expected_bars`` / ``n_missing_interior_bars``: completeness between the endpoints.
      DIAGNOSTIC, NEVER GATING: gating on the expected grid recreates a replan loop for alphas
      that legitimately dropped a point. ``None`` means the grid is not enumerable (CONTINUOUS
      venue, ``1s``), NEVER "zero gaps".
    """

    coverage_start: Optional[pd.Timestamp]
    coverage_end: Optional[pd.Timestamp]
    n_bars: int
    covers_window: bool
    covers_window_end: bool
    overlaps_window: bool
    n_expected_bars: Optional[int]
    n_missing_interior_bars: Optional[int]
    warmup: Optional[WarmupAssessment] = None
    """Add-only: set only when the caller supplied :class:`WarmupInputs`
    and the universe is CONTINUOUS. ``covers_window`` never reads it."""


class WindowEndFrequencyError(ValueError):
    """A bar longer than a day, for which a bare end date cannot resolve (it would silently
    end before the declared date). Guard for a future coarser frequency.
    """


class NonAdjacentWindowsError(ValueError):
    """Two declared windows leave bars between them that no run requested."""


_BARE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DeclaredWindowEnd = Union[str, date, datetime, pd.Timestamp]


def span_coverage_fraction(
    first: datetime, last: datetime, start: datetime, end: datetime
) -> float:
    """Share of the ``[start, end]`` span the populated ``[first, last]`` spans.

    ``start`` is where the data first allows a row, not the requested window start, so a
    contract that lists late is not charged for the time before it existed; callers report
    that leading share separately.

    The one definition of ``is_span_coverage``: the alpha eval measures it on its signal panel
    and the pre-launch stored-bar read measures it on stored bars, so the two agree by
    construction.
    """
    requested_span = (end - start).total_seconds()
    if requested_span <= 0.0:
        return 0.0
    return min(float((last - first).total_seconds()) / requested_span, 1.0)


def _is_bare_date(value: DeclaredWindowEnd) -> bool:
    """Whether ``value`` declares a whole day, detected by input SHAPE, not by being at
    midnight (else each round-trip would extend a resolved end).
    """
    if isinstance(value, str):
        return bool(_BARE_DATE_RE.fullmatch(value.strip()))
    return isinstance(value, date) and not isinstance(value, datetime)


def resolve_declared_window_end(
    value: DeclaredWindowEnd,
    *,
    frequency: Frequency | str,
) -> pd.Timestamp:
    """The bar-grid instant a declared window END means, aware UTC.

    A value with a time of day is already resolved (idempotent). A bare date means its
    last bar (23:00 for ``1h``, the day's bar for ``1d``). Starts are not handled here.
    """
    freq = Frequency(frequency)
    delta = FREQUENCY_DELTAS[freq]
    if delta > timedelta(days=1):
        raise WindowEndFrequencyError(
            f"cannot resolve a bare end-date at frequency {freq.value!r}: its bar "
            f"({delta}) is longer than a day, so the last bar of a declared day is "
            "not well defined"
        )
    if not _is_bare_date(value):
        return _to_utc_timestamp(pd.Timestamp(value))
    day = pd.Timestamp(value, tz="UTC")
    return day + pd.Timedelta(days=1) - pd.Timedelta(delta)


def assert_windows_adjacent(
    first_end: pd.Timestamp,
    second_start: pd.Timestamp,
    *,
    frequency: Frequency | str,
) -> None:
    """Raise unless ``second_start`` is exactly one bar after ``first_end``.

    Both arguments must already be resolved instants.
    """
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    gap = _to_utc_timestamp(pd.Timestamp(second_start)) - _to_utc_timestamp(pd.Timestamp(first_end))
    if gap != pd.Timedelta(delta):
        raise NonAdjacentWindowsError(
            f"declared windows are not adjacent on the {Frequency(frequency).value} grid: "
            f"first end {pd.Timestamp(first_end).isoformat()} -> second start "
            f"{pd.Timestamp(second_start).isoformat()} is {gap}, expected exactly one bar "
            f"({pd.Timedelta(delta)}). A single span stamped across this pair would claim "
            "bars neither run requested."
        )


def _to_utc_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _utc_datetime_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.to_datetime(index, utc=True)
    elif index.tz is None:
        index = index.tz_localize("UTC")
    else:
        index = index.tz_convert("UTC")
    return index


def _expected_bar_bounds(
    instruments: pd.Index,
    utc_window_start: pd.Timestamp,
    utc_window_end: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp, Optional[pd.DatetimeIndex]]:
    """First and last expected bar in the window, plus the full grid when enumerable (else
    ``None``), from one calendar resolution (``resolve_universe_market_calendar`` and
    ``BarGrid``, as ``AlphaIcRunner`` generates signals).

    Boundaries on non-trading timestamps are not demanded. ``CONTINUOUS`` universes keep
    the window bounds and never materialise the grid.
    """
    market_calendar = resolve_universe_market_calendar(list(instruments))
    if market_calendar is MarketCalendar.CONTINUOUS:
        return utc_window_start, utc_window_end, None
    # Calendar-bound grids are daily-only by BarGrid's own contract
    # (exchange_calendars has no intraday session data).
    points = BarGrid(Frequency.D_1, market_calendar).points_in_range(
        utc_window_start, utc_window_end
    )
    if not points:
        raise WindowHasNoExpectedBarsError(
            f"No trading session on calendar {market_calendar!r} within window "
            f"[{utc_window_start.isoformat()}, {utc_window_end.isoformat()}] — no signal "
            "coverage can exist for a window containing zero expected bars."
        )
    grid = pd.DatetimeIndex(pd.to_datetime(pd.Index(points), utc=True))
    return pd.Timestamp(grid[0]), pd.Timestamp(grid[-1]), grid


def window_bar_bounds(
    instruments: Sequence[str], window_start: pd.Timestamp, window_end: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last bar a window expects on ``instruments``' trading calendar (UTC).

    The same bounds ``covers_window`` compares a persisted frame against, so a caller
    deciding which side of a window is missing asks exactly the question coverage asks:
    a weekend or holiday boundary on a session-bound venue is not a missing bar.
    """
    first, last, _grid = _expected_bar_bounds(
        pd.Index(list(instruments)),
        _to_utc_timestamp(window_start),
        _to_utc_timestamp(window_end),
    )
    return first, last


def persisted_signal_extent(
    key: str, *, alpha_id: str, backend: "StorageBackend"
) -> Optional[tuple[pd.Timestamp, pd.Timestamp]]:
    """The persisted signal frame's own first and last bar (UTC); ``None`` when it holds none.

    Raises:
        SignalCoverageUnavailableError: The signal parquet cannot be loaded at all.
    """
    df = load_signal_score_frame(key, backend=backend)
    if df is None:
        raise SignalCoverageUnavailableError(alpha_id, key)
    if df.empty:
        return None
    index = _utc_datetime_index(df)
    return pd.Timestamp(index.min()), pd.Timestamp(index.max())


def _signal_coverage_from_index(
    index: pd.DatetimeIndex,
    columns: pd.Index,
    window: ExtentWindow,
) -> _SignalCoverage:
    """Compare an alpha's persisted signal frame to a window.

    Only the calendar's continuity class comes from the ids, so a CONTINUOUS resolution
    over session-bound panels skips the interior-hole count (never a false COVERED).
    Pass ``window.instruments``: ``None`` takes the calendar from every stored column and
    one stray column makes the window unanswerable. ``warmup`` never relaxes
    ``covers_window``.
    """
    if len(index) == 0 or len(columns) == 0:
        return _SignalCoverage(
            coverage_start=None,
            coverage_end=None,
            n_bars=0,
            covers_window=False,
            covers_window_end=False,
            overlaps_window=False,
            n_expected_bars=None,
            n_missing_interior_bars=None,
        )

    coverage_start = pd.Timestamp(index.min())
    coverage_end = pd.Timestamp(index.max())

    utc_window_start = _to_utc_timestamp(window.start)
    utc_window_end = _to_utc_timestamp(window.end)

    calendar_instruments = pd.Index(list(window.instruments)) if window.instruments else columns
    expected_first_bar, expected_last_bar, expected_grid = _expected_bar_bounds(
        calendar_instruments, utc_window_start, utc_window_end
    )
    covers_window_end = coverage_end >= expected_last_bar
    covers_window = coverage_start <= expected_first_bar and covers_window_end
    overlaps_window = coverage_start <= utc_window_end and coverage_end >= utc_window_start

    n_expected_bars: Optional[int] = None
    n_missing_interior_bars: Optional[int] = None
    if expected_grid is not None:
        n_expected_bars = len(expected_grid)
        # Scoped to the persisted range on purpose: bars the artifact never
        # reached are a coverage question ``covers_window`` already answers.
        # This field answers only "are there holes INSIDE what it does hold".
        interior = expected_grid[
            (expected_grid >= coverage_start) & (expected_grid <= coverage_end)
        ]
        n_missing_interior_bars = len(interior.difference(index))

    assessment: Optional[WarmupAssessment] = None
    if window.warmup is not None and expected_grid is None:
        # CONTINUOUS universes only: first bar + n * delta is the n-th bar there.
        assessment = assess_warmup(window.warmup, utc_window_start, coverage_start)
        if not covers_window_end:
            assessment = replace(assessment, warmup_explained=False)

    return _SignalCoverage(
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        n_bars=len(index),
        covers_window=covers_window,
        covers_window_end=covers_window_end,
        overlaps_window=overlaps_window,
        n_expected_bars=n_expected_bars,
        n_missing_interior_bars=n_missing_interior_bars,
        warmup=assessment,
    )


class ExtentEvidence(StrEnum):
    """What evidence backed an :class:`EvaluatedExtent` verdict.

    ``GRID_NOT_ENUMERABLE`` (continuous venues) means interior completeness is UNKNOWN,
    never zero missing bars; check for this member, not a zero or ``None``.
    """

    NO_ARTIFACT = "no_artifact"
    """The persisted frame exists but holds no bars."""

    ENUMERABLE_GRID = "enumerable_grid"
    """The calendar grid was materialised; interior completeness is a real fact."""

    GRID_NOT_ENUMERABLE = "grid_not_enumerable"
    """``CONTINUOUS`` venue — interior completeness is unknown, not zero."""

    DECLARED_SPAN = "declared_span"
    """A ``RecordedEvaluation`` describing this parquet backed the verdict."""


class ExtentVerdict(StrEnum):
    """What an artifact's evaluated extent is, relative to one window."""

    NO_OVERLAP = "no_overlap"
    OVERLAPS_ONLY = "overlaps_only"
    OVERLAPS_REACHING_END = "overlaps_reaching_end"
    """Overlaps and reaches the window's last expected bar, but starts late."""

    COVERED = "covered"
    COVERED_WITH_REPAIRABLE_HOLE = "covered_with_repairable_hole"
    """Spans the window but is missing interior bars no evaluation record explains."""

    COVERED_WITH_EXPLAINED_HOLE = "covered_with_explained_hole"
    """Spans the window; the interior holes are what the recorded evaluation produced.

    FA-2388's shape: re-running reproduces the identical frame, so this is
    NOT repairable and must never be planned for repair.
    """

    EVALUATED_NOT_COVERED = "evaluated_not_covered"
    """Combiner-only: endpoints fall short, but a describing record covers the range."""

    TRUNCATED = "truncated"
    """Combiner-only: neither the endpoints nor a describing record reach the range."""


#: Verdicts meaning "the persisted bars span every bar the window expects".
COVERED_VERDICTS: frozenset[ExtentVerdict] = frozenset(
    {
        ExtentVerdict.COVERED,
        ExtentVerdict.COVERED_WITH_REPAIRABLE_HOLE,
        ExtentVerdict.COVERED_WITH_EXPLAINED_HOLE,
    }
)

_REACHES_END_VERDICTS: frozenset[ExtentVerdict] = COVERED_VERDICTS | {
    ExtentVerdict.OVERLAPS_REACHING_END
}


@dataclass(frozen=True)
class EvaluatedExtent:
    """What an artifact has actually been evaluated over, relative to a window."""

    verdict: ExtentVerdict
    evidence: ExtentEvidence
    coverage_start: Optional[pd.Timestamp]
    coverage_end: Optional[pd.Timestamp]
    _record_describes_parquet: bool = False
    _n_missing_interior_bars: int = 0
    warmup: Optional[WarmupAssessment] = None
    """Why the frame starts late, when the caller supplied :class:`WarmupInputs`.

    Add-only and orthogonal to ``verdict``: a warm-up-explained frame is still
    ``OVERLAPS_*``. ``None`` means no claim was asked for or none can be made.
    """

    @property
    def repairable_hole_count(self) -> int:
        """Interior bars a re-evaluation can fill, for operator-facing text.

        Zero unless ``verdict`` is ``COVERED_WITH_REPAIRABLE_HOLE`` — so it
        can never be read as "checked and complete". The verdict,
        never this number, is what says whether the grid was knowable.
        """
        if self.verdict is not ExtentVerdict.COVERED_WITH_REPAIRABLE_HOLE:
            return 0
        return self._n_missing_interior_bars


def load_evaluated_extent(
    key: str,
    window: ExtentWindow,
    *,
    alpha_id: str,
    backend: "StorageBackend",
    recorded: Optional[RecordedEvaluation],
) -> EvaluatedExtent:
    """The single answer to "what has this artifact been evaluated over", joining
    ``recorded`` provenance with coverage.

    ``None`` for ``recorded`` authorises nothing: the verdict rests on persisted bars.
    """
    df = load_signal_score_frame(key, backend=backend)
    if df is None:
        raise SignalCoverageUnavailableError(alpha_id, key)
    return evaluated_extent_from_frame(df, window, recorded=recorded)


def evaluated_extent_from_frame(
    df: pd.DataFrame,
    window: ExtentWindow,
    *,
    recorded: Optional[RecordedEvaluation],
) -> EvaluatedExtent:
    """:func:`load_evaluated_extent` for a frame the caller already holds."""
    return evaluated_extent_from_index(
        _utc_datetime_index(df),
        df.columns,
        window,
        recorded=recorded,
    )


def evaluated_extent_from_index(
    index: pd.DatetimeIndex,
    columns: pd.Index,
    window: ExtentWindow,
    *,
    recorded: Optional[RecordedEvaluation],
) -> EvaluatedExtent:
    """:func:`evaluated_extent_from_frame` for a caller that holds only the frame's UTC row
    index and column names (``rivus.application.research.alpha.pool.signal_coverage`` reads no
    score values for
    this question, so a pool of large artifacts never sits in memory). The verdict is the
    same function of the frame either way.
    """
    coverage = _signal_coverage_from_index(index, columns, window)
    if coverage.coverage_start is None or coverage.coverage_end is None:
        return EvaluatedExtent(
            verdict=ExtentVerdict.NO_OVERLAP,
            evidence=ExtentEvidence.NO_ARTIFACT,
            coverage_start=None,
            coverage_end=None,
        )

    describes = recorded is not None and recorded.describes(
        n_bars=coverage.n_bars,
        coverage_start=coverage.coverage_start,
        coverage_end=coverage.coverage_end,
    )
    missing = coverage.n_missing_interior_bars
    if coverage.n_expected_bars is None:
        evidence = ExtentEvidence.GRID_NOT_ENUMERABLE
    else:
        evidence = ExtentEvidence.ENUMERABLE_GRID

    if coverage.covers_window:
        if missing:
            verdict = (
                ExtentVerdict.COVERED_WITH_EXPLAINED_HOLE
                if describes
                else ExtentVerdict.COVERED_WITH_REPAIRABLE_HOLE
            )
        else:
            verdict = ExtentVerdict.COVERED
    elif coverage.overlaps_window:
        verdict = (
            ExtentVerdict.OVERLAPS_REACHING_END
            if coverage.covers_window_end
            else ExtentVerdict.OVERLAPS_ONLY
        )
    else:
        verdict = ExtentVerdict.NO_OVERLAP

    return EvaluatedExtent(
        verdict=verdict,
        evidence=evidence,
        coverage_start=coverage.coverage_start,
        coverage_end=coverage.coverage_end,
        _record_describes_parquet=describes,
        _n_missing_interior_bars=missing or 0,
        warmup=coverage.warmup,
    )


def combine_declared_range_extent(
    is_extent: EvaluatedExtent,
    oos_extent: Optional[EvaluatedExtent],
    *,
    recorded: Optional[RecordedEvaluation],
    declared_start: pd.Timestamp,
    declared_end: pd.Timestamp,
) -> EvaluatedExtent:
    """Join the IS and OOS verdicts into one for the declared range.

    Asymmetric: "reaches the end" is asked of OOS alone, "already evaluated" is
    containment of the whole range, and a repairable hole is either one.
    ``declared_start`` is the caller's effective start.
    """
    covers_is = is_extent.verdict in COVERED_VERDICTS
    covers_oos = None if oos_extent is None else oos_extent.verdict in COVERED_VERDICTS
    covers_declared_range = covers_is and covers_oos is not False

    end_extent = oos_extent if oos_extent is not None else is_extent
    reaches_declared_end = end_extent.verdict in _REACHES_END_VERDICTS

    already_evaluated = (
        recorded is not None
        and recorded.span.contains(declared_start, declared_end)
        and is_extent._record_describes_parquet
        and reaches_declared_end
    )

    sub_extents = [e for e in (is_extent, oos_extent) if e is not None]
    repairable = [e for e in sub_extents if e.verdict is ExtentVerdict.COVERED_WITH_REPAIRABLE_HOLE]
    explained = any(e.verdict is ExtentVerdict.COVERED_WITH_EXPLAINED_HOLE for e in sub_extents)

    if covers_declared_range and not repairable:
        verdict = ExtentVerdict.COVERED_WITH_EXPLAINED_HOLE if explained else ExtentVerdict.COVERED
    elif already_evaluated:
        verdict = ExtentVerdict.EVALUATED_NOT_COVERED
    elif covers_declared_range:
        verdict = ExtentVerdict.COVERED_WITH_REPAIRABLE_HOLE
    else:
        verdict = ExtentVerdict.TRUNCATED

    if verdict is ExtentVerdict.EVALUATED_NOT_COVERED:
        evidence = ExtentEvidence.DECLARED_SPAN
    elif any(e.evidence is ExtentEvidence.NO_ARTIFACT for e in sub_extents):
        evidence = ExtentEvidence.NO_ARTIFACT
    elif any(e.evidence is ExtentEvidence.GRID_NOT_ENUMERABLE for e in sub_extents):
        evidence = ExtentEvidence.GRID_NOT_ENUMERABLE
    else:
        evidence = ExtentEvidence.ENUMERABLE_GRID

    return EvaluatedExtent(
        verdict=verdict,
        evidence=evidence,
        coverage_start=is_extent.coverage_start,
        coverage_end=is_extent.coverage_end,
        _record_describes_parquet=is_extent._record_describes_parquet,
        _n_missing_interior_bars=sum(e._n_missing_interior_bars for e in repairable),
        warmup=is_extent.warmup,
    )
