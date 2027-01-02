"""Skip bookkeeping for instruments a job drops instead of failing (standing order 13).

One instrument whose bars cannot be had is excluded, counted, logged and stamped on the result
metadata (``skipped_units`` as ``(bounded_instrument_id, reason)`` pairs, requested and effective
universe size, ``partial_universe``). A reason is ``"<cause>: <bounded id> @ <frequency>"``: a fixed
typed :class:`SkipCause`, never exception text.

The job fails only when nothing usable remains. More than ``SKIP_FRACTION_LIMIT`` of the requested
universe skipped, or fewer than ``MIN_REMAINING_UNITS`` instruments remaining, is one
``skip_limit_warning`` per stage (the other units, positions and events, still fail on both).
Only a per-instrument data failure is skippable: data absence, or a transport/API failure that
persisted through the venue's bounded retries (``fetch_failed``). A vendor outage ends the run
once it has failed every instrument. The rule is evaluated only when a unit was
skipped, so a small universe with nothing skipped still runs. A partial universe is not edge
evidence.

``requested`` is every TRADED instrument the stage reads bars for (:func:`traded_instrument_count`;
references never count). A later stage adds the instruments an earlier stage already dropped back
to what it sees, so both stages evaluate the same universe.
"""

from __future__ import annotations

import dataclasses
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence, TypedDict

from rivus.core.contracts.untradable_span import (
    UntradableReason,
    UntradableSpan,
    tradable_coverage,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.closure.bars_skipped_no_data import bars_skipped_no_data
from rivus.core.market_data.closure.constant import (
    BARS_SKIPPED_NO_DATA_SUMMARY_KEY,
    MIN_REMAINING_UNITS,
    SKIP_FRACTION_LIMIT,
    SKIP_REASON_MAX_CHARS,
    UNIVERSE_ERROR_MAX_LISTED,
)
from rivus.core.market_data.closure.errors import UniverseTooPartialError
from rivus.core.market_data.closure.types import FetchFailureKind, SkipCause
from rivus.core.market_data.constant import (
    SKIPPED_UNIT_ID_MAX_CHARS,
    SKIPPED_UNITS_SUMMARY_MAX_ROWS,
)
from rivus.core.prediction_markets.game_market.skipped_unit_row import (
    SkippedUnitRow,
    required_row_text,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedUnitKind
from rivus.core.prediction_markets.instrument_convention import (
    is_game_state_instrument,
    is_per_game_bar_instrument,
)
from rivus.core.research.analysis.constant import (
    SKIPPED_UNIT_COUNT_SUMMARY_KEY,
    SKIPPED_UNITS_SUMMARY_KEY,
)

if TYPE_CHECKING:
    from rivus.core.contracts.backtest_result_metadata import BacktestResultMetadata
    from rivus.core.infra.config.rivus_config import RivusConfig

logger = logging.getLogger(__name__)

# Result-summary keys carrying the universe size and partial flag. The child writes the merged
# record; the parent's metadata overlay must not replace it with an earlier stage's partial one.
# ``skipped_units`` is not listed: the summary carries it as capped rows, never as raw pairs.
UNIVERSE_SUMMARY_KEYS = (
    "requested_universe_size",
    "effective_universe_size",
    "partial_universe",
    "partial_universe_label",
    BARS_SKIPPED_NO_DATA_SUMMARY_KEY,
    "untradable_spans_label",
)


def display_id(instrument_id: str) -> str:
    """The id escaped and capped, for reasons, logs, rows and errors. Never a counting key."""
    escaped = safe_log_text(instrument_id, SKIPPED_UNIT_ID_MAX_CHARS)
    # An ordinary id comes back as itself in quotes: keep it unquoted.
    return instrument_id if escaped == f"'{instrument_id}'" else escaped


def traded_instrument_count(instrument_ids: Iterable[str], reference_ids: Iterable[str]) -> int:
    """Distinct ids that are traded: a reference (required or optional) never counts as usable.

    The ONE denominator every instrument-skip stage passes as ``requested``, so an all-skipped
    traded universe still fails at zero usable however many references have bars.
    """
    return len(set(instrument_ids) - set(reference_ids))


def skip_reason(
    cause: SkipCause,
    instrument_id: str,
    frequency: str,
    failure_kind: FetchFailureKind | None = None,
) -> str:
    """The fixed reason, built from the display id. Skips are keyed by the FULL instrument id.

    A fetch failure names its closed ``failure_kind`` after the capped body, never vendor text."""
    suffix = "" if failure_kind is None else f" [{failure_kind.value}]"
    body = f"{cause.value}: {display_id(instrument_id)} @ {frequency}"
    return body[: SKIP_REASON_MAX_CHARS - len(suffix)] + suffix


def is_game_bar_instrument(instrument_id: str) -> bool:
    """True for a per-game bar id (NFL and the other sports, and per-game NBA)."""

    return is_game_state_instrument(instrument_id) or is_per_game_bar_instrument(instrument_id)


def skip_cause_name(reason: str) -> str:
    """The typed :class:`SkipCause` value a :func:`skip_reason` string starts with."""
    return reason.split(":", 1)[0]


def _warn_skip_limit(requested: int, skipped: Mapping[str, str]) -> None:
    """Log once per stage when instrument skips cross the 20% share or the five-unit floor.

    The run continues: only zero usable units fails. The counts cover this stage's whole requested
    set; the per-game share is the job's game coverage summary.
    """
    games = sum(is_game_bar_instrument(instrument_id) for instrument_id in skipped)
    remaining = requested - len(skipped)
    over_fraction = len(skipped) / requested > SKIP_FRACTION_LIMIT
    below_floor = remaining < MIN_REMAINING_UNITS
    if over_fraction or below_floor:
        logger.warning(
            "skip_limit_warning",
            extra={
                "requested": requested,
                "skipped": len(skipped),
                "game_skipped": games,
                "remaining": remaining,
                "over_fraction": over_fraction,
                "below_min_remaining": below_floor,
                "fraction_limit": SKIP_FRACTION_LIMIT,
                "min_remaining": MIN_REMAINING_UNITS,
            },
        )


def _listing(skipped: Mapping[str, str]) -> str:
    shown = list(skipped.items())[:UNIVERSE_ERROR_MAX_LISTED]
    text = "; ".join(
        f"{display_id(unit)}: {reason[:SKIP_REASON_MAX_CHARS]}" for unit, reason in shown
    )
    hidden = len(skipped) - len(shown)
    return text if hidden <= 0 else f"{text}; ... and {hidden} more"


def check_skip_threshold(
    requested: int, skipped: Mapping[str, str], skipped_count: int = 0, unit: str = "instrument"
) -> None:
    """Raise ``UniverseTooPartialError`` when ``skipped`` crosses the limit; no-op if empty.

    ``skipped_count`` is a known lower bound on the skips when more were counted than listed
    (the summary lists at most ``SKIPPED_UNITS_SUMMARY_MAX_ROWS`` rows).
    """
    count = max(len(skipped), skipped_count)
    if not count:
        return
    remaining = requested - count
    listing = _listing(skipped)
    if remaining <= 0:
        raise UniverseTooPartialError(f"no usable {unit} remains (0 of {requested}): {listing}")
    # An instrument skip (closure bar loop, executor, funding) fails only at zero usable, checked
    # above: the user never stated the 20% share or the five-unit floor. Crossing either is a
    # warning from ``record_skipped_units``. They still bind the other units (positions, events).
    if unit == "instrument":
        return
    if count / requested > SKIP_FRACTION_LIMIT:
        raise UniverseTooPartialError(
            f"{count} of {requested} {unit}s skipped, over the "
            f"{SKIP_FRACTION_LIMIT:.0%} limit: {listing}"
        )
    if remaining < MIN_REMAINING_UNITS:
        raise UniverseTooPartialError(
            f"fewer than {MIN_REMAINING_UNITS} {unit}s would remain "
            f"({remaining} of {requested}): {listing}"
        )


def record_skipped_units(config: "RivusConfig", requested: int, skipped: Mapping[str, str]) -> None:
    """Merge ``skipped`` into the result metadata, then apply the threshold to the totals.

    ``requested`` is the number of instruments this stage reads bars for after any earlier
    stage's drops; the earlier drops are added back to give the denominator. A config without
    result metadata cannot carry the record, so a skip there fails instead of being silent.
    """
    if not skipped:
        return
    metadata = config.backtest_result_metadata
    if metadata is None:
        raise RuntimeError(
            "instruments were skipped but the config carries no backtest_result_metadata to "
            f"record them on (strategy {config.strategy_name!r}): {_listing(skipped)}"
        )
    prior = dict(metadata.skipped_units or ())
    total_requested = requested + len(prior)
    merged = {**prior, **skipped}
    # An id both traded-listed and a reference is skipped yet not counted: never a negative size.
    effective = max(0, total_requested - len(merged))
    logger.warning(
        "universe_partial",
        extra={
            "requested_universe_size": total_requested,
            "effective_universe_size": effective,
            "skipped_units": {display_id(unit): reason for unit, reason in merged.items()},
        },
    )
    config.backtest_result_metadata = dataclasses.replace(
        metadata,
        requested_universe_size=total_requested,
        effective_universe_size=effective,
        skipped_units=tuple(merged.items()),
        partial_universe=True,
    )
    # Stamped first so a job that fails the threshold still reports what it skipped.
    check_skip_threshold(total_requested, merged)
    _warn_skip_limit(total_requested, merged)


def record_untradable_spans(
    config: "RivusConfig", traded: int, spans: Sequence[UntradableSpan]
) -> None:
    """Stamp the empty spans of instruments that stay in the run; ``traded`` is the traded count.

    A config without result metadata cannot carry them to the engine or the result, so it fails.
    """
    if not spans:
        return
    metadata = config.backtest_result_metadata
    if metadata is None:
        raise RuntimeError(
            "instruments have spans without bars but the config carries no "
            f"backtest_result_metadata to record them on (strategy {config.strategy_name!r})"
        )
    for span in spans:
        logger.warning(
            "instrument_untradable_span",
            extra={**span.to_row(), "instrument_id": display_id(span.instrument_id)},
        )
    stamped = dataclasses.replace(
        metadata,
        untradable_spans=(*(metadata.untradable_spans or ()), *spans),
        traded_universe_size=traded,
        coverage_frequency=config.primary_frequency,
    )
    # Proven missing data (NO_VENDOR_BARS) marks the result partial; listings, delistings,
    # confirmed suspensions, and covered bar-free spans (no trading or no data) do not.
    if _gapped_names(stamped) and stamped.skipped_units is None:
        stamped = dataclasses.replace(
            stamped,
            partial_universe=True,
            requested_universe_size=traded,
            effective_universe_size=traded,
        )
    config.backtest_result_metadata = stamped


def _gapped_names(metadata: "BacktestResultMetadata") -> set[str]:
    return {
        s.instrument_id
        for s in metadata.untradable_spans or ()
        if s.reason is UntradableReason.NO_VENDOR_BARS
    }


def _partial_label(effective: int, requested: int, metadata: "BacktestResultMetadata") -> str:
    """The marker counts names with full bars: a gapped name stays in the run but is not one."""
    gapped = _gapped_names(metadata) - {unit for unit, _ in metadata.skipped_units or ()}
    full = max(0, effective - len(gapped))
    return f"partial universe: {full} of {requested} instruments; not edge evidence"


def _untradable_spans_label(spans: Sequence[UntradableSpan], universe: int) -> str | None:
    """Informative count of instruments with suspended or covered bar-free sessions.

    Reported separately from ``partial_universe_label`` so ordinary trading halts stay visible
    without marking the run as missing edge evidence.
    """
    suspended = {s.instrument_id for s in spans if s.reason is UntradableReason.SUSPENDED}
    no_trading_or_data = {
        s.instrument_id for s in spans if s.reason is UntradableReason.NO_TRADING_OR_DATA
    }
    parts: list[str] = []
    if suspended:
        parts.append(f"{len(suspended)} of {universe} instruments suspended")
    if no_trading_or_data:
        parts.append(
            f"{len(no_trading_or_data)} of {universe} instruments had bar-free sessions "
            "(no trading or no data)"
        )
    return "; ".join(parts) if parts else None


class UniverseSummaryFields(TypedDict, total=False):
    """Universe fields of a persisted result summary row."""

    requested_universe_size: int | None
    effective_universe_size: int | None
    partial_universe: bool | None
    partial_universe_label: str
    bars_skipped_no_data: list[str]
    untradable_spans: list[dict[str, str | None]]
    tradable_coverage: list[dict[str, str | int]]
    untradable_spans_label: str


def universe_summary_fields(
    metadata: "BacktestResultMetadata | None",
) -> UniverseSummaryFields:
    """Universe sizes, partial flag and its label, and the tradable coverage over time, as summary
    fields; empty if nothing was skipped and every instrument has bars throughout."""
    if metadata is None:
        return {}
    coverage: UniverseSummaryFields = {}
    if metadata.untradable_spans is not None:
        universe = metadata.effective_universe_size
        if universe is None:
            universe = metadata.traded_universe_size
        if universe is None:
            raise ValueError("untradable_spans are recorded without a universe size")
        dropped = {unit for unit, _ in metadata.skipped_units or ()}
        spans = [s for s in metadata.untradable_spans if s.instrument_id not in dropped]
        start = datetime.fromisoformat(metadata.backtest_start)
        coverage = {
            "untradable_spans": [span.to_row() for span in spans],
            "tradable_coverage": tradable_coverage(
                [s for s in spans if s.frequency == metadata.coverage_frequency],
                universe,
                start if start.tzinfo else start.replace(tzinfo=timezone.utc),
            ),
        }
        spans_label = _untradable_spans_label(spans, universe)
        if spans_label is not None:
            coverage["untradable_spans_label"] = spans_label
    if metadata.skipped_units is None and not metadata.partial_universe:
        return coverage
    if metadata.requested_universe_size is None or metadata.effective_universe_size is None:
        raise ValueError("a partial universe is recorded without universe sizes")
    return {
        **coverage,
        "requested_universe_size": metadata.requested_universe_size,
        "effective_universe_size": metadata.effective_universe_size,
        "partial_universe": metadata.partial_universe,
        "partial_universe_label": _partial_label(
            metadata.effective_universe_size, metadata.requested_universe_size, metadata
        ),
        BARS_SKIPPED_NO_DATA_SUMMARY_KEY: [
            display_id(instrument_id)
            for instrument_id in bars_skipped_no_data(metadata.skipped_units or ())
        ],
    }


def _as_count(value: object) -> int | None:
    """``value`` when it is a non-negative int (not a bool), else None; the child wrote it."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _clean_child_row(
    row: object,
) -> dict[str, str | None] | None:  # summary row boundary
    """A child-written skipped-unit row reduced to the four known keys, or None if malformed."""
    parsed = SkippedUnitRow.from_row(row)
    return None if parsed is None else parsed.to_row()


def apply_parent_skip_floor(
    summary: dict[str, object],
    metadata: "BacktestResultMetadata | None",
) -> None:
    """Make the parent's skip record a floor under the child-written summary (standing order 13).

    The child (user code) writes the summary manifest, so it can leave out or lower what the
    parent recorded before the child started. The worker parent calls this after reading it:
    ``skipped_units`` becomes the union (the parent's instrument rows win), ``partial_universe``
    is true, ``requested_universe_size`` is the larger and ``effective_universe_size`` the smaller
    of parent and child, and the label is rebuilt. A child can only add skips, never hide one. A
    parent with no skips leaves the summary alone.
    """
    if metadata is None or not (metadata.skipped_units or metadata.partial_universe):
        return
    if metadata.requested_universe_size is None or metadata.effective_universe_size is None:
        raise ValueError("parent skipped_units are recorded without universe sizes")
    parent_rows = instrument_summary_rows(metadata)
    # Child ids are capped by the row cleaner: compare against the parent's ids capped the same way.
    parent_ids = {row["id"][:SKIPPED_UNIT_ID_MAX_CHARS] for row in parent_rows if row["id"]}
    raw_rows = summary.get(SKIPPED_UNITS_SUMMARY_KEY)
    cleaned = [_clean_child_row(row) for row in raw_rows] if isinstance(raw_rows, list) else []
    kept = [
        row
        for row in cleaned
        if row is not None
        and not (row["unit_kind"] == SkippedUnitKind.INSTRUMENT.value and row["id"] in parent_ids)
    ]
    union = parent_rows + kept
    summary[SKIPPED_UNITS_SUMMARY_KEY] = union[:SKIPPED_UNITS_SUMMARY_MAX_ROWS]
    # A lower bound: the child's own count (rows beyond the cap) is kept when larger.
    summary[SKIPPED_UNIT_COUNT_SUMMARY_KEY] = max(
        _as_count(summary.get(SKIPPED_UNIT_COUNT_SUMMARY_KEY)) or 0, len(union)
    )
    requested = max(
        metadata.requested_universe_size,
        _as_count(summary.get("requested_universe_size")) or 0,
    )
    child_effective = _as_count(summary.get("effective_universe_size"))
    effective = (
        metadata.effective_universe_size
        if child_effective is None
        else min(metadata.effective_universe_size, child_effective)
    )
    summary["requested_universe_size"] = requested
    summary["effective_universe_size"] = effective
    summary["partial_universe"] = True
    summary["partial_universe_label"] = _partial_label(effective, requested, metadata)
    # Derived from the same union (uncapped), so a child cannot hide a no-data skip.
    summary[BARS_SKIPPED_NO_DATA_SUMMARY_KEY] = list(
        bars_skipped_no_data(
            [
                (row["id"], row["reason"])
                for row in union
                if row["unit_kind"] == SkippedUnitKind.INSTRUMENT.value
                and row["id"]
                and row["reason"]
            ]
        )
    )


def recheck_child_universe(
    summary: dict[str, object],
    metadata: "BacktestResultMetadata | None",
    universe_size: int,
) -> None:
    """Recompute universe coverage from the child-written summary (standing order 13).

    The child runs its own skip threshold in user code, so the parent re-applies it to what the
    summary lists: distinct skipped instrument ids against a denominator the parent controls
    (its own recorded size, or ``universe_size`` plus the instruments it already dropped), never
    the child's ``requested_universe_size``, which could dilute the limit. The job fails when the
    child reports no usable instrument (instruments have no fraction limit; positions and events
    keep theirs); otherwise ``effective_universe_size`` is lowered to what the listed rows imply
    and the result is flagged partial. A child that hides a skip entirely is not detectable here.
    """
    raw_rows = summary.get(SKIPPED_UNITS_SUMMARY_KEY)
    # Bounded well above the 50 rows a summary keeps: the child wrote the list.
    cleaned = (
        [_clean_child_row(row) for row in raw_rows[: 20 * SKIPPED_UNITS_SUMMARY_MAX_ROWS]]
        if isinstance(raw_rows, list)
        else []
    )
    ids = {
        row["id"]
        for row in cleaned
        if row is not None and row["unit_kind"] == SkippedUnitKind.INSTRUMENT.value and row["id"]
    }
    parent_ids = (
        {instrument_id for instrument_id, _ in (metadata.skipped_units or ())}
        if metadata
        else set()
    )
    requested = max(
        (metadata.requested_universe_size or 0) if metadata else 0,
        universe_size + len(parent_ids),
    )
    child_effective = _as_count(summary.get("effective_universe_size"))
    if child_effective == 0 and requested > 0:
        raise UniverseTooPartialError(
            f"no usable instrument remains (0 of {requested}): the result reports an empty universe"
        )
    # The rows are capped, so the child's own effective size is a second count of the skips.
    implied = max(0, requested - child_effective) if child_effective is not None else 0
    if not ids and not implied:
        return
    check_skip_threshold(requested, {instrument_id: "skipped" for instrument_id in ids}, implied)
    effective = requested - max(len(ids), implied)
    if child_effective is not None:
        effective = min(effective, child_effective)
    summary["effective_universe_size"] = effective
    summary["requested_universe_size"] = max(
        requested, _as_count(summary.get("requested_universe_size")) or 0
    )
    summary["partial_universe"] = True
    summary["partial_universe_label"] = (
        f"partial universe: {effective} of {summary['requested_universe_size']} instruments; "
        "not edge evidence"
    )


def instrument_summary_rows(
    metadata: "BacktestResultMetadata | None",
) -> list[dict[str, str | None]]:
    """Skipped instruments as rows of the summary's ``skipped_units`` list (the ESPN-unit shape)."""
    if metadata is None or metadata.skipped_units is None:
        return []
    return [row.to_row() for row in _instrument_rows(metadata.skipped_units)]


def _instrument_rows(skips: Sequence[tuple[str, str]]) -> list[SkippedUnitRow]:
    return [
        SkippedUnitRow(SkippedUnitKind.INSTRUMENT, None, display_id(instrument_id), reason)
        for instrument_id, reason in skips
    ]


def closure_skipped_unit_count(config: "RivusConfig") -> int | None:
    """Units the parent dropped while building the data closure, for the job status.

    Counts skipped instruments, excluded games (no venue resolution, no stored object) and skipped
    ESPN days/games. ``None`` = the closure reported no skip bookkeeping at all (not "zero").
    """
    metadata = config.backtest_result_metadata
    instrument_skips = () if metadata is None else (metadata.skipped_units or ())
    scoreboard = config.skipped_scoreboard_units
    excluded_games = config.excluded_nba_games
    if scoreboard is None and not excluded_games and not instrument_skips:
        return None
    return len(scoreboard or ()) + len(excluded_games) + len(instrument_skips)


def closure_skipped_unit_total(config: "RivusConfig") -> int:
    """Units skipped for a progress snapshot: the closure's count, 0 when it reported none."""
    count = closure_skipped_unit_count(config)
    return 0 if count is None else count


def closure_skipped_unit_rows(config: "RivusConfig") -> list[SkippedUnitRow]:
    """Every unit :func:`closure_skipped_unit_count` counts, as rows (uncapped; callers cap).

    Same union as the count (instruments, scoreboard days/games, excluded games), so the rows and
    the count cannot disagree. An excluded game carries its fixed ``ExclusionReason`` name.
    """
    metadata = config.backtest_result_metadata
    return [
        *_instrument_rows(() if metadata is None else (metadata.skipped_units or ())),
        *[
            SkippedUnitRow(
                SkippedUnitKind(required_row_text(row, "unit_kind")),
                row["et_date"],
                None if row["espn_event_id"] is None else display_id(row["espn_event_id"]),
                required_row_text(row, "reason"),
            )
            for row in (config.skipped_scoreboard_units or ())
        ],
        *[
            SkippedUnitRow(
                SkippedUnitKind.GAME, None, display_id(row["instrument_id"]), row["reason"]
            )
            for row in config.excluded_nba_games
        ],
    ]


def resolve_time_exclusion_rows(
    excluded_games: Sequence[tuple[str, str]],
) -> list[dict[str, str]]:
    """``excluded_nba_games`` rows for games the game-market resolve left out (SO-13).

    ``excluded_games`` are ``(instrument_id, ExclusionReason name)`` pairs; the row shape is the
    stamp's (``instrument_id`` / ``reason`` / ``detail``), so the loss reaches the result's
    ``games_excluded`` and the job's skip count with its reason.
    """
    return [
        {
            "instrument_id": instrument_id,
            "reason": reason,
            "detail": f"game_market resolve: {reason}",
        }
        for instrument_id, reason in excluded_games
    ]
