"""Warm-up arithmetic: the earliest signal a lookback-L alpha can produce
(:func:`first_possible_signal_start`, read by ``signal_coverage``), so a late start is
reported rather than failed or silently passed.

CONTINUOUS universes only: on calendar-bound grids ``first_bar + n * delta`` is not
the n-th bar, so no claim is made.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Sequence

import pandas as pd

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.research.analysis.signal_row_key import SignalRowKey
from rivus.core.research.analysis.warmup.thresholds import WarmupThresholds
from rivus.core.research.analysis.warmup.types import WarmupDeclaration
from rivus.core.research.features.field.chunked_panel import ChunkedPanel


@dataclass(frozen=True)
class WarmupInputs:
    """Everything the warm-up claim rests on; absent inputs mean no claim."""

    lookback_bars: int
    first_bar_by_instrument: Mapping[str, pd.Timestamp]
    bar_frequency: Frequency
    row_key: SignalRowKey

    def __post_init__(self) -> None:
        if self.lookback_bars < 1:
            raise ValueError(f"lookback_bars must be >= 1, got {self.lookback_bars}")
        if not self.first_bar_by_instrument:
            raise ValueError("first_bar_by_instrument must name at least one instrument")


def warmup_bars(lookback_bars: int, row_key: SignalRowKey) -> int:
    """Bars that must PRECEDE the first scoreable row's own bar.

    A lookback-L family needs L-1 earlier bars for ``BAR_START`` rows and L for ``AS_OF`` rows.
    """
    return lookback_bars - 1 if row_key is SignalRowKey.BAR_START else lookback_bars


def bar_delta(bar_frequency: Frequency) -> pd.Timedelta:
    """The fixed bar spacing of ``bar_frequency`` (every :class:`Frequency` has one)."""
    return pd.Timedelta(FREQUENCY_DELTAS[bar_frequency])


def first_possible_signal_start(warmup: WarmupInputs, window_start: pd.Timestamp) -> pd.Timestamp:
    """``max(window_start, earliest first bar + warm-up)``: as early as the data allows."""
    delta = bar_delta(warmup.bar_frequency)
    earliest = min(as_utc(ts) for ts in warmup.first_bar_by_instrument.values())
    return max(
        as_utc(window_start), earliest + delta * warmup_bars(warmup.lookback_bars, warmup.row_key)
    )


@dataclass(frozen=True)
class WarmupAssessment:
    """Why a frame starts where it does, relative to the window.

    ``covers`` is NOT touched by this: a frame that starts after the window is
    still not covering it. This says whether that lateness is the physics of the
    data (``warmup_explained``) or a real gap (``unexplained_gap_bars`` > 0).
    """

    first_possible: pd.Timestamp
    leading_gap_bars: int
    unexplained_gap_bars: int
    warmup_explained: bool


def assess_warmup(
    warmup: WarmupInputs, window_start: pd.Timestamp, coverage_start: pd.Timestamp
) -> WarmupAssessment:
    """The assessment for one frame."""
    delta = bar_delta(warmup.bar_frequency)
    first_possible = first_possible_signal_start(warmup, window_start)
    start, cov = as_utc(window_start), as_utc(coverage_start)
    leading = max(0, (cov - start) // delta)
    unexplained = max(0, -((first_possible - cov) // delta))  # ceil((cov - first_possible) / delta)
    return WarmupAssessment(
        first_possible=first_possible,
        leading_gap_bars=int(leading),
        unexplained_gap_bars=int(unexplained),
        warmup_explained=bool(leading > 0 and unexplained == 0),
    )


def span_share(at: pd.Timestamp | None, start: pd.Timestamp, span: pd.Timedelta) -> float | None:
    """Share of ``[start, start + span]`` that precedes ``at``, clamped to ``[0, 1]``."""
    if at is None or span <= pd.Timedelta(0):
        return None
    return min(max(float((at - start) / span), 0.0), 1.0)


def as_utc(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


class WarmupReason(StrEnum):
    """Why one instrument's first valid signal is later than the window start."""

    NONE = "none"
    """It has a valid signal at the window start."""

    HISTORY_LIMITED = "history_limited"
    """The bars start late (listing or vendor history) and the signal starts as early as
    they allow."""

    DATA_HOLE_IN_WINDOW = "data_hole_in_window"
    """A hole of more than the ffill limit sits between its first bar and its first valid signal."""

    NO_SIGNAL = "no_signal"
    """It has bars and no valid signal at all."""

    UNEXPLAINED = "unexplained"
    """Later than the bars and holes explain: a truncated prewarm or an evaluator regression."""


class WarmupFlag(StrEnum):
    """A flag raised, never an exception, by default."""

    UNEXPLAINED_GAP = "unexplained_gap"
    LARGE_GAP = "large_gap"
    FEW_VALID_INSTRUMENTS = "few_valid_instruments"


def _summarize_warmup_from_first_valid(
    *,
    first_valid_by_inst: Mapping[str, pd.Timestamp],
    first_populated: pd.Timestamp | None,
    bars_by_instrument: Mapping[str, Sequence[pd.Timestamp]],
    declaration: WarmupDeclaration,
    thresholds: WarmupThresholds,
) -> dict[str, object]:
    delta = bar_delta(declaration.bar_frequency)
    start, end = as_utc(declaration.window_start), as_utc(declaration.window_end)
    need = warmup_bars(declaration.lookback_bars, declaration.row_key)
    per: dict[str, dict[str, Any]] = {}
    for inst, raw_ts in bars_by_instrument.items():
        ts = sorted(as_utc(t) for t in raw_ts)
        if not ts:
            continue
        first_bar = ts[0]
        raw_first = first_valid_by_inst.get(inst)
        first_valid = as_utc(raw_first) if raw_first is not None else None
        earliest = max(start, first_bar + delta * need)
        if first_valid is None:
            reason, gap = WarmupReason.NO_SIGNAL, None
        else:
            gap = max(0, int((first_valid - start) // delta))
            if first_valid <= start:
                reason = WarmupReason.NONE
            elif first_valid <= earliest:
                reason = WarmupReason.HISTORY_LIMITED
            elif any(
                (b - a) // delta > thresholds.max_interior_gap_bars + 1
                for a, b in zip(ts, ts[1:], strict=False)
                if a < first_valid
            ):
                reason = WarmupReason.DATA_HOLE_IN_WINDOW
            else:
                reason = WarmupReason.UNEXPLAINED
        per[inst] = {
            "first_bar": first_bar.isoformat(),
            "first_valid": None if first_valid is None else first_valid.isoformat(),
            "warmup_gap_bars": gap,
            "reason": reason.value,
        }
    gaps = [v["warmup_gap_bars"] for v in per.values() if v["warmup_gap_bars"] is not None]
    reason_counts: dict[str, int] = {}
    for v in per.values():
        reason_counts[v["reason"]] = reason_counts.get(v["reason"], 0) + 1
    n_valid_at_start = sum(1 for v in per.values() if v["reason"] == WarmupReason.NONE.value)
    span_bars = max(1, int((end - start) // delta))
    gap_max = max(gaps) if gaps else None
    flags: list[WarmupFlag] = []
    if any(
        v["reason"] in (WarmupReason.UNEXPLAINED.value, WarmupReason.NO_SIGNAL.value)
        for v in per.values()
    ):
        flags.append(WarmupFlag.UNEXPLAINED_GAP)
    if gap_max is not None and (
        gap_max * delta > thresholds.large_gap
        or gap_max > thresholds.large_gap_span_fraction * span_bars
    ):
        flags.append(WarmupFlag.LARGE_GAP)
    if n_valid_at_start < thresholds.min_valid_instruments:
        flags.append(WarmupFlag.FEW_VALID_INSTRUMENTS)
    span = end - start
    earliest_bar = min((as_utc(v["first_bar"]) for v in per.values()), default=None)
    return {
        "lookback_bars": declaration.lookback_bars,
        "window_start": start.isoformat(),
        # Reported beside is_span_coverage: a late first row with an equally late first bar is
        # missing data (instruments not yet listed), not warmup. Shares of the requested span.
        "first_populated": None if first_populated is None else first_populated.isoformat(),
        "leading_unpopulated_share": span_share(first_populated, start, span),
        "earliest_bar": None if earliest_bar is None else earliest_bar.isoformat(),
        "leading_no_bar_share": span_share(earliest_bar, start, span),
        "n_instruments_valid_at_window_start": n_valid_at_start,
        "warmup_gap_bars_max": gap_max,
        "reason_counts": reason_counts,
        "flags": [flag.value for flag in flags],
        "per_instrument": per,
    }


def summarize_warmup(
    signal_df: pd.DataFrame | None,
    *,
    bars_by_instrument: Mapping[str, Sequence[pd.Timestamp]],
    declaration: WarmupDeclaration,
    thresholds: WarmupThresholds,
) -> dict[str, object]:
    """The ``warmup`` eval-result block (JSON, add-only): per instrument the first bar,
    first finite signal, leading gap and :class:`WarmupReason`. ``bars_by_instrument``
    holds real timestamps, never forward-filled.
    """
    first_valid_by_inst: dict[str, pd.Timestamp] = {}
    if signal_df is not None:
        for inst in bars_by_instrument:
            if inst in signal_df:
                first_idx = signal_df[inst].first_valid_index()
                if first_idx is not None:
                    first_valid_by_inst[inst] = pd.Timestamp(first_idx)
    first_populated = (
        as_utc(signal_df.dropna(how="all").index.min())
        if signal_df is not None and signal_df.notna().any(axis=None)
        else None
    )
    return _summarize_warmup_from_first_valid(
        first_valid_by_inst=first_valid_by_inst,
        first_populated=first_populated,
        bars_by_instrument=bars_by_instrument,
        declaration=declaration,
        thresholds=thresholds,
    )


def summarize_warmup_panel(
    signal_panel: ChunkedPanel | None,
    *,
    bars_by_instrument: Mapping[str, Sequence[pd.Timestamp]],
    declaration: WarmupDeclaration,
    thresholds: WarmupThresholds,
) -> dict[str, object]:
    """:func:`summarize_warmup` over a :class:`ChunkedPanel` without dense materialisation."""
    first_valid_by_inst = signal_panel.first_valid_by_column() if signal_panel is not None else {}
    bounds = signal_panel.index_bounds() if signal_panel is not None else None
    first_populated = as_utc(bounds[0]) if bounds is not None else None
    return _summarize_warmup_from_first_valid(
        first_valid_by_inst=first_valid_by_inst,
        first_populated=first_populated,
        bars_by_instrument=bars_by_instrument,
        declaration=declaration,
        thresholds=thresholds,
    )
