"""Dense read adapter for sparse generic Polymarket trade-derived OHLCV bars."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

from rivus.core.market_data.bars.bar_builder import bucket_start_for_timestamp
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.contracts.fetch_window import contract_fetch_window
from rivus.core.prediction_markets.contracts.liveness import overlaps_contract_life
from rivus.core.prediction_markets.data.types import DensifyDaySlice


def iter_complete_bucket_starts(
    start: datetime,
    end: datetime,
    bucket_delta: timedelta,
) -> List[datetime]:
    """Return bucket-start times for complete buckets within ``[start, end]``.

    Complete means ``start + delta <= end``; the label is the bucket start.
    """
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    first_start = bucket_start_for_timestamp(start, bucket_delta)
    starts: list[datetime] = []
    bucket_start = first_start
    while bucket_start < end:
        bucket_close = bucket_start + bucket_delta
        if bucket_start >= start and bucket_close <= end:
            starts.append(bucket_start)
        bucket_start += bucket_delta
    return starts


def densify_trade_bars(
    sparse_bars: List[Bar],
    start: datetime,
    end: datetime,
    frequency: str,
) -> List[Bar]:
    """Fill no-trade buckets after the first sparse bar with flat OHLC and volume 0.

    Read-time only (durable cache and live producers stay sparse); buckets before the first trade
    are omitted.
    """
    if frequency not in PREDICTION_FREQUENCY_DELTAS:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")
    if not sparse_bars:
        return []

    bucket_delta = PREDICTION_FREQUENCY_DELTAS[frequency]
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    by_start = {bar.timestamp: bar for bar in sparse_bars}
    first_trade_start = min(by_start)
    starts = [
        bucket_start
        for bucket_start in iter_complete_bucket_starts(start, end, bucket_delta)
        if bucket_start >= first_trade_start
    ]

    dense: list[Bar] = []
    last_close: float | None = None
    instrument_id = sparse_bars[0].instrument_id
    for start_ts in starts:
        existing = by_start.get(start_ts)
        if existing is not None:
            last_close = float(existing.close)
            dense.append(existing)
            continue
        if last_close is None:
            continue
        dense.append(
            Bar(
                instrument_id=instrument_id,
                timestamp=start_ts,
                open=last_close,
                high=last_close,
                low=last_close,
                close=last_close,
                volume=0.0,
            )
        )
    return dense


@dataclass(frozen=True)
class DensifyCarryState:
    """Cross-day carry threaded through sequential :func:`densify_trade_day_slice`
    calls so a per-day walk reproduces :func:`densify_trade_bars`'s
    whole-window output exactly, including at day boundaries.

    Attributes:
        last_close: The most recent real trade close price seen so far, used to
            forward-fill the next no-trade bucket. ``None`` exactly while no
            real trade has been observed yet, which is also what makes buckets
            before the first trade get omitted rather than forward-filled —
            mirroring :func:`densify_trade_bars`'s "no pre-market forward
            fill" rule. This single field carries both facts deliberately: a
            separate ``seen_first_trade`` flag would be a second source of
            truth for the same condition and could drift out of sync with it.
    """

    last_close: Optional[float] = None


def densify_trade_day_slice(
    sparse_day_bars: List[Bar],
    day: DensifyDaySlice,
    carry: DensifyCarryState,
) -> Tuple[List[Bar], DensifyCarryState]:
    """Incremental one-UTC-day sibling of :func:`densify_trade_bars`.

    A naive per-day call would treat each day as its own first-trade window (dropping the prefix,
    ``[]`` for a quiet day), so state is threaded through ``carry`` across ascending days. Bucket
    starts are on the absolute-epoch grid and every ``PREDICTION_FREQUENCY_DELTAS`` divides
    86400s, so concatenated days reproduce the whole-window output exactly.

    With ``spec``, the day is bounded to contract life by the same :func:`contract_fetch_window`
    clamp as the eager path; a non-overlapping day returns ``([], carry)``.

    Args:
        sparse_day_bars: real bars in ``[day.day_start, day.day_end)``; may be empty.
        day: instrument id (needed to build filled bars), UTC day bounds, frequency, spec.
        carry: previous day's state, ``DensifyCarryState()`` for the first day.
    """
    instrument_id = day.instrument_id
    day_start = day.day_start
    day_end = day.day_end
    frequency = day.frequency
    spec = day.spec
    if frequency not in PREDICTION_FREQUENCY_DELTAS:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")

    bucket_delta = PREDICTION_FREQUENCY_DELTAS[frequency]
    if day_start.tzinfo is None:
        day_start = day_start.replace(tzinfo=timezone.utc)
    if day_end.tzinfo is None:
        day_end = day_end.replace(tzinfo=timezone.utc)

    window_start, window_end = day_start, day_end
    if spec is not None:
        if not overlaps_contract_life(spec, day_start, day_end):
            return [], carry
        window_start, window_end = contract_fetch_window(spec, day_start, day_end)

    by_start = {bar.timestamp: bar for bar in sparse_day_bars}
    last_close = carry.last_close
    dense: list[Bar] = []
    for start_ts in iter_complete_bucket_starts(window_start, window_end, bucket_delta):
        existing = by_start.get(start_ts)
        if existing is not None:
            last_close = float(existing.close)
            dense.append(existing)
            continue
        if last_close is None:
            continue
        dense.append(
            Bar(
                instrument_id=instrument_id,
                timestamp=start_ts,
                open=last_close,
                high=last_close,
                low=last_close,
                close=last_close,
                volume=0.0,
            )
        )
    return dense, DensifyCarryState(last_close=last_close)
