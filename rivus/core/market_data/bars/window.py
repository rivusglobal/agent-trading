"""The UTC interval a bar read is clipped to."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.instrument_convention import has_precise_trade_bar_window


@dataclass(frozen=True)
class BarWindow:
    """``[start, end)`` on the bar's close instant.

    ``inclusive_end`` keeps a bar closing exactly at ``end``.
    """

    start: datetime
    end: datetime
    inclusive_end: bool = False


def _bar_is_inside_window(
    bar: Bar,
    instrument_id: str,
    frequency: str,
    window: BarWindow,
) -> bool:
    """Apply point-bar or generic-Polymarket close-instant interval semantics.

    Plain ``market_data_client.Bar`` carries the interval **start** as
    ``timestamp`` (start-aligned convention) and has no ``end_ts`` field, so
    the close/actionable instant is computed from the explicit ``frequency``
    Non-Polymarket windows are half-open ``[start, end)`` on the close
    instant by default; ``inclusive_end`` (used by the per-UTC-day streaming
    partition) keeps the bar ending exactly at ``end`` in the window so a bar
    closing at UTC midnight is not dropped from both adjacent day slices.
    Polymarket windows are inclusive on both boundaries.
    """
    start = window.start
    end = window.end
    inclusive_end = window.inclusive_end
    if not has_precise_trade_bar_window(instrument_id):
        delta = FREQUENCY_DELTAS[Frequency(frequency)]
        bar_end = bar.timestamp + delta
        if inclusive_end:
            return start <= bar_end <= end
        return start <= bar_end < end
    bucket_delta = PREDICTION_FREQUENCY_DELTAS.get(frequency)
    if bucket_delta is None:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")
    return bar.timestamp >= start and bar.timestamp + bucket_delta <= end


def filter_bars_in_window(
    bars: Sequence[Bar],
    instrument_id: str,
    frequency: str,
    window: BarWindow,
) -> list[Bar]:
    """Filter ``bars`` by :func:`_bar_is_inside_window`, resolving convention and delta once."""
    if not bars:
        return []
    start = window.start
    end = window.end
    if not has_precise_trade_bar_window(instrument_id):
        delta = FREQUENCY_DELTAS[Frequency(frequency)]
        lo = start - delta
        hi = end - delta
        if window.inclusive_end:
            return [bar for bar in bars if lo <= bar.timestamp <= hi]
        return [bar for bar in bars if lo <= bar.timestamp < hi]
    bucket_delta = PREDICTION_FREQUENCY_DELTAS.get(frequency)
    if bucket_delta is None:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")
    hi = end - bucket_delta
    return [bar for bar in bars if start <= bar.timestamp <= hi]
