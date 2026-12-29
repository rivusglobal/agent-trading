"""Read-time split adjustment of stored OKX tokenized-equity bars.

OKX does not restate history when the underlying stock splits: the stored price series jumps by
the split ratio while ``ctVal`` stays 1. Stored rows are never rewritten. A read divides the
prices of every bar that ended by the switch instant by ``ratio`` and multiplies its base volume
by it, which puts the whole series on the latest share basis (the same basis US-equity daily bars
carry). Quote volume is notional USDT and does not change.

A bar ``[start, start + frequency)`` that the switch lands inside opens on the old basis and
closes on the new one. Its open is divided; the extreme that sat on the old basis (high for
ratio > 1, low for ratio < 1) becomes the larger/smaller of the adjusted open and the close, so a
new-basis extreme beyond both is not recoverable, and the opposite extreme is clamped to include
the adjusted open and close so ``low <= min(open, close) <= max(open, close) <= high`` holds.
Its volume mixes both bases and is left as stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import numpy.typing as npt
import pandas as pd

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.client import Bar
from rivus.core.market_data.constant import PRICE_SPLITS_BY_SYMBOL

_UNRESTATED_PREFIXES = frozenset({"okx_perp", "okx_futures"})


@dataclass(frozen=True)
class OhlcColumns:
    open: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]
    low: npt.NDArray[np.float64]
    close: npt.NDArray[np.float64]


@dataclass(frozen=True)
class SplitAdjustedBars:
    open: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]
    low: npt.NDArray[np.float64]
    close: npt.NDArray[np.float64]
    quantity_scale: npt.NDArray[np.float64]  # multiply base-unit volume by this


def _splits_of(instrument_id: str) -> tuple[tuple[datetime, float], ...]:
    prefix, _, native = instrument_id.partition(":")
    coin = native.split("-", 1)[0]
    if prefix not in _UNRESTATED_PREFIXES or coin not in PRICE_SPLITS_BY_SYMBOL:
        return ()
    return PRICE_SPLITS_BY_SYMBOL[coin]


def split_adjusted_bars(
    instrument_id: str, timestamps: Sequence[datetime], ohlc: OhlcColumns, frequency: str
) -> SplitAdjustedBars:
    """OHLC on the latest share basis, plus the factor that scales base-unit quantities."""
    splits = _splits_of(instrument_id)
    scale = np.ones(len(timestamps), dtype=np.float64)
    o, h, lo, c = ohlc.open.copy(), ohlc.high.copy(), ohlc.low.copy(), ohlc.close.copy()
    if not splits:
        return SplitAdjustedBars(o, h, lo, c, scale)
    starts = pd.DatetimeIndex(timestamps)
    ends = starts + FREQUENCY_DELTAS[Frequency(frequency)]
    for switch, ratio in splits:
        stamp = pd.Timestamp(switch)
        before = np.asarray(ends <= stamp)
        for prices in (o, h, lo, c):
            prices[before] /= ratio
        scale[before] *= ratio
        straddle = np.asarray((starts < stamp) & (ends > stamp))
        o[straddle] /= ratio
        if ratio > 1:
            h[straddle] = np.maximum(o[straddle], c[straddle])
            lo[straddle] = np.minimum(lo[straddle], np.minimum(o[straddle], c[straddle]))
        elif ratio < 1:
            lo[straddle] = np.minimum(o[straddle], c[straddle])
            h[straddle] = np.maximum(h[straddle], np.maximum(o[straddle], c[straddle]))
    return SplitAdjustedBars(o, h, lo, c, scale)


def split_adjusted_bar_list(bars: list[Bar], frequency: str) -> list[Bar]:
    """``bars`` (one instrument's stored rows) on the latest share basis; inputs are not mutated."""
    if not bars or not _splits_of(bars[0].instrument_id):
        return bars
    adjusted = split_adjusted_bars(
        bars[0].instrument_id,
        [bar.timestamp for bar in bars],
        OhlcColumns(
            np.array([bar.open for bar in bars], dtype=np.float64),
            np.array([bar.high for bar in bars], dtype=np.float64),
            np.array([bar.low for bar in bars], dtype=np.float64),
            np.array([bar.close for bar in bars], dtype=np.float64),
        ),
        frequency,
    )
    return [
        replace(
            bar,
            open=float(o),
            high=float(h),
            low=float(lo),
            close=float(c),
            volume=bar.volume * float(scale),
            base_volume=None if bar.base_volume is None else bar.base_volume * float(scale),
            vwap=None if bar.vwap is None else bar.vwap / float(scale),
        )
        for bar, o, h, lo, c, scale in zip(
            bars,
            adjusted.open,
            adjusted.high,
            adjusted.low,
            adjusted.close,
            adjusted.quantity_scale,
            strict=True,
        )
    ]
