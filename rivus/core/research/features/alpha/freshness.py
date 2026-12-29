"""Cross-section membership and forward-return validity at a timestamp, so
``AlphaIcRunner`` signal and label sides agree and interior gaps are never frozen.
Pure; callers log.
"""

from __future__ import annotations

import bisect
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np
import pandas as pd

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid


def fresh_trail(bars: Sequence[Bar], ts: datetime, lookback: int) -> list[Bar]:
    """The trailing ``lookback`` bars up to ``ts``, or ``[]`` unless the newest bar is
    exactly at ``ts`` (never shortened or padded). ``bars`` must be ascending and is not
    re-sorted; bisect keeps the grid walk from being O(n^2).
    """
    idx = bisect.bisect_right(bars, ts, key=lambda b: b.timestamp)
    if idx == 0 or bars[idx - 1].timestamp != ts:
        return []
    return list(bars[max(0, idx - lookback) : idx])


def sealed_trail(
    bars: Sequence[Bar], asof: datetime, bar_delta: timedelta, lookback: int
) -> list[Bar]:
    """The trailing ``lookback`` bars sealed by ``asof`` for an off-grid instrument.

    A bar stamped ``T`` is visible once ``T + bar_delta <= asof``. ``[]`` unless the
    newest is the latest that could have sealed: a gap reads absent, never stale.
    """
    idx = bisect.bisect_right(bars, asof - bar_delta, key=lambda b: b.timestamp)
    if idx == 0 or bars[idx - 1].timestamp + 2 * bar_delta <= asof:
        return []
    return list(bars[max(0, idx - lookback) : idx])


def contiguous_suffix(trail: list[Bar], bar_delta: timedelta, max_gap_bars: int) -> list[Bar]:
    """The newest run of ``trail`` with no hole over ``max_gap_bars``, so a lookback never
    bridges a data hole. Continuous grids only; may only shorten.
    """
    limit = bar_delta * (max_gap_bars + 1)
    for i in range(len(trail) - 1, 0, -1):
        if trail[i].timestamp - trail[i - 1].timestamp > limit:
            return trail[i:]
    return trail


def contiguous_forward_mask(
    index: pd.DatetimeIndex, horizon_bars: int, grid: BarGrid
) -> np.ndarray:
    """True at row i iff ``i + horizon_bars`` is in range and exactly that many expected
    bars later.

    ``CONTINUOUS``: by elapsed time. Calendar-bound: by session positions, so weekend
    gaps pass and missing weekdays fail.
    """
    n = len(index)
    mask = np.zeros(n, dtype=bool)
    if horizon_bars <= 0 or horizon_bars >= n:
        return mask
    if grid.market_calendar is MarketCalendar.CONTINUOUS:
        deltas = index[horizon_bars:] - index[: n - horizon_bars]
        mask[: n - horizon_bars] = deltas == (horizon_bars * grid.bar_delta)
        return mask
    pos = grid.session_positions(index)
    mask[: n - horizon_bars] = (
        (pos[: n - horizon_bars] >= 0)
        & (pos[horizon_bars:] >= 0)
        & ((pos[horizon_bars:] - pos[: n - horizon_bars]) == horizon_bars)
    )
    return mask


def offgrid_timestamp_count(index: pd.DatetimeIndex, grid: BarGrid) -> int | None:
    """Diagnostic count of ``index`` entries off ``grid`` (gates nothing). ``None``, never 0,
    for continuous grids. Surfaces a wrong or stale exchange calendar that would otherwise
    look like a weak alpha.
    """
    if grid.market_calendar is MarketCalendar.CONTINUOUS:
        return None
    pos = grid.session_positions(index)
    return int((pos < 0).sum())
