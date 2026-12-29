"""Detect a front-adjusted (qfq) basis restatement between stored and fresh A-share bars.

Each ex-date rescales every earlier multiplicative qfq price by one constant factor. The US 2%
basis check misses small dividends (splicing two bases) and freezes larger ones, so the signal
here is per-bar proportionality at any size above rounding. A legacy stored bar with non-positive
prices (from retired additive qfq) against a positive fetched bar also signals a basis restatement
so a resync bumps the epoch cleanly instead of refusing. Anything else returns ``None`` and the
grow-only writer still refuses genuine conflicts.
"""

from __future__ import annotations

import math
from datetime import date
from statistics import median
from typing import Final, Mapping, Optional, Sequence

from rivus.core.market_data.equity_adjustment_resync import AdjustmentBasisChange

# Tolerance floor matching 3-decimal quoted precision so benign vendor rounding never trips a
# full-history resync while any real dividend or split restatement does.
QFQ_PRICE_HALF_UNIT: Final[float] = 0.0005

_PRICE_FIELDS: Final[int] = 4  # open, high, low, close


def _rounding_band(prices: Sequence[float]) -> float:
    """Largest ratio error rounding alone can put on this bar's prices (both sides rounded)."""
    return 2.0 * QFQ_PRICE_HALF_UNIT / min(abs(p) for p in prices)


def _usable(prices: Sequence[float]) -> bool:
    return len(prices) == _PRICE_FIELDS and all(math.isfinite(p) and p > 0 for p in prices)


def _finite_non_positive(prices: Sequence[float]) -> bool:
    return (
        len(prices) == _PRICE_FIELDS
        and all(math.isfinite(p) for p in prices)
        and any(p <= 0 for p in prices)
    )


def detect_qfq_basis_restatement(
    instrument_id: str,
    frequency: str,
    stored_ohlc_by_date: Mapping[date, Sequence[float]],
    fetched_ohlc_by_date: Mapping[date, Sequence[float]],
) -> Optional[AdjustmentBasisChange]:
    """The newest shared day whose prices all moved by one ratio beyond rounding, else
    ``None``.

    Every shared day must be internally proportional (OHLC ratios within twice the
    rounding band, finite and positive), else the whole verdict is ``None`` — except when
    a stored bar holds legacy non-positive additive-qfq prices while the fetched bar is
    positive, which always reports a basis change. Ratios may differ across days (several
    ex-dates).
    """
    change: Optional[AdjustmentBasisChange] = None
    for day in sorted(set(stored_ohlc_by_date) & set(fetched_ohlc_by_date), reverse=True):
        stored = [float(p) for p in stored_ohlc_by_date[day]]
        fetched = [float(p) for p in fetched_ohlc_by_date[day]]
        if not _usable(fetched):
            return None
        if _finite_non_positive(stored):
            if change is None:
                change = AdjustmentBasisChange(
                    instrument_id=instrument_id,
                    frequency=frequency,
                    sample_date=day,
                    cached_close=stored[3],
                    fetched_close=fetched[3],
                    rel_diff=1.0,
                )
            continue
        if not _usable(stored):
            return None
        band = max(_rounding_band(stored), _rounding_band(fetched))
        ratios = [f / s for f, s in zip(fetched, stored, strict=True)]
        ratio = median(ratios)
        if max(abs(r - ratio) for r in ratios) > 2.0 * band:
            return None
        if change is None and abs(ratio - 1.0) > band:
            stored_close, fetched_close = stored[3], fetched[3]
            change = AdjustmentBasisChange(
                instrument_id=instrument_id,
                frequency=frequency,
                sample_date=day,
                cached_close=stored_close,
                fetched_close=fetched_close,
                rel_diff=abs(stored_close - fetched_close) / max(stored_close, fetched_close),
            )
    return change
