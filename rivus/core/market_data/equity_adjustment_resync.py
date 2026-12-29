"""Adjustment-basis staleness detection for equity bar caches.

US-equity bars (daily and intraday) are split-adjusted, so a shard cached before a split holds
the old basis while looking complete, and a tail append would splice two bases.

Signal: the close of the newest date (intraday: newest bar) present in BOTH cache and a fresh
window must match
within tolerance (vendors restate the whole series on a split; the returned :class:`Bar` has
no ``splitFactor``/``divCash``). On mismatch the caller opens a new ledger epoch: older shards
read as absent and the series is re-downloaded from its oldest stored bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Final, Mapping, Optional

from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)

# Structured-log event emitted when a basis change opens a new ledger epoch.
EQUITY_ADJUSTMENT_RESYNC_EVENT: Final[str] = "equity_adjustment_resync"

DAILY_FREQUENCY: Final[str] = "1d"

# Relative-close tolerance separating a genuine adjustment-basis change from
# benign noise on a shared date. The smallest routine stock split (5:4 = 1.25x)
# moves a same-date close by 25%; a material stock dividend by >=5%. Meanwhile a
# single cash dividend re-adjustment (out-of-contract vendor drift) and vendor
# rounding stay well under 1%. 2% sits cleanly between the two: it never trips on
# dividend/rounding drift, always trips on any split or stock dividend.
ADJUSTMENT_BASIS_REL_TOLERANCE: Final[float] = 0.02

_REL_DIFF_EPSILON: Final[float] = 1e-9


@dataclass(frozen=True)
class AdjustmentBasisChange:
    """A detected adjustment-basis mismatch on a shared date."""

    instrument_id: str
    frequency: str
    sample_date: date
    cached_close: float
    fetched_close: float
    rel_diff: float


def is_equity_daily_instrument(instrument_id: str, frequency: str) -> bool:
    """Return True for a US-equity instrument at the daily frequency."""
    return frequency == DAILY_FREQUENCY and is_us_equity_instrument(instrument_id)


def is_us_equity_instrument(instrument_id: str) -> bool:
    """Return True for a vendor-pinned or generic US-equity instrument id."""
    prefix, separator, _feedcode = instrument_id.partition(":")
    if not separator:
        return False
    return prefix in us_equity_instrument_prefixes() or prefix == GENERIC_US_EQUITY_PREFIX


def detect_adjustment_basis_change(
    instrument_id: str,
    frequency: str,
    cached_closes_by_date: Mapping[date, float],
    fetched_closes_by_date: Mapping[date, float],
    *,
    rel_tolerance: float = ADJUSTMENT_BASIS_REL_TOLERANCE,
) -> Optional[AdjustmentBasisChange]:
    """Detect an adjustment-basis change between a cache and a fresh fetch."""
    if rel_tolerance < 0:
        raise ValueError(f"rel_tolerance must be non-negative, got {rel_tolerance}")
    shared_dates = set(cached_closes_by_date) & set(fetched_closes_by_date)
    if not shared_dates:
        return None
    sample_date = max(shared_dates)
    cached_close = cached_closes_by_date[sample_date]
    fetched_close = fetched_closes_by_date[sample_date]
    denominator = max(abs(cached_close), abs(fetched_close), _REL_DIFF_EPSILON)
    rel_diff = abs(cached_close - fetched_close) / denominator
    if rel_diff <= rel_tolerance:
        return None
    return AdjustmentBasisChange(
        instrument_id=instrument_id,
        frequency=frequency,
        sample_date=sample_date,
        cached_close=cached_close,
        fetched_close=fetched_close,
        rel_diff=rel_diff,
    )
