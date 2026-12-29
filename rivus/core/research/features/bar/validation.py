"""Validation of live-fetched bars before anything is written.

One check for every caller of the live-fetch seam: an invalid batch raises
:class:`BarValidationError` before the scratch cache or the cold store sees a row, so there is
never a half-written series to repair.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timedelta
from typing import Final, Sequence

from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.sources.ashare_bar_source import ASHARE_INSTRUMENT_PREFIXES
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    MASSIVE_EQUITY,
    POLYGON_EQUITY,
    TIINGO_IEX,
    TWELVE_DATA_EQUITY,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.freq_tolerance import freq_tolerance

_EXAMPLE_LIMIT = 3

_EQUITY_POSITIVE_PRICE_PREFIXES: Final[frozenset[str]] = frozenset(
    {
        *ASHARE_INSTRUMENT_PREFIXES,
        GENERIC_US_EQUITY_PREFIX,
        TIINGO_IEX,
        YFINANCE_EQUITY,
        TWELVE_DATA_EQUITY,
        POLYGON_EQUITY,
        MASSIVE_EQUITY,
    }
)


def _requires_positive_price(instrument_id: str) -> bool:
    """Equity bars must carry strictly positive OHLC; non-equity venues (e.g. settled
    prediction markets at 0.0) are excluded."""
    prefix, separator, _symbol = instrument_id.partition(":")
    if not separator:
        return False
    return prefix in _EQUITY_POSITIVE_PRICE_PREFIXES or prefix.endswith("_equity")


class BarValidationError(ValueError):
    """A fetched batch broke a bar invariant; ``rule`` names which, ``examples`` the offenders."""

    def __init__(self, instrument_id: str, frequency: str, rule: str, examples: Sequence[str]):
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.rule = rule
        self.examples = tuple(examples)
        super().__init__(
            f"invalid bars for {safe_log_text(instrument_id)} at {safe_log_text(frequency)}: "
            f"{rule}; e.g. {safe_log_text('; '.join(self.examples))}"
        )


def validate_bars(
    bars: Sequence[Bar],
    instrument_id: str,
    frequency: str,
    start: datetime | None,
    end: datetime,
) -> None:
    """Raise :class:`BarValidationError` unless every bar is well formed: aware UTC stamps
    in ``[start, end]`` (a bar opening one bar before ``start`` is allowed), no duplicate
    stamps, ``high >= max(open, close)``, ``low <= min(open, close)``, finite prices
    (strictly positive for equity instruments), and finite non-negative volume.
    """

    def fail(rule: str, offenders: Sequence[Bar]) -> BarValidationError:
        return BarValidationError(
            instrument_id,
            frequency,
            rule,
            [_describe(bar) for bar in offenders[:_EXAMPLE_LIMIT]],
        )

    tolerance = freq_tolerance(frequency)
    not_utc = [bar for bar in bars if bar.timestamp.utcoffset() != timedelta(0)]
    if not_utc:
        raise fail("timestamp is not timezone-aware UTC", not_utc)
    outside = [
        bar
        for bar in bars
        if bar.timestamp > end or (start is not None and bar.timestamp < start - tolerance)
    ]
    if outside:
        raise fail(f"timestamp outside the requested window ending {end.isoformat()}", outside)
    stamp_counts = Counter(bar.timestamp for bar in bars)
    duplicated = [bar for bar in bars if stamp_counts[bar.timestamp] > 1]
    if duplicated:
        raise fail("duplicate timestamp", duplicated)
    non_finite = [
        bar
        for bar in bars
        if not all(math.isfinite(v) for v in (bar.open, bar.high, bar.low, bar.close, bar.volume))
    ]
    if non_finite:
        raise fail("non-finite price or volume", non_finite)
    if _requires_positive_price(instrument_id):
        non_positive = [
            bar
            for bar in bars
            if not all(v > 0.0 for v in (bar.open, bar.high, bar.low, bar.close))
        ]
        if non_positive:
            raise fail("non-positive equity price", non_positive)
    bad_high = [bar for bar in bars if bar.high < max(bar.open, bar.close)]
    if bad_high:
        raise fail("high below max(open, close)", bad_high)
    bad_low = [bar for bar in bars if bar.low > min(bar.open, bar.close)]
    if bad_low:
        raise fail("low above min(open, close)", bad_low)
    negative = [bar for bar in bars if bar.volume < 0]
    if negative:
        raise fail("negative volume", negative)


def _describe(bar: Bar) -> str:
    return (
        f"{bar.timestamp.isoformat()} o={bar.open} h={bar.high} l={bar.low} "
        f"c={bar.close} v={bar.volume}"
    )
