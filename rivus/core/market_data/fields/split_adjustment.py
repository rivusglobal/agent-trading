"""Read-time stock-split adjustment of the SEC per-share fields.

Stored values stay as filed. A daily bar carries ``split_factor``: the number its vendor prices were
divided by, taken from the same response. A value filed on day ``d`` is divided by the factor of the
last daily bar on or before ``d``, which puts it on the share basis of the stored closes, splits
after the read date included: value / close is what was knowable then, the per-share level alone
reflects later splits. A name whose factor is unknown, and any read on a non-daily grid without
served daily bars, is missing, never unadjusted.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

import pandas as pd

from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    TIINGO_IEX,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.equity_adjustment_resync import DAILY_FREQUENCY
from rivus.core.market_data.fields.ingestion.constant import SPLIT_ADJUSTED_FIELD_NAMES
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.trading_calendar import MarketCalendar, calendar_through

# Written beside the series of a run-private field root, whose bars cover only the run's window.
SPLIT_FACTORS_FILENAME = "split_factors.json"
_SPLIT_FACTOR_PREFIXES = (TIINGO_IEX, YFINANCE_EQUITY, GENERIC_US_EQUITY_PREFIX)


def _valid_factor(factor: float) -> bool:
    """True only for a finite, strictly positive split factor."""
    return math.isfinite(factor) and factor > 0.0


def asof_bar_day(asof: datetime) -> date:
    """The latest daily US-equity session date that can be sealed by ``asof``.

    An exact UTC midnight (a daily bar's ``bar_end_instant`` = ``bar_start + 1d`` or an
    exchange session midnight) seals bars through the prior calendar day; an intraday
    instant covers through its own UTC date. Snapping backward to the last XNYS session
    prevents a weekend or exchange holiday between the last trading bar and ``asof``
    from reading as a missing split-factor bar.
    """
    prior = asof.astimezone(timezone.utc) - timedelta(microseconds=1)
    calendar = calendar_through(MarketCalendar.XNYS, prior)
    session = calendar.date_to_session(pd.Timestamp(prior.date()), direction="previous")
    return date(session.year, session.month, session.day)


class _StagedFactors(TypedDict):
    last: str
    steps: list[tuple[str, float]]


@dataclass(frozen=True)
class SplitFactors:
    """One instrument's daily-bar factors: ``(first day, factor)`` of each run, up to ``last``.

    A NaN factor is a run of bars that carry none.
    """

    steps: tuple[tuple[date, float], ...]
    last: date

    def at(self, day: date) -> float:
        """The factor of the last bar on or before ``day``; NaN if outside span or invalid."""
        index = bisect.bisect_right(self.steps, day, key=lambda step: step[0])
        if not index or day > self.last:
            return math.nan
        factor = self.steps[index - 1][1]
        return factor if _valid_factor(factor) else math.nan

    def known_across(self, start: date, end: date) -> bool:
        """Whether every bar step spanning ``[start, end]`` carries a finite positive factor."""
        if not self.steps or end < start or end > self.last:
            return False
        lo = bisect.bisect_right(self.steps, start, key=lambda step: step[0])
        if lo == 0:
            return False
        hi = bisect.bisect_right(self.steps, end, key=lambda step: step[0])
        return all(_valid_factor(factor) for _, factor in self.steps[lo - 1 : hi])

    def factor_for_interval(self, filing_day: date, asof_day: date) -> float:
        """The factor on ``filing_day`` iff every step in ``[filing_day, asof_day]`` is known."""
        end = asof_day if asof_day >= filing_day else filing_day
        if not self.known_across(filing_day, end):
            return math.nan
        return self.at(filing_day)


NO_FACTORS = SplitFactors((), date.min)


def share_basis_frequency(frequency: str, served_frequencies: Collection[str] | None = None) -> str:
    """Bar frequency supplying the share basis for split-adjusted fields."""
    if served_frequencies is not None and DAILY_FREQUENCY in served_frequencies:
        return DAILY_FREQUENCY
    return frequency


def off_share_basis(field_name: str, frequency: str) -> bool:
    """Whether bars of ``frequency`` are on another share basis than the adjusted field."""
    return field_name in SPLIT_ADJUSTED_FIELD_NAMES and frequency != DAILY_FREQUENCY


def factors_from_bars(provider: BarProvider, instrument_id: str) -> SplitFactors:
    # Only these series can hold rows from a source that states the factor.
    prefix, separator, _ = instrument_id.partition(":")
    if not separator or prefix not in _SPLIT_FACTOR_PREFIXES:
        return NO_FACTORS
    bars = provider.get_bars(instrument_id, 0, DAILY_FREQUENCY)
    if not bars:
        return NO_FACTORS
    steps: list[tuple[date, float]] = []
    for bar in bars:
        raw = float(bar.split_factor)
        factor = raw if _valid_factor(raw) else math.nan
        previous = steps[-1][1] if steps else None
        if previous is None or not (
            math.isclose(factor, previous, rel_tol=1e-6)
            or (math.isnan(factor) and math.isnan(previous))
        ):
            steps.append((bar.timestamp.date(), factor))
    return SplitFactors(tuple(steps), bars[-1].timestamp.date())


def _read_file(root: Path) -> dict[str, _StagedFactors]:
    path = root / SPLIT_FACTORS_FILENAME
    file_port = require_local_file_io()
    return json.loads(file_port.read_bytes(path)) if path.exists() else {}


def write_split_factors(root: Path, provider: BarProvider, instrument_ids: Iterable[str]) -> None:
    """Record in ``root`` each instrument's factors over its whole stored history."""
    entries = _read_file(root)
    for instrument_id in instrument_ids:
        factors = factors_from_bars(provider, instrument_id)
        if factors.steps:
            entries[instrument_id] = _StagedFactors(
                last=factors.last.isoformat(),
                steps=[(day.isoformat(), factor) for day, factor in factors.steps],
            )
    file_port = require_local_file_io()
    file_port.atomic_write_bytes(
        root / SPLIT_FACTORS_FILENAME, json.dumps(entries, sort_keys=True).encode()
    )


def split_factors(root: Path, provider: BarProvider, instrument_id: str) -> SplitFactors:
    """The staged record of ``root`` when it has one, else the instrument's stored daily bars."""
    if not (root / SPLIT_FACTORS_FILENAME).exists():
        return factors_from_bars(provider, instrument_id)
    entry = _read_file(root).get(instrument_id)
    if entry is None:
        return NO_FACTORS
    return SplitFactors(
        tuple((date.fromisoformat(day), float(factor)) for day, factor in entry["steps"]),
        date.fromisoformat(entry["last"]),
    )
