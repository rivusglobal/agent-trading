"""Read-time stock-split adjustment of per-share and share-count fields.

Stored values stay as filed. A daily bar carries ``split_factor``: the number its vendor prices were
divided by, taken from the same response. Per-share dollar fields divide by the factor on the
observation's reference date; share-count fields multiply by that factor after dividing out vendor
spin-off price factors occurring between the reference date and the read date (spin-offs after the
read date stay in because stored prices and volumes on the read date contain them). Real stock
splits and spin-offs are distinguished strictly by FINRA ``stockSplitFlag=S``. A name whose factor
or corporate-action classification is unknown, and any read on a non-daily grid without served
daily bars, is missing, never unadjusted.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import pandas as pd

from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    TIINGO_IEX,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.equity_adjustment_resync import DAILY_FREQUENCY
from rivus.core.market_data.fields.ingestion.constant import (
    DIV_TTM_PS,
    FINRA_DISSEMINATION_LAG_BUSINESS_DAYS,
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
    SHORT_INTEREST_SHARES,
    SPLIT_ADJUSTED_FIELD_NAMES,
    SPLIT_MULTIPLIED_FIELD_NAMES,
)
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.trading_calendar import MarketCalendar, calendar_through

# Written beside the series of a run-private field root, whose bars cover only the run's window.
SPLIT_FACTORS_FILENAME = "split_factors.json"
FINRA_SPLIT_FLAGS_DIRNAME = "finra_stock_splits"
_SPLIT_FACTOR_PREFIXES = (TIINGO_IEX, YFINANCE_EQUITY, GENERIC_US_EQUITY_PREFIX)
_EASTERN = ZoneInfo("America/New_York")
_SEC_13F_FILING_LAG_DAYS = 45
# FINRA reports settle semi-monthly (~15 calendar days apart); 25 days covers month-end and
# holiday shifts while failing closed on a missing settlement report.
_FINRA_SPLIT_MATCH_WINDOW_DAYS = 25
# US equities transitioned from T+2 to T+1 settlement on this effective date.
_US_T_PLUS_1_EFFECTIVE_DATE = date(2024, 5, 28)
_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9_\-]")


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


def finra_settlement_date(publication_date: date) -> date:
    """FINRA settlement date for ``publication_date`` (7 XNYS sessions prior)."""
    calendar = calendar_through(
        MarketCalendar.XNYS,
        datetime(
            publication_date.year,
            publication_date.month,
            publication_date.day,
            tzinfo=timezone.utc,
        ),
    )
    session = calendar.date_to_session(pd.Timestamp(publication_date), direction="previous")
    return calendar.session_offset(session, -FINRA_DISSEMINATION_LAG_BUSINESS_DAYS).date()


def sec_13f_quarter_end(available_date: date) -> date:
    """Latest calendar quarter-end on or before ``available_date - 45 days``."""
    cutoff = available_date - timedelta(days=_SEC_13F_FILING_LAG_DAYS)
    for month, day in ((12, 31), (9, 30), (6, 30), (3, 31)):
        candidate = date(cutoff.year, month, day)
        if cutoff >= candidate:
            return candidate
    return date(cutoff.year - 1, 12, 31)


def split_reference_day(field_name: str, timestamp: datetime) -> date:
    """Economic as-of date on which ``field_name``'s stored value was measured.

    FINRA short interest refers to its settlement date (7 NYSE sessions before publication);
    SEC Form 13F shares refer to the quarter-end (at least 45 days before availability);
    ``div_ttm_ps`` refers to the US-Eastern stamping date; other split-adjusted fields use the
    observation's UTC filing date.
    """
    if field_name == SHORT_INTEREST_SHARES:
        return finra_settlement_date(timestamp.astimezone(_EASTERN).date())
    if field_name == SEC_13F_INSTITUTIONAL_SHARES_HELD:
        return sec_13f_quarter_end(timestamp.astimezone(_EASTERN).date())
    if field_name == DIV_TTM_PS:
        return timestamp.astimezone(_EASTERN).date()
    return timestamp.date()


@dataclass(frozen=True)
class FinraSplitMetadata:
    """FINRA settlement dates and ``stockSplitFlag=S`` dates recorded for one instrument."""

    settlement_dates: tuple[date, ...]
    split_settlement_dates: frozenset[date]


class _StagedFactors(TypedDict):
    last: str
    steps: list[tuple[str, float]]
    spinoffs: list[tuple[str, float]]
    unverified_steps: list[str]


class _FinraSplitMetadataPayload(TypedDict):
    settlement_dates: list[str]
    split_settlement_dates: list[str]


@dataclass(frozen=True)
class SplitFactors:
    """One instrument's daily-bar factors: ``(first day, factor)`` of each run, up to ``last``.

    A NaN factor is a run of bars that carry none. ``spinoff_events`` lists ``(ex_date, ratio)``
    for vendor factor steps confirmed as non-split spin-offs via FINRA ``stockSplitFlag``.
    ``unverified_step_dates`` lists ex-dates of factor steps lacking verified classification.
    """

    steps: tuple[tuple[date, float], ...]
    last: date
    spinoff_events: tuple[tuple[date, float], ...] = ()
    unverified_step_dates: tuple[date, ...] = ()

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

    def share_count_factor_for_interval(self, ref_day: date, read_day: date) -> float:
        """Share-count factor for ``ref_day`` read on ``read_day``, excluding interim spin-offs.

        Starts from ``factor_for_interval(ref_day, read_day)`` and divides out every confirmed
        spin-off with ``ref_day < ex_date <= read_day``. Spin-offs after ``read_day`` stay in so
        prices and volumes on ``read_day`` remain on the same basis. Returns NaN if any factor
        step in ``(ref_day, read_day]`` lacks verified FINRA ``stockSplitFlag`` classification.
        """
        base = self.factor_for_interval(ref_day, read_day)
        if math.isnan(base) or read_day <= ref_day:
            return base
        for step_day in self.unverified_step_dates:
            if ref_day < step_day <= read_day:
                return math.nan
        spinoff_product = 1.0
        for ex_date, ratio in self.spinoff_events:
            if ref_day < ex_date <= read_day:
                spinoff_product *= ratio
        return base / spinoff_product

    def factor_for_field(self, field_name: str, ref_day: date, read_day: date) -> float:
        """Effective split factor for ``field_name`` on ``ref_day`` read at ``read_day``."""
        if field_name in SPLIT_MULTIPLIED_FIELD_NAMES:
            return self.share_count_factor_for_interval(ref_day, read_day)
        return self.factor_for_interval(ref_day, read_day)


NO_FACTORS = SplitFactors((), date.min)


def share_basis_frequency(frequency: str, served_frequencies: Collection[str] | None = None) -> str:
    """Bar frequency supplying the share basis for split-adjusted fields."""
    if served_frequencies is not None and DAILY_FREQUENCY in served_frequencies:
        return DAILY_FREQUENCY
    return frequency


def off_share_basis(field_name: str, frequency: str) -> bool:
    """Whether bars of ``frequency`` are on another share basis than the adjusted field."""
    return field_name in SPLIT_ADJUSTED_FIELD_NAMES and frequency != DAILY_FREQUENCY


def _step_changes(steps: Sequence[tuple[date, float]]) -> list[tuple[date, float]]:
    """Every ``(ex_date, ratio)`` transition between valid adjacent steps."""
    changes: list[tuple[date, float]] = []
    for index in range(1, len(steps)):
        previous = steps[index - 1][1]
        current_day, current = steps[index]
        if (
            _valid_factor(previous)
            and _valid_factor(current)
            and not math.isclose(previous, current, rel_tol=1e-6)
        ):
            changes.append((current_day, previous / current))
    return changes


def _ex_date_settlement_day(ex_date: date) -> date:
    """NYSE session when trades on ``ex_date`` settle (T+1 from effective date, else T+2)."""
    lag = 1 if ex_date >= _US_T_PLUS_1_EFFECTIVE_DATE else 2
    calendar = calendar_through(
        MarketCalendar.XNYS,
        datetime(ex_date.year, ex_date.month, ex_date.day, tzinfo=timezone.utc),
    )
    session = calendar.date_to_session(pd.Timestamp(ex_date), direction="next")
    return calendar.session_offset(session, lag).date()


def _match_finra_settlement(
    ex_date: date,
    settlements: Sequence[date],
    split_settlements: frozenset[date],
) -> date | None:
    """Settlement cycle that reflects ``ex_date`` under T+1/T+2 rules, or ``None`` if unverified."""
    idx = bisect.bisect_left(settlements, ex_date)
    if idx >= len(settlements):
        return None
    matched = settlements[idx]
    if (matched - ex_date).days > _FINRA_SPLIT_MATCH_WINDOW_DAYS:
        return None
    # When ex_date has not yet settled by ``matched`` (T+1/T+2 cutoff), that snapshot still
    # reflects pre-split settled positions; FINRA stamps stockSplitFlag=S on the next cycle.
    if matched < _ex_date_settlement_day(ex_date) and matched not in split_settlements:
        if idx + 1 >= len(settlements):
            return None
        next_settlement = settlements[idx + 1]
        if (next_settlement - matched).days > _FINRA_SPLIT_MATCH_WINDOW_DAYS:
            return None
        return next_settlement
    return matched


def _classify_step_changes(
    steps: Sequence[tuple[date, float]],
    finra_metadata: FinraSplitMetadata | None,
) -> tuple[tuple[tuple[date, float], ...], tuple[date, ...]]:
    """Classify bar factor steps into confirmed spin-offs vs unverified steps via FINRA flags."""
    changes = _step_changes(steps)
    if not changes:
        return (), ()
    if finra_metadata is None or not finra_metadata.settlement_dates:
        return (), tuple(day for day, _ in changes)

    settlements = finra_metadata.settlement_dates
    split_settlements = finra_metadata.split_settlement_dates
    grouped: dict[date, list[tuple[date, float]]] = {}
    unverified: list[date] = []

    for ex_date, ratio in changes:
        matched = _match_finra_settlement(ex_date, settlements, split_settlements)
        if matched is None:
            unverified.append(ex_date)
            continue
        if matched not in grouped:
            grouped[matched] = []
        grouped[matched].append((ex_date, ratio))

    spinoffs: list[tuple[date, float]] = []
    for matched, group in sorted(grouped.items()):
        if matched in split_settlements:
            # A single stockSplitFlag=S cannot disambiguate multiple factor steps in one cycle.
            if len(group) > 1:
                unverified.extend(day for day, _ in group)
        else:
            spinoffs.extend(group)
    return tuple(sorted(spinoffs)), tuple(sorted(unverified))


def _finra_metadata_path(root: Path, instrument_id: str) -> Path:
    canonical = canonical_field_instrument_id(instrument_id)
    safe = _UNSAFE_PATH_CHARS.sub("_", canonical)
    if not safe or safe in (".", ".."):
        raise ValueError(f"cannot derive FINRA split metadata filename for {instrument_id!r}")
    if root.is_symlink():
        raise ValueError(f"FINRA split metadata root may not be a symlink: {root}")
    resolved_root = root.resolve()
    raw_dir = root / FINRA_SPLIT_FLAGS_DIRNAME
    if raw_dir.is_symlink():
        raise ValueError(f"FINRA split metadata directory may not be a symlink: {raw_dir}")
    base = raw_dir.resolve()
    if base != resolved_root / FINRA_SPLIT_FLAGS_DIRNAME:
        raise ValueError(f"FINRA split metadata directory escapes {resolved_root}: {raw_dir}")
    raw_target = base / f"{safe}.json"
    if raw_target.is_symlink():
        raise ValueError(f"FINRA split metadata file may not be a symlink: {raw_target}")
    target = raw_target.resolve()
    if target.parent != base or target.name != f"{safe}.json":
        raise ValueError(f"FINRA split metadata path escapes {base}: {instrument_id!r}")
    return target


def _read_finra_split_metadata_at(path: Path) -> FinraSplitMetadata | None:
    if not path.exists():
        return None
    file_port = require_local_file_io()
    payload: _FinraSplitMetadataPayload = json.loads(file_port.read_bytes(path))
    settlements = tuple(sorted(date.fromisoformat(day) for day in payload["settlement_dates"]))
    splits = frozenset(date.fromisoformat(day) for day in payload["split_settlement_dates"])
    return FinraSplitMetadata(settlement_dates=settlements, split_settlement_dates=splits)


def read_finra_split_metadata(root: Path, instrument_id: str) -> FinraSplitMetadata | None:
    """Read FINRA settlement and ``stockSplitFlag=S`` dates stored for ``instrument_id``."""
    canonical = canonical_field_instrument_id(instrument_id)
    if not canonical:
        return None
    return _read_finra_split_metadata_at(_finra_metadata_path(root, instrument_id))


def write_finra_split_metadata(
    root: Path,
    instrument_id: str,
    settlement_dates: Iterable[date],
    split_settlement_dates: Iterable[date],
) -> None:
    """Merge and atomically persist FINRA settlement and ``stockSplitFlag=S`` dates."""
    path = _finra_metadata_path(root, instrument_id)
    lock_path = path.with_suffix(".lock")
    if lock_path.is_symlink():
        raise ValueError(f"FINRA split metadata lock file may not be a symlink: {lock_path}")
    new_settlements = tuple(settlement_dates)
    new_splits = tuple(split_settlement_dates)
    file_port = require_local_file_io()

    def _merge_and_write() -> None:
        existing = _read_finra_split_metadata_at(path)
        merged_settlements = set(existing.settlement_dates) if existing is not None else set()
        merged_splits = set(existing.split_settlement_dates) if existing is not None else set()
        merged_settlements.update(new_settlements)
        merged_splits.update(new_splits)
        payload: _FinraSplitMetadataPayload = {
            "settlement_dates": [day.isoformat() for day in sorted(merged_settlements)],
            "split_settlement_dates": [day.isoformat() for day in sorted(merged_splits)],
        }
        file_port.atomic_write_bytes(path, json.dumps(payload, sort_keys=True).encode())

    file_port.with_file_lock(lock_path, _merge_and_write)


def factors_from_bars(
    provider: BarProvider,
    instrument_id: str,
    *,
    finra_metadata: FinraSplitMetadata | None = None,
) -> SplitFactors:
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
    step_tuple = tuple(steps)
    spinoffs, unverified = _classify_step_changes(step_tuple, finra_metadata)
    return SplitFactors(step_tuple, bars[-1].timestamp.date(), spinoffs, unverified)


def _read_file(root: Path) -> dict[str, _StagedFactors]:
    path = root / SPLIT_FACTORS_FILENAME
    file_port = require_local_file_io()
    return json.loads(file_port.read_bytes(path)) if path.exists() else {}


def write_split_factors(
    root: Path,
    provider: BarProvider,
    instrument_ids: Iterable[str],
    *,
    metadata_root: Path | None = None,
) -> None:
    """Record in ``root`` each instrument's factors and corporate-action classifications."""
    entries = _read_file(root)
    meta_root = metadata_root if metadata_root is not None else root
    for instrument_id in instrument_ids:
        meta = read_finra_split_metadata(meta_root, instrument_id)
        factors = factors_from_bars(provider, instrument_id, finra_metadata=meta)
        if factors.steps:
            entries[instrument_id] = _StagedFactors(
                last=factors.last.isoformat(),
                steps=[(day.isoformat(), factor) for day, factor in factors.steps],
                spinoffs=[(day.isoformat(), ratio) for day, ratio in factors.spinoff_events],
                unverified_steps=[day.isoformat() for day in factors.unverified_step_dates],
            )
    file_port = require_local_file_io()
    file_port.atomic_write_bytes(
        root / SPLIT_FACTORS_FILENAME, json.dumps(entries, sort_keys=True).encode()
    )


def split_factors(root: Path, provider: BarProvider, instrument_id: str) -> SplitFactors:
    """The staged record of ``root`` when it has one, else the instrument's stored daily bars."""
    if not (root / SPLIT_FACTORS_FILENAME).exists():
        meta = read_finra_split_metadata(root, instrument_id)
        return factors_from_bars(provider, instrument_id, finra_metadata=meta)
    entry = _read_file(root).get(instrument_id)
    if entry is None:
        return NO_FACTORS
    steps = tuple((date.fromisoformat(day), float(factor)) for day, factor in entry["steps"])
    last = date.fromisoformat(entry["last"])
    if "spinoffs" in entry and "unverified_steps" in entry:
        spinoffs = tuple(
            (date.fromisoformat(day), float(ratio)) for day, ratio in entry["spinoffs"]
        )
        unverified = tuple(date.fromisoformat(day) for day in entry["unverified_steps"])
    else:
        spinoffs = ()
        unverified = tuple(day for day, _ in _step_changes(steps))
    return SplitFactors(steps, last, spinoffs, unverified)
