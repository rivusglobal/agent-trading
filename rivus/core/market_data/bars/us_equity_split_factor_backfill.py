"""Historical ``split_factor`` backfill for stored US equity daily bar shards.

Populates the missing/NaN ``split_factor`` column on existing consolidated monthly feather shards
(``bar/consolidated/<sid>_1d_<YYYYMM>_M.feather``) and rebuilds their settled compact feather
(``bar/compact/<sid>_1d_<first>-<last>_R.feather``) without altering OHLCV, timestamps, epoch,
or Arrow schema metadata.

Safety invariant: before writing any shard of a series, the stored daily closes are verified
against the reference source's split-adjusted closes across the whole series, every calendar year,
every split regime, and both sides of every split ex-date. A basis mismatch or conflict with an
already-populated ``split_factor`` fails closed for that series without writing a single byte.
"""

from __future__ import annotations

import bisect
import io
import logging
import math
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import pandas as pd
import pyarrow as pa
import pyarrow.feather as pa_feather

from rivus.core.infra.storage.base import (
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    COMPACTED_FREQUENCIES,
    MonthlyShardRef,
    SourceShard,
    compact_bytes,
    compact_shard_key,
    compact_sources,
    parse_monthly_shard_month,
    parse_shard_epoch_token,
    settled_monthly_run,
)
from rivus.core.market_data.bars.provider import (
    _on_cold_shards_written,
    batch_consolidated_summary_updates,
)
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    TIINGO_IEX,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.bars.timestamp_convention import (
    read_convention,
    read_series_epoch,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.equity_adjustment_resync import (
    ADJUSTMENT_BASIS_REL_TOLERANCE,
    DAILY_FREQUENCY,
)
from rivus.core.market_data.fetch.errors import VenueQuotaExhaustedError, VenueRateLimitError
from rivus.core.market_data.series.identity import SeriesId

logger = logging.getLogger(__name__)

BAR_CONSOLIDATED_PREFIX = "bar/consolidated/"
ALLOWED_US_EQUITY_BACKFILL_PREFIXES = frozenset(
    {GENERIC_US_EQUITY_PREFIX, str(TIINGO_IEX), str(YFINANCE_EQUITY)}
)
DEFAULT_MAX_WORKERS = 16
DEFAULT_CAS_RETRIES = 3
DEFAULT_EXISTING_FACTOR_REL_TOL = 1e-3
DEFAULT_SPLIT_BOUNDARY_REL_TOL = 0.03
MIN_YEAR_SHARED_DAYS_FOR_CHECK = 5
_REL_DIFF_EPSILON = 1e-9
_PANDAS_METADATA_KEY = b"pandas"
_SPLIT_FACTOR_COLUMN = "split_factor"
_SOURCE_COLUMN = "source"
_MONTHLY_SHARD_PATTERN = re.compile(
    r"^(?P<prefix>us_equity|tiingo_iex|yfinance_equity)_(?P<symbol>[A-Za-z0-9.-]+)_1d_(?:e\d+_)?\d{6}_M\.feather$"
)


class BackfillOutcome(StrEnum):
    ALREADY_COMPLETE = "already_complete"
    WOULD_UPDATE = "would_update"
    UPDATED = "updated"
    NO_STORED_SHARDS = "no_stored_shards"
    REFERENCE_UNAVAILABLE = "reference_unavailable"
    BASIS_MISMATCH = "basis_mismatch"
    FACTOR_CONFLICT = "factor_conflict"
    CAS_CONFLICT = "cas_conflict"


class CompactStatus(StrEnum):
    UNCHANGED = "unchanged"
    WOULD_REBUILD = "would_rebuild"
    REBUILT = "rebuilt"
    SKIPPED = "skipped"
    NOT_APPLICABLE = "not_applicable"


FAILED_OUTCOMES = frozenset(
    {
        BackfillOutcome.REFERENCE_UNAVAILABLE,
        BackfillOutcome.BASIS_MISMATCH,
        BackfillOutcome.FACTOR_CONFLICT,
        BackfillOutcome.CAS_CONFLICT,
    }
)


@dataclass(frozen=True)
class SplitEvent:
    """One stock split or spinoff adjustment event on its ex-date.

    ``ratio`` is the multiplier by which pre-split historical prices were divided (e.g. ``4.0`` for
    a 4-for-1 split, ``0.1`` for a 1-for-10 reverse split).
    """

    ex_date: date
    ratio: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.ratio) or self.ratio <= 0.0:
            raise ValueError(
                f"SplitEvent ratio on {self.ex_date.isoformat()} must be finite and positive, "
                f"got {self.ratio!r}"
            )


@dataclass(frozen=True)
class SplitSchedule:
    """Cumulative split factor schedule over daily bar dates.

    ``factor_on(day)`` returns the product of ``ratio`` for every split with ``ex_date > day``
    (``1.0`` on or after the latest split).
    """

    ex_dates: tuple[date, ...]
    suffix_factors: tuple[float, ...]

    @classmethod
    def from_events(cls, events: Sequence[SplitEvent]) -> "SplitSchedule":
        by_date: dict[date, float] = {}
        for event in events:
            if math.isclose(event.ratio, 1.0, rel_tol=1e-9):
                continue
            current = by_date[event.ex_date] if event.ex_date in by_date else 1.0
            by_date[event.ex_date] = current * event.ratio
        sorted_dates = tuple(sorted(by_date))
        factors = [1.0] * (len(sorted_dates) + 1)
        running = 1.0
        for idx in range(len(sorted_dates) - 1, -1, -1):
            running *= by_date[sorted_dates[idx]]
            factors[idx] = running
        return cls(ex_dates=sorted_dates, suffix_factors=tuple(factors))

    def factor_on(self, day: date) -> float:
        idx = bisect.bisect_right(self.ex_dates, day)
        return self.suffix_factors[idx]

    def events(self) -> tuple[SplitEvent, ...]:
        return tuple(
            SplitEvent(ex_date=ex_date, ratio=self.suffix_factors[i] / self.suffix_factors[i + 1])
            for i, ex_date in enumerate(self.ex_dates)
        )


@dataclass(frozen=True)
class ReferenceDailySeries:
    """Vendor-fetched daily closes and cumulative split factors for one symbol."""

    source_name: str
    closes_by_date: Mapping[date, float]
    factors_by_date: Mapping[date, float]
    splits: tuple[SplitEvent, ...]
    schedule: SplitSchedule

    @classmethod
    def from_bars(cls, source_name: str, bars: Sequence[Bar]) -> "ReferenceDailySeries":
        ordered = sorted(bars, key=lambda bar: bar.timestamp)
        closes_by_date: dict[date, float] = {}
        factors_by_date: dict[date, float] = {}
        events: list[SplitEvent] = []
        previous_factor: float | None = None
        for bar in ordered:
            sf = bar.split_factor
            if sf is None or not math.isfinite(sf) or sf <= 0.0:
                raise ValueError(
                    f"Reference bar from {source_name!r} for {bar.instrument_id!r} on "
                    f"{bar.timestamp.date().isoformat()} carries invalid split_factor {sf!r}"
                )
            day = bar.timestamp.date()
            factor = float(sf)
            closes_by_date[day] = float(bar.close)
            factors_by_date[day] = factor
            if previous_factor is not None and not math.isclose(
                previous_factor, factor, rel_tol=1e-4
            ):
                events.append(SplitEvent(ex_date=day, ratio=previous_factor / factor))
            previous_factor = factor
        return cls(
            source_name=source_name,
            closes_by_date=closes_by_date,
            factors_by_date=factors_by_date,
            splits=tuple(events),
            schedule=SplitSchedule.from_events(events),
        )

    def factor_for_date(self, day: date) -> float:
        direct = self.factors_by_date.get(day)
        if direct is not None:
            return direct
        return self.schedule.factor_on(day)


class SplitReferenceSource(Protocol):
    """Fetches daily closes and cumulative split factors for one US equity symbol."""

    def fetch_reference(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        preferred_vendor: str | None,
    ) -> ReferenceDailySeries | None: ...


class BackfillJournal(Protocol):
    """Durable per-series progress for resumable runs."""

    def is_done(self, instrument_id: str) -> bool: ...

    def mark_done(self, instrument_id: str, report: "SeriesBackfillReport") -> None: ...


class EpochLookup(Protocol):
    """Current coverage-ledger epoch for one series (0 when unstamped/no ledger)."""

    def epoch(self, instrument_id: str) -> int: ...


@dataclass(frozen=True)
class BasisCheckResult:
    ok: bool
    shared_days: int
    median_rel_diff: float | None
    max_split_boundary_rel_diff: float | None
    reason: str | None = None


@dataclass(frozen=True)
class ShardPatchResult:
    needs_update: bool
    patched_bytes: bytes
    rows_total: int
    rows_populated: int
    conflict_detail: str | None = None


@dataclass(frozen=True)
class SeriesBackfillReport:
    instrument_id: str
    symbol: str
    outcome: BackfillOutcome
    serving_vendors: tuple[str, ...] = ()
    reference_source: str | None = None
    total_shards: int = 0
    shards_needing_update: int = 0
    shards_updated: int = 0
    rows_total: int = 0
    rows_populated: int = 0
    splits_verified: tuple[tuple[str, float], ...] = ()
    shared_days: int = 0
    median_rel_diff: float | None = None
    max_split_boundary_rel_diff: float | None = None
    compact_status: CompactStatus = CompactStatus.UNCHANGED
    detail: str | None = None


@dataclass(frozen=True)
class SeriesAuditReport:
    """Read-only audit of stored ``split_factor`` coverage for one US equity daily series."""

    instrument_id: str
    total_shards: int
    shards_missing_column: int
    rows_total: int
    rows_missing_or_nan: int
    compact_checked: bool
    compact_missing_or_nan: int
    ok: bool


@dataclass(frozen=True)
class BackfillOptions:
    apply: bool = False
    rebuild_compact: bool = True
    max_workers: int = DEFAULT_MAX_WORKERS
    basis_rel_tolerance: float = ADJUSTMENT_BASIS_REL_TOLERANCE
    existing_factor_rel_tolerance: float = DEFAULT_EXISTING_FACTOR_REL_TOL
    pause_seconds: float = 0.0
    sleep: Callable[[float], None] = time.sleep
    epoch_lookup: EpochLookup | None = None
    journal: BackfillJournal | None = None
    cas_backend: ConditionalWriteBackend | None = None


@dataclass(frozen=True)
class BackfillRun:
    reports: tuple[SeriesBackfillReport, ...]
    rate_limited_at: str | None = None


@dataclass(frozen=True)
class _LoadedShard:
    key: str
    month: tuple[int, int] | None
    modified: float
    raw_bytes: bytes
    version: str | None
    epoch: int
    closes_by_date: dict[date, float]
    vendors: frozenset[str]


@dataclass(frozen=True)
class _WriteContext:
    backend: StorageBackend
    cas: ConditionalWriteBackend | None
    reference: ReferenceDailySeries
    existing_factor_rel_tolerance: float


@dataclass(frozen=True)
class _CompactTarget:
    series: SeriesId
    monthly_bytes_by_key: Mapping[str, bytes]
    monthly_refs: Sequence[MonthlyShardRef]
    epoch: int
    any_monthly_updated: bool


def normalize_us_equity_instrument_id(
    raw: str, *, default_prefix: str = GENERIC_US_EQUITY_PREFIX
) -> str:
    """Normalize a bare symbol (``AAPL``) or prefixed id (``us_equity:AAPL``) to an id."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Empty US equity symbol or instrument_id")
    if ":" in cleaned:
        prefix, _, symbol = cleaned.partition(":")
        if prefix not in ALLOWED_US_EQUITY_BACKFILL_PREFIXES:
            raise ValueError(
                f"Unsupported US equity backfill prefix {prefix!r} in {cleaned!r}; "
                f"expected one of {sorted(ALLOWED_US_EQUITY_BACKFILL_PREFIXES)}"
            )
        if not symbol:
            raise ValueError(f"Missing symbol in instrument_id {cleaned!r}")
        return f"{prefix}:{symbol.upper()}"
    if default_prefix not in ALLOWED_US_EQUITY_BACKFILL_PREFIXES:
        raise ValueError(f"Unsupported default prefix {default_prefix!r}")
    return f"{default_prefix}:{cleaned.upper()}"


def stored_us_equity_daily_instruments(
    backend: StorageBackend,
    *,
    prefixes: Sequence[str] = (GENERIC_US_EQUITY_PREFIX,),
) -> list[str]:
    """Enumerate every stored US equity ``1d`` instrument id under ``prefixes``, sorted."""
    allowed = tuple(prefixes)
    for prefix in allowed:
        if prefix not in ALLOWED_US_EQUITY_BACKFILL_PREFIXES:
            raise ValueError(f"Unsupported US equity prefix {prefix!r}")
    found: set[str] = set()
    for prefix in allowed:
        for key in backend.list_entries(f"{BAR_CONSOLIDATED_PREFIX}{prefix}_"):
            match = _MONTHLY_SHARD_PATTERN.match(Path(key).name)
            if match is not None and match.group("prefix") == prefix:
                found.add(f"{prefix}:{match.group('symbol')}")
    return sorted(found)


def _rel_diff(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), _REL_DIFF_EPSILON)


def _check_yearly_basis(
    stored: Mapping[date, float],
    reference: Mapping[date, float],
    shared_dates: Sequence[date],
    rel_tolerance: float,
) -> str | None:
    by_year: dict[int, list[float]] = defaultdict(list)
    for day in shared_dates:
        by_year[day.year].append(_rel_diff(stored[day], reference[day]))
    for year, diffs in sorted(by_year.items()):
        if len(diffs) < MIN_YEAR_SHARED_DAYS_FOR_CHECK:
            continue
        year_median = statistics.median(diffs)
        if year_median > rel_tolerance:
            return f"year_{year}_median_rel_diff={year_median:.4f} > {rel_tolerance:.4f}"
    return None


def _check_split_spans(
    stored: Mapping[date, float],
    reference: Mapping[date, float],
    shared_dates: Sequence[date],
    in_range_splits: Sequence[SplitEvent],
    rel_tolerance: float,
) -> str | None:
    min_stored = min(stored)
    max_stored = max(stored)
    boundaries = (
        [min_stored]
        + [event.ex_date for event in in_range_splits]
        + [date.fromordinal(max_stored.toordinal() + 1)]
    )
    for span_start, span_end in zip(boundaries, boundaries[1:], strict=False):
        if not any(span_start <= d < span_end for d in stored):
            continue
        span_shared = [d for d in shared_dates if span_start <= d < span_end]
        if not span_shared:
            return f"no_shared_dates_in_split_span_{span_start.isoformat()}_{span_end.isoformat()}"
        span_median = statistics.median(_rel_diff(stored[d], reference[d]) for d in span_shared)
        if span_median > rel_tolerance:
            return (
                f"split_span_{span_start.isoformat()}_median_rel_diff={span_median:.4f} > "
                f"{rel_tolerance:.4f}"
            )
    return None


def _check_split_boundaries(
    stored: Mapping[date, float],
    reference: Mapping[date, float],
    shared_dates: Sequence[date],
    in_range_splits: Sequence[SplitEvent],
    boundary_rel_tolerance: float,
) -> tuple[float | None, str | None]:
    max_boundary_diff: float | None = None
    for event in in_range_splits:
        pre_days = [d for d in shared_dates if d < event.ex_date]
        post_days = [d for d in shared_dates if d >= event.ex_date]
        for side, candidates in (("pre", pre_days[-1:]), ("post", post_days[:1])):
            if not candidates:
                continue
            check_day = candidates[0]
            diff = _rel_diff(stored[check_day], reference[check_day])
            max_boundary_diff = diff if max_boundary_diff is None else max(max_boundary_diff, diff)
            if diff > boundary_rel_tolerance:
                reason = (
                    f"split_{event.ex_date.isoformat()}_{side}_{check_day.isoformat()}_"
                    f"rel_diff={diff:.4f} > {boundary_rel_tolerance:.4f}"
                )
                return max_boundary_diff, reason
    return max_boundary_diff, None


def verify_basis_alignment(
    stored_closes_by_date: Mapping[date, float],
    reference: ReferenceDailySeries,
    *,
    rel_tolerance: float = ADJUSTMENT_BASIS_REL_TOLERANCE,
    split_boundary_rel_tolerance: float = DEFAULT_SPLIT_BOUNDARY_REL_TOL,
) -> BasisCheckResult:
    """Verify stored daily closes share the reference source's exact split-adjustment basis."""
    if not stored_closes_by_date:
        return BasisCheckResult(False, 0, None, None, "no_stored_closes")
    shared_dates = sorted(set(stored_closes_by_date) & set(reference.closes_by_date))
    min_required = min(3, len(stored_closes_by_date))
    if len(shared_dates) < min_required:
        return BasisCheckResult(
            False,
            len(shared_dates),
            None,
            None,
            f"insufficient_shared_dates ({len(shared_dates)} < {min_required})",
        )
    overall_median = statistics.median(
        _rel_diff(stored_closes_by_date[d], reference.closes_by_date[d]) for d in shared_dates
    )
    if overall_median > rel_tolerance:
        return BasisCheckResult(
            False,
            len(shared_dates),
            overall_median,
            None,
            f"overall_median_rel_diff={overall_median:.4f} > {rel_tolerance:.4f}",
        )
    yearly_err = _check_yearly_basis(
        stored_closes_by_date, reference.closes_by_date, shared_dates, rel_tolerance
    )
    if yearly_err is not None:
        return BasisCheckResult(False, len(shared_dates), overall_median, None, yearly_err)

    min_stored = min(stored_closes_by_date)
    max_stored = max(stored_closes_by_date)
    in_range_splits = sorted(
        (event for event in reference.splits if min_stored < event.ex_date <= max_stored),
        key=lambda event: event.ex_date,
    )
    if not in_range_splits:
        return BasisCheckResult(True, len(shared_dates), overall_median, None)

    span_err = _check_split_spans(
        stored_closes_by_date,
        reference.closes_by_date,
        shared_dates,
        in_range_splits,
        rel_tolerance,
    )
    if span_err is not None:
        return BasisCheckResult(False, len(shared_dates), overall_median, None, span_err)
    max_boundary_diff, boundary_err = _check_split_boundaries(
        stored_closes_by_date,
        reference.closes_by_date,
        shared_dates,
        in_range_splits,
        split_boundary_rel_tolerance,
    )
    if boundary_err is not None:
        return BasisCheckResult(
            False, len(shared_dates), overall_median, max_boundary_diff, boundary_err
        )
    return BasisCheckResult(True, len(shared_dates), overall_median, max_boundary_diff)


def _audit_existing_factor_column(
    row_dates: Sequence[date],
    existing_values: Sequence[object],
    computed: Sequence[float],
    rel_tolerance: float,
) -> tuple[int, str | None]:
    rows_to_populate = 0
    for day, existing, target in zip(row_dates, existing_values, computed, strict=True):
        if existing is None:
            rows_to_populate += 1
            continue
        existing_float = float(str(existing))
        if math.isnan(existing_float):
            rows_to_populate += 1
            continue
        if not math.isclose(existing_float, target, rel_tol=rel_tolerance):
            return (
                0,
                f"existing split_factor={existing_float} on {day.isoformat()} "
                f"disagrees with computed={target}",
            )
    return rows_to_populate, None


def patch_shard_split_factor(
    raw_bytes: bytes,
    reference: ReferenceDailySeries,
    *,
    existing_factor_rel_tolerance: float = DEFAULT_EXISTING_FACTOR_REL_TOL,
) -> ShardPatchResult:
    """Populate missing/NaN ``split_factor`` rows in one shard, preserving all other data."""
    table = pa_feather.read_table(pa.BufferReader(raw_bytes))
    num_rows = table.num_rows
    if num_rows == 0:
        return ShardPatchResult(False, raw_bytes, 0, 0)
    stamps = pd.to_datetime(table.column("timestamp").to_pandas(), utc=True)
    row_dates = [ts.date() for ts in stamps]
    computed = [reference.factor_for_date(d) for d in row_dates]
    for day, factor in zip(row_dates, computed, strict=True):
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(
                f"Computed invalid split_factor {factor!r} for {day.isoformat()} "
                f"from {reference.source_name!r}"
            )

    has_column = _SPLIT_FACTOR_COLUMN in table.column_names
    if has_column:
        rows_to_populate, conflict = _audit_existing_factor_column(
            row_dates,
            table.column(_SPLIT_FACTOR_COLUMN).to_pylist(),
            computed,
            existing_factor_rel_tolerance,
        )
        if conflict is not None:
            return ShardPatchResult(False, raw_bytes, num_rows, 0, conflict_detail=conflict)
        if rows_to_populate == 0 and pa.types.is_float64(
            table.schema.field(_SPLIT_FACTOR_COLUMN).type
        ):
            return ShardPatchResult(False, raw_bytes, num_rows, 0)
    else:
        rows_to_populate = num_rows

    sf_array = pa.array(computed, type=pa.float64())
    existing_metadata = dict(table.schema.metadata or {})
    if has_column:
        idx = table.column_names.index(_SPLIT_FACTOR_COLUMN)
        patched_table = table.set_column(idx, _SPLIT_FACTOR_COLUMN, sf_array)
        target_metadata = existing_metadata
    else:
        patched_table = table.append_column(_SPLIT_FACTOR_COLUMN, sf_array)
        target_metadata = {k: v for k, v in existing_metadata.items() if k != _PANDAS_METADATA_KEY}

    buf = io.BytesIO()
    pa_feather.write_feather(patched_table.replace_schema_metadata(target_metadata), buf)
    patched_bytes = buf.getvalue()
    if read_convention(patched_bytes, ".feather") != read_convention(raw_bytes, ".feather"):
        raise RuntimeError("Timestamp convention metadata changed during split_factor patch")
    if read_series_epoch(patched_bytes) != read_series_epoch(raw_bytes):
        raise RuntimeError("Series epoch metadata changed during split_factor patch")
    return ShardPatchResult(True, patched_bytes, num_rows, rows_to_populate)


def _read_shard(
    backend: StorageBackend,
    cas: ConditionalWriteBackend | None,
    key: str,
    modified: float,
    shard_prefix: str,
) -> _LoadedShard:
    if cas is not None:
        raw_bytes, version = cas.read_bytes_with_version(key)
    else:
        raw_bytes, version = backend.read_bytes(key), None
    epoch = read_series_epoch(raw_bytes)
    table = pa_feather.read_table(pa.BufferReader(raw_bytes))
    closes_by_date: dict[date, float] = {}
    vendors: set[str] = set()
    if table.num_rows > 0:
        stamps = pd.to_datetime(table.column("timestamp").to_pandas(), utc=True)
        closes = table.column("close").to_pylist()
        for ts, close in zip(stamps, closes, strict=True):
            if close is not None and math.isfinite(float(close)):
                closes_by_date[ts.date()] = float(close)
        if _SOURCE_COLUMN in table.column_names:
            for value in table.column(_SOURCE_COLUMN).to_pylist():
                if value is not None and str(value):
                    vendors.add(str(value))
    return _LoadedShard(
        key=key,
        month=parse_monthly_shard_month(Path(key).name, shard_prefix),
        modified=modified,
        raw_bytes=raw_bytes,
        version=version,
        epoch=epoch,
        closes_by_date=closes_by_date,
        vendors=frozenset(vendors),
    )


def _write_patched_shard(
    ctx: _WriteContext,
    shard: _LoadedShard,
    initial_patch: ShardPatchResult,
) -> tuple[bool, bytes, str | None]:
    """Write one patched shard with CAS retry on concurrent updates."""
    if ctx.cas is None or shard.version is None:
        ctx.backend.write_bytes(shard.key, initial_patch.patched_bytes)
        return True, initial_patch.patched_bytes, None
    expected_version = shard.version
    candidate = initial_patch.patched_bytes
    for _ in range(DEFAULT_CAS_RETRIES):
        try:
            ctx.cas.write_bytes_if_match(shard.key, candidate, expected_version)
            return True, candidate, None
        except StorageWriteConflictError:
            fresh_bytes, expected_version = ctx.cas.read_bytes_with_version(shard.key)
            re_patch = patch_shard_split_factor(
                fresh_bytes,
                ctx.reference,
                existing_factor_rel_tolerance=ctx.existing_factor_rel_tolerance,
            )
            if re_patch.conflict_detail is not None:
                return False, fresh_bytes, re_patch.conflict_detail
            if not re_patch.needs_update:
                return False, fresh_bytes, None
            candidate = re_patch.patched_bytes
    return (
        False,
        shard.raw_bytes,
        f"CAS write conflict on {shard.key} after {DEFAULT_CAS_RETRIES} retries",
    )


def _compact_needs_rebuild(
    backend: StorageBackend,
    series: SeriesId,
    settled: Sequence[MonthlyShardRef],
    epoch: int,
    any_monthly_updated: bool,
) -> tuple[bool, str, tuple[str, ...]]:
    compact_epoch = (
        epoch
        if epoch > 0
        and any(
            parse_shard_epoch_token(Path(ref.key).name, series.shard_prefix) == epoch
            for ref in settled
        )
        else 0
    )
    target_key = compact_shard_key(
        series.shard_prefix, settled[0].month, settled[-1].month, epoch=compact_epoch
    )
    existing_keys = tuple(
        sorted(
            key
            for key in backend.list_entries(f"{BAR_COMPACT_PREFIX}{series.shard_prefix}")
            if Path(key).name.startswith(series.shard_prefix) and key.endswith("_R.feather")
        )
    )
    if any_monthly_updated or target_key not in existing_keys:
        return True, target_key, existing_keys
    existing_bytes = backend.read_bytes(target_key)
    if read_series_epoch(existing_bytes) != epoch:
        return True, target_key, existing_keys
    wanted = {Path(ref.key).name: ref.modified for ref in settled}
    recorded = {source.name: source.modified for source in compact_sources(existing_bytes)}
    if recorded != wanted:
        return True, target_key, existing_keys
    with pa.ipc.open_file(pa.BufferReader(existing_bytes)) as reader:
        if _SPLIT_FACTOR_COLUMN not in reader.schema.names:
            return True, target_key, existing_keys
    return False, target_key, existing_keys


def _reconcile_compact(
    backend: StorageBackend,
    target: _CompactTarget,
    *,
    apply: bool,
) -> CompactStatus:
    if target.series.frequency not in COMPACTED_FREQUENCIES:
        return CompactStatus.NOT_APPLICABLE
    settled = settled_monthly_run(target.monthly_refs)
    if len(settled) < 2:
        return CompactStatus.NOT_APPLICABLE
    needs_rebuild, target_key, existing_keys = _compact_needs_rebuild(
        backend, target.series, settled, target.epoch, target.any_monthly_updated
    )
    if not needs_rebuild:
        return CompactStatus.UNCHANGED
    if not apply:
        return CompactStatus.WOULD_REBUILD
    fresh_entries = backend.list_entries(f"{BAR_CONSOLIDATED_PREFIX}{target.series.shard_prefix}")
    source_shards = [
        SourceShard(
            name=Path(ref.key).name,
            modified=fresh_entries[ref.key] if ref.key in fresh_entries else ref.modified,
            data=target.monthly_bytes_by_key[ref.key],
        )
        for ref in settled
    ]
    rebuilt = compact_bytes(source_shards)
    if rebuilt is None or read_series_epoch(rebuilt) != target.epoch:
        raise RuntimeError(
            f"Failed to build valid compact shard for {target.series.instrument_id} "
            f"epoch={target.epoch}"
        )
    backend.write_bytes(target_key, rebuilt)
    for old_key in existing_keys:
        if old_key != target_key:
            backend.delete(old_key)
    return CompactStatus.REBUILT


def _load_current_shards(
    backend: StorageBackend,
    cas: ConditionalWriteBackend | None,
    series: SeriesId,
    epoch: int,
    max_workers: int,
) -> tuple[list[_LoadedShard], bool]:
    listed = backend.list_entries(f"{BAR_CONSOLIDATED_PREFIX}{series.shard_prefix}")
    shard_entries = sorted(
        (key, modified)
        for key, modified in listed.items()
        if Path(key).name.startswith(series.shard_prefix) and key.endswith(".feather")
    )
    if not shard_entries:
        return [], False
    workers = max(1, min(max_workers, len(shard_entries)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded_all = list(
            pool.map(
                lambda item: _read_shard(backend, cas, item[0], item[1], series.shard_prefix),
                shard_entries,
            )
        )
    return [shard for shard in loaded_all if shard.epoch == epoch], True


def _apply_shard_writes(
    ctx: _WriteContext,
    to_update: Sequence[tuple[_LoadedShard, ShardPatchResult]],
    final_bytes_by_key: dict[str, bytes],
    max_workers: int,
) -> tuple[int, str | None]:
    if not to_update:
        return 0, None
    write_workers = max(1, min(max_workers, len(to_update)))
    with ThreadPoolExecutor(max_workers=write_workers) as pool:
        write_results = list(
            pool.map(lambda pair: _write_patched_shard(ctx, pair[0], pair[1]), to_update)
        )
    shards_updated = 0
    for (shard, _), (updated, final_bytes, err) in zip(to_update, write_results, strict=True):
        if err is not None:
            return shards_updated, err
        final_bytes_by_key[shard.key] = final_bytes
        if updated:
            shards_updated += 1
    return shards_updated, None


def backfill_series_split_factors(
    instrument_id: str,
    backend: StorageBackend,
    reference_source: SplitReferenceSource,
    options: BackfillOptions,
    *,
    epoch: int = 0,
) -> SeriesBackfillReport:
    """Audit and (with ``options.apply``) backfill ``split_factor`` for one daily series."""
    normalized = normalize_us_equity_instrument_id(instrument_id)
    prefix, _, symbol = normalized.partition(":")
    series = SeriesId(normalized, DAILY_FREQUENCY)
    cas = options.cas_backend
    loaded, had_any_shards = _load_current_shards(backend, cas, series, epoch, options.max_workers)
    if not loaded:
        detail = f"no shards matching current epoch={epoch}" if had_any_shards else None
        return SeriesBackfillReport(
            instrument_id=normalized,
            symbol=symbol,
            outcome=BackfillOutcome.NO_STORED_SHARDS,
            detail=detail,
        )

    stored_closes: dict[date, float] = {}
    vendors: set[str] = set()
    for shard in loaded:
        stored_closes.update(shard.closes_by_date)
        vendors.update(shard.vendors)
    serving_vendors = tuple(sorted(vendors))
    preferred_vendor = (
        serving_vendors[0]
        if len(serving_vendors) == 1
        else (prefix if prefix in (str(TIINGO_IEX), str(YFINANCE_EQUITY)) else None)
    )
    if not stored_closes:
        return SeriesBackfillReport(
            instrument_id=normalized,
            symbol=symbol,
            outcome=BackfillOutcome.NO_STORED_SHARDS,
            serving_vendors=serving_vendors,
            total_shards=len(loaded),
            detail="stored shards contain no finite close values",
        )

    min_date, max_date = min(stored_closes), max(stored_closes)
    reference = reference_source.fetch_reference(symbol, min_date, max_date, preferred_vendor)
    if reference is None:
        return SeriesBackfillReport(
            instrument_id=normalized,
            symbol=symbol,
            outcome=BackfillOutcome.REFERENCE_UNAVAILABLE,
            serving_vendors=serving_vendors,
            total_shards=len(loaded),
            detail=f"no split reference data available for {symbol}",
        )

    basis = verify_basis_alignment(
        stored_closes, reference, rel_tolerance=options.basis_rel_tolerance
    )
    verified_splits = tuple(
        (event.ex_date.isoformat(), event.ratio)
        for event in reference.splits
        if min_date < event.ex_date <= max_date
    )
    if not basis.ok:
        return SeriesBackfillReport(
            instrument_id=normalized,
            symbol=symbol,
            outcome=BackfillOutcome.BASIS_MISMATCH,
            serving_vendors=serving_vendors,
            reference_source=reference.source_name,
            total_shards=len(loaded),
            splits_verified=verified_splits,
            shared_days=basis.shared_days,
            median_rel_diff=basis.median_rel_diff,
            max_split_boundary_rel_diff=basis.max_split_boundary_rel_diff,
            detail=basis.reason,
        )

    patches = [
        patch_shard_split_factor(
            shard.raw_bytes,
            reference,
            existing_factor_rel_tolerance=options.existing_factor_rel_tolerance,
        )
        for shard in loaded
    ]
    conflict = next(
        (
            f"{Path(shard.key).name}: {patch.conflict_detail}"
            for shard, patch in zip(loaded, patches, strict=True)
            if patch.conflict_detail is not None
        ),
        None,
    )
    if conflict is not None:
        return SeriesBackfillReport(
            instrument_id=normalized,
            symbol=symbol,
            outcome=BackfillOutcome.FACTOR_CONFLICT,
            serving_vendors=serving_vendors,
            reference_source=reference.source_name,
            total_shards=len(loaded),
            splits_verified=verified_splits,
            shared_days=basis.shared_days,
            median_rel_diff=basis.median_rel_diff,
            max_split_boundary_rel_diff=basis.max_split_boundary_rel_diff,
            detail=conflict,
        )

    rows_total = sum(patch.rows_total for patch in patches)
    rows_populated = sum(patch.rows_populated for patch in patches)
    to_update = [
        (shard, patch) for shard, patch in zip(loaded, patches, strict=True) if patch.needs_update
    ]
    monthly_refs = [
        MonthlyShardRef(month=shard.month, key=shard.key, modified=shard.modified)
        for shard in loaded
        if shard.month is not None
    ]
    final_bytes_by_key: dict[str, bytes] = {shard.key: shard.raw_bytes for shard in loaded}

    shards_updated = 0
    if options.apply:
        ctx = _WriteContext(backend, cas, reference, options.existing_factor_rel_tolerance)
        shards_updated, write_err = _apply_shard_writes(
            ctx, to_update, final_bytes_by_key, options.max_workers
        )
        if write_err is not None:
            return SeriesBackfillReport(
                instrument_id=normalized,
                symbol=symbol,
                outcome=BackfillOutcome.CAS_CONFLICT,
                serving_vendors=serving_vendors,
                reference_source=reference.source_name,
                total_shards=len(loaded),
                shards_needing_update=len(to_update),
                shards_updated=shards_updated,
                rows_total=rows_total,
                rows_populated=rows_populated,
                splits_verified=verified_splits,
                shared_days=basis.shared_days,
                median_rel_diff=basis.median_rel_diff,
                max_split_boundary_rel_diff=basis.max_split_boundary_rel_diff,
                detail=write_err,
            )

    compact_status = (
        _reconcile_compact(
            backend,
            _CompactTarget(
                series=series,
                monthly_bytes_by_key=final_bytes_by_key,
                monthly_refs=monthly_refs,
                epoch=epoch,
                any_monthly_updated=shards_updated > 0 if options.apply else bool(to_update),
            ),
            apply=options.apply,
        )
        if options.rebuild_compact
        else CompactStatus.SKIPPED
    )
    if options.apply:
        if shards_updated > 0:
            _on_cold_shards_written(
                backend, series, include_compacts=compact_status is CompactStatus.REBUILT
            )
        outcome = (
            BackfillOutcome.UPDATED
            if shards_updated > 0 or compact_status is CompactStatus.REBUILT
            else BackfillOutcome.ALREADY_COMPLETE
        )
    else:
        outcome = (
            BackfillOutcome.WOULD_UPDATE
            if to_update or compact_status is CompactStatus.WOULD_REBUILD
            else BackfillOutcome.ALREADY_COMPLETE
        )
    return SeriesBackfillReport(
        instrument_id=normalized,
        symbol=symbol,
        outcome=outcome,
        serving_vendors=serving_vendors,
        reference_source=reference.source_name,
        total_shards=len(loaded),
        shards_needing_update=len(to_update),
        shards_updated=shards_updated,
        rows_total=rows_total,
        rows_populated=rows_populated,
        splits_verified=verified_splits,
        shared_days=basis.shared_days,
        median_rel_diff=basis.median_rel_diff,
        max_split_boundary_rel_diff=basis.max_split_boundary_rel_diff,
        compact_status=compact_status,
    )


def backfill_us_equity_split_factors(
    instruments: Sequence[str],
    backend: StorageBackend,
    reference_source: SplitReferenceSource,
    options: BackfillOptions,
) -> BackfillRun:
    """Backfill ``split_factor`` over ``instruments`` with resumable rate-limit handling."""
    normalized_ids = [normalize_us_equity_instrument_id(item) for item in instruments]
    reports: list[SeriesBackfillReport] = []
    with batch_consolidated_summary_updates(backend):
        for idx, instrument_id in enumerate(normalized_ids):
            if options.journal is not None and options.journal.is_done(instrument_id):
                _, _, symbol = instrument_id.partition(":")
                reports.append(
                    SeriesBackfillReport(
                        instrument_id=instrument_id,
                        symbol=symbol,
                        outcome=BackfillOutcome.ALREADY_COMPLETE,
                        detail="skipped_via_journal",
                    )
                )
                continue
            epoch = options.epoch_lookup.epoch(instrument_id) if options.epoch_lookup else 0
            try:
                report = backfill_series_split_factors(
                    instrument_id, backend, reference_source, options, epoch=epoch
                )
            except (VenueRateLimitError, VenueQuotaExhaustedError):
                return BackfillRun(reports=tuple(reports), rate_limited_at=instrument_id)
            logger.info(
                "us_equity_split_factor_backfill_series",
                extra={
                    "instrument_id": instrument_id,
                    "outcome": report.outcome.value,
                    "shards_updated": report.shards_updated,
                    "shards_needing_update": report.shards_needing_update,
                    "rows_populated": report.rows_populated,
                    "compact_status": report.compact_status.value,
                },
            )
            reports.append(report)
            if (
                options.apply
                and options.journal is not None
                and report.outcome in (BackfillOutcome.UPDATED, BackfillOutcome.ALREADY_COMPLETE)
            ):
                options.journal.mark_done(instrument_id, report)
            if (
                options.pause_seconds > 0.0
                and idx + 1 < len(normalized_ids)
                and report.outcome is not BackfillOutcome.NO_STORED_SHARDS
            ):
                options.sleep(options.pause_seconds)
    return BackfillRun(reports=tuple(reports), rate_limited_at=None)


def _count_invalid_factors(table: pa.Table) -> int:
    if _SPLIT_FACTOR_COLUMN not in table.column_names:
        return table.num_rows
    values = table.column(_SPLIT_FACTOR_COLUMN).to_pylist()
    return sum(
        1
        for value in values
        if value is None or not math.isfinite(float(value)) or float(value) <= 0.0
    )


def audit_series_split_factors(
    instrument_id: str,
    backend: StorageBackend,
    *,
    epoch: int = 0,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> SeriesAuditReport:
    """Read-only scan of stored consolidated and compact shards for missing/NaN ``split_factor``."""
    normalized = normalize_us_equity_instrument_id(instrument_id)
    series = SeriesId(normalized, DAILY_FREQUENCY)
    listed = backend.list_entries(f"{BAR_CONSOLIDATED_PREFIX}{series.shard_prefix}")
    shard_keys = sorted(
        key
        for key in listed
        if Path(key).name.startswith(series.shard_prefix) and key.endswith(".feather")
    )

    def _inspect(key: str) -> tuple[bool, bool, int, int]:
        raw = backend.read_bytes(key)
        if read_series_epoch(raw) != epoch:
            return False, False, 0, 0
        table = pa_feather.read_table(pa.BufferReader(raw))
        missing_col = _SPLIT_FACTOR_COLUMN not in table.column_names
        return True, missing_col, table.num_rows, _count_invalid_factors(table)

    workers = max(1, min(max_workers, len(shard_keys) or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inspected = list(pool.map(_inspect, shard_keys))

    current = [row for row in inspected if row[0]]
    shards_missing_col = sum(1 for row in current if row[1])
    rows_total = sum(row[2] for row in current)
    rows_missing = sum(row[3] for row in current)

    compact_keys = sorted(
        key
        for key in backend.list_entries(f"{BAR_COMPACT_PREFIX}{series.shard_prefix}")
        if Path(key).name.startswith(series.shard_prefix) and key.endswith("_R.feather")
    )
    compact_checked = False
    compact_missing = 0
    for compact_key in compact_keys:
        raw = backend.read_bytes(compact_key)
        if read_series_epoch(raw) != epoch:
            continue
        compact_checked = True
        compact_missing += _count_invalid_factors(pa_feather.read_table(pa.BufferReader(raw)))

    ok = len(current) > 0 and rows_missing == 0 and compact_missing == 0
    return SeriesAuditReport(
        instrument_id=normalized,
        total_shards=len(current),
        shards_missing_column=shards_missing_col,
        rows_total=rows_total,
        rows_missing_or_nan=rows_missing,
        compact_checked=compact_checked,
        compact_missing_or_nan=compact_missing,
        ok=ok,
    )


def utc_midnight_for_date(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
