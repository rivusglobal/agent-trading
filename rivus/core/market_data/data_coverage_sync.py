"""DB-agnostic dual-write hooks and key/metric builders for live data coverage.

Bridges consolidated bar shard refreshes, adjustment-basis epoch bumps, quarantine
markers, and field-catalog availability writes onto the installed :class:`DataCoverageStore`
behind ``RIVUS_DATA_COVERAGE_PG_WRITE``. Every write path is guarded and non-fatal so
a store blip logs a structured warning without interrupting primary ingest while static
manifests remain authoritative.
"""

from __future__ import annotations

import calendar
import contextvars
import logging
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING, Final

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.storage.io_errors import STORE_IO_ERRORS_BASE, store_io_errors
from rivus.core.market_data.bars.sources.ashare_bar_source import ASHARE_INSTRUMENT_PREFIXES
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.data_coverage_store import (
    BAR_COVERAGE_FIELD,
    DataCoverageKey,
    DataCoverageQuarantine,
    DataCoverageRecord,
)
from rivus.core.market_data.data_coverage_store_hook import optional_data_coverage_store
from rivus.core.market_data.series.identity import SeriesId

if TYPE_CHECKING:
    from rivus.core.market_data.bars.shard_index import ConsolidatedCoverageSummary

logger = logging.getLogger(__name__)

DATA_COVERAGE_PG_WRITE_ENV: Final[str] = "RIVUS_DATA_COVERAGE_PG_WRITE"
DATA_COVERAGE_SHADOW_COMPARE_ENV: Final[str] = "RIVUS_DATA_COVERAGE_SHADOW_COMPARE"
BASIS_RESYNC_PENDING_REASON: Final[str] = "basis_resync_pending"
MAX_STORED_MISSING_MONTHS: Final[int] = 240
DEFAULT_COVERAGE_WRITE_BATCH_SIZE: Final[int] = 500

_TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_VALID_FREQ_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9]+\Z")
_ASHARE_SLUG_EXCHANGE_RE: Final[re.Pattern[str]] = re.compile(r"\A([0-9]{6})_(SH|SZ|BJ)\Z")
_HYPERLIQUID_PERP_VENUE: Final[str] = "hyperliquid_perp"
_HYPERLIQUID_HIP3_SLUG_RE: Final[re.Pattern[str]] = re.compile(
    r"\A([a-z][a-z0-9]*)_([A-Za-z0-9][A-Za-z0-9\-]*)\Z"
)
_NON_BAR_SERIES_KEY_PREFIXES: Final[tuple[str, ...]] = (
    "field:",
    "field-checked:",
    "field-seed:",
)
_KNOWN_BAR_VENUES: Final[tuple[str, ...]] = (
    "twelve_data_equity",
    "polymarket_durable",
    "polymarket_sports",
    "polymarket_tennis",
    "databento_equity",
    _HYPERLIQUID_PERP_VENUE,
    "yfinance_equity",
    "massive_equity",
    "polygon_equity",
    "polymarket_nba",
    "polymarket_mlb",
    "alpaca_equity",
    "ashare_equity",
    "coinbase_spot",
    "polymarket_us",
    "binance_perp",
    "binance_spot",
    "deribit_perp",
    "kalshi_event",
    "lighter_perp",
    "okx_futures",
    "binance_um",
    "bybit_perp",
    "bybit_spot",
    "tiingo_iex",
    "gate_perp",
    GENERIC_US_EQUITY_PREFIX,
    "okx_perp",
    "okx_spot",
    "okx_swap",
)


@dataclass
class _WriteBatchBuffer:
    depth: int
    chunk_size: int
    source: str
    closed: bool = False
    records: list[DataCoverageRecord] = field(default_factory=list)
    cadence_cache: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


_ACTIVE_WRITE_BATCH: contextvars.ContextVar[_WriteBatchBuffer | None] = contextvars.ContextVar(
    "rivus_data_coverage_write_batch", default=None
)


def _env_flag_enabled(name: str) -> bool:
    try:
        raw = read_process_env(name)
    except RuntimeError:
        logger.debug("data_coverage_env_reader_uninstalled", extra={"env": name})
        return False
    return (raw or "").strip().lower() in _TRUTHY_ENV_VALUES


def data_coverage_pg_write_enabled() -> bool:
    """Whether dual-write hooks onto the live data-coverage store are enabled."""
    return _env_flag_enabled(DATA_COVERAGE_PG_WRITE_ENV)


def data_coverage_shadow_compare_enabled() -> bool:
    """Whether read-path shadow comparison against the live data-coverage store is enabled."""
    return _env_flag_enabled(DATA_COVERAGE_SHADOW_COMPARE_ENV)


def known_bar_venue_prefixes_longest_first() -> tuple[str, ...]:
    """Return known bar venue prefixes ordered longest-first for unambiguous slug splitting."""
    prefixes: set[str] = set(_KNOWN_BAR_VENUES)
    try:
        registry = require_venue_descriptors()
        prefixes.update(registry.instrument_prefixes())
        prefixes.update(registry.bar_fetch_prefixes())
    except RuntimeError:
        logger.debug("data_coverage_venue_descriptors_uninstalled")
    try:
        prefixes.update(us_equity_instrument_prefixes())
    except RuntimeError:
        logger.debug("data_coverage_us_equity_prefixes_uninstalled")
    return tuple(sorted(prefixes, key=len, reverse=True))


def bar_coverage_key_from_instrument_id(
    instrument_id: str, frequency: str
) -> DataCoverageKey | None:
    """Split a prefixed fetch ``instrument_id`` (``venue:symbol``) into a bar coverage key."""
    venue, sep, tail = instrument_id.partition(":")
    if not sep or not venue.strip() or not tail.strip() or not frequency.strip():
        return None
    return DataCoverageKey(
        venue=venue,
        instrument_id=tail,
        freq=frequency,
        field=BAR_COVERAGE_FIELD,
    )


def bar_coverage_key_from_series(series: SeriesId) -> DataCoverageKey | None:
    """Build the normalized bar coverage key for ``series``."""
    return bar_coverage_key_from_instrument_id(series.instrument_id, series.frequency)


def _restore_slug_instrument_id(venue: str, raw_symbol: str) -> str:
    if venue in ASHARE_INSTRUMENT_PREFIXES:
        match = _ASHARE_SLUG_EXCHANGE_RE.fullmatch(raw_symbol)
        if match is not None:
            return f"{match.group(1)}.{match.group(2)}"
    if venue == _HYPERLIQUID_PERP_VENUE:
        match = _HYPERLIQUID_HIP3_SLUG_RE.fullmatch(raw_symbol)
        if match is not None:
            return f"{match.group(1)}:{match.group(2)}"
    return raw_symbol


def parse_bar_series_key(
    series_key: str,
    *,
    frequency: str | None = None,
    venue_prefixes: Sequence[str] = (),
) -> DataCoverageKey | None:
    """Parse a slugged bar ``series_key`` (``{venue}_{symbol}_{freq}``) into a coverage key.

    Returns ``None`` for field ledger keys (``field:*``, ``field-checked:*``, ``field-seed:*``)
    or malformed tokens.
    """
    if not series_key or series_key.startswith(_NON_BAR_SERIES_KEY_PREFIXES):
        return None
    if frequency is not None:
        suffix = f"_{frequency}"
        if not series_key.endswith(suffix):
            return None
        slug = series_key[: -len(suffix)]
        freq = frequency
    else:
        slug, sep, freq = series_key.rpartition("_")
        if not sep or not slug or _VALID_FREQ_TOKEN_RE.fullmatch(freq) is None:
            return None
    if not slug or not freq.strip() or _VALID_FREQ_TOKEN_RE.fullmatch(freq) is None:
        return None
    prefixes = (
        tuple(sorted(venue_prefixes, key=len, reverse=True))
        if venue_prefixes
        else known_bar_venue_prefixes_longest_first()
    )
    for prefix in prefixes:
        marker = f"{prefix}_"
        if slug.startswith(marker) and len(slug) > len(marker):
            symbol = _restore_slug_instrument_id(prefix, slug[len(marker) :])
            if symbol.strip():
                return DataCoverageKey(
                    venue=prefix,
                    instrument_id=symbol,
                    freq=freq,
                    field=BAR_COVERAGE_FIELD,
                )
    venue, sep, rest = slug.partition("_")
    if sep and venue.strip() and rest.strip():
        symbol = _restore_slug_instrument_id(venue, rest)
        return DataCoverageKey(
            venue=venue,
            instrument_id=symbol,
            freq=freq,
            field=BAR_COVERAGE_FIELD,
        )
    return None


_DetailScalar = str | int | float | bool | None
QuarantineDetailMap = Mapping[str, _DetailScalar]


def missing_months_from_covered(covered: Sequence[tuple[int, int]]) -> tuple[str, ...]:
    """Return sorted interior ``YYYY-MM`` months absent between the first and last covered month."""
    for year, month in covered:
        if not (1 <= year <= 9999) or not (1 <= month <= 12):
            raise ValueError(f"invalid covered (year, month) tuple: {(year, month)!r}")
    if len(covered) <= 1:
        return ()
    prev_y, prev_m = covered[0]
    contiguous = True
    for y, m in covered[1:]:
        if (y == prev_y and m == prev_m + 1) or (y == prev_y + 1 and prev_m == 12 and m == 1):
            prev_y, prev_m = y, m
        else:
            contiguous = False
            break
    if contiguous:
        return ()
    have = set(covered)
    (y, m), (last_y, last_m) = min(have), max(have)
    missing: list[str] = []
    while (y, m) < (last_y, last_m):
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if (y, m) not in have and (y, m) < (last_y, last_m):
            missing.append(f"{y:04d}-{m:02d}")
    return tuple(missing)


def _month_overlap_days(month: str, start: date, end: date) -> int:
    year = int(month[:4])
    month_num = int(month[5:7])
    first = date(year, month_num, 1)
    last = date(year, month_num, calendar.monthrange(year, month_num)[1])
    return max((min(last, end) - max(first, start)).days + 1, 0)


def bar_coverage_metrics(
    first_date: date | None,
    last_date: date | None,
    missing_months: Sequence[str] = (),
) -> tuple[float, float]:
    """Compute ``(pct_covered, nan_share)`` over ``[first_date, last_date]`` inclusive."""
    if first_date is None or last_date is None:
        return (0.0, 1.0)
    total_days = (last_date - first_date).days + 1
    if total_days <= 0:
        return (0.0, 1.0)
    unique_months = dict.fromkeys(missing_months)
    missing_days = sum(_month_overlap_days(m, first_date, last_date) for m in unique_months)
    covered_days = max(0, min(total_days, total_days - missing_days))
    pct_covered = covered_days / total_days
    nan_share = 1.0 - pct_covered
    return (pct_covered, nan_share)


def cap_missing_months(missing_months: tuple[str, ...], *, context_key: str) -> tuple[str, ...]:
    """Clamp ``missing_months`` to the 240-entry storage cap with a structured warning."""
    if len(missing_months) <= MAX_STORED_MISSING_MONTHS:
        return missing_months
    logger.warning(
        "data_coverage_missing_months_truncated",
        extra={
            "key": context_key,
            "total_missing_months": len(missing_months),
            "cap": MAX_STORED_MISSING_MONTHS,
        },
    )
    return missing_months[-MAX_STORED_MISSING_MONTHS:]


def record_from_consolidated_summary(
    series: SeriesId,
    summary: ConsolidatedCoverageSummary,
    *,
    live_capable: bool = False,
    pit_safe: bool = True,
) -> DataCoverageRecord | None:
    """Build a normalized bar :class:`DataCoverageRecord` from a consolidated summary."""
    key = bar_coverage_key_from_series(series)
    if key is None:
        return None
    full_missing = missing_months_from_covered(summary.covered_months)
    pct_covered, nan_share = bar_coverage_metrics(summary.first_bar, summary.last_bar, full_missing)
    stored_missing = cap_missing_months(full_missing, context_key=series.coverage_key)
    epoch = 0 if summary.epoch is None else summary.epoch
    return DataCoverageRecord(
        venue=key.venue,
        instrument_id=key.instrument_id,
        freq=key.freq,
        field=BAR_COVERAGE_FIELD,
        first_date=summary.first_bar,
        last_date=summary.last_bar,
        pct_covered=pct_covered,
        nan_share=nan_share,
        missing_months=stored_missing,
        epoch=epoch,
        quarantine_reason=None,
        quarantine_detail=None,
        live_capable=live_capable,
        pit_safe=pit_safe,
    )


def empty_bar_record(
    series: SeriesId,
    *,
    epoch: int = 0,
    quarantine_reason: str | None = None,
    quarantine_detail: QuarantineDetailMap | None = None,
) -> DataCoverageRecord | None:
    """Build an empty/quarantined bar :class:`DataCoverageRecord` at ``epoch``."""
    key = bar_coverage_key_from_series(series)
    if key is None:
        return None
    return DataCoverageRecord(
        venue=key.venue,
        instrument_id=key.instrument_id,
        freq=key.freq,
        field=BAR_COVERAGE_FIELD,
        first_date=None,
        last_date=None,
        pct_covered=0.0,
        nan_share=1.0,
        missing_months=(),
        epoch=epoch,
        quarantine_reason=quarantine_reason,
        quarantine_detail=quarantine_detail,
        live_capable=False,
        pit_safe=False,
    )


def _dual_write_caught_errors() -> tuple[type[Exception], ...]:
    try:
        return store_io_errors(RuntimeError, ValueError)
    except RuntimeError:
        logger.debug("data_coverage_store_io_errors_uninstalled")
        return (*STORE_IO_ERRORS_BASE, RuntimeError, ValueError)


def _flush_records_guarded(records: Sequence[DataCoverageRecord], *, source: str) -> int:
    if not records:
        return 0
    try:
        store = optional_data_coverage_store()
        if store is None:
            return 0
        return store.upsert_many(records)
    except _dual_write_caught_errors() as exc:
        logger.warning(
            "data_coverage_dual_write_failed",
            extra={
                "source": source,
                "count": len(records),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        return 0


def _flush_records_chunked(
    records: Sequence[DataCoverageRecord], *, chunk_size: int, source: str
) -> int:
    if not records:
        return 0
    step = max(chunk_size, 1)
    written = 0
    for offset in range(0, len(records), step):
        written += _flush_records_guarded(records[offset : offset + step], source=source)
    return written


def _drain_active_batch() -> tuple[list[DataCoverageRecord], int, str]:
    buf = _ACTIVE_WRITE_BATCH.get()
    if buf is None:
        return [], DEFAULT_COVERAGE_WRITE_BATCH_SIZE, "batch"
    with buf.lock:
        if buf.closed or not buf.records:
            return [], buf.chunk_size, buf.source
        drained = list(buf.records)
        buf.records.clear()
        return drained, buf.chunk_size, buf.source


def active_batch_cadence_cache() -> dict[str, str] | None:
    """Return the active write batch's field-cadence cache, or ``None`` outside a batch."""
    buf = _ACTIVE_WRITE_BATCH.get()
    if buf is None or buf.closed:
        return None
    return buf.cadence_cache


@contextmanager
def batch_data_coverage_writes(
    *,
    source: str,
    chunk_size: int = DEFAULT_COVERAGE_WRITE_BATCH_SIZE,
) -> Iterator[None]:
    """Coalesce dual-write upserts in this context into bounded ``upsert_many`` calls."""
    existing = _ACTIVE_WRITE_BATCH.get()
    token: contextvars.Token[_WriteBatchBuffer | None] | None = None
    reused = False
    if existing is not None:
        with existing.lock:
            if not existing.closed:
                existing.depth += 1
                reused = True
    if reused and existing is not None:
        buf = existing
    else:
        buf = _WriteBatchBuffer(depth=1, chunk_size=max(chunk_size, 1), source=source)
        token = _ACTIVE_WRITE_BATCH.set(buf)
    try:
        yield
    finally:
        pending: list[DataCoverageRecord] = []
        with buf.lock:
            buf.depth -= 1
            if buf.depth == 0:
                buf.closed = True
                pending = list(buf.records)
                buf.records.clear()
        if token is not None:
            _ACTIVE_WRITE_BATCH.reset(token)
        if pending and data_coverage_pg_write_enabled():
            _flush_records_chunked(pending, chunk_size=buf.chunk_size, source=buf.source)


def dual_write_coverage_records(records: Sequence[DataCoverageRecord], *, source: str) -> int:
    """Guarded non-fatal dual-write of ``records`` when ``RIVUS_DATA_COVERAGE_PG_WRITE=1``."""
    if not records or not data_coverage_pg_write_enabled():
        return 0
    buf = _ACTIVE_WRITE_BATCH.get()
    if buf is not None:
        to_flush: list[DataCoverageRecord] = []
        closed = False
        with buf.lock:
            if buf.closed:
                closed = True
            else:
                buf.records.extend(records)
                if len(buf.records) >= buf.chunk_size:
                    to_flush = list(buf.records)
                    buf.records.clear()
        if closed:
            return _flush_records_chunked(records, chunk_size=buf.chunk_size, source=source)
        if to_flush:
            return _flush_records_chunked(to_flush, chunk_size=buf.chunk_size, source=buf.source)
        return 0
    return _flush_records_guarded(records, source=source)


def dual_write_bar_epoch_bump(
    series: SeriesId,
    *,
    epoch: int,
    detail: QuarantineDetailMap | None = None,
    source: str = "bar_resync.resync_on_adjustment_basis_change",
) -> int:
    """Guarded dual-write marking ``series`` at ``epoch`` as ``basis_resync_pending``."""
    if not data_coverage_pg_write_enabled():
        return 0
    try:
        record = empty_bar_record(
            series,
            epoch=epoch,
            quarantine_reason=BASIS_RESYNC_PENDING_REASON,
            quarantine_detail=detail,
        )
    except _dual_write_caught_errors() as exc:
        logger.warning(
            "data_coverage_dual_write_failed",
            extra={
                "source": source,
                "count": 1,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        return 0
    if record is None:
        return 0
    return dual_write_coverage_records((record,), source=source)


def dual_write_bar_quarantines(updates: Sequence[DataCoverageQuarantine], *, source: str) -> int:
    """Guarded non-fatal quarantine dual-write when ``RIVUS_DATA_COVERAGE_PG_WRITE=1``."""
    if not updates or not data_coverage_pg_write_enabled():
        return 0
    pending, chunk_size, batch_source = _drain_active_batch()
    if pending:
        _flush_records_chunked(pending, chunk_size=chunk_size, source=batch_source)
    try:
        store = optional_data_coverage_store()
        if store is None:
            return 0
        return store.mark_quarantined_many(updates)
    except _dual_write_caught_errors() as exc:
        logger.warning(
            "data_coverage_dual_write_quarantine_failed",
            extra={
                "source": source,
                "count": len(updates),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        return 0


def preserve_existing_quarantines(
    records: Sequence[DataCoverageRecord],
    existing: Mapping[DataCoverageKey, DataCoverageRecord],
    *,
    clear_basis_resync_on_data: bool = False,
) -> tuple[DataCoverageRecord, ...]:
    """Merge ``records`` against ``existing`` without clearing active quarantines or live flags.

    - Stale lower-epoch records are dropped.
    - Empty records (``first_date is None``) never overwrite a quarantined row at the same epoch.
    - At the same epoch, active quarantines are preserved (except ``basis_resync_pending`` when
      ``clear_basis_resync_on_data=True`` and real coverage bounds have landed), and a verified
      ``live_capable=True`` flag on an unquarantined row is never downgraded to ``False``.
    """
    merged: list[DataCoverageRecord] = []
    for rec in records:
        prior = existing.get(rec.key)
        if prior is None:
            merged.append(rec)
            continue
        if rec.epoch < prior.epoch:
            continue
        if rec.epoch > prior.epoch:
            merged.append(rec)
            continue
        if prior.is_quarantined:
            if rec.first_date is None:
                continue
            can_clear_resync = (
                clear_basis_resync_on_data
                and prior.quarantine_reason == BASIS_RESYNC_PENDING_REASON
            )
            if can_clear_resync:
                merged.append(rec)
            else:
                merged.append(
                    replace(
                        rec,
                        quarantine_reason=prior.quarantine_reason,
                        quarantine_detail=prior.quarantine_detail,
                        live_capable=False,
                    )
                )
            continue
        if prior.live_capable and not rec.live_capable and not rec.is_quarantined:
            merged.append(replace(rec, live_capable=True))
        else:
            merged.append(rec)
    return tuple(merged)


def dual_write_records_preserving_quarantine(
    records: Sequence[DataCoverageRecord],
    *,
    source: str,
    clear_basis_resync_on_data: bool = False,
) -> int:
    """Guarded dual-write that preserves same-epoch server quarantines and ``live_capable``."""
    if not records or not data_coverage_pg_write_enabled():
        return 0
    try:
        store = optional_data_coverage_store()
        if store is None:
            return 0
        existing = store.get_many([rec.key for rec in records])
    except _dual_write_caught_errors() as exc:
        logger.warning(
            "data_coverage_dual_write_failed",
            extra={
                "source": source,
                "count": len(records),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        return 0
    safe_records = preserve_existing_quarantines(
        records,
        existing,
        clear_basis_resync_on_data=clear_basis_resync_on_data,
    )
    if not safe_records:
        return 0
    return dual_write_coverage_records(safe_records, source=source)


@dataclass(frozen=True)
class FieldCoverageWrite:
    """Typed payload for dual-writing one field availability record."""

    venue: str
    instrument_id: str
    freq: str
    field_name: str
    earliest_obs: date | None
    latest_obs: date | None
    live_capable: bool
    pit_safe: bool
    quarantine_reason: str | None = None
    quarantine_detail: QuarantineDetailMap | None = None


def record_from_field_coverage_write(write: FieldCoverageWrite) -> DataCoverageRecord:
    """Build a normalized field :class:`DataCoverageRecord` from ``write``."""
    has_bounds = write.earliest_obs is not None and write.latest_obs is not None
    first_date = write.earliest_obs if has_bounds else None
    last_date = write.latest_obs if has_bounds else None
    pct_covered, nan_share = bar_coverage_metrics(first_date, last_date)
    return DataCoverageRecord(
        venue=write.venue,
        instrument_id=write.instrument_id,
        freq=write.freq,
        field=write.field_name,
        first_date=first_date,
        last_date=last_date,
        pct_covered=pct_covered,
        nan_share=nan_share,
        missing_months=(),
        epoch=0,
        quarantine_reason=write.quarantine_reason,
        quarantine_detail=write.quarantine_detail,
        live_capable=write.live_capable,
        pit_safe=write.pit_safe,
    )


def dual_write_field_availability(
    write: FieldCoverageWrite,
    *,
    source: str = "catalog_writer.write_availability",
) -> int:
    """Guarded dual-write for one field-catalog availability write."""
    if not data_coverage_pg_write_enabled():
        return 0
    return dual_write_coverage_records((record_from_field_coverage_write(write),), source=source)
