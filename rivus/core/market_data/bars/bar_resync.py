"""Backfill fetching, basis-change resync, local scratch writing, and cold-store persistence."""

from __future__ import annotations

import logging
import math
import os
import time
from collections import defaultdict
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator

from rivus.core.infra.storage import backend_hook
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.ashare_volume_rebase import RequestBudgetExhaustedError
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.cold_store_sync import (
    ColdStoreSyncDeps,
    stored_by_date,
    stored_months,
)
from rivus.core.market_data.bars.compact_shard import (
    CompactReconcileReport,
    CompactReconcileStatus,
    compactable,
    parse_shard_epoch_token,
)
from rivus.core.market_data.bars.fetch_options import FetchOptions
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.fetcher_hook import BarFetcherFactory
from rivus.core.market_data.bars.freshness import bar_immutability_horizon
from rivus.core.market_data.bars.provider_errors import (
    _BAR_CONSOLIDATED_PREFIX,
    _LOG_DETAIL_MAX_CHARS,
    _UNWRITTEN_STATUSES,
    BAR_PROVIDER_LOGGER_NAME,
    AShareResyncOptions,
    LiveBackfillRetriesExhaustedError,
    NoBarsAvailableError,
    RebasedHistoryIncompleteError,
    RebaseRefusedError,
    _as_utc,
    _ashare_live_backfill_days,
    _basis_resync_applies,
    _serving_vendor,
    _transient_backfill_errors,
    bar_backfill_claim_key,
    is_ashare_daily_instrument,
)
from rivus.core.market_data.bars.shard_codec import (
    _cold_store_write_month_key,
    _compacted_month_bytes,
    _consolidated_shard_filename,
    _equity_shard_paths_for_months,
    _fetched_closes_by_date,
    _fetched_ohlc_by_date,
    _local_compacts,
    _ohlc_by_date_from_frame,
    _ohlc_by_stamp_from_frame,
    _refuse_foreign_vendor,
    _refuse_foreign_vendor_bytes,
    _shard_covered_months,
)
from rivus.core.market_data.bars.shard_index import (
    _read_cold_store_shard_bytes,
    consolidated_scope_entries,
)
from rivus.core.market_data.bars.timestamp_convention import (
    ensure_bars_epoch_aligned,
    read_series_epoch,
)
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.coverage_ledger import CoverageLedger, SeriesConvention
from rivus.core.market_data.data_coverage_sync import dual_write_bar_epoch_bump
from rivus.core.market_data.equity_adjustment_resync import (
    DAILY_FREQUENCY,
    EQUITY_ADJUSTMENT_RESYNC_EVENT,
    AdjustmentBasisChange,
    detect_adjustment_basis_change,
    is_equity_daily_instrument,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.coalescer import ClaimOutcome
from rivus.core.market_data.fetch.errors import TransientVenueError, is_rate_limit_fault
from rivus.core.market_data.fetch.governor import bucket_for_instrument, retry_policy_for_bucket
from rivus.core.market_data.fetch.retry import RetryHooks, retry_transient
from rivus.core.market_data.ingestion_ledger.active_run import ledger_fetch_context
from rivus.core.market_data.local_file_io import LocalFileIo
from rivus.core.market_data.qfq_basis_restatement import detect_qfq_basis_restatement
from rivus.core.market_data.rate_limit_cooldown import (
    BasisRefetchCooldownActiveError,
    CooldownBranch,
    HeadDepthRateLimitErrorClass,
    RateLimitCooldown,
    RefetchBranch,
    is_rate_limit_cooldown_active,
)
from rivus.core.market_data.series.errors import SeriesVendorMismatchError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.ashare_resync_result import (
    AShareResyncFailedError,
    AShareResyncResult,
)
from rivus.core.research.features.bar.types import BarShardTarget, BarWriteReport, BarWriteStatus
from rivus.core.research.features.bar.write_report_collector import (
    collect_bar_write_reports,
    record_bar_write_report,
)
from rivus.core.research.features.types import LiveBackfillRequest, StoredBarSeries

if TYPE_CHECKING:
    from rivus.core.market_data.fetch.governor import JobRequestGovernor

logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)


@dataclass(frozen=True)
class ColdStoreMonthBatch:
    """Monthly shard keys and bars ready for grow-only cold-store persistence."""

    keys_by_month: dict[str, str]
    bars_by_month: dict[str, list[MarketDataBar]]
    excluded_tail_bars: int
    source: str | None


@dataclass(frozen=True)
class BarResyncDeps:
    """Runtime seams injected by ``provider.py`` for backfill, resync, and cold-store writes."""

    get_backend: Callable[[], StorageBackend | None]
    series_epoch: Callable[[str, str], int]
    file_io: Callable[[], LocalFileIo]
    coverage_ledger: Callable[[], CoverageLedger]
    bar_fetcher_factory: Callable[[], BarFetcherFactory]
    fetch_claim: Callable[..., AbstractContextManager[ClaimOutcome]]
    validate_bars: Callable[..., None]
    now_utc: Callable[[], datetime]
    existing_bar_closes: Callable[[Path, str, str], dict[datetime, float]]
    fetch_live_backfill_bars: Callable[..., list[MarketDataBar]]
    fetch_live_backfill_request: Callable[..., list[MarketDataBar]]
    fetch_live_backfill_bars_with_retry: Callable[..., list[MarketDataBar]]
    recorded_serving_vendor: Callable[[str, str], str | None]
    claim_serving_vendor: Callable[[str, str, str | None], bool]
    write_backfilled_feather_shards: Callable[[str, str, Path, list[MarketDataBar]], int]
    write_back_immutable_bars_to_cold_store: Callable[..., int]
    read_rate_limit_cooldown: Callable[[CooldownBranch, str, str], RateLimitCooldown | None]
    write_rate_limit_cooldown: Callable[..., None]
    current_shard_entries: Callable[..., dict[str, float]]
    cold_store_newest_ts: Callable[..., datetime]
    stored_oldest_ts_local: Callable[[str, str, Path], datetime | None]
    refetch_full_history_on_basis_change: Callable[..., list[MarketDataBar]]
    reconcile_series_compact_shards: Callable[..., CompactReconcileReport]
    merge_bars_into_feather: Callable[
        [bytes | None, list[MarketDataBar], BarShardTarget, str | None], bytes
    ]
    write_cold_store_months: Callable[
        [StorageBackend, SeriesId, ColdStoreMonthBatch],
        BarWriteReport,
    ]
    sync_deps: ColdStoreSyncDeps


_EXISTING_CLOSES_WINDOW: ContextVar[tuple[datetime, datetime] | None] = ContextVar(
    "bar_resync_existing_closes_window", default=None
)


def _months_between(start: datetime, end: datetime) -> set[tuple[int, int]]:
    """Every ``(year, month)`` overlapping ``[start, end]`` in UTC."""
    lo, hi = _as_utc(start), _as_utc(end)
    if lo > hi:
        return set()
    months: set[tuple[int, int]] = set()
    year, month = lo.year, lo.month
    end_ym = (hi.year, hi.month)
    while (year, month) <= end_ym:
        months.add((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def existing_bar_closes(
    bar_root: Path, instrument_id: str, frequency: str, deps: BarResyncDeps
) -> dict[datetime, float]:
    """``{UTC timestamp: close}`` already stored for the active fetch window (or all local shards
    outside a candidate fetch) -- the dedup baseline for the ledger's ``rows_new``."""
    import io

    import pandas as pd

    have: dict[datetime, float] = {}
    epoch = deps.series_epoch(instrument_id, frequency)
    sid = SeriesId(instrument_id, frequency).slug
    window = _EXISTING_CLOSES_WINDOW.get()
    wanted = None if window is None else _months_between(window[0], window[1])
    file_io = deps.file_io()
    for shard in _equity_shard_paths_for_months(
        bar_root, (sid, frequency), epoch, months=wanted, file_io=file_io
    ):
        frame = pd.read_feather(str(shard), columns=["timestamp", "close"])
        stamps = pd.to_datetime(frame["timestamp"], utc=True)
        for stamp, close in zip(stamps, frame["close"].astype(float), strict=False):
            have[stamp.to_pydatetime()] = float(close)
    if wanted is None:
        return have
    backend = deps.get_backend()
    if not wanted or backend is None:
        return have
    listed = consolidated_scope_entries(backend, _BAR_CONSOLIDATED_PREFIX, sid, frequency)
    for year, month in sorted(wanted):
        month_key = f"{year:04d}{month:02d}"
        unprefixed = (
            f"{_BAR_CONSOLIDATED_PREFIX}{_consolidated_shard_filename(sid, frequency, month_key)}"
        )
        candidates = (
            [
                (
                    f"{_BAR_CONSOLIDATED_PREFIX}"
                    f"{_consolidated_shard_filename(sid, frequency, month_key, epoch=epoch)}"
                ),
                unprefixed,
            ]
            if epoch > 0
            else [unprefixed]
        )
        for key in candidates:
            if key not in listed:
                continue
            data = _read_cold_store_shard_bytes(backend, key, listed[key], file_io=file_io)
            if read_series_epoch(data) == epoch:
                frame = pd.read_feather(io.BytesIO(data), columns=["timestamp", "close"])
                stamps = pd.to_datetime(frame["timestamp"], utc=True)
                for stamp, close in zip(stamps, frame["close"].astype(float), strict=False):
                    have[stamp.to_pydatetime()] = float(close)
                break
    return have


@dataclass(frozen=True)
class CandidateFetchTarget:
    """Target bar root and optional explicit bar source for one candidate fetch."""

    bar_root: Path
    bar_source: BarFetchSource | None = None


@dataclass(frozen=True)
class RetryFetchOptions:
    """Retry pacing, sleep hook, and optional source override for governed backfill fetches."""

    governor: "JobRequestGovernor | None"
    sleep: Callable[[float], None] = time.sleep
    bar_source: BarFetchSource | None = None


@dataclass(frozen=True)
class EquityResyncOptions:
    """Per-run parameters for :func:`resync_equity_daily_history`."""

    frequency: str = "1d"
    governor: "JobRequestGovernor | None" = None
    window: tuple[datetime, datetime] | None = None


@dataclass(frozen=True)
class AShareResyncRunOptions:
    """Per-run parameters for :func:`resync_ashare_daily_history`."""

    frequency: str = "1d"
    governor: "JobRequestGovernor | None" = None
    options: AShareResyncOptions | None = None


def fetch_candidate_bars(
    request: LiveBackfillRequest,
    candidate_instrument_id: str,
    candidate_start: datetime,
    target: CandidateFetchTarget,
    deps: BarResyncDeps,
) -> tuple[list[MarketDataBar], None]:
    bar_root, bar_source = target.bar_root, target.bar_source
    window_token = _EXISTING_CLOSES_WINDOW.set((candidate_start, request.end))
    try:
        if bar_source is not None:
            with ledger_fetch_context(
                request.instrument_id,
                lambda: deps.existing_bar_closes(
                    bar_root, request.instrument_id, request.frequency
                ),
            ):
                bars = bar_source.fetch_window(
                    candidate_instrument_id,
                    candidate_start,
                    request.end,
                    request.frequency,
                )
            return bars, None

        efs_backend = backend_hook.require_storage_backend_factory().local_backend(bar_root)
        fetcher = deps.bar_fetcher_factory()(
            instruments=[candidate_instrument_id],
            configured_source="auto",
            backend=efs_backend,
        )
        # Names the requested instrument + dedup baseline for the ingestion
        # ledger, which records at the real vendor boundary inside the fetcher
        # (HistoricalDataFetcher.fetch_bars -> source.fetch_window). Does nothing
        # unless an IngestionRun is active.
        with ledger_fetch_context(
            request.instrument_id,
            lambda: deps.existing_bar_closes(bar_root, request.instrument_id, request.frequency),
        ):
            # A restating series' stored copy may be on an older basis, so only the vendor can
            # answer its tail overlap, staleness probe and full refetch.
            bars = fetcher.fetch_bars(
                candidate_instrument_id,
                candidate_start,
                request.end,
                request.frequency,
                options=FetchOptions(
                    use_cache=not _basis_resync_applies(request.instrument_id, request.frequency),
                    tiered_cache=False,
                    # These bars are persisted, and stored rows stay on the vendor's basis.
                    split_adjusted=False,
                ),
            )
        return bars, None
    finally:
        _EXISTING_CLOSES_WINDOW.reset(window_token)


def fetch_live_backfill_bars_with_retry(
    request: LiveBackfillRequest,
    bar_root: Path,
    *,
    options: RetryFetchOptions,
    deps: BarResyncDeps,
) -> list[MarketDataBar]:
    """Charge the governor and live-backfill fetch, retrying transient venue faults."""
    governor, sleep, bar_source = options.governor, options.sleep, options.bar_source
    instrument_id = request.instrument_id
    frequency = request.frequency
    end = request.end
    start = request.start

    venue = bucket_for_instrument(instrument_id)
    policy = retry_policy_for_bucket(venue)

    def _charge(_attempt: int) -> None:
        # Charged before EVERY attempt that issues real I/O, so retries can never
        # pace every attempt at the venue's configured rate. Pacing is the only
        # so it propagates out of retry_transient immediately.
        if governor is not None:
            governor.charge(venue)

    def _fetch() -> list[MarketDataBar]:
        # Only forward an explicit override: passing `start=None` outright
        # (rather than omitting it) is behaviorally identical to
        # `_fetch_live_backfill_bars`'s own default, but forwarding it
        # unconditionally would require every caller-supplied fetch stub to
        # accept a `start` keyword it never uses.
        if bar_source is not None:
            return deps.fetch_live_backfill_request(request, bar_root, bar_source=bar_source)
        if start is not None:
            return deps.fetch_live_backfill_bars(
                instrument_id, end, frequency, bar_root, start=start
            )
        return deps.fetch_live_backfill_bars(instrument_id, end, frequency, bar_root)

    def _log_retry(attempt: int, exc: BaseException, delay: float) -> None:
        # Read the attribute under an inline isinstance so mypy NARROWS here.
        # Hoisting the check into a separate `rate_limited` bool and reading the
        # attribute in a ternary is correct at runtime but defeats narrowing, and
        # produced a real `"BaseException" has no attribute "retry_after_seconds"`
        # error that the pre-refactor `if isinstance(...)` block did not have.
        retry_after_seconds = exc.retry_after_seconds if is_rate_limit_fault(exc) else None
        logger.warning(
            "bar_backfill_transient_retry",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "venue": venue,
                "attempt": attempt,
                "max_attempts": policy.max_attempts,
                "error_class": ("rate_limit" if is_rate_limit_fault(exc) else "transient"),
                "backoff_seconds": delay,
                "retry_after_seconds": retry_after_seconds,
                "error": str(exc),
            },
        )

    def _exhausted(attempts: int, last_error: BaseException) -> BaseException:
        # Message text is byte-identical to the earlier plain `RuntimeError`
        # raise — `rivus/application/research/campaigns/quota.py`'s classifier matches on it (see
        # LiveBackfillRetriesExhaustedError's docstring).
        return LiveBackfillRetriesExhaustedError(
            f"Live backfill failed for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} after "
            f"{attempts} attempts: {safe_log_text(str(last_error), _LOG_DETAIL_MAX_CHARS)}"
        )

    bars = retry_transient(
        _fetch,
        policy=policy,
        transient_errors=_transient_backfill_errors(),
        on_exhausted=_exhausted,
        hooks=RetryHooks(before_attempt=_charge, on_retry=_log_retry, sleep=sleep),
    )
    # The one seam every caller fetches through, so an invalid batch raises
    # before the scratch cache or the cold store is written.
    deps.validate_bars(bars, instrument_id, frequency, start, end)
    return bars


def basis_change(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> AdjustmentBasisChange | None:
    """The re-basis ``bars`` reveal against the stored series of a vendor that restates history.

    US equity compares the close on the newest shared date (intraday: of the newest shared bar),
    beyond a tolerance (a split or other retroactive adjustment); A-share (qfq) flags any
    proportional restatement above price rounding.
    """
    if not bars or not _basis_resync_applies(instrument_id, frequency):
        return None
    series = StoredBarSeries(instrument_id, frequency, bar_root)
    if frequency != DAILY_FREQUENCY:
        # The same bar on both sides: a day's last close depends on how much of the day each
        # holds. The newest session is left out, since its last bar may still be forming.
        horizon = bar_immutability_horizon(instrument_id, deps.now_utc(), frequency)
        final: dict[date, float] = {
            at: float(bar.close) for bar in bars if (at := _as_utc(bar.timestamp)) <= horizon
        }
        by_stamp = stored_by_date(series, bars, _ohlc_by_stamp_from_frame, deps.sync_deps)
        return detect_adjustment_basis_change(
            instrument_id,
            frequency,
            {at: ohlc[3] for at, ohlc in by_stamp.items()},
            final,
        )
    stored = stored_by_date(series, bars, _ohlc_by_date_from_frame, deps.sync_deps)
    if is_ashare_daily_instrument(instrument_id, frequency):
        return detect_qfq_basis_restatement(
            instrument_id, frequency, stored, _fetched_ohlc_by_date(bars)
        )
    return detect_adjustment_basis_change(
        instrument_id,
        frequency,
        {day: ohlc[3] for day, ohlc in stored.items()},
        _fetched_closes_by_date(bars),
    )


def start_basis_refetch_cooldown(
    instrument_id: str,
    frequency: str,
    error_class: HeadDepthRateLimitErrorClass,
    deps: BarResyncDeps,
) -> None:
    deps.write_rate_limit_cooldown(
        RefetchBranch.BASIS_REFETCH,
        instrument_id,
        frequency,
        error_class=error_class,
        now=deps.now_utc(),
    )


def require_every_stored_month(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> None:
    """Refuse to re-base a series on history that omits a stored month.

    The omitted month would be read as absent under the new epoch while the ledger still proved the
    span around it, so it would never be asked for again.
    """
    fetched = {(ts.year, ts.month) for ts in (_as_utc(bar.timestamp) for bar in bars)}
    missing = sorted(stored_months(instrument_id, frequency, bar_root, deps.sync_deps) - fetched)
    if not missing:
        return
    start_basis_refetch_cooldown(
        instrument_id, frequency, HeadDepthRateLimitErrorClass.REFUSED, deps
    )
    raise RebasedHistoryIncompleteError(
        f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} has re-based, and the "
        f"vendor's history omits {len(missing)} stored month(s), first "
        f"{missing[0][0]}-{missing[0][1]:02d}; nothing was written",
        instrument_id=instrument_id,
    )


def raise_if_basis_refetch_cooling_down(
    instrument_id: str, frequency: str, deps: BarResyncDeps
) -> None:
    cooldown = deps.read_rate_limit_cooldown(RefetchBranch.BASIS_REFETCH, instrument_id, frequency)
    if cooldown is None or not is_rate_limit_cooldown_active(cooldown, now=deps.now_utc()):
        return
    message = (
        f"Live backfill failed for {safe_log_text(instrument_id)} at {safe_log_text(frequency)}: "
        "full-history refetch suppressed by an active cooldown "
        f"(error_class={cooldown.error_class.value}, "
        f"expires_at={cooldown.expires_at.isoformat()})"
    )
    if cooldown.error_class is HeadDepthRateLimitErrorClass.REFUSED:
        raise RebasedHistoryIncompleteError(
            message,
            instrument_id=instrument_id,
            suppressed_by_cooldown=True,
        )
    raise BasisRefetchCooldownActiveError(message)


_OLDER_FILL: ContextVar[bool] = ContextVar("bar_older_fill", default=False)


def is_filling_older_history() -> bool:
    return _OLDER_FILL.get()


@contextmanager
def filling_older_history() -> Iterator[None]:
    """Within this block a re-based series raises :class:`RebaseRefusedError` instead of being
    refetched whole, so no stored value changes, and months are written newest first, so a stopped
    write leaves the stored bars contiguous."""
    token = _OLDER_FILL.set(True)
    try:
        yield
    finally:
        _OLDER_FILL.reset(token)


def refetch_full_history_on_basis_change(
    series: StoredBarSeries,
    bars: list[MarketDataBar],
    *,
    governor: "JobRequestGovernor | None",
    bar_source: BarFetchSource | None,
    deps: BarResyncDeps,
) -> list[MarketDataBar]:
    """Swap a partial fetch for the full history when the series has re-based."""
    instrument_id, frequency, bar_root = series.instrument_id, series.frequency, series.bar_root
    if not bars or not _basis_resync_applies(instrument_id, frequency):
        return bars

    def _fetch_span(start: datetime, end: datetime) -> list[MarketDataBar]:
        request = LiveBackfillRequest(
            instrument_id=instrument_id,
            frequency=frequency,
            end=end,
            start=start,
        )
        if bar_source is not None:
            return deps.fetch_live_backfill_bars_with_retry(
                request, bar_root, governor=governor, bar_source=bar_source
            )
        return deps.fetch_live_backfill_bars_with_retry(request, bar_root, governor=governor)

    change = basis_change(instrument_id, frequency, bar_root, bars, deps)
    backend = deps.get_backend()
    if change is None and backend and deps.current_shard_entries(instrument_id, frequency, backend):
        newest = deps.cold_store_newest_ts(instrument_id, frequency, backend)
        if max(_as_utc(bar.timestamp) for bar in bars) < newest:
            try:
                probed = _fetch_span(newest, newest + FREQUENCY_DELTAS[Frequency(frequency)])
            except NoBarsAvailableError as exc:
                raise RebasedHistoryIncompleteError(
                    f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)}: the vendor no "
                    "longer serves the newest stored bar; nothing was written",
                    instrument_id=instrument_id,
                ) from exc
            change = basis_change(instrument_id, frequency, bar_root, probed, deps)
    if change is None:
        return bars
    if _OLDER_FILL.get():
        raise RebaseRefusedError(
            f"RebaseRefused: {safe_log_text(instrument_id)} at {safe_log_text(frequency)}: stored "
            f"close {change.cached_close} on {change.sample_date.isoformat()} is now "
            f"{change.fetched_close} at the vendor; nothing was written",
            instrument_id=instrument_id,
        )
    raise_if_basis_refetch_cooling_down(instrument_id, frequency, deps)
    stored_oldest = deps.stored_oldest_ts_local(instrument_id, frequency, bar_root)
    fetched_oldest = min(_as_utc(bar.timestamp) for bar in bars)
    start = fetched_oldest if stored_oldest is None else min(stored_oldest, fetched_oldest)
    logger.warning(
        "bar_basis_change_full_refetch",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "sample_date": change.sample_date.isoformat(),
            "cached_close": change.cached_close,
            "fetched_close": change.fetched_close,
            "rel_diff": change.rel_diff,
            "refetch_start": start.isoformat(),
        },
    )
    try:
        full = _fetch_span(start, deps.now_utc())
    except TransientVenueError as exc:
        start_basis_refetch_cooldown(
            instrument_id,
            frequency,
            HeadDepthRateLimitErrorClass.RATE_LIMIT
            if is_rate_limit_fault(exc)
            else HeadDepthRateLimitErrorClass.TRANSIENT,
            deps,
        )
        raise
    except NoBarsAvailableError as exc:
        start_basis_refetch_cooldown(
            instrument_id, frequency, HeadDepthRateLimitErrorClass.REFUSED, deps
        )
        raise RebasedHistoryIncompleteError(
            f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} has re-based, and the "
            "vendor returned no history; nothing was written",
            instrument_id=instrument_id,
        ) from exc
    except (RuntimeError, ValueError):
        start_basis_refetch_cooldown(
            instrument_id, frequency, HeadDepthRateLimitErrorClass.REFUSED, deps
        )
        raise
    require_every_stored_month(instrument_id, frequency, bar_root, full, deps)
    return full


def resync_on_adjustment_basis_change(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> AdjustmentBasisChange | None:
    """Open a new ledger epoch when a fresh fetch reveals a re-basis (:func:`_basis_change`).

    Every shard written before the break is then stale and read as absent, and a write merges
    into no stale shard, so the ensuing write re-materializes the fetched bars on one basis,
    never a splice of two, and nothing is deleted. Returns the change, or ``None``.
    """
    change = basis_change(instrument_id, frequency, bar_root, bars, deps)
    if change is None:
        return None
    require_every_stored_month(instrument_id, frequency, bar_root, bars, deps)
    logger.warning(
        EQUITY_ADJUSTMENT_RESYNC_EVENT,
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "trigger": "adjustment_basis_change",
            "sample_date": change.sample_date.isoformat(),
            "cached_close": change.cached_close,
            "fetched_close": change.fetched_close,
            "rel_diff": change.rel_diff,
        },
    )
    series = SeriesId(instrument_id, frequency)
    pin = deps.coverage_ledger().bump_epoch(
        series.coverage_key,
        _serving_vendor(instrument_id, bars) or bucket_for_instrument(instrument_id),
        SeriesConvention.VERIFIED,
    )

    def _finite_float(val: float) -> float | None:
        return val if math.isfinite(val) else None

    dual_write_bar_epoch_bump(
        series,
        epoch=pin.epoch,
        detail={
            "trigger": "adjustment_basis_change",
            "sample_date": change.sample_date.isoformat(),
            "cached_close": _finite_float(change.cached_close),
            "fetched_close": _finite_float(change.fetched_close),
            "rel_diff": _finite_float(change.rel_diff),
        },
    )
    return change


def _check_recorded_vendor(
    instrument_id: str, frequency: str, source: str | None, deps: BarResyncDeps
) -> str | None:
    """Enforce the series' ledger vendor pin; returns the recorded vendor (or ``None``)."""
    if source is None:
        return None
    recorded_vendor = deps.recorded_serving_vendor(instrument_id, frequency)
    if recorded_vendor is not None and recorded_vendor != source:
        sid = SeriesId(instrument_id, frequency).slug
        raise SeriesVendorMismatchError(
            safe_log_text(sid, _LOG_DETAIL_MAX_CHARS),
            safe_log_text(frequency, _LOG_DETAIL_MAX_CHARS),
            safe_log_text(recorded_vendor, _LOG_DETAIL_MAX_CHARS),
            safe_log_text(source, _LOG_DETAIL_MAX_CHARS),
        )
    return recorded_vendor


def _refuse_cold_store_foreign_vendor(
    backend: StorageBackend,
    series: SeriesId,
    source: str | None,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> dict[str, float]:
    """List cold-store shards for ``series`` and refuse a foreign vendor before any mutation."""
    listed = consolidated_scope_entries(
        backend, _BAR_CONSOLIDATED_PREFIX, series.slug, series.frequency
    )
    shard_prefix = series.shard_prefix
    has_explicit_epoch = any(
        parse_shard_epoch_token(Path(k).name, shard_prefix) is not None for k in listed
    )
    precheck_epoch = (
        deps.series_epoch(series.instrument_id, series.frequency) if has_explicit_epoch else 0
    )
    _refuse_foreign_vendor(
        backend,
        series,
        source,
        [k for k in listed if Path(k).name.startswith(shard_prefix) and k.endswith(".feather")],
        [
            _cold_store_write_month_key(listed, backend, series, month, precheck_epoch)
            for month in sorted({_as_utc(bar.timestamp).strftime("%Y%m") for bar in bars})
        ],
    )
    return listed


def prepare_cold_store_resync(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> None:
    """Enforce vendor pin and bump epoch on basis change without writing local hot-cache shards."""
    if not bars:
        return
    source = _serving_vendor(instrument_id, bars)
    ensure_bars_epoch_aligned(bars, instrument_id, frequency)
    recorded_vendor = _check_recorded_vendor(instrument_id, frequency, source, deps)
    if source is not None and recorded_vendor is None:
        backend = deps.get_backend()
        if backend is not None:
            _refuse_cold_store_foreign_vendor(
                backend, SeriesId(instrument_id, frequency), source, bars, deps
            )
    if _basis_resync_applies(instrument_id, frequency):
        resync_on_adjustment_basis_change(instrument_id, frequency, bar_root, bars, deps)


def write_backfilled_feather_shards(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    deps: BarResyncDeps,
) -> int:
    """Write live-fetched bars to provider-readable monthly feather shards."""
    if not bars:
        return 0
    source = _serving_vendor(instrument_id, bars)
    ensure_bars_epoch_aligned(bars, instrument_id, frequency)

    bars_by_month: dict[str, list[MarketDataBar]] = defaultdict(list)
    for bar in bars:
        month_key = _as_utc(bar.timestamp).strftime("%Y%m")
        bars_by_month[month_key].append(bar)

    file_port = deps.file_io()
    dest_dir = bar_root / "consolidated"
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    # All-or-nothing wrt vendor refusal, before the first write. The ledger pin, when
    # there is one, is authoritative (only target months are scanned, matching cold-store
    # ``_refuse_foreign_vendor``). Without a pin every existing local shard is scanned.
    recorded_vendor = _check_recorded_vendor(instrument_id, frequency, source, deps)
    if source is not None:
        # Only a vendor-pinned series has a foreign-vendor refusal to apply; scanning the shard
        # directories for every other series (107k prediction-market contracts) is a quadratic
        # no-op.
        shard_glob = f"{series.shard_prefix}*.feather"
        glob = file_port.glob
        target_months = {(int(m[:4]), int(m[4:])) for m in bars_by_month}
        for existing_shard in sorted({*glob(bar_root, shard_glob), *glob(dest_dir, shard_glob)}):
            if recorded_vendor is not None:
                covered = _shard_covered_months(existing_shard.name, sid, frequency)
                if covered and not target_months.intersection(covered):
                    continue
            _refuse_foreign_vendor_bytes(
                file_port.read_bytes(existing_shard), source, instrument_id, frequency
            )
    if _basis_resync_applies(instrument_id, frequency):
        # This runs inside `coalesce_fetch`'s `fetch()` closure, NOT its
        # `writeback()`; the claim is held for both. Callers that write without a
        # claim (the lazy read path) can race: two racers each detect the same
        # basis change and each purge. That is tolerated: the deletes are
        # idempotent, so no wrong-basis data can be exposed. The one real hazard
        # is a peer purging (from an older key listing) a shard this process just
        # wrote — a GAP, not a splice, which the internal-gap top-up refills on
        # the next read at the cost of one extra live fetch.
        resync_on_adjustment_basis_change(instrument_id, frequency, bar_root, bars, deps)
    written = 0
    # Listed once per call, and only when a month is new.
    compacts = cache(partial(_local_compacts, dest_dir, series, file_io=file_port))
    for month_key, month_bars in bars_by_month.items():
        epoch = deps.series_epoch(instrument_id, frequency)
        explicit_dest = dest_dir / _consolidated_shard_filename(
            sid, frequency, month_key, epoch=epoch
        )
        dest = (
            explicit_dest
            if epoch > 0 and explicit_dest.exists()
            else dest_dir / _consolidated_shard_filename(sid, frequency, month_key)
        )
        existing_bytes = (
            file_port.read_bytes(dest)
            if dest.exists()
            else _compacted_month_bytes(compacts(), dest.name, epoch, file_io=file_port)
        )
        merged = deps.merge_bars_into_feather(
            existing_bytes,
            month_bars,
            BarShardTarget(instrument_id, frequency, month_key, shard_key=str(dest), epoch=epoch),
            source,
        )
        tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
        file_port.make_parent_dir(dest)
        file_port.write_bytes(tmp, merged)
        os.replace(tmp, dest)
        written += 1
    return written


def persist_immutable_bars_to_cold_store(
    instrument_id: str,
    frequency: str,
    bars: list[MarketDataBar],
    *,
    now: datetime | None,
    deps: BarResyncDeps,
) -> BarWriteReport:
    """Core of :func:`_write_back_immutable_bars_to_cold_store`."""
    backend = deps.get_backend()
    if backend is None:
        return BarWriteReport.nothing_written(
            instrument_id, frequency, BarWriteStatus.NO_COLD_STORE, "no cold store configured"
        )

    source = _serving_vendor(instrument_id, bars)
    ensure_bars_epoch_aligned(bars, instrument_id, frequency)
    series = SeriesId(instrument_id, frequency)
    # Refuse a foreign vendor BEFORE the basis purge, any write or the record claim: a refused batch
    # deletes and creates nothing.
    listed = _refuse_cold_store_foreign_vendor(backend, series, source, bars, deps)
    shard_prefix = series.shard_prefix
    has_explicit_epoch = any(
        parse_shard_epoch_token(Path(k).name, shard_prefix) is not None for k in listed
    )

    horizon = bar_immutability_horizon(instrument_id, now or deps.now_utc(), frequency)

    bars_by_month: dict[str, list[MarketDataBar]] = defaultdict(list)
    excluded_tail_bars = 0
    for bar in bars:
        bar_ts = _as_utc(bar.timestamp)
        if bar_ts > horizon:
            excluded_tail_bars += 1
            continue
        month_key = bar_ts.strftime("%Y%m")
        bars_by_month[month_key].append(bar)

    if not bars_by_month:
        logger.info(
            "bar_backfill_cold_store_writeback_all_tail",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "excluded_tail_bars": excluded_tail_bars,
                "horizon": horizon.isoformat(),
            },
        )
        return BarWriteReport(
            instrument_id,
            frequency,
            BarWriteStatus.ALL_TAIL,
            0,
            0,
            0,
            excluded_tail_bars,
            0,
            "",
        )

    # The foreign-vendor refusal already ran; pin the series before the first write. A pin
    # that cannot be created writes nothing.
    if not deps.claim_serving_vendor(instrument_id, frequency, source):
        return BarWriteReport.nothing_written(
            instrument_id,
            frequency,
            BarWriteStatus.WRITE_FAILED,
            "series record could not be created: nothing written",
        )

    current_epoch = deps.series_epoch(instrument_id, frequency) if has_explicit_epoch else 0
    keys_by_month = {
        month_key: _cold_store_write_month_key(listed, backend, series, month_key, current_epoch)
        for month_key in bars_by_month
    }
    report = deps.write_cold_store_months(
        backend,
        series,
        ColdStoreMonthBatch(
            keys_by_month=keys_by_month,
            bars_by_month=bars_by_month,
            excluded_tail_bars=excluded_tail_bars,
            source=source,
        ),
    )
    logger.info(
        "bar_backfill_cold_store_writeback_complete",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "status": report.status.value,
            "shards": report.shards_written,
            "bars_inserted": report.bars_inserted,
            "bars_already_stored": report.bars_already_stored,
            "excluded_tail_bars": excluded_tail_bars,
            "horizon": horizon.isoformat(),
        },
    )
    if (
        report.shards_written > 0
        and compactable(series)
        and deps.series_epoch(instrument_id, frequency) > 0
    ):
        try:
            reconcile_report = deps.reconcile_series_compact_shards(
                instrument_id, frequency, apply=True
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "bar_compact_stale_reconcile_failed",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": frequency,
                    "error_type": stored_class_name(exc),
                },
                exc_info=True,
            )
        else:
            if reconcile_report.status in (
                CompactReconcileStatus.REBUILT,
                CompactReconcileStatus.REMOVED,
            ):
                logger.info(
                    "bar_compact_stale_reconciled",
                    extra={
                        "instrument_id": instrument_id,
                        "frequency": frequency,
                        "epoch": reconcile_report.epoch,
                        "status": reconcile_report.status.value,
                        "rebuilt_key": reconcile_report.rebuilt_key,
                        "removed_keys": list(reconcile_report.removed_keys),
                    },
                )
    return report


def write_back_refusals(
    instrument_id: str,
    frequency: str,
    bars: list[MarketDataBar],
    write_back_fn: Callable[[str, str, list[MarketDataBar]], int],
) -> list[BarWriteReport]:
    """Write ``bars`` back to the cold store; return the reports that left them unstored."""
    with collect_bar_write_reports() as reports:
        write_back_fn(instrument_id, frequency, bars)
    for report in reports:
        # Hand each on to any outer collector (an ensurer around this run) as well.
        record_bar_write_report(report)
    return [report for report in reports if report.status in _UNWRITTEN_STATUSES]


def resync_equity_daily_history(
    instruments: list[str],
    *,
    bar_root: Path,
    options: EquityResyncOptions,
    deps: BarResyncDeps,
) -> dict[str, int]:
    """Re-download full daily history for each equity instrument, replacing shards."""
    frequency, governor, window = options.frequency, options.governor, options.window
    refused: dict[str, str] = {}
    fetch_start, fetch_end = window if window is not None else (None, deps.now_utc())
    written_by_instrument: dict[str, int] = {}
    for instrument_id in instruments:
        if not is_equity_daily_instrument(instrument_id, frequency):
            raise ValueError(
                f"resync_equity_daily_history requires US-equity daily instruments; "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is not one"
            )
        # Hold the shared backfill lock across the whole purge+rewrite so a
        # concurrent reader/backfiller never observes a truncated shard set
        # mid-invalidation. Under transient-error retry the fetch (and thus this
        # hold) can span several backoff sleeps; that is intentional — the lock
        # must stay held until the rewrite completes, and a contending resync
        # simply skips (outcome is not ACQUIRED) rather than waiting.
        _bar_pk, _bar_sk = bar_backfill_claim_key(instrument_id, frequency)
        with deps.fetch_claim(pk=_bar_pk, sk=_bar_sk) as outcome:
            if outcome is not ClaimOutcome.ACQUIRED:
                logger.info(
                    "equity_resync_skipped_locked",
                    extra={"instrument_id": instrument_id, "frequency": frequency},
                )
                written_by_instrument[instrument_id] = 0
                continue
            bars = deps.fetch_live_backfill_bars_with_retry(
                LiveBackfillRequest(
                    instrument_id=instrument_id,
                    frequency=frequency,
                    end=fetch_end,
                    start=fetch_start,
                ),
                bar_root,
                governor=governor,
            )
            try:
                bars = deps.refetch_full_history_on_basis_change(
                    StoredBarSeries(instrument_id, frequency, bar_root), bars, governor=governor
                )
                written = deps.write_backfilled_feather_shards(
                    instrument_id, frequency, bar_root, bars
                )
            except (RebasedHistoryIncompleteError, BasisRefetchCooldownActiveError) as exc:
                refused[instrument_id] = safe_log_text(str(exc), _LOG_DETAIL_MAX_CHARS)
                logger.warning(
                    "equity_resync_instrument_refused",
                    extra={"instrument_id": instrument_id, "reason": refused[instrument_id]},
                )
                continue
            written_by_instrument[instrument_id] = written
            if written > 0:
                # Already holding `fetch_claim` (acquired above, checked
                # at the top of this block) — do not re-acquire; the claim
                # is not reentrant (see
                # _write_back_immutable_bars_to_cold_store's docstring). When the
                # write above just detected a basis change on this same
                # iteration, the write-back replaces the stale-epoch shards
                # with THESE bars — the full-history window this
                # function fetched, on the current basis. That is the intended
                # outcome, and the reason a basis change no longer strands the
                # cold store: this is the path that re-seeds it.
                deps.write_back_immutable_bars_to_cold_store(instrument_id, frequency, bars)
    if refused:
        raise RebasedHistoryIncompleteError(
            f"{len(refused)} instrument(s) not re-synced, the rest were: "
            + "; ".join(f"{safe_log_text(key)}: {why}" for key, why in refused.items())
        )
    return written_by_instrument


def resync_one_ashare_instrument(
    series: StoredBarSeries,
    governor: "JobRequestGovernor | None",
    reach_back: datetime | None,
    bar_source: BarFetchSource | None,
    deps: BarResyncDeps,
) -> int | None:
    """Resync one instrument under its backfill claim: shards written, ``None`` when locked."""
    instrument_id, frequency, bar_root = series.instrument_id, series.frequency, series.bar_root
    _bar_pk, _bar_sk = bar_backfill_claim_key(instrument_id, frequency)
    with deps.fetch_claim(pk=_bar_pk, sk=_bar_sk) as outcome:
        if outcome is not ClaimOutcome.ACQUIRED:
            logger.info(
                "ashare_resync_skipped_locked",
                extra={"instrument_id": instrument_id, "frequency": frequency},
            )
            return None
        now = deps.now_utc()
        # Reach back to the stored oldest bar when it is older than the default lookback, so the
        # replace never makes the series shallower; otherwise keep the default (start=None).
        known = [
            ts
            for ts in (deps.stored_oldest_ts_local(instrument_id, frequency, bar_root), reach_back)
            if ts is not None
        ]
        stored_oldest = min(known) if known else None
        default_start = now - timedelta(days=_ashare_live_backfill_days())
        start = (
            stored_oldest if stored_oldest is not None and stored_oldest < default_start else None
        )
        request = LiveBackfillRequest(
            instrument_id=instrument_id, frequency=frequency, end=now, start=start
        )
        if bar_source is not None:
            bars = deps.fetch_live_backfill_bars_with_retry(
                request, bar_root, governor=governor, bar_source=bar_source
            )
        else:
            bars = deps.fetch_live_backfill_bars_with_retry(request, bar_root, governor=governor)
        written = deps.write_backfilled_feather_shards(instrument_id, frequency, bar_root, bars)
        if written > 0:
            refused = write_back_refusals(
                instrument_id, frequency, bars, deps.write_back_immutable_bars_to_cold_store
            )
            if refused:
                raise RuntimeError(
                    f"cold-store write-back {refused[0].status.value} for "
                    f"{safe_log_text(instrument_id)}: {safe_log_text(refused[0].detail)}"
                )
        return written


def resync_ashare_daily_history(
    instruments: list[str],
    *,
    bar_root: Path,
    run_options: AShareResyncRunOptions,
    deps: BarResyncDeps,
) -> AShareResyncResult:
    """Re-download each A-share instrument's full daily history, replacing shards on one basis."""
    frequency, governor, options = run_options.frequency, run_options.governor, run_options.options
    reach_back = None if options is None else options.reach_back
    bar_source = None if options is None else options.bar_source
    written_by_instrument: dict[str, int] = {}
    skipped: dict[str, str] = {}
    locked: list[str] = []
    for instrument_id in instruments:
        if not is_ashare_daily_instrument(instrument_id, frequency):
            raise ValueError(
                f"resync_ashare_daily_history requires A-share daily instruments; "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is not one"
            )
        try:
            written = resync_one_ashare_instrument(
                StoredBarSeries(instrument_id, frequency, bar_root),
                governor,
                None if reach_back is None else reach_back.get(instrument_id),
                bar_source,
                deps,
            )
        except RequestBudgetExhaustedError:
            raise
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            if is_rate_limit_fault(exc):
                raise
            if exc.__cause__ is not None and is_rate_limit_fault(exc.__cause__):
                raise exc.__cause__ from exc
            reason = f"{stored_class_name(exc)}: {safe_log_text(str(exc), _LOG_DETAIL_MAX_CHARS)}"
            skipped[instrument_id] = reason
            logger.warning(
                "ashare_resync_instrument_skipped",
                extra={"instrument_id": instrument_id, "frequency": frequency, "reason": reason},
            )
            continue
        if written is None:
            locked.append(instrument_id)
            continue
        written_by_instrument[instrument_id] = written
    logger.info(
        "ashare_resync_done",
        extra={
            "frequency": frequency,
            "requested": len(instruments),
            "resynced": len(written_by_instrument),
            "locked": len(locked),
            "skipped_count": len(skipped),
            "skipped": dict(list(skipped.items())[:10]),
        },
    )
    if instruments and len(skipped) == len(instruments):
        examples = "; ".join(f"{key}: {why}" for key, why in list(skipped.items())[:3])
        raise AShareResyncFailedError(len(skipped), safe_log_text(examples))
    return AShareResyncResult(written_by_instrument, skipped, tuple(locked))
