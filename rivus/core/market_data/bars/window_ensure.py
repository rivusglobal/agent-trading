"""Window ensure, hole-filling remedies, prewarm orchestration, and snapshot delivery."""

from __future__ import annotations

import contextvars
import logging
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.bar_resync import write_back_refusals
from rivus.core.market_data.bars.coverage_holes import (
    Hole,
    HoleKind,
    expected_head,
    head_proven_empty,
    window_coverage,
)
from rivus.core.market_data.bars.ensure.constant import TAIL_PROVEN_EMPTY_TTL
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.bars.provider_errors import (
    _COOLDOWN_KINDS,
    _PREWARM_PARALLEL_INSTRUMENTS,
    BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT,
    BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT,
    BAR_PROVIDER_LOGGER_NAME,
    InternalGapUnfetchableError,
    NoBarsAvailableError,
    RebasedHistoryIncompleteError,
    StaleEpochShardError,
    TailHoleRefusedError,
    _as_utc,
    _attach_prewarm_branch,
    _EnsureContext,
    _validate_request_date_map,
    bar_backfill_claim_key,
)
from rivus.core.market_data.bars.shard_codec import (
    _fail_hole,
    _fail_zero_bar_hole,
    _raise_cooldown_active,
)
from rivus.core.market_data.bars.shard_index import _invalidate_cold_store_list_cache
from rivus.core.market_data.catalog.fetched_instrument_hook import record_fetched_instrument
from rivus.core.market_data.catalog.universe_asof import clamp_window_to_listing
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    CoverageLedger,
    SeriesConvention,
    uncovered,
)
from rivus.core.market_data.fetch.coalescer import coalesce_fetch
from rivus.core.market_data.fetch.errors import TransientVenueError, is_rate_limit_fault
from rivus.core.market_data.fetch.governor import bucket_for_instrument
from rivus.core.market_data.fetch.types import CoalesceFetchSteps
from rivus.core.market_data.ingestion_ledger.active_run import (
    ACTIVE_RUN,
    ledger_begin_instrument,
    ledger_begin_prewarm,
    ledger_finish_instruments,
    ledger_instrument_scope,
)
from rivus.core.market_data.rate_limit_cooldown import (
    BasisRefetchCooldownActiveError,
    CooldownBranch,
    HeadDepthRateLimitErrorClass,
    RateLimitCooldown,
    is_rate_limit_cooldown_active,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.market_data.trading_calendar import is_calendar_bound_instrument
from rivus.core.research.features.bar.types import BarPrewarmRequest
from rivus.core.research.features.cold_types import ColdStoreEnsure
from rivus.core.research.features.types import LiveBackfillRequest, StoredBarSeries

if TYPE_CHECKING:
    from rivus.core.market_data.fetch.governor import JobRequestGovernor

logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)

HoleClosures = tuple[
    Callable[[], bool],
    Callable[[], list[MarketDataBar]],
    Callable[[list[MarketDataBar]], None],
]


@dataclass(frozen=True)
class WindowEnsureDeps:
    """Runtime seams injected by ``provider.py`` for window ensure, prewarm, and snapshots."""

    now_utc: Callable[[], datetime]
    series_epoch: Callable[[str, str], int]
    coverage_ledger: Callable[[], CoverageLedger]
    clamp_delisting: Callable[
        [tuple[datetime, datetime], date | None], tuple[datetime, datetime] | None
    ]
    record_coverage: Callable[..., None]
    active_cooldown: Callable[[HoleKind, str, str, datetime], RateLimitCooldown | None]
    read_rate_limit_cooldown: Callable[[CooldownBranch, str, str], RateLimitCooldown | None]
    write_rate_limit_cooldown: Callable[..., None]
    record_head_proven_empty: Callable[..., None]
    copy_cold_store_shards_to_hot_cache: Callable[[str, str, Path], int]
    cold_store_newest_ts: Callable[..., datetime]
    cold_store_oldest_ts: Callable[..., datetime]
    cold_store_covered_months: Callable[..., tuple[tuple[int, int], ...]]
    cold_store_shards_not_in_hot_cache: Callable[[str, str, Path], list[str]]
    fetch_live_backfill_bars_with_retry: Callable[..., list[MarketDataBar]]
    refetch_full_history_on_basis_change: Callable[..., list[MarketDataBar]]
    require_contiguous_tail: Callable[[str, str, datetime, list[MarketDataBar]], None]
    write_backfilled_feather_shards: Callable[[str, str, Path, list[MarketDataBar]], int]
    prepare_cold_store_resync: Callable[[str, str, Path, list[MarketDataBar]], None]
    write_back_immutable_bars_to_cold_store: Callable[..., int]
    record_filled_hole: Callable[..., None]
    fetch_hole_bars: Callable[[_EnsureContext, Hole], list[MarketDataBar]]
    hole_closures: Callable[[_EnsureContext, Hole], HoleClosures]
    run_coalesced_topup: Callable[[_EnsureContext, HoleClosures], list[MarketDataBar] | None]
    recopy_peer_resolved_topup: Callable[[str, str, Path, HoleKind], None]
    ensure_cold_store: Callable[..., ColdStoreEnsure]
    prefetch_cold_store_bar_keys: Callable[[Sequence[str], str, Path], None]
    unlink_stale_epoch_shards: Callable[[str, str, Path], None]
    raise_if_window_awaits_rebased_bars: Callable[[str, str, tuple[datetime, datetime]], None]


def ledger_vendor(
    instrument_id: str, frequency: str, coverage_ledger_fn: Callable[[], CoverageLedger]
) -> str | None:
    """The vendor a ledger record of this series names: its pin, else the venue that serves it.

    ``None`` only for a generic US-equity series that has no pin yet, which has no vendor to
    attribute a proof to.
    """
    series = SeriesId(instrument_id, frequency)
    pin = coverage_ledger_fn().series(series.coverage_key)
    if pin is not None:
        return pin.vendor
    if series.family is SeriesFamily.US_EQUITY_GENERIC:
        return None
    return bucket_for_instrument(instrument_id)


def recopy_peer_resolved_topup(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    branch: HoleKind,
    deps: WindowEnsureDeps,
) -> None:
    """Re-copy the cold store into ``bar_root`` after a peer resolved ``branch``'s top-up."""
    copied = deps.copy_cold_store_shards_to_hot_cache(instrument_id, frequency, bar_root)
    if copied > 0:
        return
    logger.error(
        BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT,
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "branch": branch.value,
            "bar_root": str(bar_root),
        },
    )
    exc = RuntimeError(
        f"prewarm_bar_cache: a peer resolved the {safe_log_text(branch.value)} top-up for "
        f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)}, but the re-copy of the "
        "cold store into the job's hot cache copied 0 shards (cold-store listing failure or only "
        "shards of an older ledger epoch) — the hot cache does not hold the coverage the "
        "peer's write implies, so the child would fail on it."
    )
    _attach_prewarm_branch(exc, branch)
    raise exc


def run_coalesced_topup(ctx: _EnsureContext, closures: HoleClosures) -> list[MarketDataBar] | None:
    """Run one remedy's (still_needed, fetch, writeback) through ``coalesce_fetch``.

    ``None`` means a peer acted while this call waited for the claim.
    """
    still_needed, fetch, writeback = closures
    pk, sk = bar_backfill_claim_key(ctx.series.instrument_id, ctx.series.frequency)
    return coalesce_fetch(
        pk=pk,
        sk=sk,
        steps=CoalesceFetchSteps(
            still_needed=still_needed,
            fetch=fetch,
            writeback=writeback,
            invalidate_local_view=partial(
                _invalidate_cold_store_list_cache,
                SeriesId(ctx.series.instrument_id, ctx.series.frequency),
            ),
        ),
    ).value


def active_cooldown(
    kind: HoleKind,
    instrument_id: str,
    frequency: str,
    now: datetime,
    deps: WindowEnsureDeps,
) -> RateLimitCooldown | None:
    """The unexpired rate-limit cooldown a peer recorded for this remedy, if any."""
    if kind not in _COOLDOWN_KINDS:
        return None
    cooldown = deps.read_rate_limit_cooldown(kind, instrument_id, frequency)
    if cooldown is not None and is_rate_limit_cooldown_active(cooldown, now=now):
        return cooldown
    return None


@dataclass(frozen=True)
class EnsureColdStoreOptions:
    """Window and execution options for :func:`ensure_cold_store`."""

    window: tuple[datetime, datetime] | None
    governor: "JobRequestGovernor | None"
    delisted: bool = False
    bar_source: BarFetchSource | None = None
    materialize_hot_cache: bool = True


def record_filled_hole(
    series: SeriesId,
    hole: Hole,
    bars: list[MarketDataBar],
    *,
    now: datetime,
    deps: WindowEnsureDeps,
) -> None:
    """Write the ledger interval of a hole whose bars landed once listed in the cold store."""
    instrument_id, frequency = series.instrument_id, series.frequency
    if hole.start is None:
        return
    recordable_end = min(hole.end, recordable_coverage_end(instrument_id, now, frequency))
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    proven_timestamps = [
        ts for ts in (_as_utc(bar.timestamp) for bar in bars) if ts + delta <= recordable_end
    ]
    proven_months = {(ts.year, ts.month) for ts in proven_timestamps}
    _invalidate_cold_store_list_cache(SeriesId(instrument_id, frequency))
    if not proven_months or not proven_months <= set(
        deps.cold_store_covered_months(instrument_id, frequency)
    ):
        logger.warning(
            "bar_prewarm_hole_not_recorded",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "hole_kind": hole.kind.value,
                "reason": "cold_store_listing_lacks_fetched_months",
            },
        )
        return
    vendor = ledger_vendor(instrument_id, frequency, deps.coverage_ledger)
    if vendor is None:
        logger.warning(
            "bar_prewarm_hole_not_recorded",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "hole_kind": hole.kind.value,
                "reason": "series_has_no_recorded_vendor",
            },
        )
        return
    oldest = min(proven_timestamps)
    present_start = min(hole.start, oldest)
    if hole.kind in (HoleKind.HEAD_TOPUP, HoleKind.COLD_MISS) and oldest > hole.start:
        present_start = oldest
        deps.record_head_proven_empty(instrument_id, frequency, hole.start, oldest, now=now)
    present_end = recordable_end
    if hole.kind in (HoleKind.TAIL_TOPUP, HoleKind.COLD_MISS):
        present_end = min(recordable_end, max(proven_timestamps) + delta)
    series_key = SeriesId(instrument_id, frequency).coverage_key
    if present_start < present_end:
        deps.coverage_ledger().record(
            series_key,
            SeriesConvention.VERIFIED,
            CoverageInterval(present_start, present_end, CoverageKind.PRESENT, vendor, now, None),
            now,
        )
    if hole.kind in (HoleKind.TAIL_TOPUP, HoleKind.COLD_MISS):
        tail_empty_start = max(hole.start, present_end)
        tail_empty_end = min(hole.required_end, recordable_end)
        if tail_empty_start < tail_empty_end:
            deps.coverage_ledger().record(
                series_key,
                SeriesConvention.VERIFIED,
                CoverageInterval(
                    tail_empty_start,
                    tail_empty_end,
                    CoverageKind.PROVEN_EMPTY,
                    vendor,
                    now,
                    now + TAIL_PROVEN_EMPTY_TTL,
                ),
                now,
            )


def store_filled_hole(
    instrument_id: str,
    frequency: str,
    hole: Hole,
    bars: list[MarketDataBar],
    deps: WindowEnsureDeps,
) -> None:
    """Write a hole's bars back, then claim it: a refused write stored nothing to claim."""
    if not write_back_refusals(
        instrument_id, frequency, bars, deps.write_back_immutable_bars_to_cold_store
    ):
        deps.record_filled_hole(instrument_id, frequency, hole, bars, now=deps.now_utc())


def fetch_hole_bars(ctx: _EnsureContext, hole: Hole, deps: WindowEnsureDeps) -> list[MarketDataBar]:
    """The vendor bars of one hole, on the series' current adjustment basis."""
    series = ctx.series
    instrument_id, frequency = series.instrument_id, series.frequency
    start, end = hole.start, hole.end
    stored_newest = None
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    extend_for_close_window = hole.kind in (HoleKind.HEAD_TOPUP, HoleKind.GAP_TOPUP) or (
        hole.kind in (HoleKind.COLD_MISS, HoleKind.TAIL_TOPUP)
        and not is_calendar_bound_instrument(instrument_id)
        and end <= recordable_coverage_end(instrument_id, deps.now_utc(), frequency)
    )
    if extend_for_close_window:
        # Coverage counts bar starts, the vendor window bar closes: without one more bar width
        # the bar ending at ``hole.end`` is never fetched by close-filtering vendors.
        end += delta
    if hole.kind is HoleKind.TAIL_TOPUP and start is not None:
        stored_newest = deps.cold_store_newest_ts(instrument_id, frequency)
        start = min(start, stored_newest)
    request = LiveBackfillRequest(
        instrument_id=instrument_id, frequency=frequency, end=end, start=start
    )
    if ctx.bar_source is not None:
        bars = deps.fetch_live_backfill_bars_with_retry(
            request, series.bar_root, governor=ctx.governor, bar_source=ctx.bar_source
        )
    else:
        bars = deps.fetch_live_backfill_bars_with_retry(
            request, series.bar_root, governor=ctx.governor
        )
    if extend_for_close_window and bars:
        # A vendor whose window filters bar starts also returns the bar starting at ``hole.end``.
        bars = [bar for bar in bars if _as_utc(bar.timestamp) < hole.end]
        if not bars:
            raise NoBarsAvailableError(f"{instrument_id} {frequency}: no bars before {hole.end}")
    if stored_newest is not None:
        deps.require_contiguous_tail(instrument_id, frequency, stored_newest, bars)
    if ctx.bar_source is not None:
        return deps.refetch_full_history_on_basis_change(
            series, bars, governor=ctx.governor, bar_source=ctx.bar_source
        )
    return deps.refetch_full_history_on_basis_change(series, bars, governor=ctx.governor)


def _finalize_fetched_hole(
    ctx: _EnsureContext, kind: HoleKind, bars: list[MarketDataBar], deps: WindowEnsureDeps
) -> None:
    """Persist local scratch shards (or run cold-store-only resync checks) after a hole fetch."""
    series = ctx.series
    instrument_id, frequency, bar_root = series.instrument_id, series.frequency, series.bar_root
    if ctx.materialize_hot_cache:
        has_output = (
            deps.write_backfilled_feather_shards(instrument_id, frequency, bar_root, bars) > 0
        )
    else:
        deps.prepare_cold_store_resync(instrument_id, frequency, bar_root, bars)
        has_output = bool(bars)
    if kind is HoleKind.COLD_MISS and not has_output:
        zero_bars = RuntimeError(
            f"prewarm_bar_cache: no bars available for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} (cold store empty and live fetch produced 0 shards)"
        )
        _attach_prewarm_branch(zero_bars, kind)
        raise zero_bars


def hole_closures(ctx: _EnsureContext, hole: Hole, deps: WindowEnsureDeps) -> HoleClosures:
    """The ``still_needed``/``fetch``/``writeback`` triple of one hole for ``coalesce_fetch``."""
    series = ctx.series
    instrument_id, frequency, bar_root = series.instrument_id, series.frequency, series.bar_root
    kind = hole.kind
    series_key = SeriesId(instrument_id, frequency).coverage_key

    def _still_needed() -> bool:
        now = deps.now_utc()
        if hole.start is None:
            if deps.copy_cold_store_shards_to_hot_cache(instrument_id, frequency, bar_root) > 0:
                return False
        elif not uncovered(
            hole.start,
            hole.required_end,
            deps.coverage_ledger().current_coverage(series_key),
            now,
        ):
            return False
        return deps.active_cooldown(kind, instrument_id, frequency, now) is None

    def _fetch() -> list[MarketDataBar]:
        try:
            bars = deps.fetch_hole_bars(ctx, hole)
        except (TailHoleRefusedError, RebasedHistoryIncompleteError):
            raise
        except BasisRefetchCooldownActiveError as exc:
            # Suppressed, so no venue was asked: this hole starts no cooldown of its own.
            _fail_hole(kind, instrument_id, frequency, hole, exc)
        except TransientVenueError as exc:
            if kind in _COOLDOWN_KINDS:
                deps.write_rate_limit_cooldown(
                    kind,
                    instrument_id,
                    frequency,
                    error_class=(
                        HeadDepthRateLimitErrorClass.RATE_LIMIT
                        if is_rate_limit_fault(exc)
                        else HeadDepthRateLimitErrorClass.TRANSIENT
                    ),
                    now=deps.now_utc(),
                )
            _fail_hole(kind, instrument_id, frequency, hole, exc)
        except NoBarsAvailableError as exc:
            if kind is HoleKind.HEAD_TOPUP and hole.start is not None:
                deps.record_head_proven_empty(
                    instrument_id, frequency, hole.start, hole.end, now=deps.now_utc()
                )
            _fail_zero_bar_hole(ctx, kind, hole, exc)
        except (RuntimeError, ValueError) as exc:
            _fail_hole(kind, instrument_id, frequency, hole, exc)
        _finalize_fetched_hole(ctx, kind, bars, deps)
        return bars

    def _writeback(bars: list[MarketDataBar]) -> None:
        store_filled_hole(instrument_id, frequency, hole, bars, deps)

    return _still_needed, _fetch, _writeback


def fill_hole(ctx: _EnsureContext, hole: Hole, deps: WindowEnsureDeps) -> list[MarketDataBar]:
    """Fetch one hole through the coalescer; the bars this call fetched, empty when it did not."""
    instrument_id, frequency = ctx.series.instrument_id, ctx.series.frequency
    cooldown = deps.active_cooldown(hole.kind, instrument_id, frequency, deps.now_utc())
    if cooldown is not None:
        _raise_cooldown_active(hole.kind, cooldown, instrument_id, frequency, hole)
    try:
        bars = deps.run_coalesced_topup(ctx, deps.hole_closures(ctx, hole))
    except NoBarsAvailableError as exc:
        if hole.kind is not HoleKind.HEAD_TOPUP:
            raise
        logger.warning(
            "bar_prewarm_head_depth_unavailable",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "window_start": None if hole.start is None else hole.start.isoformat(),
                "hole_end": hole.end.isoformat(),
                "error": str(exc),
            },
        )
        return []
    if bars is None:
        cooldown = deps.active_cooldown(hole.kind, instrument_id, frequency, deps.now_utc())
        if cooldown is not None:
            _raise_cooldown_active(hole.kind, cooldown, instrument_id, frequency, hole)
        proof = (
            None
            if hole.start is None or hole.kind is not HoleKind.HEAD_TOPUP
            else head_proven_empty(instrument_id, frequency, hole.start, hole.end, deps.now_utc())
        )
        if proof is not None:
            logger.warning(
                BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT,
                extra={
                    "instrument_id": instrument_id,
                    "frequency": frequency,
                    "window_start": None if hole.start is None else hole.start.isoformat(),
                    "proven_empty_start": proof.start.isoformat(),
                    "proven_empty_recorded_at": proof.fetched_at.isoformat(),
                },
            )
        elif ctx.materialize_hot_cache:
            deps.recopy_peer_resolved_topup(
                instrument_id, frequency, ctx.series.bar_root, hole.kind
            )
        return []
    logger.info(
        "bar_prewarm_hole_filled",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "hole_kind": hole.kind.value,
            "hole_start": None if hole.start is None else hole.start.isoformat(),
            "hole_end": hole.end.isoformat(),
            "n_bars": len(bars),
        },
    )
    if bars:
        record_fetched_instrument(instrument_id)
    return bars


def raise_if_shards_not_landed(
    instrument_id: str, frequency: str, bar_root: Path, deps: WindowEnsureDeps
) -> None:
    """Refuse a cold-to-hot copy that left a listed shard out of ``bar_root``."""
    not_landed = deps.cold_store_shards_not_in_hot_cache(instrument_id, frequency, bar_root)
    if not_landed:
        raise RuntimeError(
            f"prewarm_bar_cache: {len(not_landed)} cold-store shard(s) for "
            f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} failed to "
            f"materialize into {bar_root / 'consolidated'} (e.g. {safe_log_text(not_landed[0])}; "
            "see bar_backfill_cold_store_copy_failed) — the hot cache does not hold the coverage "
            "the cold-store listing reports, so the child would fail on it."
        )


def ensure_cold_store(
    series: StoredBarSeries,
    *,
    options: EnsureColdStoreOptions,
    deps: WindowEnsureDeps,
) -> ColdStoreEnsure:
    """Make the cold store hold one instrument's window; report what it established."""
    window = options.window
    materialize_hot_cache = options.materialize_hot_cache or window is None
    ctx = _EnsureContext(
        series,
        options.governor,
        None if window is None else expected_head(series.instrument_id, window[0]),
        options.delisted,
        options.bar_source,
        materialize_hot_cache=materialize_hot_cache,
    )
    instrument_id, frequency = series.instrument_id, series.frequency
    copied = 0
    if materialize_hot_cache:
        copied = deps.copy_cold_store_shards_to_hot_cache(instrument_id, frequency, series.bar_root)
        logger.info(
            "bar_prewarm_cold_store_lookup",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "copied": copied,
                "window_is_none": window is None,
            },
        )
    now = deps.now_utc()
    if window is None:
        filled = (
            [] if copied > 0 else [fill_hole(ctx, Hole(None, now, HoleKind.COLD_MISS, now), deps)]
        )
    else:
        if materialize_hot_cache and copied > 0:
            raise_if_shards_not_landed(instrument_id, frequency, series.bar_root, deps)
        filled = []
        gaps: list[InternalGapUnfetchableError] = []
        for hole in window_coverage(instrument_id, frequency, window, now).holes:
            try:
                filled.append(fill_hole(ctx, hole, deps))
            except InternalGapUnfetchableError as exc:
                gaps.append(exc)
        if gaps:
            gaps[0].gap_windows = tuple(w for gap in gaps for w in gap.gap_windows)
            raise gaps[0]
    fetched = [bars for bars in filled if bars]
    newests = [max(_as_utc(bar.timestamp) for bar in bars) for bars in fetched]
    oldests = [min(_as_utc(bar.timestamp) for bar in bars) for bars in fetched]
    status = OutcomeStatus.FETCHED if fetched else OutcomeStatus.PRESENT
    if not materialize_hot_cache and window is not None:
        return ColdStoreEnsure(
            instrument_id,
            frequency,
            status,
            max(newests) if newests else now,
            min(oldests) if oldests else window[0],
        )
    if copied > 0 or not fetched:
        newests.append(deps.cold_store_newest_ts(instrument_id, frequency))
        if window is not None:
            oldests.append(deps.cold_store_oldest_ts(instrument_id, frequency))
    return ColdStoreEnsure(
        instrument_id, frequency, status, max(newests), None if window is None else min(oldests)
    )


def _failure_priority(index: int, exc: BaseException) -> tuple[int, int]:
    """Order concurrent worker failures so control-flow stops beat shared venue faults beat
    per-instrument exceptions, breaking ties in instrument order."""
    if not issubclass(type(exc), Exception):
        return (0, index)
    if issubclass(type(exc), TransientVenueError):
        return (1, index)
    return (2, index)


def run_ensures(
    pending: list[tuple[str, tuple[datetime, datetime] | None]],
    ensure_one: Callable[[str, tuple[datetime, datetime] | None], ColdStoreEnsure],
) -> list[ColdStoreEnsure]:
    """Run ``ensure_one`` for every pending instrument, up to the pool width at once.

    Returns the results in instrument order. A single instrument runs inline (the lazy
    ``get_bars`` path). Any worker failure immediately cancels queued instruments; once in-flight
    workers drain, control-flow stops (non-``Exception`` ``BaseException`` such as quota deferral)
    take precedence over shared ``TransientVenueError`` faults, which take precedence over regular
    per-instrument exceptions (ties broken in instrument order).
    """
    if len(pending) <= 1:
        return [ensure_one(instrument_id, window) for instrument_id, window in pending]
    with ThreadPoolExecutor(max_workers=_PREWARM_PARALLEL_INSTRUMENTS) as pool:
        future_to_index: dict[Future[ColdStoreEnsure], int] = {
            pool.submit(contextvars.copy_context().run, ensure_one, instrument_id, window): idx
            for idx, (instrument_id, window) in enumerate(pending)
        }
        results: dict[int, ColdStoreEnsure] = {}
        failures: list[tuple[int, BaseException]] = []
        cancelled = False
        try:
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                if future.cancelled():
                    continue
                exc = future.exception()
                if exc is not None:
                    failures.append((idx, exc))
                    if not cancelled:
                        cancelled = True
                        for other in future_to_index:
                            other.cancel()
                else:
                    results[idx] = future.result()
        finally:
            for other in future_to_index:
                other.cancel()
        if failures:
            _, winner = min(failures, key=lambda item: _failure_priority(item[0], item[1]))
            raise winner
        return [results[idx] for idx in range(len(pending))]


def clamp_instrument_window(
    window: tuple[datetime, datetime],
    instrument_id: str,
    request: BarPrewarmRequest,
    *,
    log_events: bool,
    clamp_delisting: Callable[
        [tuple[datetime, datetime], date | None], tuple[datetime, datetime] | None
    ],
) -> tuple[tuple[datetime, datetime] | None, bool]:
    """Clamp ``window`` to ``[listing_date, delisting_date]``; return ``(clamped, delisted)``."""
    delisting_date = request.delisting_dates[instrument_id]
    listing_date = None if request.listing_dates is None else request.listing_dates[instrument_id]
    delisted_window = clamp_delisting(window, delisting_date)
    if delisted_window is None:
        if log_events:
            logger.info(
                "bar_prewarm_skipped_after_delisting",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": request.frequency,
                    "delisting_date": str(delisting_date),
                    "window_start": window[0].isoformat(),
                },
            )
        return None, True
    delisted = delisted_window != window
    if delisted and log_events:
        logger.info(
            "bar_prewarm_window_clamped_to_delisting",
            extra={
                "instrument_id": instrument_id,
                "frequency": request.frequency,
                "delisting_date": str(delisting_date),
                "window_end": window[1].isoformat(),
                "clamped_end": delisted_window[1].isoformat(),
            },
        )
    clamped = clamp_window_to_listing(delisted_window, listing_date)
    if clamped is None:
        if log_events:
            logger.info(
                "bar_prewarm_skipped_before_listing",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": request.frequency,
                    "listing_date": str(listing_date),
                    "window_end": delisted_window[1].isoformat(),
                },
            )
        return None, delisted
    if clamped != delisted_window and log_events:
        logger.info(
            "bar_prewarm_window_clamped_to_listing",
            extra={
                "instrument_id": instrument_id,
                "frequency": request.frequency,
                "listing_date": str(listing_date),
                "window_start": delisted_window[0].isoformat(),
                "clamped_start": clamped[0].isoformat(),
            },
        )
    return clamped, delisted


def _dispatch_ensure_one(
    series: StoredBarSeries,
    window: tuple[datetime, datetime] | None,
    options: EnsureColdStoreOptions,
    deps: WindowEnsureDeps,
) -> ColdStoreEnsure:
    """Run one instrument ensure, keeping the hot-cache seam for ``deps.ensure_cold_store``."""
    try:
        if options.materialize_hot_cache:
            return deps.ensure_cold_store(
                series, window=window, governor=options.governor, delisted=options.delisted
            )
        return ensure_cold_store(series, options=options, deps=deps)
    except TailHoleRefusedError:
        # One delisted name must not fail the batch; its caller records no coverage for it.
        return ColdStoreEnsure(
            series.instrument_id,
            series.frequency,
            OutcomeStatus.FAILED,
            deps.cold_store_newest_ts(series.instrument_id, series.frequency),
            None,
        )


def _clamp_pending_instruments(
    request: BarPrewarmRequest,
    *,
    parallel_ledger: bool,
    deps: WindowEnsureDeps,
) -> tuple[list[tuple[str, tuple[datetime, datetime] | None]], set[str]]:
    """Clamp each requested instrument's window; emit zero-call ledger rows for skipped names."""
    window = request.window
    frequency = request.frequency
    delisted_instruments: set[str] = set()
    active: list[tuple[str, tuple[datetime, datetime] | None]] = []
    for instrument_id in request.instruments:
        instrument_window = window
        if window is not None:
            instrument_window, delisted = clamp_instrument_window(
                window,
                instrument_id,
                request,
                log_events=True,
                clamp_delisting=deps.clamp_delisting,
            )
            if instrument_window is None:
                if parallel_ledger:
                    with ledger_instrument_scope(instrument_id, frequency, window[0], window[1]):
                        pass
                continue
            if delisted:
                delisted_instruments.add(instrument_id)
        active.append((instrument_id, instrument_window))
    return active, delisted_instruments


def ensure_bar_windows(
    request: BarPrewarmRequest,
    *,
    hot_root: Path,
    governor: "JobRequestGovernor | None",
    deps: WindowEnsureDeps,
) -> list[ColdStoreEnsure]:
    """Ensure the cold store holds each ``(instrument, frequency)`` window."""
    instruments = request.instruments
    frequency = request.frequency
    window = request.window
    delisting_dates = request.delisting_dates
    listing_dates = request.listing_dates
    # Atomic (no row, no guess): validate the whole mapping BEFORE any fetch.
    _validate_request_date_map(
        instruments, window, delisting_dates, field_name="delisting_dates", noun="delisting"
    )
    if listing_dates is not None:
        _validate_request_date_map(
            instruments, window, listing_dates, field_name="listing_dates", noun="listing"
        )

    # Ingestion ledger: no-ops outside an IngestionRun. An instrument that
    # ends with zero vendor calls is recorded as skipped_by_coverage; one left open by
    # an earlier prewarm that raised is recorded as failed_before_call.
    ledger_begin_prewarm()
    ensured_by_instrument: dict[str, ColdStoreEnsure] = {}
    run_active = ACTIVE_RUN.get() is not None
    parallel_ledger = run_active and request.parallel_under_ledger

    def _run_one(
        instrument_id: str,
        instrument_window: tuple[datetime, datetime] | None,
        delisted_instruments: set[str],
    ) -> ColdStoreEnsure:
        series = StoredBarSeries(instrument_id, frequency, hot_root)
        opts = EnsureColdStoreOptions(
            window=instrument_window,
            governor=governor,
            delisted=instrument_id in delisted_instruments,
            materialize_hot_cache=request.materialize_hot_cache,
        )
        if not parallel_ledger:
            return _dispatch_ensure_one(series, instrument_window, opts, deps)
        with ledger_instrument_scope(
            instrument_id,
            frequency,
            None if window is None else window[0],
            None if window is None else window[1],
        ):
            return _dispatch_ensure_one(series, instrument_window, opts, deps)

    if run_active and not parallel_ledger:
        delisted_serial: set[str] = set()
        for instrument_id in instruments:
            ledger_begin_instrument(
                instrument_id,
                frequency,
                None if window is None else window[0],
                None if window is None else window[1],
            )
            instrument_window = window
            if window is not None:
                instrument_window, delisted = clamp_instrument_window(
                    window,
                    instrument_id,
                    request,
                    log_events=True,
                    clamp_delisting=deps.clamp_delisting,
                )
                if instrument_window is None:
                    continue
                if delisted:
                    delisted_serial.add(instrument_id)
            ensured_by_instrument[instrument_id] = _run_one(
                instrument_id, instrument_window, delisted_serial
            )
        ledger_finish_instruments()
        return [ensured_by_instrument[i] for i in instruments if i in ensured_by_instrument]

    pending, delisted_instruments = _clamp_pending_instruments(
        request, parallel_ledger=parallel_ledger, deps=deps
    )
    if request.materialize_hot_cache:
        deps.prefetch_cold_store_bar_keys([i for i, _w in pending], frequency, hot_root)
    for ensured in run_ensures(
        pending,
        lambda inst, win: _run_one(inst, win, delisted_instruments),
    ):
        ensured_by_instrument[ensured.instrument_id] = ensured
    return [ensured_by_instrument[i] for i in instruments if i in ensured_by_instrument]


def snapshot_bars(request: BarPrewarmRequest, *, bar_root: Path, deps: WindowEnsureDeps) -> None:
    """Deliver stored shards and coverage manifest of ``request`` to ``bar_root``."""
    window = request.window
    listing_dates = request.listing_dates
    if listing_dates is not None:
        _validate_request_date_map(
            request.instruments, window, listing_dates, field_name="listing_dates", noun="listing"
        )
    active_instruments: list[tuple[str, tuple[datetime, datetime] | None]] = []
    for instrument_id in request.instruments:
        instrument_window = window
        if window is not None:
            instrument_window, _ = clamp_instrument_window(
                window,
                instrument_id,
                request,
                log_events=False,
                clamp_delisting=deps.clamp_delisting,
            )
            if instrument_window is None:
                continue
        active_instruments.append((instrument_id, instrument_window))
    deps.prefetch_cold_store_bar_keys(
        [instrument_id for instrument_id, _w in active_instruments], request.frequency, bar_root
    )
    for instrument_id, instrument_window in active_instruments:
        for snap_attempt in range(2):
            try:
                copy_epoch = deps.series_epoch(instrument_id, request.frequency)
                deps.unlink_stale_epoch_shards(instrument_id, request.frequency, bar_root)
                copied = deps.copy_cold_store_shards_to_hot_cache(
                    instrument_id, request.frequency, bar_root
                )
                if copied == 0:
                    raise RuntimeError(
                        f"snapshot_bars: no stored bars for {safe_log_text(instrument_id)} at "
                        f"{safe_log_text(request.frequency)} to deliver"
                    )
                if instrument_window is not None:
                    raise_if_shards_not_landed(instrument_id, request.frequency, bar_root, deps)
                    deps.raise_if_window_awaits_rebased_bars(
                        instrument_id, request.frequency, instrument_window
                    )
                newest_ts = deps.cold_store_newest_ts(instrument_id, request.frequency)
                oldest_ts = (
                    None
                    if instrument_window is None
                    else deps.cold_store_oldest_ts(instrument_id, request.frequency)
                )
                epoch_changed = deps.series_epoch(instrument_id, request.frequency) != copy_epoch
                if epoch_changed and snap_attempt == 0:
                    _invalidate_cold_store_list_cache(
                        SeriesId(instrument_id, request.frequency), include_compacts=True
                    )
                    continue
                deps.record_coverage(
                    bar_root,
                    instrument_id,
                    request.frequency,
                    newest_ts,
                    oldest_ts=oldest_ts,
                )
                break
            except (FileNotFoundError, StaleEpochShardError, RuntimeError):
                epoch_changed = deps.series_epoch(instrument_id, request.frequency) != copy_epoch
                if snap_attempt == 1 or (
                    not epoch_changed and deps.series_epoch(instrument_id, request.frequency) == 0
                ):
                    raise
                _invalidate_cold_store_list_cache(
                    SeriesId(instrument_id, request.frequency), include_compacts=True
                )


def prewarm_bar_cache(
    request: BarPrewarmRequest,
    *,
    bar_root: Path,
    governor: "JobRequestGovernor | None",
    deps: WindowEnsureDeps,
) -> dict[str, OutcomeStatus]:
    """:func:`ensure_bar_windows` into ``bar_root``, then its coverage manifest."""
    ensured = ensure_bar_windows(request, hot_root=bar_root, governor=governor, deps=deps)
    statuses = {instrument_id: OutcomeStatus.PRESENT for instrument_id in request.instruments}
    for entry in ensured:
        statuses[entry.instrument_id] = entry.status
        if (
            not request.materialize_hot_cache and request.window is not None
        ) or entry.status is OutcomeStatus.FAILED:
            continue
        deps.record_coverage(
            bar_root, entry.instrument_id, entry.frequency, entry.newest, oldest_ts=entry.oldest
        )
    return statuses
