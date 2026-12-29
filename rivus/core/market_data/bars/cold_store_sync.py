"""Cold-store boundary queries, shard copying/staging, compaction, and stored series inspection."""

from __future__ import annotations

import contextvars
import hashlib
import logging
import os
import re
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as pf

from rivus.core.contracts.rivus_constant import POSTGRES_MAX_CONNECTIONS_PER_PROCESS
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.io_errors import STORE_IO_ERRORS_BASE
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.cold_store_prefix_hook import (
    is_mirror_eligible_bar_key,
    resolve_cold_store_prefix,
    uses_custom_cold_store_prefix,
)
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    COMPACT_MONTHS_LEFT_AS_SHARDS,
    CompactReconcileReport,
    CompactReconcileStatus,
    MonthlyShardRef,
    SourceShard,
    compact_bytes,
    compact_shard_key,
    compact_sources,
    compactable,
    parse_monthly_shard_month,
    parse_shard_epoch_token,
    settled_monthly_run,
    strip_epoch_token,
)
from rivus.core.market_data.bars.coverage_holes import window_coverage
from rivus.core.market_data.bars.market_mirror import mirrored_shard
from rivus.core.market_data.bars.provider_errors import (
    _ASHARE_SHARD_KEY,
    _BAR_CONSOLIDATED_PREFIX,
    _PREWARM_PARALLEL_SHARDS,
    ASHARE_INSTRUMENT_ID_PREFIX,
    BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT,
    BAR_PROVIDER_LOGGER_NAME,
    StaleEpochShardError,
    _as_utc,
    _basis_resync_applies,
)
from rivus.core.market_data.bars.shard_codec import (
    _compact_uses_explicit_epoch,
    _consolidated_shard_filename,
    _covered_month_runs,
    _ensure_seed_shard_stamps_clean,
    _equity_shard_paths,
    _equity_shard_paths_for_months,
    _log_local_shard_replaced,
    _prefer_explicit_epoch_keys,
    _read_valid_local_shard_epoch,
    _read_valid_local_shard_table,
    _shard_covered_end,
    _shard_covered_months,
    _shard_covered_start,
    _staged_compacts,
    _superseded_local_shard_incompatibility,
)
from rivus.core.market_data.bars.shard_index import (
    ConsolidatedCoverageSummary,
    ConsolidatedSummaryManifest,
    ConsolidatedSummaryPatch,
    ShardReadIo,
    _cold_store_entries_cached,
    _compact_known_epochs,
    _compact_scope_entries,
    _invalidate_cold_store_list_cache,
    _listed_consolidated_shards,
    _MonthBounds,
    _read_cold_store_shard_bytes,
    _shard_copy_recently_failed,
    _shard_epoch,
    _shard_index,
    _shard_overall_bounds,
    clear_dirty_consolidated_markers,
    clear_dirty_overflow_if_empty,
    consolidated_scope_entries,
    dirty_summary_prefix,
    read_consolidated_summary_manifest,
    read_dirty_overflow_state,
    shard_listing_digest,
    stored_shard_index,
    write_consolidated_summary_manifest,
)
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.bars.timestamp_convention import (
    read_schema_series_epoch,
    read_series_epoch,
)
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.data_coverage_store import DataCoverageRecord
from rivus.core.market_data.data_coverage_sync import (
    data_coverage_pg_write_enabled,
    dual_write_coverage_records,
    empty_bar_record,
    record_from_consolidated_summary,
)
from rivus.core.market_data.equity_adjustment_resync import DAILY_FREQUENCY
from rivus.core.market_data.local_file_io import LocalFileIo
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarShardTarget
from rivus.core.research.features.cold_types import ColdStoreShardCopy
from rivus.core.research.features.types import StoredBarSeries

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)


@dataclass(frozen=True)
class ColdStoreSyncDeps:
    """Runtime seams injected by ``provider.py`` so callers and test overrides stay transparent."""

    get_backend: Callable[[], StorageBackend | None]
    series_epoch: Callable[[str, str], int]
    stored_shard_epoch: Callable[[str, str], int | None]
    live_fetch_disabled: Callable[[], bool]
    file_io: Callable[[], LocalFileIo]
    month_bounds: Callable[[bytes], _MonthBounds]
    current_shard_entries: Callable[..., dict[str, float]]
    scoped_cold_store_entries: Callable[
        [StorageBackend, SeriesId, bool, int | None],
        tuple[dict[str, float], dict[str, float]] | None,
    ]
    attempt_shard_copy: Callable[[ColdStoreShardCopy, float], bool]
    cold_store_oldest_ts: Callable[..., datetime]
    cold_store_newest_ts: Callable[..., datetime]
    now_utc: Callable[[], datetime]
    merge_shard_bytes: Callable[[bytes, bytes, BarShardTarget], bytes]


def active_epoch_listed_shards(
    entries: dict[str, float],
    instrument_id: str,
    frequency: str,
    deps: ColdStoreSyncDeps,
) -> tuple[dict[str, float], int | None]:
    """Filter listed consolidated shards to those eligible for the series' active epoch.

    Returns ``(filtered_entries, epoch)`` where ``epoch`` is :func:`stored_shard_epoch`.
    When ``epoch is None`` on an un-bumped restating series (epoch=0 with live fetch enabled),
    explicit ``e<N>_`` keys of another epoch (uncommitted repin stages) are excluded so
    pre-commit staged shards never leak into coverage bounds, covered months, or snapshots.
    """
    if not entries:
        return entries, None
    epoch = deps.stored_shard_epoch(instrument_id, frequency)
    shard_prefix = SeriesId(instrument_id, frequency).shard_prefix
    if epoch is None:
        if deps.live_fetch_disabled() or not _basis_resync_applies(instrument_id, frequency):
            return entries, None
        return {
            key: modified
            for key, modified in entries.items()
            if parse_shard_epoch_token(Path(key).name, shard_prefix) in (None, 0)
        }, None
    return {
        key: modified
        for key, modified in entries.items()
        if parse_shard_epoch_token(Path(key).name, shard_prefix) in (None, epoch)
    }, epoch


def current_shard_entries(
    instrument_id: str,
    frequency: str,
    backend: StorageBackend,
    epoch: int | None,
    deps: ColdStoreSyncDeps,
) -> dict[str, float]:
    """The series' stored history in the cold store: ``{shard key: last modified}``.

    A shard written before a basis break is stale and read as absent (:func:`stored_shard_epoch`);
    ``epoch`` selects the shards of that earlier epoch instead. Explicit ``e<N>_`` shard keys
    of another epoch are ignored without reading their bytes so pre-commit staged writes never leak
    into an active epoch. Settled monthly shards whose ``(name, modified)`` match a compact file
    resolve in one compact read; any remaining shard pays one schema-only epoch read without
    decoding timestamps.
    """
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    shard_prefix = series.shard_prefix
    entries = _listed_consolidated_shards(backend, sid, frequency)
    if not entries:
        return entries
    if epoch is None:
        entries, epoch = active_epoch_listed_shards(entries, instrument_id, frequency, deps)
        if epoch is None:
            return entries
    else:
        entries = {
            key: modified
            for key, modified in entries.items()
            if parse_shard_epoch_token(Path(key).name, shard_prefix) in (None, epoch)
        }
    known = (
        {}
        if uses_custom_cold_store_prefix(sid)
        else _compact_known_epochs(
            backend, series, entries, read_io=ShardReadIo(file_io=deps.file_io())
        )
    )
    matched = {
        key: modified
        for key, modified in entries.items()
        if (
            known[key]
            if key in known
            else _shard_epoch(backend, key, sid, frequency, file_io=deps.file_io())
        )
        == epoch
    }
    return _prefer_explicit_epoch_keys(matched, shard_prefix, epoch)


def stored_ashare_daily_instruments(deps: ColdStoreSyncDeps) -> list[str]:
    """Every ``ashare_equity:<code>.<SUFFIX>`` the cold store holds a daily shard of, sorted."""
    backend = deps.get_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend is configured; nothing to enumerate")
    slug_prefix = (
        f"{_BAR_CONSOLIDATED_PREFIX}{SeriesId(ASHARE_INSTRUMENT_ID_PREFIX, DAILY_FREQUENCY).slug}"
    )
    found: set[str] = set()
    for key in _cold_store_entries_cached(backend, slug_prefix):
        match = _ASHARE_SHARD_KEY.match(Path(key).name)
        if match is not None:
            found.add(f"{ASHARE_INSTRUMENT_ID_PREFIX}{match['code']}.{match['suffix']}")
    return sorted(found)


@dataclass(frozen=True)
class ListedScopeShards:
    """Listed shard maps and target epoch for one series copy pass."""

    shards: dict[str, float]
    compacts: dict[str, float]
    entries: dict[str, float]
    epoch: int


def stored_by_date(
    series: StoredBarSeries,
    bars: list[MarketDataBar],
    reduce_frame: "Callable[[pd.DataFrame, dict[date, tuple[float, ...]]], None]",
    deps: ColdStoreSyncDeps,
) -> dict[date, tuple[float, ...]]:
    """Stored per-day values on the days ``bars`` cover: scratch shards, then the cold store.

    The cold store is read too because it is what the write-back compares against, and a
    resync job starts on an empty scratch. Only the months the fetch touches are read.
    """
    import io

    import pandas as pd

    instrument_id, frequency, bar_root = series.instrument_id, series.frequency, series.bar_root
    sid = SeriesId(instrument_id, frequency).slug
    months = {_as_utc(bar.timestamp).strftime("%Y%m") for bar in bars}
    wanted = {(int(m[:4]), int(m[4:])) for m in months}
    epoch = deps.series_epoch(instrument_id, frequency)
    stored: dict[date, tuple[float, ...]] = {}
    file_io = deps.file_io()
    for path in _equity_shard_paths_for_months(
        bar_root, (sid, frequency), epoch, months=wanted, file_io=file_io
    ):
        reduce_frame(pd.read_feather(str(path)), stored)
    backend = deps.get_backend()
    if backend is None:
        return stored
    prefix = resolve_cold_store_prefix(sid)
    listed = consolidated_scope_entries(backend, prefix, sid, frequency)
    for month_key in sorted(months):
        unprefixed = f"{prefix}{_consolidated_shard_filename(sid, frequency, month_key)}"
        candidates = (
            [
                f"{prefix}{_consolidated_shard_filename(sid, frequency, month_key, epoch=epoch)}",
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
                reduce_frame(pd.read_feather(io.BytesIO(data)), stored)
                break
    return stored


def stored_oldest_ts_local_or_cold(
    instrument_id: str, frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> datetime | None:
    """Oldest bar the cold store or scratch holds; ``None`` when nothing is stored."""
    import pandas as pd

    backend = deps.get_backend()
    oldest: datetime | None = None
    if backend is not None and deps.current_shard_entries(instrument_id, frequency, backend):
        oldest = deps.cold_store_oldest_ts(instrument_id, frequency, backend)
    epoch = deps.series_epoch(instrument_id, frequency)
    sid = SeriesId(instrument_id, frequency).slug
    for path in _equity_shard_paths(bar_root, sid, frequency, epoch, file_io=deps.file_io()):
        stamps = pd.to_datetime(pd.read_feather(str(path), columns=["timestamp"])["timestamp"])
        if len(stamps):
            first = _as_utc(stamps.min().to_pydatetime())
            oldest = first if oldest is None else min(oldest, first)
    return oldest


def stored_oldest_ts_for_epoch(
    instrument_id: str,
    frequency: str,
    epoch: int,
    deps: ColdStoreSyncDeps,
) -> datetime | None:
    backend = deps.get_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend is configured; nothing to read")
    sid = SeriesId(instrument_id, frequency).slug
    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=deps.file_io())
    firsts = [
        first
        for key in deps.current_shard_entries(instrument_id, frequency, backend, epoch)
        for first, _last in _shard_index(backend, key, sid, frequency, read_io=read_io)[1].values()
    ]
    return min(firsts) if firsts else None


def stored_bars_by_year(
    instrument_id: str,
    frequency: str,
    epoch: int,
    deps: ColdStoreSyncDeps,
) -> dict[int, tuple[int, datetime, datetime]]:
    """``{year: (bar count, first bar, last bar)}`` of the cold-store shards of ``epoch``."""
    backend = deps.get_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend is configured; nothing to read")
    stamps = [
        pf.read_table(pa.BufferReader(backend.read_bytes(key)), columns=["timestamp"])
        .column("timestamp")
        .combine_chunks()
        .drop_null()
        for key in deps.current_shard_entries(instrument_id, frequency, backend, epoch)
    ]
    if not stamps:
        return {}
    column = pa.chunked_array(stamps).combine_chunks()
    column = column.cast(pa.timestamp(column.type.unit, tz="UTC"))
    grouped = (
        pa.table({"year": pc.call_function("year", [column]), "ts": column})
        .group_by("year")
        .aggregate([("ts", "count"), ("ts", "min"), ("ts", "max")])
    )
    return {
        year: (count, _as_utc(lo), _as_utc(hi))
        for year, count, lo, hi in zip(
            grouped["year"].to_pylist(),
            grouped["ts_count"].to_pylist(),
            grouped["ts_min"].to_pylist(),
            grouped["ts_max"].to_pylist(),
            strict=True,
        )
    }


def stored_min_ohlc_price(
    instrument_id: str,
    frequency: str,
    epoch: int,
    deps: ColdStoreSyncDeps,
) -> float | None:
    """Minimum OHLC price across all cold-store shards of ``epoch``; ``None`` when empty."""
    backend = deps.get_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend is configured; nothing to read")
    price_cols = ["open", "high", "low", "close"]
    min_price: float | None = None
    for key in deps.current_shard_entries(instrument_id, frequency, backend, epoch):
        table = pf.read_table(pa.BufferReader(backend.read_bytes(key)), columns=price_cols)
        for col_name in price_cols:
            col_min = pc.call_function("min", [table.column(col_name)]).as_py()
            if col_min is not None:
                val = float(col_min)
                min_price = val if min_price is None else min(min_price, val)
    return min_price


def stored_newest_ts(
    instrument_id: str, frequency: str, deps: ColdStoreSyncDeps
) -> datetime | None:
    """Newest cold-store bar of the current epoch; ``None`` when nothing is stored."""
    backend = deps.get_backend()
    if backend is None or not deps.current_shard_entries(instrument_id, frequency, backend):
        return None
    return deps.cold_store_newest_ts(instrument_id, frequency, backend)


def stored_months(
    instrument_id: str, frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> set[tuple[int, int]]:
    """Every ``(year, month)`` a current-epoch shard holds a bar of: scratch and cold store."""
    import pandas as pd

    sid = SeriesId(instrument_id, frequency).slug
    months: set[tuple[int, int]] = set()
    epoch = deps.series_epoch(instrument_id, frequency)
    file_io = deps.file_io()
    for path in _equity_shard_paths(bar_root, sid, frequency, epoch, file_io=file_io):
        frame = pd.read_feather(str(path), columns=["timestamp"])
        stamps = pd.to_datetime(frame["timestamp"], utc=True)
        months.update(zip(stamps.dt.year.tolist(), stamps.dt.month.tolist(), strict=True))
    backend = deps.get_backend()
    if backend is not None:
        read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=file_io)
        for key in deps.current_shard_entries(instrument_id, frequency, backend):
            months.update(_shard_index(backend, key, sid, frequency, read_io=read_io)[1])
    return months


def copy_cold_store_shard(
    request: ColdStoreShardCopy, cold_last_modified: float, deps: ColdStoreSyncDeps
) -> None:
    """Copy (seed or merge-refresh) one cold-store shard into the hot cache.

    A seed the market mirror holds is linked to it, after the same checks over its bytes.
    """
    file_port = deps.file_io()
    mirrored = (
        None
        if (request.local_is_valid or not is_mirror_eligible_bar_key(request.key))
        else mirrored_shard(request.key, cold_last_modified)
    )
    data = (
        request.backend.read_bytes(request.key)
        if mirrored is None
        else file_port.read_bytes(mirrored)
    )
    shard_epoch = read_series_epoch(data)
    if shard_epoch != request.epoch:
        raise StaleEpochShardError(
            f"cold-store shard {request.key} is epoch {shard_epoch}, the series is at "
            f"epoch {request.epoch}"
        )
    _ensure_seed_shard_stamps_clean(data, request.key, request.instrument_id, request.frequency)
    if request.local_is_valid:
        existing_bytes = file_port.read_bytes(request.dest)
        incompatibility = _superseded_local_shard_incompatibility(existing_bytes, data, request)
        if incompatibility is not None:
            logger.warning(
                BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT,
                extra={
                    "instrument_id": request.instrument_id,
                    "frequency": request.frequency,
                    "key": request.key,
                    "dest": str(request.dest),
                    "reason": incompatibility,
                },
            )
        else:
            # Refreshing a superseded shard, not seeding an empty slot. A
            # bare overwrite would drop rows that live ONLY here: a fetch writes
            # the local shard before the claimed cold-store write-back, so the hot
            # cache can hold history the cold store has not received yet. Merge through the same
            # byte-format contract the writers use, with the cold-store rows
            # passed as the NEW rows so they win every overlapping timestamp.
            # `month_key` here is the shard's own filename remainder (same
            # parsing `_shard_covered_end` does). Out-of-window rows on
            # EITHER side are filtered with a warning, never merged and
            # never a reason to skip the whole refresh.
            month_key = strip_epoch_token(
                request.dest.name[len(request.shard_prefix) : -len(".feather")]
            )
            data = deps.merge_shard_bytes(
                existing_bytes,
                data,
                BarShardTarget(
                    request.instrument_id,
                    request.frequency,
                    month_key,
                    shard_key=str(request.dest),
                    epoch=request.epoch,
                ),
            )
    tmp = request.dest.with_suffix(request.dest.suffix + f".tmp.{os.getpid()}")
    file_port.make_parent_dir(request.dest)
    if mirrored is None:
        file_port.write_bytes(tmp, data)
    else:
        os.symlink(mirrored, tmp)
    os.replace(tmp, request.dest)


def list_bar_scope(
    backend: StorageBackend, sid: str, frequency: str, needs_compact: bool, epoch: int | None = None
) -> tuple[dict[str, float], dict[str, float]]:
    prefix = resolve_cold_store_prefix(sid)
    use_compact = needs_compact and prefix == _BAR_CONSOLIDATED_PREFIX
    return (
        consolidated_scope_entries(backend, prefix, sid, frequency),
        _compact_scope_entries(backend, sid, frequency, epoch=epoch) if use_compact else {},
    )


def prefetch_one_instrument_bar_keys(
    backend: StorageBackend,
    dest_dir: Path,
    instrument_id: str,
    frequency: str,
    deps: ColdStoreSyncDeps,
) -> list[str]:
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    shard_prefix = series.shard_prefix
    file_port = deps.file_io()
    custom_prefix = uses_custom_cold_store_prefix(sid)
    needs_compact = (
        not custom_prefix
        and compactable(series)
        and not file_port.glob(dest_dir, f"{shard_prefix}*.feather")
    )
    epoch = deps.series_epoch(instrument_id, frequency)
    listed = deps.scoped_cold_store_entries(backend, series, needs_compact, epoch)
    if listed is None:
        return []
    _shards, compacts = listed
    try:
        entries = deps.current_shard_entries(instrument_id, frequency, backend)
    except FileNotFoundError:
        _invalidate_cold_store_list_cache(series, include_compacts=True)
        return []
    if not entries:
        return []
    out: list[str] = []
    if compacts:
        newest_compact_key, newest_compact_mtime = max(compacts.items(), key=lambda item: item[1])
        if (
            not is_mirror_eligible_bar_key(newest_compact_key)
            or mirrored_shard(newest_compact_key, newest_compact_mtime) is None
        ):
            out.append(newest_compact_key)
        ordered = sorted(
            entries.items(),
            key=lambda item: _shard_covered_end(Path(item[0]).name, sid, frequency),
        )
        candidate_entries = [*ordered[:1], *ordered[-COMPACT_MONTHS_LEFT_AS_SHARDS:]]
    else:
        candidate_entries = list(entries.items())
    for key, cold_mtime in candidate_entries:
        dest = dest_dir / Path(key).name
        if dest.exists() and dest.stat().st_mtime >= cold_mtime:
            continue
        if is_mirror_eligible_bar_key(key) and mirrored_shard(key, cold_mtime) is not None:
            continue
        out.append(key)
    return out


def prefetch_cold_store_bar_keys(
    instruments: Sequence[str], frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> None:
    """Batch-mint read-only SAS URLs for cold-store bar shards across ``instruments`` before
    downloading them, cutting per-shard ``/blobs/url`` traffic by up to 200x."""
    if not instruments:
        return
    backend = deps.get_backend()
    if backend is None:
        return
    dest_dir = bar_root / "consolidated"
    keys_to_prefetch: list[str] = []
    for instrument_id in dict.fromkeys(instruments):
        keys_to_prefetch.extend(
            prefetch_one_instrument_bar_keys(backend, dest_dir, instrument_id, frequency, deps)
        )
    if len(keys_to_prefetch) > 1:
        backend.prefetch_read_keys(keys_to_prefetch)


def stage_cold_store_shard(
    shard_copy: ColdStoreShardCopy, cold_last_modified: float, deps: ColdStoreSyncDeps
) -> bool:
    """Leave one cold-store shard current in the hot cache; ``False`` when it did not land."""
    backend, key, dest = shard_copy.backend, shard_copy.key, shard_copy.dest
    instrument_id, frequency = shard_copy.instrument_id, shard_copy.frequency
    dest_already_present = dest.exists()
    table = _read_valid_local_shard_table(dest) if dest_already_present else None
    local_is_valid = table is not None
    if (
        table is not None
        and not deps.live_fetch_disabled()
        and _basis_resync_applies(instrument_id, frequency)
        and read_schema_series_epoch(table.schema) != shard_copy.epoch
    ):
        local_is_valid = False
    # ponytail: mtime comparison across S3-server and EFS-container clocks.
    # A correction lands minutes-to-hours after the copy, not milliseconds,
    # so skew isn't a factor. Upgrade to ETag/checksum if sub-second
    # correctness ever matters.
    if local_is_valid and dest.stat().st_mtime >= cold_last_modified:
        # Already populated on the shared EFS hot cache by a prior container,
        # and no newer cold-store twin has landed since — count it as present
        # so the IC runner reads it directly from EFS. Validity alone is not
        # enough: a well-formed shard copied before the cold store was
        # corrected stays stale forever, because nothing else on this path
        # ever re-reads it.
        return True
    if _shard_copy_recently_failed(backend, key, cold_last_modified):
        # This exact key already failed the merge below within the TTL
        # window — the failure is deterministic (a poisoned shard byte
        # range, not a transient network hiccup), so retrying it on
        # every get_bars() call (once per fold, per instrument) never
        # makes progress and only re-does the same S3 read + merge.
        # The listing-cache TTL (`_COLD_STORE_LIST_TTL_SECS`) bounds how
        # long a since-corrected cold-store twin stays skipped. Logged at
        # debug (not warning) since this fires up to once per fold per
        # instrument for the TTL's duration -- the one-time failure above
        # already carries a warning; this is for tracing an open
        # problem, not for alerting.
        logger.debug(
            "bar_backfill_cold_store_copy_skip_memoized instrument_id=%s frequency=%s key=%s",
            safe_log_text(instrument_id),
            safe_log_text(frequency),
            safe_log_text(key),
            extra={"instrument_id": instrument_id, "frequency": frequency, "key": key},
        )
        return False
    shard_copy = replace(shard_copy, local_is_valid=local_is_valid)
    _log_local_shard_replaced(shard_copy, dest_already_present, cold_last_modified)
    return deps.attempt_shard_copy(shard_copy, cold_last_modified)


def copy_listed_shards_once(
    backend: StorageBackend,
    dest_dir: Path,
    series: SeriesId,
    scope: ListedScopeShards,
    deps: ColdStoreSyncDeps,
) -> int:
    file_port = deps.file_io()
    shards, compacts, entries, epoch = scope.shards, scope.compacts, scope.entries, scope.epoch
    keys = list(shards)
    shard_prefix = series.shard_prefix
    if compacts:
        for key, modified in sorted(compacts.items(), key=lambda item: item[1])[-1:]:
            deps.attempt_shard_copy(
                ColdStoreShardCopy(
                    backend=backend,
                    key=key,
                    dest=dest_dir / Path(key).name,
                    keys=keys,
                    shard_prefix=shard_prefix,
                    instrument_id=series.instrument_id,
                    frequency=series.frequency,
                    local_is_valid=False,
                    epoch=epoch,
                ),
                modified,
            )
    compacted, stale = _staged_compacts(dest_dir, series, entries, file_io=file_port)
    pending = [
        (
            ColdStoreShardCopy(
                backend=backend,
                key=key,
                dest=dest_dir / Path(key).name,
                keys=keys,
                shard_prefix=shard_prefix,
                instrument_id=series.instrument_id,
                frequency=series.frequency,
                local_is_valid=False,
                epoch=epoch,
            ),
            modified,
        )
        for key, modified in entries.items()
        if key not in compacted
    ]
    keys_to_prefetch = [
        shard.key
        for shard, cold_mtime in pending
        if not (shard.dest.exists() and shard.dest.stat().st_mtime >= cold_mtime)
        and (
            not is_mirror_eligible_bar_key(shard.key)
            or mirrored_shard(shard.key, cold_mtime) is None
        )
    ]
    if len(keys_to_prefetch) > 1:
        backend.prefetch_read_keys(keys_to_prefetch)
    with ThreadPoolExecutor(max_workers=_PREWARM_PARALLEL_SHARDS) as pool:
        futures = [
            pool.submit(
                contextvars.copy_context().run,
                partial(stage_cold_store_shard, shard_copy, modified, deps),
            )
            for shard_copy, modified in pending
        ]
        copied = len(compacted) + sum(future.result() for future in futures)
    if copied == len(entries):
        for path in stale:
            file_port.remove_file(path)
    return copied


def unlink_stale_epoch_shards(
    instrument_id: str, frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> None:
    """Remove ``bar_root``'s shards of another epoch, in both cache tiers.

    The network-isolated child reads what is staged and has no ledger to tell two bases apart.
    """
    pattern = f"{SeriesId(instrument_id, frequency).shard_prefix}*.feather"
    file_port = deps.file_io()
    glob = file_port.glob
    epoch = deps.series_epoch(instrument_id, frequency)
    for path in [*glob(bar_root, pattern), *glob(bar_root / "consolidated", pattern)]:
        shard_epoch = _read_valid_local_shard_epoch(path)
        if shard_epoch is not None and shard_epoch != epoch:
            logger.warning(
                "bar_snapshot_stale_epoch_shard_removed",
                extra={"instrument_id": instrument_id, "frequency": frequency, "path": str(path)},
            )
            file_port.remove_file(path)


def copy_cold_store_shards_to_hot_cache(
    instrument_id: str, frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> int:
    """Copy consolidated bar shards from the cloud cold store into the hot cache."""
    backend = deps.get_backend()
    if backend is None:
        return 0

    file_port = deps.file_io()
    series = SeriesId(instrument_id, frequency)
    shard_prefix = series.shard_prefix
    dest_dir = bar_root / "consolidated"
    if not deps.live_fetch_disabled():
        unlink_stale_epoch_shards(instrument_id, frequency, bar_root, deps)
    needs_compact = (
        not uses_custom_cold_store_prefix(series.slug)
        and compactable(series)
        and not file_port.glob(dest_dir, f"{shard_prefix}*.feather")
    )
    epoch = deps.series_epoch(instrument_id, frequency)

    for attempt_index in range(2):
        listed = deps.scoped_cold_store_entries(backend, series, needs_compact, epoch)
        if listed is None:
            return 0
        shards, compacts = listed
        try:
            entries = deps.current_shard_entries(instrument_id, frequency, backend)
        except FileNotFoundError:
            if attempt_index == 0:
                _invalidate_cold_store_list_cache(series, include_compacts=True)
                epoch = deps.series_epoch(instrument_id, frequency)
                continue
            raise
        if not entries:
            has_scope_shards = any(
                Path(k).name.startswith(shard_prefix) and k.endswith(".feather") for k in shards
            )
            if attempt_index == 0 and has_scope_shards:
                _invalidate_cold_store_list_cache(series, include_compacts=True)
                epoch = deps.series_epoch(instrument_id, frequency)
                continue
            return 0
        if attempt_index == 0 and any(
            parse_shard_epoch_token(Path(k).name, shard_prefix) not in (None, epoch) for k in shards
        ):
            active_periods = {
                strip_epoch_token(Path(k).name[len(shard_prefix) : -len(".feather")])
                for k in entries
                if Path(k).name.startswith(shard_prefix) and k.endswith(".feather")
            }
            all_periods = {
                strip_epoch_token(Path(k).name[len(shard_prefix) : -len(".feather")])
                for k in shards
                if Path(k).name.startswith(shard_prefix) and k.endswith(".feather")
            }
            if active_periods < all_periods:
                _invalidate_cold_store_list_cache(series, include_compacts=True)
                epoch = deps.series_epoch(instrument_id, frequency)
                continue
        copied = copy_listed_shards_once(
            backend,
            dest_dir,
            series,
            ListedScopeShards(shards=shards, compacts=compacts, entries=entries, epoch=epoch),
            deps,
        )
        if copied == len(entries):
            return copied
        if attempt_index == 0 and (
            copied < len(entries) or deps.stored_shard_epoch(instrument_id, frequency) is not None
        ):
            _invalidate_cold_store_list_cache(series, include_compacts=True)
            epoch = deps.series_epoch(instrument_id, frequency)
            continue
        return copied
    return 0


def _compact_target_is_current(
    backend: StorageBackend,
    target_key: str,
    listed_compacts: dict[str, float],
    stale_keys: tuple[str, ...],
    monthly_refs: list[MonthlyShardRef],
) -> bool:
    if target_key not in listed_compacts or target_key in stale_keys:
        return False
    recorded = {
        f"{_BAR_CONSOLIDATED_PREFIX}{source.name}": source.modified
        for source in compact_sources(backend.read_bytes(target_key))
    }
    wanted = {ref.key: ref.modified for ref in settled_monthly_run(monthly_refs)}
    return recorded == wanted


def _build_epoch_compact_candidate(
    backend: StorageBackend,
    series: SeriesId,
    monthly_refs: list[MonthlyShardRef],
    epoch: int,
) -> tuple[str, bytes] | None:
    run = settled_monthly_run(monthly_refs)
    if len(run) < 2:
        return None
    candidate = compact_bytes(
        [
            SourceShard(Path(shard.key).name, shard.modified, backend.read_bytes(shard.key))
            for shard in run
        ]
    )
    if candidate is None or read_series_epoch(candidate) != epoch:
        return None
    compact_epoch = epoch if _compact_uses_explicit_epoch(run, series.shard_prefix, epoch) else 0
    return (
        compact_shard_key(series.shard_prefix, run[0].month, run[-1].month, epoch=compact_epoch),
        candidate,
    )


def _remove_compact_keys(backend: StorageBackend, series: SeriesId, keys: tuple[str, ...]) -> None:
    for old_key in keys:
        backend.delete(old_key)
    if keys:
        _invalidate_cold_store_list_cache(series, include_compacts=True)


def reconcile_series_compact_shards(
    series: SeriesId,
    *,
    apply: bool,
    epoch: int | None,
    prune_stale: bool,
    deps: ColdStoreSyncDeps,
) -> CompactReconcileReport:
    """Detect and (with ``apply=True``) rebuild or drop stale-epoch compact files of a series."""
    instrument_id, frequency = series.instrument_id, series.frequency
    if not compactable(series) or uses_custom_cold_store_prefix(series.slug):
        return CompactReconcileReport(
            instrument_id, frequency, 0, CompactReconcileStatus.NOT_COMPACTABLE
        )
    backend = deps.get_backend()
    if backend is None:
        return CompactReconcileReport(
            instrument_id, frequency, 0, CompactReconcileStatus.NO_COLD_STORE
        )
    resolved_epoch = deps.series_epoch(instrument_id, frequency) if epoch is None else epoch
    listed_compacts = consolidated_scope_entries(
        backend, BAR_COMPACT_PREFIX, series.slug, frequency
    )
    compact_keys = sorted(
        key
        for key in listed_compacts
        if Path(key).name.startswith(series.shard_prefix) and key.endswith("_R.feather")
    )
    stale_keys = tuple(
        key for key in compact_keys if read_series_epoch(backend.read_bytes(key)) != resolved_epoch
    )
    if not stale_keys and prune_stale:
        return CompactReconcileReport(
            instrument_id, frequency, resolved_epoch, CompactReconcileStatus.CURRENT
        )
    current_entries = deps.current_shard_entries(
        instrument_id, frequency, backend, epoch=resolved_epoch
    )
    monthly_refs = [
        MonthlyShardRef(month=month, key=key, modified=modified)
        for key, modified in current_entries.items()
        if (month := parse_monthly_shard_month(Path(key).name, series.shard_prefix)) is not None
    ]
    if not monthly_refs:
        return CompactReconcileReport(
            instrument_id,
            frequency,
            resolved_epoch,
            CompactReconcileStatus.MISSING_CURRENT_SHARDS,
            stale_keys=stale_keys,
            current_monthly_shards=0,
        )
    rebuilt = _build_epoch_compact_candidate(backend, series, monthly_refs, resolved_epoch)
    if rebuilt is None:
        if not apply:
            return CompactReconcileReport(
                instrument_id,
                frequency,
                resolved_epoch,
                CompactReconcileStatus.WOULD_REMOVE,
                stale_keys=stale_keys,
                current_monthly_shards=len(monthly_refs),
            )
        removed = stale_keys if prune_stale else ()
        _remove_compact_keys(backend, series, removed)
        return CompactReconcileReport(
            instrument_id,
            frequency,
            resolved_epoch,
            CompactReconcileStatus.REMOVED if removed else CompactReconcileStatus.NOT_COMPACTABLE,
            stale_keys=stale_keys,
            current_monthly_shards=len(monthly_refs),
            removed_keys=removed,
        )
    target_key, rebuilt_bytes = rebuilt
    target_is_current = _compact_target_is_current(
        backend, target_key, listed_compacts, stale_keys, monthly_refs
    )
    if target_is_current and not stale_keys:
        return CompactReconcileReport(
            instrument_id,
            frequency,
            resolved_epoch,
            CompactReconcileStatus.CURRENT,
            current_monthly_shards=len(monthly_refs),
            rebuilt_key=target_key,
        )
    if not apply:
        return CompactReconcileReport(
            instrument_id,
            frequency,
            resolved_epoch,
            CompactReconcileStatus.WOULD_REBUILD,
            stale_keys=stale_keys,
            current_monthly_shards=len(monthly_refs),
            rebuilt_key=target_key,
        )
    if not target_is_current:
        backend.write_bytes(target_key, rebuilt_bytes)
        _invalidate_cold_store_list_cache(series, include_compacts=True)
    removed = tuple(key for key in stale_keys if key != target_key) if prune_stale else ()
    _remove_compact_keys(backend, series, removed)
    final_status = (
        CompactReconcileStatus.CURRENT
        if target_is_current and not removed
        else CompactReconcileStatus.REBUILT
    )
    return CompactReconcileReport(
        instrument_id,
        frequency,
        resolved_epoch,
        final_status,
        stale_keys=stale_keys,
        current_monthly_shards=len(monthly_refs),
        rebuilt_key=target_key,
        removed_keys=removed,
    )


def cold_store_newest_ts(
    instrument_id: str,
    frequency: str,
    backend: StorageBackend | None,
    deps: ColdStoreSyncDeps,
) -> datetime:
    """Authoritative newest available bar timestamp from the cold store."""
    backend = backend if backend is not None else deps.get_backend()
    if backend is None:
        raise RuntimeError(
            f"prewarm_bar_cache: cold-store copy reported shards for "
            f"{safe_log_text(instrument_id)} "
            f"at {safe_log_text(frequency)} but no cold-store backend is configured — cannot "
            f"record "
            "the authoritative coverage envelope."
        )
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    file_io = deps.file_io()
    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=file_io)
    entries, epoch = active_epoch_listed_shards(
        _listed_consolidated_shards(backend, sid, frequency), instrument_id, frequency, deps
    )
    if epoch is None:
        if not entries:
            raise RuntimeError(
                f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
                f"{safe_log_text(frequency)} — cannot record the authoritative coverage envelope."
            )
        newest_key = max(
            entries, key=lambda k: _shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency)
        )
        bounds = _shard_overall_bounds(backend, newest_key, sid, frequency, read_io=read_io)
        if bounds is None:
            raise RuntimeError(
                f"prewarm_bar_cache: newest cold-store shard "
                f"{safe_log_text(newest_key.rsplit('/', 1)[-1])} for "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is empty — cannot "
                f"record the coverage envelope."
            )
        return bounds[1]
    known = _compact_known_epochs(backend, series, entries, read_io=read_io)
    ordered = sorted(
        entries,
        key=lambda k: tuple(
            -part for part in _shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency)
        ),
    )
    for key in ordered:
        if key in known and known[key] != epoch:
            continue
        shard_epoch, months = _shard_index(backend, key, sid, frequency, read_io=read_io)
        if shard_epoch != epoch:
            continue
        if not months:
            raise RuntimeError(
                f"prewarm_bar_cache: newest cold-store shard {safe_log_text(Path(key).name)} "
                f"for "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is empty — cannot "
                f"record the coverage envelope."
            )
        return max(hi for _, hi in months.values())
    raise RuntimeError(
        f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
        f"{safe_log_text(frequency)} — cannot record the authoritative coverage envelope."
    )


def cold_store_oldest_ts(
    instrument_id: str,
    frequency: str,
    backend: StorageBackend | None,
    deps: ColdStoreSyncDeps,
) -> datetime:
    """Authoritative oldest available bar timestamp from the cold store."""
    backend = backend if backend is not None else deps.get_backend()
    if backend is None:
        raise RuntimeError(
            f"prewarm_bar_cache: cold-store copy reported shards for "
            f"{safe_log_text(instrument_id)} "
            f"at {safe_log_text(frequency)} but no cold-store backend is configured — cannot check "
            "the oldest-available bar for a depth top-up."
        )
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    file_io = deps.file_io()
    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=file_io)
    entries, epoch = active_epoch_listed_shards(
        _listed_consolidated_shards(backend, sid, frequency), instrument_id, frequency, deps
    )
    if epoch is None:
        if not entries:
            raise RuntimeError(
                f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
                f"{safe_log_text(frequency)} — cannot check the oldest-available bar for a depth "
                f"top-up."
            )
        oldest_key = min(
            entries, key=lambda k: _shard_covered_start(k.rsplit("/", 1)[-1], sid, frequency)
        )
        bounds = _shard_overall_bounds(backend, oldest_key, sid, frequency, read_io=read_io)
        if bounds is None:
            raise RuntimeError(
                f"prewarm_bar_cache: oldest cold-store shard "
                f"{safe_log_text(oldest_key.rsplit('/', 1)[-1])} for "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is empty — cannot "
                f"check the oldest-available bar."
            )
        return bounds[0]
    known = _compact_known_epochs(backend, series, entries, read_io=read_io)
    ordered = sorted(
        entries, key=lambda k: _shard_covered_start(k.rsplit("/", 1)[-1], sid, frequency)
    )
    for key in ordered:
        if key in known and known[key] != epoch:
            continue
        shard_epoch, months = _shard_index(backend, key, sid, frequency, read_io=read_io)
        if shard_epoch != epoch:
            continue
        if not months:
            raise RuntimeError(
                f"prewarm_bar_cache: oldest cold-store shard {safe_log_text(Path(key).name)} "
                f"for "
                f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)} is empty — cannot "
                f"check the oldest-available bar."
            )
        return min(lo for lo, _ in months.values())
    raise RuntimeError(
        f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
        f"{safe_log_text(frequency)} — cannot check the oldest-available bar for a depth "
        f"top-up."
    )


def _collect_unknown_covered_months(
    backend: StorageBackend,
    series: SeriesId,
    entries: dict[str, float],
    *,
    epoch: int,
    read_io: ShardReadIo,
) -> tuple[bool, set[tuple[int, int]]]:
    sid, frequency = series.slug, series.frequency
    known = _compact_known_epochs(backend, series, entries, read_io=read_io, target_epoch=epoch)
    covered: set[tuple[int, int]] = set()
    found_any = False
    unknown: list[str] = []
    for key in entries:
        if key in known:
            if known[key] == epoch:
                found_any = True
                covered.update(_shard_covered_months(key.rsplit("/", 1)[-1], sid, frequency))
        else:
            unknown.append(key)
    # Yearly shards cover 12 months per check: inspect them before monthly shards so monthly
    # shards whose month is already proven covered by a current-epoch yearly/compact shard are
    # skipped without downloading their bytes.
    unknown.sort(key=lambda k: 0 if k.endswith("_Y.feather") else 1)
    boundary_keys: set[str] = set()
    if unknown:
        boundary_keys.add(
            min(entries, key=lambda k: _shard_covered_start(k.rsplit("/", 1)[-1], sid, frequency))
        )
        boundary_keys.add(
            max(entries, key=lambda k: _shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency))
        )
    for key in unknown:
        shard_months = _shard_covered_months(key.rsplit("/", 1)[-1], sid, frequency)
        if found_any and shard_months and all(month in covered for month in shard_months):
            continue
        shard_epoch = (
            _shard_index(backend, key, sid, frequency, read_io=read_io)[0]
            if key in boundary_keys
            else _shard_epoch(backend, key, sid, frequency, file_io=read_io.file_io)
        )
        if shard_epoch == epoch:
            found_any = True
            covered.update(shard_months)
    return found_any, covered


def cold_store_covered_months(
    instrument_id: str,
    frequency: str,
    backend: StorageBackend | None,
    deps: ColdStoreSyncDeps,
) -> tuple[tuple[int, int], ...]:
    """Every ``(year, month)`` with a matching cold-store shard for this instrument/frequency."""
    backend = backend if backend is not None else deps.get_backend()
    if backend is None:
        raise RuntimeError(
            f"prewarm_bar_cache: cold-store copy reported shards for "
            f"{safe_log_text(instrument_id)} "
            f"at {safe_log_text(frequency)} but no cold-store backend is configured — cannot check "
            "for an internal coverage gap."
        )
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    entries, epoch = active_epoch_listed_shards(
        _listed_consolidated_shards(backend, sid, frequency), instrument_id, frequency, deps
    )
    if epoch is None:
        if not entries:
            raise RuntimeError(
                f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
                f"{safe_log_text(frequency)} — cannot check for an internal coverage gap."
            )
        covered: set[tuple[int, int]] = set()
        for key in entries:
            covered.update(_shard_covered_months(key.rsplit("/", 1)[-1], sid, frequency))
        return tuple(sorted(covered))
    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=deps.file_io())
    found_any, covered = _collect_unknown_covered_months(
        backend, series, entries, epoch=epoch, read_io=read_io
    )
    if not found_any:
        raise RuntimeError(
            f"prewarm_bar_cache: no cold-store shard for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} — cannot check for an internal coverage gap."
        )
    return tuple(sorted(covered))


def summary_tail_metadata(
    listed: Mapping[str, float],
    instrument_id: str,
    frequency: str,
    covered_months: tuple[tuple[int, int], ...],
) -> tuple[str | None, str | None, tuple[tuple[int, int], ...] | None]:
    """Fingerprint all listed shards strictly preceding the newest shard for incremental tail
    refresh, or ``(None, None, None)`` when no clean strictly-older prefix exists."""
    if len(listed) < 2 or not covered_months:
        return None, None, None
    sid = SeriesId(instrument_id, frequency).slug
    newest_key = max(listed, key=lambda k: _shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency))
    tail_months = set(_shard_covered_months(newest_key.rsplit("/", 1)[-1], sid, frequency))
    if not tail_months:
        return None, None, None
    rest = {k: v for k, v in listed.items() if k != newest_key}
    rest_months: set[tuple[int, int]] = set()
    for key in rest:
        rest_months.update(_shard_covered_months(key.rsplit("/", 1)[-1], sid, frequency))
    if not rest_months or max(rest_months) >= min(tail_months):
        return None, None, None
    settled_covered = tuple(m for m in covered_months if m in rest_months)
    if not settled_covered:
        return None, None, None
    return newest_key, shard_listing_digest(rest), settled_covered


def _incremental_tail_base_months(
    series: SeriesId,
    listed: Mapping[str, float],
    cached: ConsolidatedCoverageSummary,
) -> tuple[str, tuple[tuple[int, int], ...], str, tuple[tuple[int, int], ...]] | None:
    """Validate that only the newest shard changed/appended and return tail refresh inputs."""
    sid, frequency = series.slug, series.frequency
    tail_key = max(listed, key=lambda k: _shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency))
    tail_declared = _shard_covered_months(tail_key.rsplit("/", 1)[-1], sid, frequency)
    if not tail_declared:
        return None
    rest = {k: v for k, v in listed.items() if k != tail_key}
    rest_digest = shard_listing_digest(rest)
    if (
        cached.newest_key == tail_key
        and cached.settled_digest == rest_digest
        and cached.settled_months
    ):
        return tail_key, tail_declared, rest_digest, cached.settled_months
    if cached.listing_digest == rest_digest and min(tail_declared) > max(cached.covered_months):
        rest_ends = [_shard_covered_end(k.rsplit("/", 1)[-1], sid, frequency) for k in rest]
        if rest_ends and max(rest_ends) < min(tail_declared):
            return tail_key, tail_declared, rest_digest, cached.covered_months
    return None


def _resolve_incremental_bar_start(
    cached: ConsolidatedCoverageSummary,
    new_covered: tuple[tuple[int, int], ...],
    shard_months: Mapping[tuple[int, int], tuple[datetime, datetime]],
    tail_declared: tuple[tuple[int, int], ...],
) -> date | None:
    old_runs = _covered_month_runs(cached.covered_months)
    new_runs = _covered_month_runs(new_covered)
    if not new_runs:
        return None
    if len(new_runs) == 1:
        return cached.first_bar
    latest_start = new_runs[-1][0]
    if latest_start in tail_declared:
        return shard_months[latest_start][0].date() if latest_start in shard_months else None
    if old_runs and latest_start == old_runs[-1][0]:
        return cached.bar_start
    return None


def incremental_tail_summary(
    backend: StorageBackend,
    series: SeriesId,
    listed: dict[str, float],
    cached: ConsolidatedCoverageSummary,
    deps: ColdStoreSyncDeps,
) -> ConsolidatedCoverageSummary | None:
    """Refresh ``cached`` by reading ONLY the single updated/appended newest shard when every
    older shard in ``listed`` is provably unchanged. Returns ``None`` to fall back to full
    derivation on any epoch mismatch, non-tail mutation, gap shift, or empty tail shard."""
    if len(listed) < 2 or not cached.covered_months:
        return None
    active, active_epoch = active_epoch_listed_shards(
        listed, series.instrument_id, series.frequency, deps
    )
    if active_epoch != cached.epoch or len(active) != len(listed):
        return None
    tail_plan = _incremental_tail_base_months(series, listed, cached)
    if tail_plan is None:
        return None
    tail_key, tail_declared, rest_digest, base_months = tail_plan

    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=deps.file_io())
    shard_epoch, shard_months = _shard_index(
        backend, tail_key, series.slug, series.frequency, read_io=read_io
    )
    if (active_epoch is not None and shard_epoch != active_epoch) or not shard_months:
        return None

    new_covered = tuple(sorted({*base_months, *tail_declared}))
    new_bar_start = _resolve_incremental_bar_start(cached, new_covered, shard_months, tail_declared)
    new_last_bar = max(hi for _, hi in shard_months.values()).date()
    if new_bar_start is None or not (cached.first_bar <= new_bar_start <= new_last_bar):
        return None
    return ConsolidatedCoverageSummary(
        epoch=active_epoch,
        listing_digest=shard_listing_digest(listed),
        covered_months=new_covered,
        bar_start=new_bar_start,
        bar_end=new_last_bar,
        first_bar=cached.first_bar,
        last_bar=new_last_bar,
        newest_key=tail_key,
        settled_digest=rest_digest,
        settled_months=base_months,
    )


def shard_boundary_ts(
    series: SeriesId,
    month: tuple[int, int],
    *,
    want: Literal["min", "max"],
    backend: StorageBackend | None,
    deps: ColdStoreSyncDeps,
) -> datetime:
    """Like :func:`cold_store_oldest_ts`/:func:`cold_store_newest_ts` scoped to ``month``."""
    instrument_id, frequency = series.instrument_id, series.frequency
    backend = backend if backend is not None else deps.get_backend()
    if backend is None:
        raise RuntimeError(
            f"_shard_boundary_ts: no cold-store backend configured for "
            f"{safe_log_text(instrument_id)} "
            f"at {safe_log_text(frequency)} — cannot resolve the {safe_log_text(month)} boundary "
            f"timestamp."
        )
    sid = series.slug
    read_io = ShardReadIo(month_bounds_fn=deps.month_bounds, file_io=deps.file_io())
    listed, epoch = active_epoch_listed_shards(
        _listed_consolidated_shards(backend, sid, frequency), instrument_id, frequency, deps
    )
    candidates = [
        k for k in listed if month in _shard_covered_months(k.rsplit("/", 1)[-1], sid, frequency)
    ]
    matching: list[str] = []
    bounds: list[datetime] = []
    for key in candidates:
        shard_epoch, shard_months = _shard_index(backend, key, sid, frequency, read_io=read_io)
        if epoch is not None and shard_epoch != epoch:
            continue
        matching.append(key)
        in_month = shard_months.get(month)
        if in_month is not None:
            bounds.append(in_month[0] if want == "min" else in_month[1])
    if not matching:
        raise RuntimeError(
            f"_shard_boundary_ts: no cold-store shard covers month {safe_log_text(month)} for "
            f"{safe_log_text(instrument_id)} at {safe_log_text(frequency)}."
        )
    if not bounds:
        raise RuntimeError(
            f"_shard_boundary_ts: no bars inside month {safe_log_text(month)} across "
            f"{len(matching)} matching shard(s) for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)}."
        )
    return min(bounds) if want == "min" else max(bounds)


def cold_store_shards_not_in_hot_cache(
    instrument_id: str, frequency: str, bar_root: Path, deps: ColdStoreSyncDeps
) -> list[str]:
    """Cold-store shard keys whose hot-cache twin is absent or older than the cold copy."""
    backend = deps.get_backend()
    if backend is None:
        raise RuntimeError(
            f"prewarm_bar_cache: cold-store shards reported for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} but no cold-store backend is configured."
        )
    hot_dir = bar_root / "consolidated"
    entries = deps.current_shard_entries(instrument_id, frequency, backend)
    compacted, _stale = _staged_compacts(
        hot_dir, SeriesId(instrument_id, frequency), entries, file_io=deps.file_io()
    )
    not_landed = []
    for key, cold_mtime in entries.items():
        dest = hot_dir / Path(key).name
        if key not in compacted and not (dest.exists() and dest.stat().st_mtime >= cold_mtime):
            not_landed.append(key)
    return sorted(not_landed)


def cold_store_version_id(instrument_id: str, frequency: str, deps: ColdStoreSyncDeps) -> str:
    """Identity of the series' stored shards: sha256 over each shard key and its modified time."""
    digest = hashlib.sha256()
    backend = deps.get_backend()
    if backend is not None:
        series = SeriesId(instrument_id, frequency)
        _invalidate_cold_store_list_cache(series)
        shard_prefix = series.shard_prefix
        entries = consolidated_scope_entries(
            backend, resolve_cold_store_prefix(series.slug), series.slug, frequency
        )
        for key, modified in sorted(entries.items()):
            if Path(key).name.startswith(shard_prefix) and key.endswith(".feather"):
                digest.update(f"{key}:{modified!r}\n".encode("utf-8"))
    return digest.hexdigest()


def raise_if_window_awaits_rebased_bars(
    instrument_id: str,
    frequency: str,
    window: tuple[datetime, datetime],
    deps: ColdStoreSyncDeps,
) -> None:
    """Refuse a snapshot of a window that a basis break has emptied and no fetch has proven again.

    A stale month is not delivered, so a job whose window still holds one, with the current
    epoch's ledger not covering the window, would read it short (the break was found after this
    job's ensure, or its write-back failed).
    """
    backend = deps.get_backend()
    if backend is None:
        return
    series = SeriesId(instrument_id, frequency)
    sid = series.slug
    shard_prefix = series.shard_prefix
    current_epoch = deps.series_epoch(instrument_id, frequency)
    current = deps.current_shard_entries(instrument_id, frequency, backend)
    current_periods = {
        strip_epoch_token(Path(key).name[len(shard_prefix) : -len(".feather")])
        for key in current
        if Path(key).name.startswith(shard_prefix) and key.endswith(".feather")
    }
    first, last = ((ts.year, ts.month) for ts in window)
    stale = [
        key
        for key in consolidated_scope_entries(
            backend, resolve_cold_store_prefix(sid), sid, frequency
        )
        if key not in current
        and strip_epoch_token(Path(key).name[len(shard_prefix) : -len(".feather")])
        not in current_periods
        and parse_shard_epoch_token(Path(key).name, shard_prefix) in (None, current_epoch)
        and any(
            first <= month <= last
            for month in _shard_covered_months(Path(key).name, sid, frequency)
        )
    ]
    if stale and window_coverage(instrument_id, frequency, window, deps.now_utc()).holes:
        raise RuntimeError(
            f"snapshot_bars: {safe_log_text(instrument_id)} at {safe_log_text(frequency)} changed "
            f"adjustment basis and the window is not yet refetched (e.g. "
            f"{safe_log_text(min(stale))}); nothing on the old basis is delivered"
        )


_SEED_SHARD_STEM_RE = re.compile(
    r"^(?P<slug>.+?)_(?P<tf>(?!e\d+_)[A-Za-z0-9]+)"
    r"(?:_e(?P<epoch>\d+))?_(?:\d{6}_M|\d{4}_Y)$"
)

_KNOWN_MULTI_WORD_VENUE_PREFIXES: tuple[str, ...] = (
    "twelve_data_equity",
    "polymarket_sports",
    "polymarket_tennis",
    "databento_equity",
    "hyperliquid_perp",
    "yfinance_equity",
    "polygon_equity",
    "massive_equity",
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
    "us_equity",
    "okx_perp",
    "okx_spot",
    "okx_swap",
)

_EXISTING_SUMMARY_FREQ_RE = re.compile(
    r"^bar/shard_index/v1/_summary_(?P<freq>[A-Za-z0-9]+)\.json$"
)


def _known_venue_prefixes_longest_first() -> tuple[str, ...]:
    prefixes = set(_KNOWN_MULTI_WORD_VENUE_PREFIXES)
    try:
        registry = require_venue_descriptors()
        prefixes.update(registry.instrument_prefixes())
        prefixes.update(registry.bar_fetch_prefixes())
    except RuntimeError:
        logger.debug("venue_descriptor_registry_unavailable_during_seed_parse")
    try:
        prefixes.update(us_equity_instrument_prefixes())
    except RuntimeError:
        logger.debug("us_equity_prefixes_unavailable_during_seed_parse")
    return tuple(sorted(prefixes, key=len, reverse=True))


def _instrument_id_from_seed_slug(slug: str, venue_prefixes: Sequence[str]) -> str | None:
    for prefix in venue_prefixes:
        marker = f"{prefix}_"
        if slug.startswith(marker) and len(slug) > len(marker):
            return f"{prefix}:{slug[len(marker) :]}"
    if "_" in slug:
        venue, rest = slug.split("_", 1)
        if venue and rest:
            return f"{venue}:{rest}"
    return None


def _summary_key_uses_custom_prefix(series_key: str, frequency: str) -> bool:
    suffix = f"_{frequency}"
    if not series_key.endswith(suffix):
        return False
    slug = series_key[: -len(suffix)]
    return uses_custom_cold_store_prefix(slug)


# Keep summary seed/refresh worker concurrency strictly inside the process Postgres semaphore so
# warm dry-runs and job heartbeats never trigger PostgresConnectionBudgetExhaustedError.
DEFAULT_SUMMARY_SEED_MAX_WORKERS = max(1, POSTGRES_MAX_CONNECTIONS_PER_PROCESS - 2)


def _bound_year_fully_covered(covered_set: frozenset[tuple[int, int]], year: int) -> bool:
    return all((year, month) in covered_set for month in range(1, 13))


def summary_is_consistent(cached: ConsolidatedCoverageSummary) -> bool:
    """True iff ``cached``'s stored span stays bounded by its verified ``covered_months``.

    Yearly shards (``_YYYY_Y.feather``) expand to all 12 months of ``YYYY`` in ``covered_months``
    even when a series begins mid-year (IPO) or ends mid-year (partial current year or delisting),
    so a boundary date inside a fully covered boundary year matches that boundary shard.
    """
    if not cached.covered_months:
        return False
    if not (cached.first_bar <= cached.bar_start <= cached.bar_end <= cached.last_bar):
        return False
    first_ym = (cached.first_bar.year, cached.first_bar.month)
    last_ym = (cached.last_bar.year, cached.last_bar.month)
    bar_start_ym = (cached.bar_start.year, cached.bar_start.month)
    bar_end_ym = (cached.bar_end.year, cached.bar_end.month)
    if bar_end_ym != last_ym:
        return False
    first_cov = cached.covered_months[0]
    last_cov = cached.covered_months[-1]
    runs = _covered_month_runs(cached.covered_months)
    if not runs:
        return False
    if len(runs) == 1 and cached.bar_start != cached.first_bar:
        return False
    latest_run_start, latest_run_end = runs[-1]
    if first_ym == first_cov and last_ym == last_cov and bar_start_ym == latest_run_start:
        return True
    covered_set = frozenset(cached.covered_months)
    if first_ym not in covered_set or last_ym not in covered_set or bar_start_ym not in covered_set:
        return False
    first_ok = first_ym == first_cov or (
        first_cov[1] == 1
        and first_ym[0] == first_cov[0]
        and _bound_year_fully_covered(covered_set, first_cov[0])
    )
    if not first_ok:
        return False
    last_ok = last_ym == last_cov or (
        last_cov[1] == 12
        and last_ym[0] == last_cov[0]
        and _bound_year_fully_covered(covered_set, last_cov[0])
    )
    if not last_ok:
        return False
    if not (latest_run_start <= bar_start_ym <= last_ym <= latest_run_end):
        return False
    return bar_start_ym == latest_run_start or (
        latest_run_start[1] == 1
        and bar_start_ym[0] == latest_run_start[0]
        and _bound_year_fully_covered(covered_set, latest_run_start[0])
    )


@dataclass(frozen=True)
class SummaryDeriveOptions:
    """Optional reuse and persistence controls for summary derivation."""

    existing: ConsolidatedCoverageSummary | None = None
    prelisted: Mapping[str, float] | None = None
    persist_shard_index: bool = True


def derive_consolidated_summary_for_series(
    backend: StorageBackend,
    series: SeriesId,
    deps: ColdStoreSyncDeps,
    *,
    options: SummaryDeriveOptions | None = None,
) -> ConsolidatedCoverageSummary | None:
    """Derive ``series``'s consolidated summary (using incremental 1-shard tail refresh when safe).

    Returns ``None`` when ``series`` has no active-epoch shards left in storage.
    """
    cfg = SummaryDeriveOptions() if options is None else options
    existing = cfg.existing
    listed = (
        _listed_consolidated_shards(backend, series.slug, series.frequency)
        if cfg.prelisted is None
        else dict(cfg.prelisted)
    )
    if not listed:
        return None
    epoch = deps.stored_shard_epoch(series.instrument_id, series.frequency)
    digest = shard_listing_digest(listed)
    if (
        existing is not None
        and existing.epoch == epoch
        and existing.listing_digest == digest
        and summary_is_consistent(existing)
    ):
        if (
            existing.newest_key is None
            or existing.settled_digest is None
            or existing.settled_months is None
        ):
            newest_key, settled_digest, settled_months = summary_tail_metadata(
                listed, series.instrument_id, series.frequency, existing.covered_months
            )
            if newest_key is not None:
                return replace(
                    existing,
                    newest_key=newest_key,
                    settled_digest=settled_digest,
                    settled_months=settled_months,
                )
        return existing
    if existing is not None and existing.epoch == epoch and summary_is_consistent(existing):
        refreshed = incremental_tail_summary(backend, series, listed, existing, deps)
        if refreshed is not None and summary_is_consistent(refreshed):
            return refreshed
    index_ctx = (
        stored_shard_index(backend, series.instrument_id, series.frequency)
        if cfg.persist_shard_index
        else nullcontext()
    )
    with index_ctx:
        active, _ = active_epoch_listed_shards(listed, series.instrument_id, series.frequency, deps)
        if not active:
            return None
        try:
            covered_months = cold_store_covered_months(
                series.instrument_id, series.frequency, backend, deps
            )
        except RuntimeError as exc:
            logger.warning(
                "consolidated_summary_covered_months_failed",
                extra={"series": series.coverage_key, "error": str(exc)},
            )
            return None
        runs = _covered_month_runs(covered_months)
        if not runs:
            return None
        first_ts = cold_store_oldest_ts(series.instrument_id, series.frequency, backend, deps)
        last_ts = cold_store_newest_ts(series.instrument_id, series.frequency, backend, deps)
        bar_start_ts = (
            first_ts
            if len(runs) == 1
            else shard_boundary_ts(series, runs[-1][0], want="min", backend=backend, deps=deps)
        )
    newest_key, settled_digest, settled_months = summary_tail_metadata(
        listed, series.instrument_id, series.frequency, covered_months
    )
    return ConsolidatedCoverageSummary(
        epoch=epoch,
        listing_digest=digest,
        covered_months=covered_months,
        bar_start=bar_start_ts.date(),
        bar_end=last_ts.date(),
        first_bar=first_ts.date(),
        last_bar=last_ts.date(),
        newest_key=newest_key,
        settled_digest=settled_digest,
        settled_months=settled_months,
    )


_SUMMARY_DERIVE_ERRORS: tuple[type[Exception], ...] = (
    *STORE_IO_ERRORS_BASE,
    RuntimeError,
    ValueError,
)


def _dual_write_refreshed_summaries(
    results: Sequence[tuple[SeriesId, ConsolidatedCoverageSummary | None, bool]],
    deps: ColdStoreSyncDeps,
) -> None:
    if not data_coverage_pg_write_enabled():
        return
    records: list[DataCoverageRecord] = []
    for target, summary, ok in results:
        if not ok:
            continue
        if summary is None:
            epoch = deps.stored_shard_epoch(target.instrument_id, target.frequency)
            rec = empty_bar_record(target, epoch=0 if epoch is None else epoch)
        else:
            rec = record_from_consolidated_summary(target, summary)
        if rec is not None:
            records.append(rec)
    if records:
        dual_write_coverage_records(
            records,
            source="cold_store_sync.refresh_consolidated_summary",
        )


def _refresh_frequency_group(
    backend: StorageBackend,
    freq: str,
    group: Sequence[SeriesId],
    deps: ColdStoreSyncDeps,
    *,
    max_workers: int,
) -> bool:
    manifest = read_consolidated_summary_manifest(backend, freq)
    updates: dict[str, ConsolidatedCoverageSummary] = {}
    removals: list[str] = []
    clear_dirty: dict[str, str] = {}

    def _derive_one(target: SeriesId) -> tuple[SeriesId, ConsolidatedCoverageSummary | None, bool]:
        try:
            summary = derive_consolidated_summary_for_series(
                backend,
                target,
                deps,
                options=SummaryDeriveOptions(existing=manifest.entries.get(target.coverage_key)),
            )
        except _SUMMARY_DERIVE_ERRORS as exc:
            logger.warning(
                "consolidated_summary_series_refresh_failed",
                extra={"series": target.coverage_key, "error": str(exc)},
            )
            return target, None, False
        return target, summary, True

    if len(group) == 1:
        results = [_derive_one(group[0])]
    else:
        workers = min(max(max_workers, 1), POSTGRES_MAX_CONNECTIONS_PER_PROCESS, len(group))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, _derive_one, item) for item in group
            ]
            results = [future.result() for future in futures]

    all_ok = True
    for target, summary, ok in results:
        if not ok:
            all_ok = False
            continue
        observed_dirty = manifest.dirty.get(target.coverage_key)
        if observed_dirty is not None:
            clear_dirty[target.coverage_key] = observed_dirty
        if summary is None:
            removals.append(target.coverage_key)
        else:
            updates[target.coverage_key] = summary

    if updates or removals or clear_dirty:
        committed = write_consolidated_summary_manifest(
            backend,
            freq,
            ConsolidatedSummaryPatch(
                updates=updates,
                removals=tuple(removals),
                clear_dirty=clear_dirty,
            ),
        )
        if not committed:
            all_ok = False
    _dual_write_refreshed_summaries(results, deps)
    return all_ok


def refresh_consolidated_summary(
    backend: StorageBackend,
    series_list: Sequence[SeriesId],
    deps: ColdStoreSyncDeps,
    *,
    max_workers: int = DEFAULT_SUMMARY_SEED_MAX_WORKERS,
) -> bool:
    """Update ``_summary_{frequency}.json`` directly for ``series_list`` in one CAS commit per
    frequency. Returns ``False`` if any series failed derivation or any CAS write exhausted."""
    by_freq: dict[str, list[SeriesId]] = defaultdict(list)
    seen: set[str] = set()
    for series in series_list:
        if series.coverage_key not in seen:
            seen.add(series.coverage_key)
            by_freq[series.frequency].append(series)
    all_ok = True
    for freq, group in sorted(by_freq.items()):
        if not _refresh_frequency_group(backend, freq, group, deps, max_workers=max_workers):
            all_ok = False
    return all_ok


def _group_seed_shards(
    backend: StorageBackend, freq_filter: frozenset[str] | None
) -> tuple[dict[str, dict[str, dict[str, float]]], list[str]]:
    venue_prefixes = _known_venue_prefixes_longest_first()
    listed_all = backend.list_entries(_BAR_CONSOLIDATED_PREFIX)
    grouped: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    unparsed_keys: list[str] = []
    for key, modified in listed_all.items():
        if not key.endswith(".feather"):
            continue
        stem = key.rsplit("/", 1)[-1][: -len(".feather")]
        match = _SEED_SHARD_STEM_RE.fullmatch(stem)
        if match is None:
            unparsed_keys.append(key)
            continue
        iid = _instrument_id_from_seed_slug(match.group("slug"), venue_prefixes)
        if iid is None:
            unparsed_keys.append(key)
            continue
        freq = match.group("tf")
        if freq_filter is not None and freq not in freq_filter:
            continue
        grouped[freq][iid][key] = modified
    return grouped, unparsed_keys


def _read_baseline_manifests_for_seed(
    backend: StorageBackend, freq_filter: frozenset[str] | None
) -> dict[str, ConsolidatedSummaryManifest]:
    """Read existing summary manifests BEFORE listing shards so concurrent live writes win."""
    freqs: set[str] = set()
    if freq_filter is not None:
        freqs.update(freq_filter)
    else:
        for key in backend.list_keys("bar/shard_index/v1/_summary_"):
            match = _EXISTING_SUMMARY_FREQ_RE.fullmatch(key)
            if match is not None:
                freqs.add(match.group("freq"))
    return {freq: read_consolidated_summary_manifest(backend, freq) for freq in sorted(freqs)}


def seed_consolidated_summary_manifest(
    backend: StorageBackend,
    deps: ColdStoreSyncDeps,
    *,
    frequencies: Sequence[str] | None = None,
    max_workers: int = DEFAULT_SUMMARY_SEED_MAX_WORKERS,
    dry_run: bool = False,
) -> dict[str, int]:
    """Offline one-shot seed of ``_summary_{freq}.json`` (``complete=True``) from storage.

    Reads baseline manifests BEFORE walking ``bar/consolidated/`` once so concurrent live writes
    are never overwritten or removed, reuses unchanged summary entries with zero shard reads,
    reconciles deleted/new series, and drains any legacy ``dirty/{freq}/`` markers.
    Worker concurrency is capped at ``POSTGRES_MAX_CONNECTIONS_PER_PROCESS`` so warm dry-runs
    and live runs never saturate the process Postgres semaphore.
    """
    freq_filter = None if frequencies is None else frozenset(frequencies)
    baselines = _read_baseline_manifests_for_seed(backend, freq_filter)
    grouped, unparsed_keys = _group_seed_shards(backend, freq_filter)
    if unparsed_keys:
        logger.warning(
            "consolidated_summary_seed_unparsed_shards",
            extra={"count": len(unparsed_keys), "examples": unparsed_keys[:5]},
        )
    target_freqs = sorted(freq_filter if freq_filter is not None else set(grouped))
    counts: dict[str, int] = {}
    for freq in target_freqs:
        manifest = baselines.get(freq) or ConsolidatedSummaryManifest(
            entries={}, absent=frozenset(), dirty={}, complete=False, exists=False
        )
        if not dry_run and manifest.unsupported_version is not None:
            logger.warning(
                "consolidated_summary_seed_refused_newer_version",
                extra={"frequency": freq, "version": manifest.unsupported_version},
            )
            counts[freq] = 0
            continue
        items = [
            (SeriesId(iid, freq), shards) for iid, shards in sorted(grouped.get(freq, {}).items())
        ]

        def _derive_seed(
            pair: tuple[SeriesId, dict[str, float]],
            prior_entries: Mapping[str, ConsolidatedCoverageSummary] = manifest.entries,
        ) -> tuple[str, ConsolidatedCoverageSummary | None]:
            series, shards = pair
            summary = derive_consolidated_summary_for_series(
                backend,
                series,
                deps,
                options=SummaryDeriveOptions(
                    existing=prior_entries.get(series.coverage_key),
                    prelisted=shards,
                    persist_shard_index=not dry_run,
                ),
            )
            return series.coverage_key, summary

        updates: dict[str, ConsolidatedCoverageSummary] = {}
        if items:
            workers = min(max(max_workers, 1), POSTGRES_MAX_CONNECTIONS_PER_PROCESS, len(items))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, _derive_seed, pair)
                    for pair in items
                ]
                for series_key, summary in (future.result() for future in futures):
                    if summary is not None:
                        updates[series_key] = summary
        counts[freq] = len(updates)
        if dry_run:
            continue
        removals = [
            k
            for k in manifest.entries
            if k not in updates and not _summary_key_uses_custom_prefix(k, freq)
        ]
        expected_prior = {k: manifest.entries.get(k) for k in {*updates, *removals}}
        committed = write_consolidated_summary_manifest(
            backend,
            freq,
            ConsolidatedSummaryPatch(
                updates=updates,
                removals=tuple(removals),
                clear_dirty=dict(manifest.dirty),
                set_complete=not unparsed_keys,
                expected_prior_entries=expected_prior,
            ),
        )
        if not committed:
            latest = read_consolidated_summary_manifest(backend, freq)
            if latest.unsupported_version is not None:
                logger.warning(
                    "consolidated_summary_seed_refused_newer_version",
                    extra={"frequency": freq, "version": latest.unsupported_version},
                )
                continue
            raise RuntimeError(
                f"CAS retries exhausted seeding consolidated summary manifest for {freq}"
            )
        legacy_markers = list(backend.list_entries(dirty_summary_prefix(freq)))
        if legacy_markers:
            clear_dirty_consolidated_markers(backend, legacy_markers)
        overflow_active, overflow_version = read_dirty_overflow_state(backend, freq)
        if overflow_active:
            clear_dirty_overflow_if_empty(backend, freq, overflow_version)
    return counts
