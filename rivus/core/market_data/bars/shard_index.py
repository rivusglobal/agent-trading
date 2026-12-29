"""Cold-store listing caches, shard boundary/epoch index, and consolidated coverage summaries."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Sequence

from rivus.core.contracts.rivus_constant import BLOB_LISTING_MAX_WORKERS
from rivus.core.infra.process.state import ProcessCache, ProcessMap
from rivus.core.infra.storage.base import (
    StorageBackend,
    StorageWriteConflictError,
    merge_json_bytes_with_version,
)
from rivus.core.infra.storage.io_errors import STORE_IO_ERRORS_BASE
from rivus.core.infra.storage.versioned_manifest import (
    UnsupportedManifestVersionError,
    higher_manifest_version,
    parse_manifest_version,
    post_write_version_token,
    sleep_cas_conflict,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.cold_store_prefix_hook import (
    cold_store_prefix_of_key,
    is_mirror_eligible_bar_key,
    resolve_cold_store_prefix,
    uses_custom_cold_store_prefix,
)
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    COMPACT_MONTHS_LEFT_AS_SHARDS,
    compact_sources,
    compactable,
    parse_monthly_shard_month,
    parse_shard_epoch_token,
)
from rivus.core.market_data.bars.market_mirror import mirrored_shard
from rivus.core.market_data.bars.provider_errors import (
    _BAR_CONSOLIDATED_PREFIX,
    BAR_PROVIDER_LOGGER_NAME,
)
from rivus.core.market_data.bars.shard_codec import (
    _filter_listed_consolidated_shards,
    _month_bounds_of_feather,
)
from rivus.core.market_data.bars.timestamp_convention import read_series_epoch
from rivus.core.market_data.local_file_io import LocalFileIo, require_local_file_io
from rivus.core.market_data.series.identity import SeriesId

logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)

# Process-level cache for cold-store listings, keyed by (backend identity, listing
# prefix). Per-instrument callers list only their own scope prefix
# (:func:`consolidated_scope_entries`) — the whole ``bar/consolidated/``
# prefix is ~280k blobs / ~56 sequential pages on Azure and is listed ONLY by the
# explicit full-catalog caller (``rivus.application.research.ml.launch_preflight.
# discover_consolidated_shard_instruments``). The TTL keeps long-lived workers
# from going stale when new monthly shards land. Backend identity (bucket/root) in
# the key means distinct tmp roots across tests never share a listing.
_COLD_STORE_LIST_TTL_SECS = 300.0
_cold_store_list_cache: ProcessCache[tuple[str, str, str], tuple[float, dict[str, float]]] = (
    ProcessCache("rivus.core.market_data.bars.shard_index._cold_store_list_cache")
)
_cold_store_list_cache_lock = threading.Lock()
# Per-cache-key single-flight: N concurrent cold callers for the same listing wait
# for ONE ``list_entries`` instead of each issuing their own. Never cleared — one
# lock per distinct listing prefix ever used, and a lock carries no data to go stale.
_cold_store_list_flights: ProcessMap[tuple[str, str, str], threading.Lock] = ProcessMap()
# In-flight ``list_entries`` calls (at most one per cache_key, serialized by its flight lock).
# Guarded by ``_cold_store_list_cache_lock``; value flips to ``True`` if an invalidation covering
# the key lands mid-flight so the stale pre-write snapshot is never committed to cache.
_cold_store_list_active_flights: ProcessMap[tuple[str, str, str], bool] = ProcessMap()


@dataclass
class _ColdStoreInvalidationLog:
    seq: int = 0
    global_seq: int = 0
    series: deque[tuple[int, SeriesId, bool]] = field(default_factory=lambda: deque(maxlen=4096))


_cold_store_invalidation_log = _ColdStoreInvalidationLog()

# A shard that fails to merge in `_copy_cold_store_shards_to_hot_cache` (e.g. a
# cold-store shard with a row outside its own month window, see
# `_merge_bar_rows_into_feather_bytes`) fails for a DETERMINISTIC reason: the
# same poisoned bytes, the same out-of-window row, every time. Without this
# cache, `get_bars()` re-attempts the same S3 read + merge for that shard on
# EVERY call within the process's lifetime -- once per instrument per
# walk-forward fold in an ML training run -- turning a bounded, one-time
# repair cost into an unbounded per-fold one. This is what turned a ~6h
# compute-worker "hang" into
# thousands of redundant S3 reads that never progress the hot cache past the
# same stuck month. Keyed on the cold twin's own `last_modified` (not just the
# shard key): a peer correcting the cold-store object produces a new
# `last_modified`, which no longer matches the recorded failure, so the retry
# happens on the very next call rather than waiting out the TTL below.
_failed_shard_copy_cache: ProcessCache[tuple[str, str, str, str], tuple[float, float]] = (
    ProcessCache("rivus.core.market_data.bars.shard_index._failed_shard_copy_cache")
)

# A shard's bar-timestamp boundaries are a property of the OBJECT VERSION, not
# of the process: the same `(key, LastModified)` always yields the same per-month
# (min, max). Memoizing them here means boundary derivation transfers a shard's
# payload at most once per object version, instead of once per call — the three
# boundary functions below used to do a whole-object GET each, which is what made
# a ~205-pair ML-readiness scan cost hundreds of full shard downloads.
# The version stamp comes from `_cold_store_entries_cached`'s already-TTL-cached
# `list_entries` result, so validating an entry costs ZERO extra S3 requests.
# Guarded by `_cold_store_list_cache_lock` (the same lock the listing uses) so
# `_invalidate_cold_store_list_cache` drops listing and index together — an index
# entry must never outlive the listing whose LastModified validated it.
# Process-local only; never persisted.
#
# Staleness bound: an entry is only as fresh as the LastModified it was
# validated against, which is `_COLD_STORE_LIST_TTL_SECS` (300s) stale in the
# worst case, same as the listing itself. Before this index existed, the
# LISTING was already subject to that TTL (shard SELECTION could be stale for
# up to 300s), but the shard READ was always live — a call always got the
# shard's true current content. After this index, the VALUE can now also be up
# to 300s stale: an in-process rewrite still calls
# `_invalidate_cold_store_list_cache` and is unaffected, but a genuinely
# OUT-OF-BAND writer (a different process — `scripts/restore_shifted_bar_shards.py`,
# `scripts/purge_bar_shard_month_spillover.py` and the one-time `bar_convention_verify`
# job all rewrite `bar/consolidated/`
# shards directly) has no way to invalidate this process's warm index, and a
# boundary read in that window returns the pre-rewrite value even though
# `read_bytes` would return the new content. This is an accepted extension of
# an existing tolerance (the same TTL already bounded shard selection), not a
# new class of risk — but it is new for these three functions specifically,
# whose docstrings say "never fabricates a bound": the bound they now provide
# is fresh-within-300s, not always-current. See
# `test_stale_index_entry_survives_an_out_of_band_rewrite_within_the_ttl`.
_MonthBounds = dict[tuple[int, int], tuple[datetime, datetime]]
_shard_boundary_index: ProcessCache[
    tuple[str, str, str, str], tuple[float, int, dict[tuple[int, int], tuple[datetime, datetime]]]
] = ProcessCache("rivus.core.market_data.bars.provider._shard_boundary_index")
# In-flight whole-object boundary reads, so concurrent callers of one shard share one transfer.
# Entries live only while a read runs; guarded by `_cold_store_list_cache_lock`.
_shard_boundary_flights: ProcessMap[tuple[str, str, str, str], threading.Event] = ProcessMap()
# Epoch-only sibling of `_shard_boundary_index`: answers epoch-filtering callers without
# running `_month_bounds_of_feather` on non-boundary shards (under `_cold_store_list_cache_lock`).
_shard_epoch_index: ProcessCache[tuple[str, str, str, str], tuple[float, int]] = ProcessCache(
    "rivus.core.market_data.bars.provider._shard_epoch_index"
)
# What each series' stored shard index holds, as last read or written by this process.
_stored_shard_records: ProcessCache[
    tuple[str, str, str], "dict[str, tuple[float, int, _MonthBounds | None]]"
] = ProcessCache("rivus.core.market_data.bars.provider._stored_shard_records")
# Bulk per-frequency bar coverage summary cache, keyed by (backend_cls, locator, frequency).
_shard_summary_cache: ProcessCache[
    tuple[str, str, str], "tuple[str | None, ConsolidatedSummaryManifest]"
] = ProcessCache("rivus.core.market_data.bars.shard_index._shard_summary_cache")
_shard_summary_flights: ProcessMap[tuple[str, str, str], threading.Lock] = ProcessMap()
_dirty_overflow_cache: ProcessCache[tuple[str, str, str], "tuple[str | None, bool]"] = ProcessCache(
    "rivus.core.market_data.bars.shard_index._dirty_overflow_cache"
)
_shard_epoch_flights: ProcessMap[tuple[str, str, str, str], threading.Event] = ProcessMap()
# Compact-file epoch + source-mtime manifest, keyed per compact object version. A compact file
# records the exact `(name, modified)` of every monthly shard it was built from and guarantees
# all of them share its own schema epoch, so an epoch-filtered scan can resolve settled months
# in one compact read instead of downloading every monthly shard.
_compact_manifest_index: ProcessCache[
    tuple[str, str, str, str], tuple[float, int, dict[str, float]]
] = ProcessCache("rivus.core.market_data.bars.provider._compact_manifest_index")
_compact_bounds_index: ProcessCache[tuple[str, str, str, str], tuple[float, _MonthBounds]] = (
    ProcessCache("rivus.core.market_data.bars.provider._compact_bounds_index")
)
_compact_manifest_flights: ProcessMap[tuple[str, str, str, str], threading.Event] = ProcessMap()

_DIRECT_CONSOLIDATED_SCOPE_THRESHOLD = 16
_MAX_CONSOLIDATED_LISTING_BUCKETS = BLOB_LISTING_MAX_WORKERS
_OBJECT_STORE_LISTING_WORKERS = 64

_SHARD_INDEX_PREFIX = "bar/shard_index/v1/"  # bump on any record-format change
_SUMMARY_DIRTY_PREFIX = f"{_SHARD_INDEX_PREFIX}dirty/"

# ``{shard key: (modified, epoch, months)}``; ``months`` is None when only the epoch was read.
_ShardRecords = dict[str, tuple[float, int, "_MonthBounds | None"]]

_SUMMARY_CAS_MAX_ATTEMPTS = 12
_SUMMARY_CAS_BACKOFF_SECONDS = 0.01

_COLD_STORE_BACKEND_OVERRIDE: contextvars.ContextVar[StorageBackend | None] = (
    contextvars.ContextVar("rivus_cold_store_backend_override", default=None)
)


def _prefix_of_key(key: str) -> str:
    if "/" not in key:
        return _BAR_CONSOLIDATED_PREFIX
    return f"{key.rsplit('/', 1)[0]}/"


def _shard_copy_recently_failed(
    backend: StorageBackend, key: str, cold_last_modified: float
) -> bool:
    """True if `key` (at its current cold-store version) failed to merge recently."""
    cache_key = (*_cold_store_cache_key(backend, _prefix_of_key(key)), key)
    with _cold_store_list_cache_lock:
        entry = _failed_shard_copy_cache.get(cache_key)
    if entry is None:
        return False
    failed_at, failed_last_modified = entry
    if failed_last_modified != cold_last_modified:
        return False  # cold-store twin changed since the failure -- worth a fresh try
    return time.monotonic() - failed_at < _COLD_STORE_LIST_TTL_SECS


def _record_shard_copy_failure(
    backend: StorageBackend, key: str, cold_last_modified: float
) -> None:
    cache_key = (*_cold_store_cache_key(backend, _prefix_of_key(key)), key)
    with _cold_store_list_cache_lock:
        _failed_shard_copy_cache[cache_key] = (time.monotonic(), cold_last_modified)


def _prefix_affected_by_series_write(
    prefix: str, written: SeriesId, *, include_compacts: bool = False
) -> bool:
    """True when a write for ``written`` can change ``list_entries(prefix)``."""
    if prefix.startswith(BAR_COMPACT_PREFIX):
        if not include_compacts:
            return False
        _, _, leaf = prefix.rpartition("/")
        if not leaf:
            return True
        scope = written.coverage_key
        return scope.startswith(leaf) or leaf.startswith((f"{scope}_", f"{scope}."))
    if _BAR_CONSOLIDATED_PREFIX.startswith(prefix):
        return True
    _, _, leaf = prefix.rpartition("/")
    if not leaf:
        return True
    scope = written.coverage_key
    return scope.startswith(leaf) or leaf.startswith((f"{scope}_", f"{scope}."))


def _key_affected_by_series_write(shard_key: str, written: SeriesId) -> bool:
    """True when ``shard_key`` names a shard or sidecar of ``written``."""
    scope = written.coverage_key
    name = shard_key.rsplit("/", 1)[-1]
    return name.startswith((f"{scope}_", f"{scope}."))


def _drop_matching_prefix_cache(
    cache: ProcessCache, active_flights: ProcessMap, written: SeriesId, *, include_compacts: bool
) -> None:
    for key in list(cache):
        if _prefix_affected_by_series_write(key[2], written, include_compacts=include_compacts):
            del cache[key]
    for active_key in active_flights:
        if _prefix_affected_by_series_write(
            active_key[2], written, include_compacts=include_compacts
        ):
            active_flights[active_key] = True


def _clear_series_cold_store_caches(written: SeriesId, include_compacts: bool) -> None:
    """Caller must hold ``_cold_store_list_cache_lock``."""
    _drop_matching_prefix_cache(
        _cold_store_list_cache,
        _cold_store_list_active_flights,
        written,
        include_compacts=include_compacts,
    )
    for entry_cache in (_failed_shard_copy_cache, _shard_boundary_index, _shard_epoch_index):
        for entry_key in list(entry_cache):
            if _key_affected_by_series_write(entry_key[3], written):
                del entry_cache[entry_key]
    if include_compacts:
        compact_prefix = f"{BAR_COMPACT_PREFIX}{written.shard_prefix}"
        for compact_cache in (_compact_manifest_index, _compact_bounds_index):
            for compact_key in list(compact_cache):
                if compact_key[3].startswith(compact_prefix):
                    del compact_cache[compact_key]
    for summary_key in list(_shard_summary_cache):
        if summary_key[2] == written.frequency:
            _shard_summary_cache.pop(summary_key, None)


def _scope_prefix_matches(prefix: str, scope: str) -> bool:
    _, _, leaf = prefix.rpartition("/")
    return (
        _BAR_CONSOLIDATED_PREFIX.startswith(prefix)
        or not leaf
        or scope.startswith(leaf)
        or leaf.startswith((f"{scope}_", f"{scope}."))
    )


def _invalidate_scope_summary_cache(slug: str, frequency: str) -> None:
    """Clear in-process caches for a raw ``(slug, frequency)`` scope without needing SeriesId."""
    scope = f"{slug}_{frequency}"
    with _cold_store_list_cache_lock:
        _cold_store_invalidation_log.seq += 1
        _cold_store_invalidation_log.global_seq += 1
        for key in list(_cold_store_list_cache):
            if _scope_prefix_matches(key[2], scope):
                del _cold_store_list_cache[key]
        for active_key in _cold_store_list_active_flights:
            if _scope_prefix_matches(active_key[2], scope):
                _cold_store_list_active_flights[active_key] = True
        for entry_cache in (_failed_shard_copy_cache, _shard_boundary_index, _shard_epoch_index):
            for entry_key in list(entry_cache):
                name = entry_key[3].rsplit("/", 1)[-1]
                if name.startswith((f"{scope}_", f"{scope}.")):
                    del entry_cache[entry_key]
        for summary_key in list(_shard_summary_cache):
            if summary_key[2] == frequency:
                _shard_summary_cache.pop(summary_key, None)
        for overflow_key in list(_dirty_overflow_cache):
            if overflow_key[2] == frequency:
                _dirty_overflow_cache.pop(overflow_key, None)


def _invalidate_cold_store_list_cache(
    written: SeriesId | None = None, *, include_compacts: bool = False
) -> None:
    """Clear the process-local cold-store listing, failed-shard and boundary caches."""
    with _cold_store_list_cache_lock:
        _cold_store_invalidation_log.seq += 1
        if written is not None:
            _cold_store_invalidation_log.series.append(
                (_cold_store_invalidation_log.seq, written, include_compacts)
            )
            _clear_series_cold_store_caches(written, include_compacts)
            return
        _cold_store_invalidation_log.global_seq += 1
        _cold_store_list_cache.clear()
        for active_key in _cold_store_list_active_flights:
            _cold_store_list_active_flights[active_key] = True
        _failed_shard_copy_cache.clear()
        _shard_boundary_index.clear()
        _shard_epoch_index.clear()
        _compact_manifest_index.clear()
        _compact_bounds_index.clear()
        _stored_shard_records.clear()
        _shard_summary_cache.clear()
        _dirty_overflow_cache.clear()


def _cold_store_cache_key(backend: StorageBackend, prefix: str) -> tuple[str, str, str]:
    """Cache identity: the backend's ``locator`` (bucket/container/root AND its key
    prefix) plus the listing prefix — two backends share an entry only
    when they read the same objects."""
    return (type(backend).__name__, backend.locator, prefix)


def _cold_store_entries_cached(backend: StorageBackend, prefix: str) -> dict[str, float]:
    """``backend.list_entries(prefix)`` as ``{key: last_modified}``, TTL-cached per prefix.

    THE single owner of cold-store listing caching: every cold-store listing in
    this module and in ``rivus.application.research.ml.launch_preflight`` /
    ``HistoricalDataFetcher``
    goes through here, so :func:`_invalidate_cold_store_list_cache` drops all of
    them at once. Raises on a listing failure — callers decide whether that is
    recoverable (copy → live fallback returns 0) or fatal (prewarm coverage
    recording must fail loud).

    The per-key write time comes from the SAME listing call as the key set
    (``StorageBackend.list_entries``), so knowing whether a hot-cache shard has
    been superseded by a corrected cold-store twin is free — no HEAD per shard,
    no sidecar, and no keys-only degraded mode in which the freshness check in
    :func:`_copy_cold_store_shards_to_hot_cache` silently does not happen.
    """
    cache_key = _cold_store_cache_key(backend, prefix)
    with _cold_store_list_cache_lock:
        flight = _cold_store_list_flights.setdefault(cache_key, threading.Lock())
    with flight:
        with _cold_store_list_cache_lock:
            cached = _cold_store_list_cache.get(cache_key)
            now = time.monotonic()
            if cached is not None and now - cached[0] < _COLD_STORE_LIST_TTL_SECS:
                return dict(cached[1])
            _cold_store_list_active_flights[cache_key] = False
        completed = False
        entries: dict[str, float] = {}
        try:
            entries = backend.list_entries(prefix)
            completed = True
        finally:
            with _cold_store_list_cache_lock:
                invalidated = _cold_store_list_active_flights.pop(cache_key, True)
                if completed and not invalidated:
                    _cold_store_list_cache[cache_key] = (now, entries)
        return dict(entries)


def _scope_bucket_items(
    items: list[tuple[str, str, str]], min_prefix_len: int
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Split ``(scope_prefix, sid, freq)`` items so no multi-scope prefix stops on ``_`` or root."""
    if len(items) == 1:
        return [(items[0][0], items)]
    common = os.path.commonprefix([item[0] for item in items])
    if len(common) <= min_prefix_len or common.endswith("_"):
        split_at = len(common)
        exact: list[tuple[str, list[tuple[str, str, str]]]] = []
        children: dict[str, list[tuple[str, str, str]]] = {}
        for item in items:
            if len(item[0]) == split_at:
                exact.append((item[0], [item]))
            else:
                children.setdefault(item[0][split_at], []).append(item)
        out = exact
        for ch in sorted(children):
            out.extend(_scope_bucket_items(children[ch], min_prefix_len))
        return out
    return [(common, items)]


def _split_one_bucket(
    prefix: str, items: list[tuple[str, str, str]], min_prefix_len: int
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Split one multi-scope bucket by its next differing prefix character."""
    split_at = len(prefix)
    exact: list[tuple[str, list[tuple[str, str, str]]]] = []
    children: dict[str, list[tuple[str, str, str]]] = {}
    for item in items:
        if len(item[0]) == split_at:
            exact.append((item[0], [item]))
        else:
            children.setdefault(item[0][split_at], []).append(item)
    out = exact
    for ch in sorted(children):
        out.extend(_scope_bucket_items(children[ch], min_prefix_len))
    return out


def _consolidated_listing_buckets(
    scopes: Sequence[tuple[str, str]],
    consolidated_prefix: str,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Partition ``(sid, freq)`` scopes into bounded shared-prefix listing buckets.

    Keeps small scopes direct and splits larger scopes into <= 32 symbol-prefix buckets,
    never emitting the broad ``consolidated_prefix`` or a bare venue prefix ending in ``_``.
    """
    items = sorted((f"{consolidated_prefix}{sid}_{freq}", sid, freq) for sid, freq in scopes)
    if len(items) <= _DIRECT_CONSOLIDATED_SCOPE_THRESHOLD:
        return [(scope_prefix, [(sid, freq)]) for scope_prefix, sid, freq in items]
    buckets = _scope_bucket_items(items, len(consolidated_prefix))
    while len(buckets) < _MAX_CONSOLIDATED_LISTING_BUCKETS:
        best_idx = -1
        best_split: list[tuple[str, list[tuple[str, str, str]]]] | None = None
        best_size = 1
        for idx, (prefix, group) in enumerate(buckets):
            if len(group) <= best_size:
                continue
            candidate = _split_one_bucket(prefix, group, len(consolidated_prefix))
            if len(candidate) <= 1:
                continue
            if len(buckets) - 1 + len(candidate) <= _MAX_CONSOLIDATED_LISTING_BUCKETS:
                best_idx = idx
                best_split = candidate
                best_size = len(group)
        if best_idx < 0 or best_split is None:
            break
        buckets = buckets[:best_idx] + best_split + buckets[best_idx + 1 :]
    return [(prefix, [(sid, freq) for _, sid, freq in group]) for prefix, group in buckets]


def _scope_invalidated_since(
    scope_prefix: str,
    seq_before: int,
    global_seq_before: int,
) -> bool:
    """True when an invalidation covering ``scope_prefix`` landed after ``seq_before``."""
    if _cold_store_invalidation_log.global_seq != global_seq_before:
        return True
    current_seq = _cold_store_invalidation_log.seq
    if current_seq == seq_before:
        return False
    if current_seq - seq_before > len(_cold_store_invalidation_log.series):
        return True
    return any(
        entry_seq > seq_before and _prefix_affected_by_series_write(scope_prefix, written)
        for entry_seq, written, _ in _cold_store_invalidation_log.series
    )


def consolidated_scope_entries(
    backend: StorageBackend, consolidated_prefix: str, sid: str, frequency: str
) -> dict[str, float]:
    """Every cold-store object of ONE ``(sid, frequency)`` scope, TTL-cached.

    Lists only ``{consolidated_prefix}{sid}_{frequency}`` — cost proportional to
    this scope, never to the whole consolidated corpus — and keeps the names whose
    next character is ``_`` (shards ``{sid}_{frequency}_*.feather`` and their
    ``.bar_timestamp_convention`` sidecars) or ``.`` (the ``{sid}_{frequency}.`` sidecars). That
    guard is what stops ``1m`` from
    matching ``1mo`` — the listing prefix itself cannot carry the trailing ``_``
    because the two sidecar markers have none. Every per-instrument caller's
    existing name filter (``startswith(f"{sid}_{frequency}_")``, exact marker
    name) selects a subset of this result, so it is equivalent to a full-prefix listing
    followed by that filter.

    ``consolidated_prefix`` ends with ``/`` (``"bar/consolidated/"`` for the cold
    store; ``HistoricalDataFetcher`` passes its own backend-relative prefix).
    """
    scope_prefix = f"{consolidated_prefix}{sid}_{frequency}"
    boundary = len(scope_prefix)
    return {
        key: modified
        for key, modified in _cold_store_entries_cached(backend, scope_prefix).items()
        if key.startswith(scope_prefix) and key[boundary : boundary + 1] in ("_", ".")
    }


def _partition_bucket_entries(
    bucket_entries: dict[str, float],
    consolidated_prefix: str,
    group: Sequence[tuple[str, str]],
) -> dict[tuple[str, str], dict[str, float]]:
    """Filter one bucket listing into exact per-``(sid, frequency)`` entry dicts."""
    if len(group) == 1:
        sid, freq = group[0]
        scope_prefix = f"{consolidated_prefix}{sid}_{freq}"
        boundary = len(scope_prefix)
        return {
            (sid, freq): {
                key: modified
                for key, modified in bucket_entries.items()
                if key.startswith(scope_prefix) and key[boundary : boundary + 1] in ("_", ".")
            }
        }
    by_prefix: dict[str, tuple[tuple[str, str], dict[str, float]]] = {}
    for sid, freq in group:
        scope_prefix = f"{consolidated_prefix}{sid}_{freq}"
        by_prefix[scope_prefix] = ((sid, freq), {})
    prefix_offset = len(consolidated_prefix)
    for key, modified in bucket_entries.items():
        if not key.startswith(consolidated_prefix):
            continue
        # Shard/sidecar names share ``{sid}_{freq}`` right before ``_`` or ``.``.
        leaf = key[prefix_offset:]
        dot_pos = leaf.find(".")
        stem = leaf if dot_pos < 0 else leaf[:dot_pos]
        # Walk backwards across '_' separators to find the matching ``{sid}_{freq}`` prefix.
        pos = len(stem)
        while pos > 0:
            candidate = key[: prefix_offset + pos]
            hit = by_prefix.get(candidate)
            if hit is not None:
                hit[1][key] = modified
                break
            pos = stem.rfind("_", 0, pos)
    return {scope: entries for scope, entries in by_prefix.values()}


def consolidated_scopes_entries(
    backend: StorageBackend,
    consolidated_prefix: str,
    scopes: Sequence[tuple[str, str]],
    *,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
) -> dict[tuple[str, str], dict[str, float]]:
    """Bulk twin of :func:`consolidated_scope_entries`: bounded prefix-bucketed parallel listings.

    Checks ``_cold_store_list_cache`` per scope first, then partitions any misses into <= 32
    shared symbol-prefix buckets (never broad ``bar/consolidated/`` or bare venue prefixes),
    filtering each bucket into per-scope entries and seeding ``_cold_store_list_cache`` while
    respecting concurrent per-series invalidations.
    """
    unique_scopes = list(dict.fromkeys(scopes))
    if not unique_scopes:
        return {}
    if len(unique_scopes) == 1:
        sid, freq = unique_scopes[0]
        return {(sid, freq): consolidated_scope_entries(backend, consolidated_prefix, sid, freq)}

    result: dict[tuple[str, str], dict[str, float]] = {}
    missing: list[tuple[str, str]] = []
    with _cold_store_list_cache_lock:
        now = time.monotonic()
        seq_before = _cold_store_invalidation_log.seq
        global_seq_before = _cold_store_invalidation_log.global_seq
        for sid, freq in unique_scopes:
            scope_prefix = f"{consolidated_prefix}{sid}_{freq}"
            cache_key = _cold_store_cache_key(backend, scope_prefix)
            cached = _cold_store_list_cache.get(cache_key)
            if cached is not None and now - cached[0] < _COLD_STORE_LIST_TTL_SECS:
                boundary = len(scope_prefix)
                result[(sid, freq)] = {
                    k: v
                    for k, v in cached[1].items()
                    if k.startswith(scope_prefix) and k[boundary : boundary + 1] in ("_", ".")
                }
            else:
                missing.append((sid, freq))

    if not missing:
        return result
    if len(missing) == 1:
        sid, freq = missing[0]
        result[(sid, freq)] = consolidated_scope_entries(backend, consolidated_prefix, sid, freq)
        return result

    if backend.prefers_prefix_bucketing:
        buckets = _consolidated_listing_buckets(missing, consolidated_prefix)
        workers = min(max(max_workers, 1), len(buckets))
    else:
        buckets = [(f"{consolidated_prefix}{sid}_{freq}", [(sid, freq)]) for sid, freq in missing]
        target_workers = (
            max(max_workers, _OBJECT_STORE_LISTING_WORKERS)
            if max_workers == BLOB_LISTING_MAX_WORKERS
            else max_workers
        )
        workers = min(max(target_workers, 1), len(buckets))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(contextvars.copy_context().run, backend.list_entries, bucket_prefix)
            for bucket_prefix, _ in buckets
        ]
        bucket_results = [future.result() for future in futures]

    partitioned: dict[tuple[str, str], dict[str, float]] = {}
    for (_, group), bucket_entries in zip(buckets, bucket_results, strict=True):
        partitioned.update(_partition_bucket_entries(bucket_entries, consolidated_prefix, group))

    with _cold_store_list_cache_lock:
        for scope, entries in partitioned.items():
            sid, freq = scope
            scope_prefix = f"{consolidated_prefix}{sid}_{freq}"
            cache_key = _cold_store_cache_key(backend, scope_prefix)
            if cache_key not in _cold_store_list_active_flights and not _scope_invalidated_since(
                scope_prefix, seq_before, global_seq_before
            ):
                _cold_store_list_cache[cache_key] = (now, entries)
            result[scope] = dict(entries)
    return result


def _compact_scope_entries(
    backend: StorageBackend, sid: str, frequency: str, epoch: int | None = None
) -> dict[str, float]:
    """Every compact cold-store file of ONE ``(sid, frequency)`` scope from one cached listing.

    Unlike ``bar/consolidated/`` (~280k monthly shards), ``bar/compact/`` holds at most one range
    file per compactable series (O(10^3) objects total). Listing ``bar/compact/`` once per process
    TTL avoids N per-instrument blob-route listing calls during a multi-symbol prewarm. When
    ``epoch`` is given, explicit ``e<N>_`` compact files of another epoch are filtered out cleanly
    so staged pre-commit compact files stay invisible to the live epoch.
    """
    scope_prefix = f"{BAR_COMPACT_PREFIX}{sid}_{frequency}_"
    matched = {
        key: modified
        for key, modified in _cold_store_entries_cached(backend, BAR_COMPACT_PREFIX).items()
        if key.startswith(scope_prefix)
    }
    if epoch is None:
        return matched
    filtered: dict[str, float] = {}
    has_explicit_target = False
    for key, modified in matched.items():
        token = parse_shard_epoch_token(Path(key).name, f"{sid}_{frequency}_")
        if token is not None and token != epoch:
            continue
        if token == epoch:
            has_explicit_target = True
        filtered[key] = modified
    if has_explicit_target and epoch > 0:
        return {
            key: modified
            for key, modified in filtered.items()
            if parse_shard_epoch_token(Path(key).name, f"{sid}_{frequency}_") == epoch
        }
    return filtered


def _listed_consolidated_shards(
    backend: StorageBackend, sid: str, frequency: str
) -> dict[str, float]:
    """All listed consolidated ``.feather`` shards of ``(sid, frequency)``."""
    prefix = resolve_cold_store_prefix(sid)
    return _filter_listed_consolidated_shards(
        consolidated_scope_entries(backend, prefix, sid, frequency),
        sid,
        frequency,
    )


def _read_cold_store_shard_bytes(
    backend: StorageBackend,
    key: str,
    last_modified: float,
    *,
    file_io: LocalFileIo | None = None,
) -> bytes:
    """Read one cold-store shard from the read-only market mirror when present, else cold store."""
    mirrored = mirrored_shard(key, last_modified) if is_mirror_eligible_bar_key(key) else None
    if mirrored is not None:
        file_port = file_io or require_local_file_io()
        return file_port.read_bytes(mirrored)
    return backend.read_bytes(key)


@dataclass(frozen=True)
class ShardReadIo:
    """Optional overrides for shard byte reads and timestamp-bound extraction."""

    month_bounds_fn: Callable[[bytes], _MonthBounds] = _month_bounds_of_feather
    file_io: LocalFileIo | None = None


def _shard_index(
    backend: StorageBackend,
    key: str,
    sid: str,
    frequency: str,
    *,
    read_io: ShardReadIo | None = None,
) -> tuple[int, dict[tuple[int, int], tuple[datetime, datetime]]]:
    """``(series epoch, {(year, month): (min_ts, max_ts)})`` of one cold-store shard,
    memoized per object version.

    Months are bucketed by **the bar's own timestamp**, never by the shard
    filename's declared window: a shard whose content sits outside the window its
    name declares must report the months it actually contains. An empty shard yields ``{}``,
    a legitimate cached value, not
    a miss.

    The version stamp is the ``LastModified`` that the ``(sid, frequency)`` scope
    listing (:func:`consolidated_scope_entries`) already carries from
    ``StorageBackend.list_entries``, so a hit costs no S3 request at all and a miss
    costs exactly one whole-object read. A key absent from the live listing is
    never servable (a delete or rename under a warm index) and raises.
    """
    prefix = resolve_cold_store_prefix(sid)
    entries = consolidated_scope_entries(backend, prefix, sid, frequency)
    if key not in entries:
        raise RuntimeError(
            f"_shard_month_bounds: {safe_log_text(key)} is not in the cold-store listing — "
            "cannot derive its boundary timestamps."
        )
    last_modified = entries[key]
    cache_key = (*_cold_store_cache_key(backend, prefix), key)
    # Single-flight per shard: a concurrent caller (a second request, or another pair sharing
    # the shard) waits for the one in-flight whole-object read instead of repeating it. On a
    # one-core replica the duplicated download + decode doubled both requests' wall time.
    while True:
        with _cold_store_list_cache_lock:
            cached = _shard_boundary_index.get(cache_key)
            if cached is not None and cached[0] == last_modified:
                return cached[1], cached[2]
            in_flight = _shard_boundary_flights.get(cache_key)
            if in_flight is None:
                _shard_boundary_flights[cache_key] = threading.Event()
                break
        in_flight.wait()

    # Outside the lock: this is the one whole-object transfer per object version,
    # and holding the lock across it would serialize the 16-way preflight fan-out.
    io_cfg = ShardReadIo() if read_io is None else read_io
    try:
        data = _read_cold_store_shard_bytes(backend, key, last_modified, file_io=io_cfg.file_io)
        epoch, months = read_series_epoch(data), io_cfg.month_bounds_fn(data)
        with _cold_store_list_cache_lock:
            _shard_boundary_index[cache_key] = (last_modified, epoch, months)
            _shard_epoch_index[cache_key] = (last_modified, epoch)
    finally:
        with _cold_store_list_cache_lock:
            _shard_boundary_flights.pop(cache_key).set()
    return epoch, months


def _shard_epoch(
    backend: StorageBackend,
    key: str,
    sid: str,
    frequency: str,
    *,
    file_io: LocalFileIo | None = None,
) -> int:
    """Ledger epoch stamped on one cold-store shard, memoized without decoding row timestamps."""
    prefix = resolve_cold_store_prefix(sid)
    entries = consolidated_scope_entries(backend, prefix, sid, frequency)
    if key not in entries:
        raise RuntimeError(
            f"_shard_epoch: {safe_log_text(key)} is not in the cold-store listing — "
            "cannot read its series epoch."
        )
    last_modified = entries[key]
    cache_key = (*_cold_store_cache_key(backend, prefix), key)
    while True:
        with _cold_store_list_cache_lock:
            bounded = _shard_boundary_index.get(cache_key)
            if bounded is not None and bounded[0] == last_modified:
                return bounded[1]
            cached = _shard_epoch_index.get(cache_key)
            if cached is not None and cached[0] == last_modified:
                return cached[1]
            in_flight = _shard_epoch_flights.get(cache_key)
            if in_flight is None:
                _shard_epoch_flights[cache_key] = threading.Event()
                break
        in_flight.wait()

    try:
        data = _read_cold_store_shard_bytes(backend, key, last_modified, file_io=file_io)
        epoch = read_series_epoch(data)
        with _cold_store_list_cache_lock:
            _shard_epoch_index[cache_key] = (last_modified, epoch)
    finally:
        with _cold_store_list_cache_lock:
            _shard_epoch_flights.pop(cache_key).set()
    return epoch


def _compact_manifest(
    backend: StorageBackend,
    compact_key: str,
    last_modified: float,
    *,
    read_io: ShardReadIo | None = None,
    target_epoch: int | None = None,
) -> tuple[int, dict[str, float]]:
    """``(series epoch, {consolidated_key: source_modified})`` of one compact cold-store file."""
    cache_key = (*_cold_store_cache_key(backend, BAR_COMPACT_PREFIX), compact_key)
    while True:
        with _cold_store_list_cache_lock:
            cached = _compact_manifest_index.get(cache_key)
            if cached is not None and cached[0] == last_modified:
                return cached[1], cached[2]
            in_flight = _compact_manifest_flights.get(cache_key)
            if in_flight is None:
                _compact_manifest_flights[cache_key] = threading.Event()
                break
        in_flight.wait()

    io_cfg = read_io or ShardReadIo()
    try:
        data = _read_cold_store_shard_bytes(
            backend, compact_key, last_modified, file_io=io_cfg.file_io
        )
        epoch = read_series_epoch(data)
        sources = {
            f"{_BAR_CONSOLIDATED_PREFIX}{source.name}": source.modified
            for source in compact_sources(data)
        }
        bounds: _MonthBounds | None = None
        if target_epoch is not None and epoch == target_epoch:
            bounds = io_cfg.month_bounds_fn(data)
        with _cold_store_list_cache_lock:
            _compact_manifest_index[cache_key] = (last_modified, epoch, sources)
            if bounds is not None:
                _compact_bounds_index[cache_key] = (last_modified, bounds)
    finally:
        with _cold_store_list_cache_lock:
            _compact_manifest_flights.pop(cache_key).set()
    return epoch, sources


def _compact_known_epochs(
    backend: StorageBackend,
    series: SeriesId,
    entries: dict[str, float],
    *,
    read_io: ShardReadIo | None = None,
    target_epoch: int | None = None,
) -> dict[str, int]:
    """Epochs of listed monthly shards proven unchanged inside this series' compact file(s).

    When ``target_epoch`` is supplied, also seeds per-month bounds of matched compact source
    shards into ``_shard_boundary_index`` from the compact bytes already read, avoiding a second
    download of the oldest settled monthly shard.
    """
    if not entries or not compactable(series) or uses_custom_cold_store_prefix(series.slug):
        return {}
    indexed = _indexed_epochs(backend, entries)
    # A few rewritten shards are cheaper to read than the whole compact file.
    if len(entries) - len(indexed) <= COMPACT_MONTHS_LEFT_AS_SHARDS:
        return indexed
    compacts = _compact_scope_entries(backend, series.slug, series.frequency)
    if not compacts:
        return {}
    known: dict[str, int] = {}
    seeded_bounds: dict[str, tuple[int, _MonthBounds]] = {}
    compact_root = _cold_store_cache_key(backend, BAR_COMPACT_PREFIX)
    for compact_key, last_modified in sorted(
        compacts.items(), key=lambda item: item[1], reverse=True
    ):
        compact_epoch, sources = _compact_manifest(
            backend,
            compact_key,
            last_modified,
            read_io=read_io,
            target_epoch=target_epoch,
        )
        compact_bounds: _MonthBounds | None = None
        if target_epoch is not None and compact_epoch == target_epoch:
            with _cold_store_list_cache_lock:
                cached_bounds = _compact_bounds_index.get((*compact_root, compact_key))
            if cached_bounds is not None and cached_bounds[0] == last_modified:
                compact_bounds = cached_bounds[1]
        for key, modified in entries.items():
            if key not in known and sources.get(key) == modified:
                known[key] = compact_epoch
                if compact_bounds is not None:
                    ym = parse_monthly_shard_month(Path(key).name, series.shard_prefix)
                    if ym is not None and ym in compact_bounds:
                        seeded_bounds[key] = (compact_epoch, {ym: compact_bounds[ym]})
    root = _cold_store_cache_key(backend, _BAR_CONSOLIDATED_PREFIX)
    with _cold_store_list_cache_lock:
        for key, epoch in known.items():
            _shard_epoch_index[(*root, key)] = (entries[key], epoch)
        for key, (epoch, months) in seeded_bounds.items():
            _shard_boundary_index[(*root, key)] = (entries[key], epoch, months)
    return known


def _indexed_epochs(backend: StorageBackend, entries: dict[str, float]) -> dict[str, int]:
    """Epochs of the listed shards already indexed at their listed version."""
    with _cold_store_list_cache_lock:
        found = {
            key: _shard_epoch_index.get(
                (*_cold_store_cache_key(backend, cold_store_prefix_of_key(key)), key)
            )
            for key in entries
        }
    return {key: hit[1] for key, hit in found.items() if hit and hit[0] == entries[key]}


def _shard_month_bounds(
    backend: StorageBackend,
    key: str,
    sid: str,
    frequency: str,
    *,
    read_io: ShardReadIo | None = None,
) -> dict[tuple[int, int], tuple[datetime, datetime]]:
    """``{(year, month): (min_ts, max_ts)}`` of one cold-store shard (:func:`_shard_index`)."""
    return _shard_index(backend, key, sid, frequency, read_io=read_io)[1]


def _shard_overall_bounds(
    backend: StorageBackend,
    key: str,
    sid: str,
    frequency: str,
    *,
    read_io: ShardReadIo | None = None,
) -> tuple[datetime, datetime] | None:
    """``(min_ts, max_ts)`` across every bar in one shard, or ``None`` when empty.

    A second view of :func:`_shard_month_bounds`'s single index entry — not a
    second index shape.
    """
    months = _shard_month_bounds(backend, key, sid, frequency, read_io=read_io)
    if not months:
        return None
    return (min(lo for lo, _ in months.values()), max(hi for _, hi in months.values()))


@contextmanager
def stored_shard_index(
    backend: StorageBackend, instrument_id: str, frequency: str
) -> Iterator[None]:
    """Keeps what the body learns about one series' shards (epoch, month bounds) in one object,
    so a later process reads that object instead of every shard.

    Each record carries the shard's listed ``modified``; a rewritten shard misses and is read
    again. A storage failure raises, as the shard reads do.
    """
    sid = SeriesId(instrument_id, frequency).slug
    entries = _listed_consolidated_shards(backend, sid, frequency)
    index_key = f"{_SHARD_INDEX_PREFIX}{sid}_{frequency}.json"
    cache_key = _cold_store_cache_key(backend, index_key)
    with _cold_store_list_cache_lock:
        stored = _stored_shard_records.get(cache_key)
    held = _shard_records(backend, entries)
    # Read the object before this process first writes it, and again only if it holds a record the
    # memos dropped: the write below must never replace what it has not seen.
    if stored is None or any(
        key not in held and key in stored and stored[key][0] == entries[key] for key in entries
    ):
        stored = _load_shard_index(backend, index_key, entries)
    yield
    stored = stored or {}
    merged = {key: record for key, record in stored.items() if entries.get(key) == record[0]}
    for key, record in _shard_records(backend, entries).items():
        if record[2] is not None or key not in merged:
            merged[key] = record
    if merged != stored:
        backend.write_bytes(index_key, _encode_shard_index(merged))
    with _cold_store_list_cache_lock:
        _stored_shard_records[cache_key] = merged


def _shard_records(backend: StorageBackend, entries: dict[str, float]) -> _ShardRecords:
    records: _ShardRecords = {}
    with _cold_store_list_cache_lock:
        for key, modified in entries.items():
            cache_key = (*_cold_store_cache_key(backend, cold_store_prefix_of_key(key)), key)
            bounded = _shard_boundary_index.get(cache_key)
            if bounded is not None and bounded[0] == modified:
                records[key] = bounded
                continue
            epoch_only = _shard_epoch_index.get(cache_key)
            if epoch_only is not None and epoch_only[0] == modified:
                records[key] = (modified, epoch_only[1], None)
    return records


def _encode_shard_index(records: _ShardRecords) -> bytes:
    return json.dumps(
        {
            key: [
                modified,
                epoch,
                None
                if months is None
                else [
                    [year, month, lo.isoformat(), hi.isoformat()]
                    for (year, month), (lo, hi) in months.items()
                ],
            ]
            for key, (modified, epoch, months) in records.items()
        }
    ).encode()


def _load_shard_index(
    backend: StorageBackend, index_key: str, entries: dict[str, float]
) -> _ShardRecords:
    """The stored records still current against ``entries``, also seeded into the memos."""
    try:
        raw = backend.read_bytes(index_key)
    except FileNotFoundError:
        logger.debug("shard_index_absent", extra={"index_key": index_key})
        return {}
    records: _ShardRecords = {}
    for key, (modified, epoch, months) in json.loads(raw).items():
        if entries.get(key) != modified:
            continue
        records[key] = (
            modified,
            epoch,
            None
            if months is None
            else {
                (year, month): (datetime.fromisoformat(lo), datetime.fromisoformat(hi))
                for year, month, lo, hi in months
            },
        )
    with _cold_store_list_cache_lock:
        for key, (modified, epoch, bounds) in records.items():
            cache_key = (*_cold_store_cache_key(backend, cold_store_prefix_of_key(key)), key)
            _shard_epoch_index[cache_key] = (modified, epoch)
            if bounds is not None:
                _shard_boundary_index[cache_key] = (modified, epoch, bounds)
    return records


@dataclass(frozen=True)
class ConsolidatedCoverageSummary:
    """Derived bar-coverage summary for one series, valid only while ``epoch`` and
    ``listing_digest`` still match the live ledger pin and cold-store shard listing.

    ``newest_key``, ``settled_digest`` and ``settled_months`` optionally fingerprint the shards
    strictly before the newest shard so daily tail top-ups refresh in one tail-shard read instead
    of opening the per-series shard index and rewriting it.
    """

    epoch: int | None
    listing_digest: str
    covered_months: tuple[tuple[int, int], ...]
    bar_start: date
    bar_end: date
    first_bar: date
    last_bar: date
    newest_key: str | None = None
    settled_digest: str | None = None
    settled_months: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class ConsolidatedSummaryManifest:
    """Versioned per-frequency consolidated bar-coverage manifest.

    ``dirty`` maps ``series_key -> token`` so a concurrent writer's dirty mark is never erased
    by a slower reader finishing an older refresh. ``complete`` is True only when the manifest
    authoritatively covers every stored series at this frequency.
    """

    entries: Mapping[str, ConsolidatedCoverageSummary]
    absent: frozenset[str] = frozenset()
    dirty: Mapping[str, str] = field(default_factory=dict)
    complete: bool = False
    legacy_format: bool = False
    exists: bool = False
    unsupported_version: int | None = None


@dataclass(frozen=True)
class ConsolidatedSummaryPatch:
    """Monotonic CAS delta applied to ``_summary_{frequency}.json``."""

    updates: Mapping[str, ConsolidatedCoverageSummary] = field(default_factory=dict)
    removals: tuple[str, ...] = ()
    add_absent: tuple[str, ...] = ()
    mark_dirty: Mapping[str, str] = field(default_factory=dict)
    clear_dirty: Mapping[str, str] = field(default_factory=dict)
    set_complete: bool | None = None
    bootstrap_entries_only: bool = False
    upgrade_entries: frozenset[str] = frozenset()
    expected_prior_entries: Mapping[str, ConsolidatedCoverageSummary | None] | None = None

    @property
    def is_empty(self) -> bool:
        return (
            not self.updates
            and not self.removals
            and not self.add_absent
            and not self.mark_dirty
            and not self.clear_dirty
            and self.set_complete is None
        )


_ABSENT_SUMMARY_MANIFEST = ConsolidatedSummaryManifest(
    entries={},
    absent=frozenset(),
    dirty={},
    complete=False,
    legacy_format=False,
    exists=False,
)

_MANIFEST_DIRTY_MARKER_PREFIX = "manifest:"
_SUMMARY_BATCH_CHUNK_SIZE = 50


_SummaryRefresher = Callable[[StorageBackend, Sequence[SeriesId]], bool]


@dataclass
class _SummaryBatchBuffer:
    depth: int
    chunk_size: int
    series: dict[str, SeriesId]
    refresher: _SummaryRefresher | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_ACTIVE_SUMMARY_BATCHES: contextvars.ContextVar[
    dict[tuple[str, str], _SummaryBatchBuffer] | None
] = contextvars.ContextVar("rivus_consolidated_summary_batches", default=None)


def object_store_bulk_workers(backend: StorageBackend, default_workers: int) -> int:
    """Bounded worker count for bulk shard/index operations on ``backend``."""
    target = (
        _OBJECT_STORE_LISTING_WORKERS
        if not backend.prefers_prefix_bucketing
        else BLOB_LISTING_MAX_WORKERS
    )
    return max(default_workers, target)


def shard_listing_digest(entries: Mapping[str, float]) -> str:
    """Deterministic fingerprint of a series' ``{shard_key: last_modified}`` listing."""
    h = hashlib.sha256()
    for key in sorted(entries):
        h.update(key.encode("utf-8"))
        h.update(b"=")
        h.update(repr(entries[key]).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:32]


_MANIFEST_FREQUENCY_RE = re.compile(r"^[A-Za-z0-9]+$")


def _validate_manifest_frequency(frequency: str) -> str:
    if not _MANIFEST_FREQUENCY_RE.fullmatch(frequency):
        raise ValueError(f"invalid bar-coverage manifest frequency: {frequency!r}")
    return frequency


def _summary_index_key(frequency: str) -> str:
    return f"{_SHARD_INDEX_PREFIX}_summary_{_validate_manifest_frequency(frequency)}.json"


def dirty_summary_prefix(frequency: str) -> str:
    """Object-store prefix for legacy/overflow per-series summary invalidation markers."""
    return f"{_SUMMARY_DIRTY_PREFIX}{_validate_manifest_frequency(frequency)}/"


def dirty_overflow_key(frequency: str) -> str:
    """Fixed-key sentinel written only when manifest CAS retries exhaust."""
    return f"{_SHARD_INDEX_PREFIX}_dirty_overflow_{_validate_manifest_frequency(frequency)}.json"


def _write_dirty_overflow(backend: StorageBackend, frequency: str, slug: str) -> None:
    """Write an overflow dirty marker file FIRST, then activate the fixed-key overflow sentinel."""
    token = uuid.uuid4().hex
    backend.write_bytes(f"{_SUMMARY_DIRTY_PREFIX}{frequency}/{slug}.{token}", b"")
    payload = json.dumps({"active": True, "nonce": token}, separators=(",", ":")).encode("utf-8")
    overflow_key = dirty_overflow_key(frequency)
    backend.write_bytes(overflow_key, payload)
    cache_key = (type(backend).__name__, backend.locator, frequency)
    with _cold_store_list_cache_lock:
        _dirty_overflow_cache.pop(cache_key, None)


def read_dirty_overflow_state(backend: StorageBackend, frequency: str) -> tuple[bool, str | None]:
    """Return ``(active, cas_version)`` for ``_dirty_overflow_{frequency}.json`` with 0 listings.

    Normal steady state (file absent or ``active=False``) returns ``(False, None)`` from a single
    version-checked metadata check without issuing ``read_bytes`` when absent.
    """
    key = dirty_overflow_key(frequency)
    cache_key = (type(backend).__name__, backend.locator, frequency)
    with _cold_store_list_cache_lock:
        cached = _dirty_overflow_cache.get(cache_key)
    try:
        current_version = _summary_version_token(backend, key)
    except FileNotFoundError:
        with _cold_store_list_cache_lock:
            _dirty_overflow_cache.pop(cache_key, None)
        return False, None
    if (
        cached is not None
        and cached[0] is not None
        and not cached[1]
        and current_version is not None
        and current_version == cached[0]
    ):
        return False, None
    try:
        raw, token = backend.read_bytes_with_version_token(key)
    except FileNotFoundError:
        with _cold_store_list_cache_lock:
            _dirty_overflow_cache.pop(cache_key, None)
        return False, None
    active = True
    try:
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict) and isinstance(parsed.get("active"), bool):
            active = parsed["active"]
    except (UnicodeDecodeError, json.JSONDecodeError):
        active = True
    if not active:
        with _cold_store_list_cache_lock:
            if token is not None:
                _dirty_overflow_cache[cache_key] = (token, False)
            else:
                _dirty_overflow_cache.pop(cache_key, None)
        return False, None
    cas_version: str | None = None
    if backend.version_token_matches_cas:
        cas_version = token
    elif (cas := backend.cas_writer()) is not None:
        try:
            _, cas_version = cas.read_bytes_with_version(key)
        except FileNotFoundError:
            with _cold_store_list_cache_lock:
                _dirty_overflow_cache.pop(cache_key, None)
            return False, None
    return True, cas_version


def clear_dirty_overflow_if_empty(
    backend: StorageBackend, frequency: str, expected_version: str | None
) -> bool:
    """Deactivate ``_dirty_overflow_{frequency}.json`` via CAS iff ``dirty/`` is empty."""
    if backend.list_entries(dirty_summary_prefix(frequency)):
        return False
    key = dirty_overflow_key(frequency)
    payload = json.dumps(
        {"active": False, "nonce": uuid.uuid4().hex}, separators=(",", ":")
    ).encode("utf-8")
    cas = backend.cas_writer()
    if cas is not None and expected_version is not None:
        try:
            cas.write_bytes_if_match(key, payload, expected_version)
        except StorageWriteConflictError:
            logger.debug("dirty_overflow_clear_cas_conflict", extra={"frequency": frequency})
            return False
    else:
        backend.write_bytes(key, payload)
    cache_key = (type(backend).__name__, backend.locator, frequency)
    with _cold_store_list_cache_lock:
        _dirty_overflow_cache.pop(cache_key, None)
    return True


def mark_consolidated_scope_dirty(backend: StorageBackend, slug: str, frequency: str) -> None:
    """Invalidate ``(slug, frequency)`` in-process and record a dirty token in the manifest.

    Falls back to ``_dirty_overflow_{frequency}.json`` + a legacy marker only if CAS retries
    exhaust, so steady-state readers never list ``dirty/{frequency}/``.
    """
    _invalidate_scope_summary_cache(slug, frequency)
    series_key = f"{slug}_{frequency}"
    token = uuid.uuid4().hex
    if not write_consolidated_summary_manifest(
        backend,
        frequency,
        ConsolidatedSummaryPatch(mark_dirty={series_key: token}),
    ):
        _write_dirty_overflow(backend, frequency, slug)


def mark_consolidated_summary_dirty(backend: StorageBackend, series: SeriesId) -> None:
    """Publish a cross-replica invalidation token for ``series``."""
    mark_consolidated_scope_dirty(backend, series.slug, series.frequency)


_SUMMARY_REFRESH_ERRORS: tuple[type[Exception], ...] = (
    *STORE_IO_ERRORS_BASE,
    RuntimeError,
    ValueError,
)


def _flush_consolidated_summary_batch(
    backend: StorageBackend,
    series_list: Sequence[SeriesId],
    *,
    refresher: _SummaryRefresher | None = None,
) -> None:
    if not series_list:
        return
    if refresher is None:
        for series in series_list:
            mark_consolidated_summary_dirty(backend, series)
        return
    try:
        ok = refresher(backend, series_list)
    except _SUMMARY_REFRESH_ERRORS as exc:
        logger.warning(
            "consolidated_summary_write_refresh_failed",
            extra={"count": len(series_list), "error": str(exc)},
        )
        ok = False
    if not ok:
        for series in series_list:
            mark_consolidated_summary_dirty(backend, series)


@contextmanager
def batch_consolidated_summary_updates(
    backend: StorageBackend,
    *,
    chunk_size: int = _SUMMARY_BATCH_CHUNK_SIZE,
    refresher: _SummaryRefresher | None = None,
) -> Iterator[None]:
    """Coalesce multi-series shard writes in this context into bounded CAS manifest commits."""
    batch_key = (type(backend).__name__, backend.locator)
    current = _ACTIVE_SUMMARY_BATCHES.get()
    existing = None if current is None else current.get(batch_key)
    token: contextvars.Token[dict[tuple[str, str], _SummaryBatchBuffer] | None] | None
    if existing is None:
        buf = _SummaryBatchBuffer(
            depth=1, chunk_size=max(chunk_size, 1), series={}, refresher=refresher
        )
        updated = {} if current is None else dict(current)
        updated[batch_key] = buf
        token = _ACTIVE_SUMMARY_BATCHES.set(updated)
    else:
        with existing.lock:
            existing.depth += 1
            if existing.refresher is None and refresher is not None:
                existing.refresher = refresher
        buf = existing
        token = None
    try:
        yield
    finally:
        pending: list[SeriesId] = []
        active_refresher: _SummaryRefresher | None = None
        with buf.lock:
            buf.depth -= 1
            if buf.depth == 0:
                pending = list(buf.series.values())
                buf.series.clear()
                active_refresher = buf.refresher
        if token is not None:
            _ACTIVE_SUMMARY_BATCHES.reset(token)
        if pending:
            _flush_consolidated_summary_batch(backend, pending, refresher=active_refresher)


def _on_cold_shards_written(
    backend: StorageBackend,
    series: SeriesId,
    *,
    include_compacts: bool = False,
    refresher: _SummaryRefresher | None = None,
) -> None:
    """Invalidate in-process cold-store caches and update the consolidated manifest."""
    _invalidate_cold_store_list_cache(series, include_compacts=include_compacts)
    active = _ACTIVE_SUMMARY_BATCHES.get()
    buf = None if active is None else active.get((type(backend).__name__, backend.locator))
    chunk_to_flush: list[SeriesId] = []
    active_refresher = refresher
    if buf is not None:
        with buf.lock:
            if buf.refresher is None and refresher is not None:
                buf.refresher = refresher
            buf.series[series.coverage_key] = series
            if len(buf.series) >= buf.chunk_size:
                chunk_to_flush = list(buf.series.values())
                buf.series.clear()
                active_refresher = buf.refresher or refresher
            else:
                return
    if chunk_to_flush:
        _flush_consolidated_summary_batch(backend, chunk_to_flush, refresher=active_refresher)
        return
    _flush_consolidated_summary_batch(backend, (series,), refresher=refresher)


def _manifest_dirty_token_key(frequency: str, series_key: str, token: str) -> str:
    return f"{_MANIFEST_DIRTY_MARKER_PREFIX}{frequency}:{series_key}:{token}"


def _parse_manifest_dirty_token_key(marker: str) -> tuple[str, str, str] | None:
    if not marker.startswith(_MANIFEST_DIRTY_MARKER_PREFIX):
        return None
    rest = marker[len(_MANIFEST_DIRTY_MARKER_PREFIX) :]
    freq, sep1, tail = rest.partition(":")
    if not sep1:
        return None
    series_key, sep2, token = tail.rpartition(":")
    if not sep2 or not series_key or not token:
        return None
    return freq, series_key, token


def list_dirty_consolidated_scopes(
    backend: StorageBackend, frequency: str
) -> dict[str, tuple[str, ...]]:
    """Return ``{sid: (marker_key, ...)}`` for pending dirty entries in manifest and overflow."""
    by_sid: dict[str, list[str]] = {}
    manifest = read_consolidated_summary_manifest(backend, frequency)
    suffix = f"_{frequency}"
    for series_key, token in manifest.dirty.items():
        if series_key.endswith(suffix):
            sid = series_key[: -len(suffix)]
            if sid:
                by_sid.setdefault(sid, []).append(
                    _manifest_dirty_token_key(frequency, series_key, token)
                )
    for key in backend.list_entries(dirty_summary_prefix(frequency)):
        leaf = key.rsplit("/", 1)[-1]
        sid, sep, _token = leaf.rpartition(".")
        if sep and sid:
            by_sid.setdefault(sid, []).append(key)
    return {sid: tuple(keys) for sid, keys in by_sid.items()}


def clear_dirty_consolidated_markers(backend: StorageBackend, marker_keys: Iterable[str]) -> None:
    """Clear consumed dirty tokens (in-manifest CAS token checks and legacy marker files)."""
    keys = list(dict.fromkeys(marker_keys))
    if not keys:
        return
    manifest_clears: dict[str, dict[str, str]] = {}
    file_keys: list[str] = []
    for key in keys:
        parsed = _parse_manifest_dirty_token_key(key)
        if parsed is not None:
            freq, series_key, token = parsed
            manifest_clears.setdefault(freq, {})[series_key] = token
        else:
            file_keys.append(key)
    for freq, clear_map in manifest_clears.items():
        write_consolidated_summary_manifest(
            backend, freq, ConsolidatedSummaryPatch(clear_dirty=clear_map)
        )
    if not file_keys:
        return
    if len(file_keys) == 1:
        backend.delete(file_keys[0])
        return
    workers = min(object_store_bulk_workers(backend, BLOB_LISTING_MAX_WORKERS), len(file_keys))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(backend.delete, file_keys))


def _summary_version_token(backend: StorageBackend, key: str) -> str | None:
    return backend.version_token(key)


def _sleep_summary_cas_conflict(
    attempt: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Apply bounded jittered backoff between CAS retries on summary index writes."""
    sleep_cas_conflict(attempt, backoff_seconds=_SUMMARY_CAS_BACKOFF_SECONDS, sleep=sleep)


def _months_to_runs(months: tuple[tuple[int, int], ...]) -> list[list[int]]:
    """Run-length encode sorted ``(year, month)`` tuples as ``[[y1, m1, y2, m2], ...]``."""
    if not months:
        return []
    runs: list[list[int]] = []
    start_y, start_m = months[0]
    prev_y, prev_m = start_y, start_m
    for year, month in months[1:]:
        expected_y, expected_m = (prev_y + 1, 1) if prev_m == 12 else (prev_y, prev_m + 1)
        if (year, month) == (expected_y, expected_m):
            prev_y, prev_m = year, month
        else:
            runs.append([start_y, start_m, prev_y, prev_m])
            start_y, start_m = year, month
            prev_y, prev_m = year, month
    runs.append([start_y, start_m, prev_y, prev_m])
    return runs


_SUMMARY_MANIFEST_MAX_VERSION = 3

# Pre-allocated (year, month) table covering realistic market history (1900..2100) so decoding
# thousands of run-length-encoded summary entries slices cached tuples instead of allocating
# millions of fresh 2-tuples per decode.
_MONTH_TABLE_START_YEAR = 1900
_MONTH_TABLE_END_YEAR = 2100
_MONTH_TABLE: tuple[tuple[int, int], ...] = tuple(
    (year, month)
    for year in range(_MONTH_TABLE_START_YEAR, _MONTH_TABLE_END_YEAR + 1)
    for month in range(1, 13)
)


def _runs_to_months(runs: Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    """Expand ``[[y1, m1, y2, m2], ...]`` back into sorted ``(year, month)`` tuples."""
    if not runs:
        return ()
    if len(runs) == 1:
        run = runs[0]
        if len(run) != 4:
            raise ValueError(f"invalid month run length: {len(run)}")
        y1, m1, y2, m2 = int(run[0]), int(run[1]), int(run[2]), int(run[3])
        if not (1 <= m1 <= 12 and 1 <= m2 <= 12 and (y1, m1) <= (y2, m2)):
            raise ValueError(f"invalid month run bounds: {(y1, m1, y2, m2)!r}")
        if _MONTH_TABLE_START_YEAR <= y1 and y2 <= _MONTH_TABLE_END_YEAR:
            lo = (y1 - _MONTH_TABLE_START_YEAR) * 12 + (m1 - 1)
            hi = (y2 - _MONTH_TABLE_START_YEAR) * 12 + m2
            return _MONTH_TABLE[lo:hi]
    months: list[tuple[int, int]] = []
    for run in runs:
        if len(run) != 4:
            raise ValueError(f"invalid month run length: {len(run)}")
        y1, m1, y2, m2 = int(run[0]), int(run[1]), int(run[2]), int(run[3])
        if not (1 <= m1 <= 12 and 1 <= m2 <= 12 and (y1, m1) <= (y2, m2)):
            raise ValueError(f"invalid month run bounds: {(y1, m1, y2, m2)!r}")
        if _MONTH_TABLE_START_YEAR <= y1 and y2 <= _MONTH_TABLE_END_YEAR:
            lo = (y1 - _MONTH_TABLE_START_YEAR) * 12 + (m1 - 1)
            hi = (y2 - _MONTH_TABLE_START_YEAR) * 12 + m2
            months.extend(_MONTH_TABLE[lo:hi])
        else:
            cur_y, cur_m = y1, m1
            while (cur_y, cur_m) <= (y2, m2):
                months.append((cur_y, cur_m))
                cur_y, cur_m = (cur_y + 1, 1) if cur_m == 12 else (cur_y, cur_m + 1)
    return tuple(months)


def _decode_summary_manifest(raw: bytes, *, summary_key: str = "") -> ConsolidatedSummaryManifest:
    try:
        payload = json.loads(raw)
        raw_version = payload["version"]
        version = parse_manifest_version(raw_version)
        newer_version = higher_manifest_version(version, _SUMMARY_MANIFEST_MAX_VERSION)
        if newer_version is not None:
            logger.warning(
                "consolidated_summary_unsupported_version",
                extra={
                    "key": summary_key,
                    "version": newer_version,
                    "max_supported_version": _SUMMARY_MANIFEST_MAX_VERSION,
                },
            )
            return ConsolidatedSummaryManifest(
                entries={},
                absent=frozenset(),
                dirty={},
                complete=False,
                legacy_format=False,
                exists=False,
                unsupported_version=newer_version,
            )
        if version not in (1, 2, 3):
            logger.warning(
                "consolidated_summary_unsupported_version",
                extra={
                    "key": summary_key,
                    "version": raw_version,
                    "max_supported_version": _SUMMARY_MANIFEST_MAX_VERSION,
                },
            )
            return _ABSENT_SUMMARY_MANIFEST
        decoded: dict[str, ConsolidatedCoverageSummary] = {}
        for series_key, item in payload["entries"].items():
            if version == 1:
                epoch_val, digest, months_raw, bar_start_s, bar_end_s, first_s, last_s = item
                covered_months = tuple((int(y), int(m)) for y, m in months_raw)
                newest_key: str | None = None
                settled_digest: str | None = None
                settled_months: tuple[tuple[int, int], ...] | None = None
            else:
                epoch_val, digest, runs_raw, bar_start_s, bar_end_s, first_s, last_s = item[:7]
                covered_months = _runs_to_months(runs_raw)
                if len(item) == 10:
                    newest_key = None if item[7] is None else str(item[7])
                    settled_digest = None if item[8] is None else str(item[8])
                    settled_months = None if item[9] is None else _runs_to_months(item[9])
                elif len(item) == 7:
                    newest_key = None
                    settled_digest = None
                    settled_months = None
                else:
                    raise ValueError(f"unexpected summary tuple length {len(item)}")
            decoded[series_key] = ConsolidatedCoverageSummary(
                epoch=epoch_val,
                listing_digest=str(digest),
                covered_months=covered_months,
                bar_start=date.fromisoformat(bar_start_s),
                bar_end=date.fromisoformat(bar_end_s),
                first_bar=date.fromisoformat(first_s),
                last_bar=date.fromisoformat(last_s),
                newest_key=newest_key,
                settled_digest=settled_digest,
                settled_months=settled_months,
            )
        complete = False
        absent: frozenset[str] = frozenset()
        dirty: dict[str, str] = {}
        if version == 3:
            complete = payload.get("complete") is True
            raw_absent = payload.get("absent", [])
            if not isinstance(raw_absent, list):
                raise ValueError("v3 summary absent must be a list")
            absent = frozenset(str(k) for k in raw_absent)
            raw_dirty = payload.get("dirty", {})
            if not isinstance(raw_dirty, dict):
                raise ValueError("v3 summary dirty must be a dict")
            dirty = {str(k): str(v) for k, v in raw_dirty.items()}
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning(
            "consolidated_summary_decode_failed",
            extra={"key": summary_key, "error": str(exc)},
        )
        return _ABSENT_SUMMARY_MANIFEST
    return ConsolidatedSummaryManifest(
        entries=decoded,
        absent=absent,
        dirty=dirty,
        complete=complete,
        legacy_format=version in (1, 2),
        exists=True,
    )


def _decode_summary_payload(
    raw: bytes, *, summary_key: str = ""
) -> dict[str, ConsolidatedCoverageSummary]:
    return dict(_decode_summary_manifest(raw, summary_key=summary_key).entries)


def _encode_summary_entry(summary: ConsolidatedCoverageSummary) -> list[object]:
    base: list[object] = [
        summary.epoch,
        summary.listing_digest,
        _months_to_runs(summary.covered_months),
        summary.bar_start.isoformat(),
        summary.bar_end.isoformat(),
        summary.first_bar.isoformat(),
        summary.last_bar.isoformat(),
    ]
    if (
        summary.newest_key is not None
        and summary.settled_digest is not None
        and summary.settled_months is not None
    ):
        base.extend(
            [
                summary.newest_key,
                summary.settled_digest,
                _months_to_runs(summary.settled_months),
            ]
        )
    return base


def _encode_summary_manifest(manifest: ConsolidatedSummaryManifest) -> bytes:
    payload: dict[str, object] = {
        "version": 3,
        "complete": manifest.complete,
        "entries": {
            series_key: _encode_summary_entry(s) for series_key, s in manifest.entries.items()
        },
    }
    if manifest.absent and not manifest.complete:
        payload["absent"] = sorted(manifest.absent)
    if manifest.dirty:
        payload["dirty"] = dict(manifest.dirty)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _encode_summary_payload(entries: Mapping[str, ConsolidatedCoverageSummary]) -> bytes:
    return _encode_summary_manifest(
        ConsolidatedSummaryManifest(entries=entries, complete=False, exists=True)
    )


def read_consolidated_summary_manifest(
    backend: StorageBackend, frequency: str
) -> ConsolidatedSummaryManifest:
    """Read the per-frequency v3 bar-coverage manifest, version-checked across replicas."""
    key = _summary_index_key(frequency)
    cache_key = (type(backend).__name__, backend.locator, frequency)
    with _cold_store_list_cache_lock:
        cached = _shard_summary_cache.get(cache_key)
    if cached is not None:
        cached_version, cached_manifest = cached
        if cached_version is not None:
            try:
                current_version = _summary_version_token(backend, key)
            except FileNotFoundError:
                logger.debug("consolidated_summary_absent", extra={"frequency": frequency})
                with _cold_store_list_cache_lock:
                    _shard_summary_cache.pop(cache_key, None)
                return _ABSENT_SUMMARY_MANIFEST
            if current_version is not None and current_version == cached_version:
                return cached_manifest
    with _cold_store_list_cache_lock:
        flight = _shard_summary_flights.setdefault(cache_key, threading.Lock())
    with flight:
        with _cold_store_list_cache_lock:
            cached_after = _shard_summary_cache.get(cache_key)
        if cached_after is not None:
            cached_version, cached_manifest = cached_after
            if cached_version is not None:
                try:
                    current_version = _summary_version_token(backend, key)
                except FileNotFoundError:
                    logger.debug("consolidated_summary_absent", extra={"frequency": frequency})
                    with _cold_store_list_cache_lock:
                        _shard_summary_cache.pop(cache_key, None)
                    return _ABSENT_SUMMARY_MANIFEST
                if current_version is not None and current_version == cached_version:
                    return cached_manifest
        try:
            raw, version = backend.read_bytes_with_version_token(key)
        except FileNotFoundError:
            logger.debug("consolidated_summary_absent", extra={"frequency": frequency})
            with _cold_store_list_cache_lock:
                _shard_summary_cache.pop(cache_key, None)
            return _ABSENT_SUMMARY_MANIFEST
        decoded = _decode_summary_manifest(raw, summary_key=key)
        with _cold_store_list_cache_lock:
            if version is not None and (decoded.exists or decoded.unsupported_version is not None):
                _shard_summary_cache[cache_key] = (version, decoded)
            else:
                _shard_summary_cache.pop(cache_key, None)
        return decoded


def read_consolidated_summary(
    backend: StorageBackend, frequency: str
) -> dict[str, ConsolidatedCoverageSummary]:
    """Read the per-frequency bulk bar-coverage summary entries, version-checked across replicas."""
    return dict(read_consolidated_summary_manifest(backend, frequency).entries)


def _token_clears_dirty(dirty: Mapping[str, str], series_key: str, observed: str | None) -> bool:
    return observed is not None and dirty.get(series_key) == observed


def _apply_dirty_and_absent(
    entries: Mapping[str, ConsolidatedCoverageSummary],
    dirty: dict[str, str],
    absent: set[str],
    patch: ConsolidatedSummaryPatch,
    *,
    complete: bool,
) -> None:
    for series_key, observed in patch.clear_dirty.items():
        if _token_clears_dirty(dirty, series_key, observed):
            dirty.pop(series_key, None)
    for series_key, token in patch.mark_dirty.items():
        dirty[series_key] = token
        absent.discard(series_key)
    if complete:
        absent.clear()
        return
    for series_key in patch.add_absent:
        if series_key not in entries and series_key not in dirty:
            absent.add(series_key)


def _merge_summary_manifest(
    prior: ConsolidatedSummaryManifest,
    patch: ConsolidatedSummaryPatch,
) -> ConsolidatedSummaryManifest:
    """Apply ``patch`` monotonically onto ``prior``."""
    entries = dict(prior.entries)
    absent = set(prior.absent)
    dirty = dict(prior.dirty)
    complete = prior.complete if patch.set_complete is None else patch.set_complete
    expected = patch.expected_prior_entries

    for removed in patch.removals:
        if (
            expected is not None
            and removed in expected
            and prior.entries.get(removed) != expected[removed]
        ):
            continue
        token_matches = _token_clears_dirty(dirty, removed, patch.clear_dirty.get(removed))
        if token_matches:
            dirty.pop(removed, None)
        if removed not in dirty and (
            token_matches or not patch.bootstrap_entries_only or removed in patch.upgrade_entries
        ):
            entries.pop(removed, None)

    for series_key, summary in patch.updates.items():
        if (
            expected is not None
            and series_key in expected
            and prior.entries.get(series_key) != expected[series_key]
        ):
            continue
        token_matches = _token_clears_dirty(dirty, series_key, patch.clear_dirty.get(series_key))
        if token_matches:
            dirty.pop(series_key, None)
        can_write = series_key not in dirty and (
            not patch.bootstrap_entries_only
            or series_key not in entries
            or series_key in patch.upgrade_entries
            or token_matches
        )
        if can_write:
            entries[series_key] = summary
            absent.discard(series_key)

    _apply_dirty_and_absent(entries, dirty, absent, patch, complete=complete)

    return ConsolidatedSummaryManifest(
        entries=entries,
        absent=frozenset(absent),
        dirty=dirty,
        complete=complete,
        legacy_format=False,
        exists=True,
    )


def write_consolidated_summary_manifest(
    backend: StorageBackend,
    frequency: str,
    patch: ConsolidatedSummaryPatch,
    *,
    on_conflict: Callable[[int], None] | None = None,
) -> bool:
    """Monotonically CAS-merge ``patch`` into ``_summary_{frequency}.json``."""
    if patch.is_empty:
        return True
    key = _summary_index_key(frequency)
    cache_key = (type(backend).__name__, backend.locator, frequency)
    latest_manifest: ConsolidatedSummaryManifest = _ABSENT_SUMMARY_MANIFEST

    def _merge(raw: bytes | None) -> bytes:
        nonlocal latest_manifest
        prior = (
            _ABSENT_SUMMARY_MANIFEST
            if raw is None
            else _decode_summary_manifest(raw, summary_key=key)
        )
        if prior.unsupported_version is not None:
            raise UnsupportedManifestVersionError(
                key, prior.unsupported_version, _SUMMARY_MANIFEST_MAX_VERSION
            )
        latest_manifest = _merge_summary_manifest(prior, patch)
        return _encode_summary_manifest(latest_manifest)

    try:
        committed = merge_json_bytes_with_version(
            backend,
            key,
            _merge,
            max_attempts=_SUMMARY_CAS_MAX_ATTEMPTS,
            on_conflict=_sleep_summary_cas_conflict if on_conflict is None else on_conflict,
        )
    except UnsupportedManifestVersionError as exc:
        logger.warning(
            "consolidated_summary_write_refused_newer_version",
            extra={
                "frequency": frequency,
                "key": key,
                "version": exc.found_version,
                "max_supported_version": exc.max_supported_version,
            },
        )
        return False
    if committed is None:
        logger.warning(
            "consolidated_summary_cas_exhausted",
            extra={"frequency": frequency, "key": key, "max_attempts": _SUMMARY_CAS_MAX_ATTEMPTS},
        )
        return False
    _merged_bytes, cas_version = committed
    version = post_write_version_token(backend, key, cas_version)
    with _cold_store_list_cache_lock:
        if version is not None:
            _shard_summary_cache[cache_key] = (version, latest_manifest)
        else:
            _shard_summary_cache.pop(cache_key, None)
    return True


def write_consolidated_summary(
    backend: StorageBackend,
    frequency: str,
    updates: Mapping[str, ConsolidatedCoverageSummary],
    *,
    removals: Iterable[str] = (),
    on_conflict: Callable[[int], None] | None = None,
) -> bool:
    """Merge ``updates`` and ``removals`` into the per-frequency bulk summary (CAS when able).

    Returns ``True`` when nothing needed persisting or the write committed cleanly, ``False`` if
    CAS contention exhausted retries.
    """
    return write_consolidated_summary_manifest(
        backend,
        frequency,
        ConsolidatedSummaryPatch(updates=updates, removals=tuple(removals)),
        on_conflict=on_conflict,
    )


@contextmanager
def override_cold_store_backend(backend: StorageBackend) -> Iterator[None]:
    """Temporarily direct cold-store reads and writes to ``backend``."""
    token = _COLD_STORE_BACKEND_OVERRIDE.set(backend)
    _invalidate_cold_store_list_cache()
    try:
        yield
    finally:
        _COLD_STORE_BACKEND_OVERRIDE.reset(token)
        _invalidate_cold_store_list_cache()
