"""Durable cross-run cache of Polymarket contract bars (the per-job scratch cache is wiped).

Keys depend on ``(instrument_id, frequency)`` only, never the backtest window:

- ``bar/polymarket_durable/{source_version}/{slug}_{freq}.{version_id}.parquet``: immutable
  bars, ``version_id`` = SHA-256 of the bytes; nothing is ever deleted.
- ``.../{slug}_{freq}.coverage.json``: POINTER with the exact ``[fetched_start, fetched_end)``
  and ``version_id`` (a pointer without one reads ``{slug}_{freq}.parquet``).

An entry serves a request iff it contains it (:meth:`DurableCoverage.covers`). Each write
records exactly the window passed and replaces the entry (no merging). The CALLER must pass
only a PROVABLY-FINAL window: until ``spec.expiry <= now - BAR_COMPLETENESS_LAG``,
``_materialize_polymarket_bars`` clamps the end to ``now - BAR_COMPLETENESS_LAG`` and filters
the bars, else a lagging tail would be stamped as full coverage and served stale.

Write order: bars first, pointer second, so coverage never points at a missing file. Single
writer per contract key assumed (the trusted parent).

Single-backend functions take ONE ``StorageBackend`` and never call
``get_storage_backend()``. :class:`TieredDurableCache` orders them (disk under
``RIVUS_DATA_ROOT``, then S3): reads take the FIRST tier whose own coverage covers the window
(never mixing tiers), a lower-tier hit back-fills higher tiers, writes fan out to all.
"""

from __future__ import annotations

import contextvars
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List

import pandas as pd

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.contracts.rivus_constant import BLOB_LISTING_MAX_WORKERS
from rivus.core.infra.process.state import ProcessCache, ProcessMap
from rivus.core.infra.storage.versioned_manifest import (
    UnsupportedManifestVersionError,
    VersionedManifestCache,
    higher_manifest_version,
    parse_manifest_version,
    read_versioned_manifest,
    write_versioned_manifest,
)
from rivus.core.market_data.bars.frame_conversion import df_to_bars
from rivus.core.market_data.bars.instrument_integrity import assert_bars_match_instrument
from rivus.core.market_data.paths import get_rivus_data_root, get_storage_backend
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.prediction_markets.constant import (
    PREDICTION_FREQUENCY_DELTAS,
    TRADE_BAR_SOURCE_VERSION,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.market_data.client import Bar

_VERSION_ID_PATTERN = re.compile(r"[0-9a-f]{64}")
_DURABLE_FREQ_RE = re.compile(r"^[A-Za-z0-9]+$")
_DURABLE_COVERAGE_FREQ_RE = re.compile(r"_(?P<freq>[0-9]+[a-z]+)\.coverage\.json$")
_DURABLE_PREFIX = f"bar/polymarket_durable/{TRADE_BAR_SOURCE_VERSION}"
logger = logging.getLogger(__name__)
_DURABLE_LIST_TTL_SECS = 300.0
_MAX_DURABLE_BUCKET_KEYS = 128
_MAX_DURABLE_BUCKET_TRAILING_CHARS = 5
_FAMILY_LIST_CACHE_MAX_ENTRIES = 256
_FAMILY_MIN_KEYS = 16
_ROLLING_FAMILY_STEM_RE = re.compile(r"^(.+-)\d{7,}$")
_DURABLE_INDEX_MAX_VERSION = 2
_CoverageIndexEntry = tuple[float, datetime, datetime, str | None]


class _LazyDurableIndexEntries(Mapping[str, _CoverageIndexEntry]):
    """Read-only on-demand view over decoded JSON ``entries`` of ``_coverage_index_{freq}.json``.

    Avoids eagerly parsing hundreds of thousands of ISO-8601 timestamps and version IDs at load
    time when a request only queries a small subset of contracts (e.g. 24 of 36k at 1m or 2.5k
    of 629k at 1s). Parsed entries are memoized thread-safely for the lifetime of the snapshot.
    """

    __slots__ = ("_lock", "_parsed", "_raw")

    def __init__(self, raw: dict[str, object]) -> None:
        self._raw = raw
        self._parsed: dict[str, _CoverageIndexEntry | None] = {}
        self._lock = threading.Lock()

    def _decode_entry(self, key: str) -> _CoverageIndexEntry | None:
        with self._lock:
            if key in self._parsed:
                return self._parsed[key]
        item = self._raw.get(key)
        if not isinstance(item, list) or len(item) != 4:
            with self._lock:
                self._parsed[key] = None
            return None
        modified, start_iso, end_iso, version_id = item
        try:
            entry: _CoverageIndexEntry = (
                float(modified),
                _parse_utc(str(start_iso)),
                _parse_utc(str(end_iso)),
                _checked_version_id(version_id),
            )
        except (TypeError, ValueError) as exc:
            logger.warning(
                "durable_coverage_index_entry_decode_failed",
                extra={"key": key, "error": str(exc)},
            )
            with self._lock:
                self._parsed[key] = None
            return None
        with self._lock:
            self._parsed[key] = entry
        return entry

    def is_corrupt(self, key: str) -> bool:
        return key in self._raw and self._decode_entry(key) is None

    def __getitem__(self, key: str) -> _CoverageIndexEntry:
        if key not in self._raw:
            raise KeyError(key)
        entry = self._decode_entry(key)
        if entry is None:
            raise KeyError(key)
        return entry

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or key not in self._raw:
            return False
        return self._decode_entry(key) is not None

    def __iter__(self) -> Iterator[str]:
        for key in self._raw:
            if isinstance(key, str) and self._decode_entry(key) is not None:
                yield key

    def __bool__(self) -> bool:
        return any(True for _ in self)

    def __len__(self) -> int:
        return sum(1 for _ in self)


def _entry_is_corrupt(entries: Mapping[str, _CoverageIndexEntry], key: str) -> bool:
    return isinstance(entries, _LazyDurableIndexEntries) and entries.is_corrupt(key)


@dataclass(frozen=True)
class _CachedFamilyListing:
    invalidation_seq: int
    listed_at: float
    entries: Mapping[str, float]


@dataclass(frozen=True)
class DurableCoverageIndex:
    """Immutable snapshot of ``_coverage_index_{frequency}.json`` entries."""

    entries: Mapping[str, _CoverageIndexEntry]
    complete: bool = False
    exists: bool = False
    unsupported_version: int | None = None


_ABSENT_DURABLE_INDEX = DurableCoverageIndex(entries={}, complete=False, exists=False)
_durable_list_cache: ProcessCache[tuple[str, str, str], dict[str, tuple[float, float | None]]] = (
    ProcessCache("rivus.adapters.polymarket.market_data.durable_bar_cache._durable_list_cache")
)
_durable_index_cache: ProcessCache[
    tuple[str, str, str], tuple[str | None, DurableCoverageIndex]
] = ProcessCache("rivus.adapters.polymarket.market_data.durable_bar_cache._durable_index_cache")
_durable_family_list_cache: ProcessCache[tuple[str, str, str], _CachedFamilyListing] = ProcessCache(
    "rivus.adapters.polymarket.market_data.durable_bar_cache._durable_family_list_cache"
)
_durable_cache_lock = threading.Lock()
_durable_index_store = VersionedManifestCache(_durable_index_cache, _durable_cache_lock)
_durable_list_flights: ProcessMap[tuple[str, str, str], threading.Lock] = ProcessMap()
_durable_list_active_flights: ProcessMap[tuple[str, str, str], bool] = ProcessMap()
_durable_invalidation_seq = 0


@dataclass(frozen=True)
class DurableCoverage:
    """The exact ``[fetched_start, fetched_end)`` window a durable write covers."""

    fetched_start: datetime
    fetched_end: datetime
    # None only for an entry written before versioning (its bars sit at the unversioned key).
    version_id: str | None = None

    def covers(self, requested_start: datetime, requested_end: datetime) -> bool:
        """True iff this coverage fully contains ``[requested_start, requested_end)``."""
        return self.fetched_start <= requested_start and self.fetched_end >= requested_end


@dataclass(frozen=True)
class TieredDurableCache:
    """An ordered set of durable backends: read preferred-tier-first, write to all.

    ``tiers`` is preference order (tier 0 = the embedded-disk tier, later tiers =
    the S3/cloud tier). Reads try each tier in turn and serve from the FIRST tier
    whose OWN coverage covers the requested window — a tier's coverage is never
    combined with another tier's bars. On a hit at a lower-preference tier, every
    higher-preference tier that missed is back-filled with the covering tier's
    FULL stored window so the next read resolves at the preferred (local) tier.
    Writes fan out to every tier (each parquet-before-coverage via
    :func:`write_durable_bars`), so a subsequent run at any tier can reuse.
    """

    tiers: "tuple[StorageBackend, ...]"

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("TieredDurableCache requires at least one tier")

    def read_covering(
        self,
        instrument_id: str,
        frequency: str,
        start: datetime,
        end: datetime,
    ) -> "tuple[int, List[Bar]] | None":
        """Serve ``[start, end)`` from the first tier whose coverage contains it.

        Returns ``(tier_index, bars)`` when some tier covers the window (``bars``
        may be empty — a covering tier with no bars inside the sub-window is the
        caller's exclude-and-warn zero-bars case, distinct from "no tier covered"),
        or ``None`` when no tier's coverage contains the window (the caller then
        fetches from the Data API). Back-fills every higher-preference tier that
        missed before returning, using the covering tier's full stored window.
        """
        missed: list[StorageBackend] = []
        for tier_index, backend in enumerate(self.tiers):
            coverage = read_durable_coverage(backend, instrument_id, frequency)
            if coverage is None or not coverage.covers(start, end):
                missed.append(backend)
                continue
            if missed:
                full_bars = _read_version_bars(
                    backend,
                    SeriesId(instrument_id, frequency),
                    coverage.version_id,
                    coverage.fetched_start,
                    coverage.fetched_end,
                )
                for stale in missed:
                    write_durable_bars(
                        stale,
                        SeriesId(instrument_id, frequency),
                        coverage.fetched_start,
                        coverage.fetched_end,
                        full_bars,
                    )
            bars = _read_version_bars(
                backend, SeriesId(instrument_id, frequency), coverage.version_id, start, end
            )
            return (tier_index, bars)
        return None

    def write_all(
        self,
        instrument_id: str,
        frequency: str,
        start: datetime,
        end: datetime,
        bars: "List[Bar]",
    ) -> None:
        """Write ``[start, end)`` bars to EVERY tier (parquet-before-coverage each)."""
        for backend in self.tiers:
            write_durable_bars(backend, SeriesId(instrument_id, frequency), start, end, bars)


def _durable_key(instrument_id: str, frequency: str, suffix: str) -> str:
    return f"{_DURABLE_PREFIX}/{SeriesId(instrument_id, frequency).coverage_key}{suffix}"


def _parquet_key(instrument_id: str, frequency: str, version_id: str | None) -> str:
    suffix = ".parquet" if version_id is None else f".{version_id}.parquet"
    return _durable_key(instrument_id, frequency, suffix)


def _coverage_key(instrument_id: str, frequency: str) -> str:
    return _durable_key(instrument_id, frequency, ".coverage.json")


def _coverage_index_key(frequency: str) -> str:
    if not _DURABLE_FREQ_RE.fullmatch(frequency):
        raise ValueError(f"invalid durable coverage frequency: {frequency!r}")
    return f"{_DURABLE_PREFIX}/_coverage_index_{frequency}.json"


def discover_durable_frequencies(backend: "StorageBackend") -> tuple[str, ...]:
    """List durable storage once to discover frequencies with stored coverage markers."""
    freqs: set[str] = set()
    for key in backend.list_keys(f"{_DURABLE_PREFIX}/"):
        match = _DURABLE_COVERAGE_FREQ_RE.search(key)
        if match is not None:
            freqs.add(match.group("freq"))
    return tuple(sorted(freqs))


def invalidate_durable_coverage_cache(
    backend: "StorageBackend | None" = None, frequency: str | None = None
) -> None:
    """Invalidate process-local durable coverage listing and index caches."""
    global _durable_invalidation_seq
    with _durable_cache_lock:
        _durable_invalidation_seq += 1
        if backend is None or frequency is None:
            _durable_list_cache.clear()
            _durable_index_cache.clear()
            _durable_family_list_cache.clear()
            for active_key in _durable_list_active_flights:
                _durable_list_active_flights[active_key] = True
            return
        backend_name = type(backend).__name__
        locator = backend.locator
        cache_key = (backend_name, locator, frequency)
        _durable_list_cache.pop(cache_key, None)
        _durable_index_cache.pop((backend_name, locator, _coverage_index_key(frequency)), None)
        stale_family_keys = [
            key
            for key in _durable_family_list_cache
            if key[0] == backend_name and key[1] == locator
        ]
        for stale_key in stale_family_keys:
            _durable_family_list_cache.pop(stale_key, None)
        if cache_key in _durable_list_active_flights:
            _durable_list_active_flights[cache_key] = True


_invalidate_durable_coverage_cache = invalidate_durable_coverage_cache


def _split_durable_prefixes(group: list[tuple[str, str]], durable_root: str) -> list[str]:
    """Partition ``(key, stem)`` pairs into tight listing prefixes without broad scans."""
    if len(group) == 1:
        return [group[0][0]]
    common = os.path.commonprefix([stem for _, stem in group])
    max_trailing = max(len(stem) - len(common) for _, stem in group)
    if (
        len(group) <= _MAX_DURABLE_BUCKET_KEYS
        and common
        and max_trailing <= _MAX_DURABLE_BUCKET_TRAILING_CHARS
        and (len(group) >= 4 or max_trailing <= 1)
    ):
        return [f"{durable_root}{common}"]
    split_idx = len(common)
    prefixes: list[str] = []
    children: dict[str, list[tuple[str, str]]] = {}
    for key, stem in group:
        if len(stem) == split_idx:
            prefixes.append(key)
        else:
            children.setdefault(stem[split_idx], []).append((key, stem))
    for ch in sorted(children):
        prefixes.extend(_split_durable_prefixes(children[ch], durable_root))
    return prefixes


def _scoped_durable_listing_prefixes(keys: Sequence[str], suffix: str) -> list[str]:
    """Minimal tight storage prefixes covering ``keys`` without listing ``_DURABLE_PREFIX``."""
    durable_root = f"{_DURABLE_PREFIX}/"
    root_len = len(durable_root)
    suffix_len = len(suffix)
    items = sorted((key, key[root_len:-suffix_len]) for key in keys)
    return _split_durable_prefixes(items, durable_root)


def _list_missing_durable_entries(
    backend: "StorageBackend",
    missing_keys: Sequence[str],
    frequency: str,
    max_workers: int,
) -> dict[str, float]:
    suffix = f"_{frequency}.coverage.json"
    prefixes = _scoped_durable_listing_prefixes(missing_keys, suffix)
    missing_set = set(missing_keys)
    listed: dict[str, float] = {}
    if len(prefixes) == 1:
        for key, modified in backend.list_entries(prefixes[0]).items():
            if key in missing_set:
                listed[key] = modified
        return listed
    workers = min(max(max_workers, 1), len(prefixes))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, backend.list_entries, prefix)
            for prefix in prefixes
        ]
        for future in futures:
            for key, modified in future.result().items():
                if key in missing_set:
                    listed[key] = modified
    return listed


def _durable_coverage_entries_for_keys(
    backend: "StorageBackend",
    target_keys: Sequence[str],
    frequency: str,
    *,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
) -> dict[str, float]:
    """``{coverage_key: last_modified}`` for ``target_keys`` via scoped listings + TTL cache."""
    unique_keys = list(dict.fromkeys(target_keys))
    if not unique_keys:
        return {}
    cache_key = (type(backend).__name__, backend.locator, frequency)
    with _durable_cache_lock:
        flight = _durable_list_flights.setdefault(cache_key, threading.Lock())
    with flight:
        with _durable_cache_lock:
            entry_map = _durable_list_cache.get(cache_key)
            now = time.monotonic()
            resolved: dict[str, float] = {}
            missing_keys: list[str] = []
            for key in unique_keys:
                hit = None if entry_map is None else entry_map.get(key)
                if hit is not None and now - hit[0] < _DURABLE_LIST_TTL_SECS:
                    if hit[1] is not None:
                        resolved[key] = hit[1]
                else:
                    missing_keys.append(key)
            if not missing_keys:
                return resolved
            _durable_list_active_flights[cache_key] = False
            seq_before = _durable_invalidation_seq
            listed_at = now
        completed = False
        listed_missing: dict[str, float] = {}
        try:
            listed_missing = _list_missing_durable_entries(
                backend, missing_keys, frequency, max_workers
            )
            completed = True
        finally:
            with _durable_cache_lock:
                invalidated = _durable_list_active_flights.pop(cache_key, True)
                if completed and not invalidated and _durable_invalidation_seq == seq_before:
                    cached_map = _durable_list_cache.setdefault(cache_key, {})
                    for cached_key, (ts, _) in list(cached_map.items()):
                        if listed_at - ts >= _DURABLE_LIST_TTL_SECS:
                            del cached_map[cached_key]
                    for key in missing_keys:
                        cached_map[key] = (listed_at, listed_missing.get(key))
        resolved.update(listed_missing)
        return resolved


def _decode_durable_index_state(raw: bytes) -> DurableCoverageIndex:
    try:
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            return _ABSENT_DURABLE_INDEX
        raw_version = payload.get("version")
        version = parse_manifest_version(raw_version)
        newer_version = higher_manifest_version(version, _DURABLE_INDEX_MAX_VERSION)
        if newer_version is not None:
            logger.warning(
                "durable_coverage_index_unsupported_version",
                extra={
                    "version": newer_version,
                    "max_supported_version": _DURABLE_INDEX_MAX_VERSION,
                },
            )
            return DurableCoverageIndex(
                entries={},
                complete=False,
                exists=False,
                unsupported_version=newer_version,
            )
        if version not in (1, 2):
            return _ABSENT_DURABLE_INDEX
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            return _ABSENT_DURABLE_INDEX
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        logger.warning("durable_coverage_index_decode_failed", extra={"error": str(exc)})
        return _ABSENT_DURABLE_INDEX
    complete = payload.get("complete") is True if version == 2 else False
    return DurableCoverageIndex(
        entries=_LazyDurableIndexEntries(raw_entries),
        complete=complete,
        exists=True,
    )


def _decode_durable_index(raw: bytes) -> dict[str, _CoverageIndexEntry]:
    return dict(_decode_durable_index_state(raw).entries)


def _encode_durable_index(
    entries: Mapping[str, _CoverageIndexEntry], *, complete: bool = False
) -> bytes:
    return json.dumps(
        {
            "version": 2,
            "complete": complete,
            "entries": {
                key: [
                    modified,
                    start.isoformat(),
                    end.isoformat(),
                    version_id,
                ]
                for key, (modified, start, end, version_id) in entries.items()
            },
        },
        separators=(",", ":"),
    ).encode("utf-8")


def _read_durable_index_state(backend: "StorageBackend", frequency: str) -> DurableCoverageIndex:
    return read_versioned_manifest(
        backend,
        _coverage_index_key(frequency),
        _durable_index_store,
        _decode_durable_index_state,
        absent=lambda: _ABSENT_DURABLE_INDEX,
    )


def _read_durable_index(
    backend: "StorageBackend", frequency: str
) -> dict[str, _CoverageIndexEntry]:
    return dict(_read_durable_index_state(backend, frequency).entries)


@dataclass(frozen=True)
class _DurableIndexPatch:
    updates: Mapping[str, _CoverageIndexEntry] = field(default_factory=dict)
    removals: tuple[str, ...] = ()
    set_complete: bool | None = None
    expected_prior_entries: Mapping[str, _CoverageIndexEntry | None] | None = None


def _write_durable_index(
    backend: "StorageBackend",
    frequency: str,
    patch: _DurableIndexPatch,
) -> DurableCoverageIndex:
    if not patch.updates and not patch.removals and patch.set_complete is None:
        return _read_durable_index_state(backend, frequency)
    index_key = _coverage_index_key(frequency)
    expected = patch.expected_prior_entries

    def _merge(raw: bytes | None) -> tuple[bytes, DurableCoverageIndex]:
        prior = _ABSENT_DURABLE_INDEX if raw is None else _decode_durable_index_state(raw)
        if prior.unsupported_version is not None:
            raise UnsupportedManifestVersionError(
                index_key, prior.unsupported_version, _DURABLE_INDEX_MAX_VERSION
            )
        merged = dict(prior.entries)
        for removed in patch.removals:
            if (
                expected is not None
                and removed in expected
                and prior.entries.get(removed) != expected[removed]
            ):
                continue
            merged.pop(removed, None)
        for key, value in patch.updates.items():
            if expected is not None and key in expected and prior.entries.get(key) != expected[key]:
                continue
            merged[key] = value
        complete = prior.complete if patch.set_complete is None else patch.set_complete
        state = DurableCoverageIndex(entries=merged, complete=complete, exists=True)
        return _encode_durable_index(merged, complete=complete), state

    try:
        committed = write_versioned_manifest(
            backend,
            index_key,
            _durable_index_store,
            _merge,
        )
    except UnsupportedManifestVersionError as exc:
        logger.warning(
            "durable_coverage_index_write_refused_newer_version",
            extra={
                "frequency": frequency,
                "key": index_key,
                "version": exc.found_version,
                "max_supported_version": exc.max_supported_version,
            },
        )
        return DurableCoverageIndex(
            entries={},
            complete=False,
            exists=False,
            unsupported_version=exc.found_version,
        )
    if committed is None:
        raise RuntimeError(f"CAS retries exhausted updating durable coverage index {index_key}")
    return committed


def _upsert_durable_index_entry(
    backend: "StorageBackend",
    frequency: str,
    coverage_key: str,
    coverage: "DurableCoverage",
) -> None:
    """Record a written contract's bounds in the persisted coverage index at write time.

    Keeps ``_coverage_index_{frequency}.json`` warm across newly ingested contracts without
    issuing directory listings on write, while overwriting same-second rewrites in place.
    """
    lm_reader = backend.last_modified_reader()
    modified = (
        lm_reader.last_modified(coverage_key).timestamp() if lm_reader is not None else time.time()
    )
    _write_durable_index(
        backend,
        frequency,
        _DurableIndexPatch(
            updates={
                coverage_key: (
                    modified,
                    coverage.fetched_start,
                    coverage.fetched_end,
                    coverage.version_id,
                )
            }
        ),
    )


def delete_durable_coverage(backend: "StorageBackend", instrument_id: str, frequency: str) -> None:
    """Delete a contract's durable coverage pointer and remove it from the coverage index."""
    coverage_key = _coverage_key(instrument_id, frequency)
    backend.delete(coverage_key)
    _invalidate_durable_coverage_cache(backend, frequency)
    state = _read_durable_index_state(backend, frequency)
    if state.exists and coverage_key in state.entries:
        _write_durable_index(backend, frequency, _DurableIndexPatch(removals=(coverage_key,)))


def _mtime_matches(indexed: float, listed: float) -> bool:
    """Match ``last_modified().timestamp()`` (us-rounded datetime) against raw ``st_mtime``."""
    return abs(indexed - listed) <= 1e-5


def seed_durable_coverage_index(
    backend: "StorageBackend",
    frequency: str,
    *,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
    dry_run: bool = False,
) -> DurableCoverageIndex:
    """Reconcile all ``_{frequency}.coverage.json`` pointers into a ``complete=True`` v2 index."""
    prior = _read_durable_index_state(backend, frequency)
    suffix = f"_{frequency}.coverage.json"
    prefix = f"{_DURABLE_PREFIX}/"
    listed_all = backend.list_entries(prefix)
    live_pointers = {key: modified for key, modified in listed_all.items() if key.endswith(suffix)}
    reconciled: dict[str, _CoverageIndexEntry] = {}
    to_fetch: list[tuple[str, float]] = []
    for key, modified in live_pointers.items():
        hit = prior.entries.get(key)
        if hit is not None and _mtime_matches(hit[0], modified):
            reconciled[key] = hit
        else:
            to_fetch.append((key, modified))
    if to_fetch:
        workers = min(max(max_workers, 1), len(to_fetch))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, _read_coverage_pointer, backend, k)
                for k, _ in to_fetch
            ]
            fetched = [future.result() for future in futures]
        for (key, modified), cov in zip(to_fetch, fetched, strict=True):
            if cov is not None:
                reconciled[key] = (
                    modified,
                    cov.fetched_start,
                    cov.fetched_end,
                    cov.version_id,
                )
    if dry_run:
        return DurableCoverageIndex(entries=reconciled, complete=True, exists=True)
    if prior.unsupported_version is not None:
        logger.warning(
            "durable_coverage_index_seed_refused_newer_version",
            extra={
                "frequency": frequency,
                "version": prior.unsupported_version,
                "max_supported_version": _DURABLE_INDEX_MAX_VERSION,
            },
        )
        return prior
    stale_removals = tuple(k for k in prior.entries if k not in live_pointers)
    expected_prior = {k: prior.entries.get(k) for k in {*reconciled, *stale_removals}}
    return _write_durable_index(
        backend,
        frequency,
        _DurableIndexPatch(
            updates=reconciled,
            removals=stale_removals,
            set_complete=True,
            expected_prior_entries=expected_prior,
        ),
    )


def _read_coverage_pointer(backend: "StorageBackend", key: str) -> "DurableCoverage | None":
    try:
        raw = backend.read_bytes(key)
    except FileNotFoundError:
        logger.debug("durable_coverage_pointer_absent", extra={"key": key})
        return None
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("source_version") != TRADE_BAR_SOURCE_VERSION:
        return None
    return DurableCoverage(
        fetched_start=_parse_utc(payload["fetched_start"]),
        fetched_end=_parse_utc(payload["fetched_end"]),
        version_id=_checked_version_id(payload.get("version_id")),
    )


def _resolve_missing_coverage_pointers(
    backend: "StorageBackend",
    frequency: str,
    missing: Sequence[tuple[str, str, float]],
    max_workers: int,
    *,
    skip_index_write: bool = False,
) -> "dict[str, DurableCoverage | None]":
    workers = min(max(max_workers, 1), len(missing))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _read_coverage_pointer, backend, item[1])
            for item in missing
        ]
        fetched = [future.result() for future in futures]
    resolved: dict[str, DurableCoverage | None] = {}
    updates: dict[str, _CoverageIndexEntry] = {}
    for (cid, key, modified), coverage in zip(missing, fetched, strict=True):
        resolved[cid] = coverage
        if coverage is not None:
            updates[key] = (
                modified,
                coverage.fetched_start,
                coverage.fetched_end,
                coverage.version_id,
            )
    if updates and not skip_index_write:
        _write_durable_index(backend, frequency, _DurableIndexPatch(updates=updates))
    return resolved


def read_durable_coverage_index(backend: "StorageBackend", frequency: str) -> DurableCoverageIndex:
    """Read ``_coverage_index_{frequency}.json`` through this module's version-checked cache."""
    return _read_durable_index_state(backend, frequency)


def _coverages_from_complete_index(
    backend: "StorageBackend",
    unique_ids: Sequence[str],
    key_by_id: Mapping[str, str],
    index: DurableCoverageIndex,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
) -> "dict[str, DurableCoverage | None]":
    out: dict[str, DurableCoverage | None] = {}
    corrupt_items: list[tuple[str, str]] = []
    for cid in unique_ids:
        key = key_by_id[cid]
        hit = index.entries.get(key)
        if hit is not None:
            out[cid] = DurableCoverage(
                fetched_start=hit[1],
                fetched_end=hit[2],
                version_id=hit[3],
            )
        elif _entry_is_corrupt(index.entries, key):
            corrupt_items.append((cid, key))
        else:
            out[cid] = None
    if corrupt_items:
        if len(corrupt_items) == 1:
            cid, key = corrupt_items[0]
            out[cid] = _read_coverage_pointer(backend, key)
        else:
            workers = min(max(max_workers, 1), len(corrupt_items))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        contextvars.copy_context().run, _read_coverage_pointer, backend, key
                    )
                    for _, key in corrupt_items
                ]
                for (cid, _), cov in zip(corrupt_items, futures, strict=True):
                    out[cid] = cov.result()
    return out


def read_durable_coverage_from_index(
    backend: "StorageBackend", instrument_id: str, frequency: str
) -> "DurableCoverage | None":
    """Read one contract's durable coverage from the complete v2 index, else its pointer."""
    index = _read_durable_index_state(backend, frequency)
    if index.complete:
        key = _coverage_key(instrument_id, frequency)
        hit = index.entries.get(key)
        if hit is not None:
            return DurableCoverage(
                fetched_start=hit[1],
                fetched_end=hit[2],
                version_id=hit[3],
            )
        if not _entry_is_corrupt(index.entries, key):
            return None
    return read_durable_coverage(backend, instrument_id, frequency)


def _family_prefix_of_coverage_key(key: str, frequency: str) -> str | None:
    root = f"{_DURABLE_PREFIX}/"
    suffix = f"_{frequency}.coverage.json"
    if not (key.startswith(root) and key.endswith(suffix)):
        return None
    stem = key[len(root) : -len(suffix)]
    match = _ROLLING_FAMILY_STEM_RE.match(stem)
    if match is None:
        return None
    return f"{root}{match.group(1)}"


def _list_family_prefix_cached(backend: "StorageBackend", prefix: str) -> Mapping[str, float]:
    cache_key = (type(backend).__name__, backend.locator, prefix)
    with _durable_cache_lock:
        seq_before = _durable_invalidation_seq
        now = time.monotonic()
        hit = _durable_family_list_cache.get(cache_key)
        if (
            hit is not None
            and hit.invalidation_seq == seq_before
            and now - hit.listed_at < _DURABLE_LIST_TTL_SECS
        ):
            return hit.entries
    listed = backend.list_entries(prefix)
    with _durable_cache_lock:
        if _durable_invalidation_seq == seq_before:
            if (
                len(_durable_family_list_cache) >= _FAMILY_LIST_CACHE_MAX_ENTRIES
                and cache_key not in _durable_family_list_cache
            ):
                _durable_family_list_cache.pop(next(iter(_durable_family_list_cache)), None)
            _durable_family_list_cache[cache_key] = _CachedFamilyListing(
                invalidation_seq=seq_before, listed_at=now, entries=listed
            )
    return listed


def _list_family_prefixes(
    backend: "StorageBackend", prefixes: Sequence[str], max_workers: int
) -> dict[str, float]:
    if not prefixes:
        return {}
    if len(prefixes) == 1:
        return dict(_list_family_prefix_cached(backend, prefixes[0]))
    workers = min(max(max_workers, 1), len(prefixes))
    merged: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _list_family_prefix_cached, backend, prefix)
            for prefix in prefixes
        ]
        for future in futures:
            merged.update(future.result())
    return merged


def _partition_family_contracts(
    unique_ids: Sequence[str], key_by_id: Mapping[str, str], frequency: str
) -> tuple[list[str], list[str], list[str]]:
    by_family: dict[str, list[str]] = {}
    fallback_ids: list[str] = []
    for cid in unique_ids:
        prefix = _family_prefix_of_coverage_key(key_by_id[cid], frequency)
        if prefix is None:
            fallback_ids.append(cid)
        else:
            by_family.setdefault(prefix, []).append(cid)
    family_prefixes: list[str] = []
    family_ids: list[str] = []
    for prefix, cids in by_family.items():
        if len(cids) >= _FAMILY_MIN_KEYS:
            family_prefixes.append(prefix)
            family_ids.extend(cids)
        else:
            fallback_ids.extend(cids)
    return family_prefixes, family_ids, fallback_ids


def read_durable_coverages_by_family(
    backend: "StorageBackend",
    contract_ids: Sequence[str],
    frequency: str,
    *,
    prefetched_index: "DurableCoverageIndex | None" = None,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
) -> "dict[str, DurableCoverage | None]":
    """Bulk coverage lookup from the complete v2 coverage index (zero listings), falling back
    to coarse family listings only while the index is unseeded (``complete=False``).
    """
    unique_ids = list(dict.fromkeys(contract_ids))
    if not unique_ids:
        return {}
    key_by_id = {cid: _coverage_key(cid, frequency) for cid in unique_ids}
    index_state = (
        prefetched_index
        if prefetched_index is not None
        else _read_durable_index_state(backend, frequency)
    )
    if index_state.complete:
        return _coverages_from_complete_index(
            backend, unique_ids, key_by_id, index_state, max_workers=max_workers
        )

    family_prefixes, family_ids, fallback_ids = _partition_family_contracts(
        unique_ids, key_by_id, frequency
    )
    result: dict[str, DurableCoverage | None] = {cid: None for cid in unique_ids}
    if fallback_ids:
        result.update(
            read_durable_coverages(backend, fallback_ids, frequency, max_workers=max_workers)
        )
    if not family_ids:
        return result

    listed = _list_family_prefixes(backend, family_prefixes, max_workers)
    present_ids = [cid for cid in family_ids if key_by_id[cid] in listed]
    if not present_ids:
        return result

    index = index_state.entries
    missing: list[tuple[str, str, float]] = []
    for cid in present_ids:
        key = key_by_id[cid]
        modified = listed[key]
        hit = index.get(key)
        if hit is not None and _mtime_matches(hit[0], modified):
            result[cid] = DurableCoverage(
                fetched_start=hit[1],
                fetched_end=hit[2],
                version_id=hit[3],
            )
        else:
            missing.append((cid, key, modified))
    if missing:
        result.update(
            _resolve_missing_coverage_pointers(
                backend,
                frequency,
                missing,
                max_workers,
                skip_index_write=index_state.unsupported_version is not None,
            )
        )
    return result


def read_durable_coverages(
    backend: "StorageBackend",
    contract_ids: Sequence[str],
    frequency: str,
    *,
    max_workers: int = BLOB_LISTING_MAX_WORKERS,
) -> "dict[str, DurableCoverage | None]":
    """Bulk coverage lookup for many contracts at ``frequency``.

    When ``_coverage_index_{frequency}.json`` is complete (``complete=True``), answers directly
    from the version-checked manifest with zero directory listings and zero pointer reads.
    Otherwise falls back to scoped listing + pointer reads for unseeded storage.
    """
    unique_ids = list(dict.fromkeys(contract_ids))
    if not unique_ids:
        return {}
    key_by_id = {cid: _coverage_key(cid, frequency) for cid in unique_ids}
    index_state = _read_durable_index_state(backend, frequency)
    if index_state.complete:
        return _coverages_from_complete_index(
            backend, unique_ids, key_by_id, index_state, max_workers=max_workers
        )

    listed = _durable_coverage_entries_for_keys(
        backend, list(key_by_id.values()), frequency, max_workers=max_workers
    )
    present_ids = [cid for cid, key in key_by_id.items() if key in listed]
    if not present_ids:
        return dict.fromkeys(unique_ids, None)

    index = index_state.entries
    result: dict[str, DurableCoverage | None] = {cid: None for cid in unique_ids}
    missing: list[tuple[str, str, float]] = []
    for cid in present_ids:
        key = key_by_id[cid]
        modified = listed[key]
        hit = index.get(key)
        if hit is not None and _mtime_matches(hit[0], modified):
            result[cid] = DurableCoverage(
                fetched_start=hit[1],
                fetched_end=hit[2],
                version_id=hit[3],
            )
        else:
            missing.append((cid, key, modified))

    if missing:
        result.update(
            _resolve_missing_coverage_pointers(
                backend,
                frequency,
                missing,
                max_workers,
                skip_index_write=index_state.unsupported_version is not None,
            )
        )
    return result


def read_durable_coverage(
    backend: "StorageBackend", instrument_id: str, frequency: str
) -> "DurableCoverage | None":
    """Return the recorded coverage for ``(instrument_id, frequency)``, or ``None``
    when nothing has been durably written yet for this key."""
    key = _coverage_key(instrument_id, frequency)
    if not backend.exists(key):
        return None
    payload = json.loads(backend.read_bytes(key).decode("utf-8"))
    if payload.get("source_version") != TRADE_BAR_SOURCE_VERSION:
        return None
    return DurableCoverage(
        fetched_start=_parse_utc(payload["fetched_start"]),
        fetched_end=_parse_utc(payload["fetched_end"]),
        version_id=_checked_version_id(payload.get("version_id")),
    )


def _checked_version_id(value: object) -> str | None:
    """The pointer's version id: ``None`` (entry written before versioning) or 64 hex characters."""
    if value is None:
        return None
    if not isinstance(value, str) or not _VERSION_ID_PATTERN.fullmatch(value):
        raise ValueError(f"durable pointer holds an invalid version_id: {value!r}")
    return value


def read_durable_bars(
    backend: "StorageBackend",
    instrument_id: str,
    frequency: str,
    start: datetime,
    end: datetime,
) -> "List[Bar]":
    """Read the durable parquet and filter to ``[start, end)``.

    Callers must have already confirmed coverage via :func:`read_durable_coverage`
    + :meth:`DurableCoverage.covers` — this performs no coverage check of its own,
    only the sub-window filter over whatever was durably written.
    """
    coverage = read_durable_coverage(backend, instrument_id, frequency)
    if coverage is None:
        raise FileNotFoundError(
            f"no durable coverage pointer for {instrument_id!r} @ {frequency!r}"
        )
    return _read_version_bars(
        backend, SeriesId(instrument_id, frequency), coverage.version_id, start, end
    )


def _read_version_bars(
    backend: "StorageBackend",
    series: SeriesId,
    version_id: str | None,
    start: datetime,
    end: datetime,
) -> "List[Bar]":
    """Bars of ONE named version in ``[start, end)``; immune to the pointer moving meanwhile."""
    raw = backend.read_bytes(_parquet_key(series.instrument_id, series.frequency, version_id))
    df = pd.read_parquet(io.BytesIO(raw), engine="pyarrow")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    bucket_delta = PREDICTION_FREQUENCY_DELTAS.get(series.frequency)
    if bucket_delta is None:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {series.frequency!r}")
    # Start-aligned bars: a bar belongs to ``[start, end)`` when its
    # interval START is >= start and its END/actionable instant is <= end.
    mask = (df["timestamp"] >= start) & ((df["timestamp"] + bucket_delta) <= end)
    df = df[mask]
    return df_to_bars(df, series.instrument_id)


def write_durable_bars(
    backend: "StorageBackend",
    series: SeriesId,
    start: datetime,
    end: datetime,
    bars: "List[Bar]",
) -> None:
    """Wholesale-replace the durable pointer for ``series`` with a new immutable version.

    Records ``[start, end)`` as the EXACT fetched window (never the full contract
    life — see module docstring).

    Raises:
        ValueError: ``bars`` is empty. A durable write always documents real
            fetched data, never a silent empty placeholder entry — an empty
            fetch must not be recorded as coverage (the caller excludes or fails;
            this cache never stores an empty promise).
        ValueError: Any bar is labelled for an instrument other than
            ``series.instrument_id``. The durable entry outlives every run that reads
            it, so a mislabeled bar written here becomes permanent
            cross-contamination — see
            :func:`~rivus.core.market_data.bars.instrument_integrity.assert_bars_match_instrument`.
    """
    instrument_id, frequency = series.instrument_id, series.frequency
    if not bars:
        raise ValueError(
            f"write_durable_bars requires at least one bar for {instrument_id!r} "
            f"@ {frequency!r} over {start.isoformat()}..{end.isoformat()} — an empty "
            "durable write would silently promise coverage for data that was never "
            "fetched."
        )
    assert_bars_match_instrument(bars, instrument_id, "write_durable_bars")
    raw = durable_parquet_bytes(bars)
    # The same SHA-256 version id the ensure step stamps; not imported from it (child-importable
    # module).
    version_id = hashlib.sha256(raw).hexdigest()
    # The versioned parquet first (immutable: the same content is the same key), the pointer
    # last — a reader checking the pointer can never observe a version whose bytes are missing.
    backend.write_bytes(_parquet_key(instrument_id, frequency, version_id), raw)

    coverage_payload = {
        "fetched_start": start.astimezone(timezone.utc).isoformat(),
        "fetched_end": end.astimezone(timezone.utc).isoformat(),
        "source_version": TRADE_BAR_SOURCE_VERSION,
        "version_id": version_id,
    }
    coverage_key = _coverage_key(instrument_id, frequency)
    start_utc = start.astimezone(timezone.utc)
    end_utc = end.astimezone(timezone.utc)
    backend.write_bytes(
        coverage_key,
        json.dumps(coverage_payload, sort_keys=True).encode("utf-8"),
    )
    _invalidate_durable_coverage_cache(backend, frequency)
    coverage = DurableCoverage(
        fetched_start=start_utc,
        fetched_end=end_utc,
        version_id=version_id,
    )
    _upsert_durable_index_entry(backend, frequency, coverage_key, coverage)


def durable_parquet_bytes(bars: "List[Bar]") -> bytes:
    """The parquet encoding of ``bars`` the durable store holds; its SHA-256 is the version id."""
    records = [
        {
            "instrument_id": bar.instrument_id,
            "timestamp": bar.timestamp,
            "open": str(bar.open),
            "high": str(bar.high),
            "low": str(bar.low),
            "close": str(bar.close),
            "volume": str(bar.volume),
        }
        for bar in bars
    ]
    buf = io.BytesIO()
    pd.DataFrame(records).to_parquet(buf, engine="pyarrow", index=False)
    return buf.getvalue()


def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 string to a UTC-aware datetime."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is timezone.utc:
        return parsed
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def default_durable_cache() -> TieredDurableCache:
    """Build the production two-tier durable cache.

    Tier 0 = an embedded-disk ``LocalStorageBackend`` rooted at
    :func:`get_rivus_data_root` (the ``/data`` EFS/Batch mount), tier 1 = the
    environment's durable store from :func:`get_storage_backend` (S3 in prod).

    Collapses to a SINGLE tier when :func:`get_storage_backend` already resolves
    to a ``LocalStorageBackend`` (dev, or the sandbox local backend): a separate disk tier
    would write the same class of physical path twice. The type check is
    explicit backend-identity detection confined to this boundary builder, never a runtime
    fallback. No env-var fallback: the disk-tier root comes only from
    :func:`get_rivus_data_root`.
    """
    durable_store = get_storage_backend()
    if isinstance(durable_store, LocalStorageBackend):
        return TieredDurableCache((durable_store,))
    disk_tier = LocalStorageBackend(root_dir=get_rivus_data_root())
    return TieredDurableCache((disk_tier, durable_store))
