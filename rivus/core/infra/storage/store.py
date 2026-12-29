"""Pluggable key-value storage for Rivus.

Defines :class:`StorageBackend` — the CRUD contract every Rivus store speaks —
plus the two wrappers that are not backend-specific.

Production wiring: :func:`rivus.application.infra.storage.factory.make_store_backend` builds
:class:`rivus.application.infra.storage.postgres.PostgresBackend` with object-store
overflow for large payloads.
Every handle is wrapped in :class:`CachingBackend`: ``rivus.entry.api.server._store``
(``pk="rivus-global"``) and the per-user handles from
``rivus.application.compute.server_runtime.get_user_store`` (``pk=<user_id>``).

``rivus.adapters.local.storage.local_file_backend_adapter.LocalFileBackend`` is FOR TEST ISOLATION
ONLY
— its
``base_dir`` is caller-supplied (tests pass a ``tmp_path``) and no environment variable
resolves it. ``RIVUS_DATABASE_DIR`` is not read anywhere; see
``tests/rivus/test_unified_storage_paths.py`` and ``tests/v3/test_paths.py``.
Filesystem artifacts elsewhere in the product resolve through
``rivus.core.market_data.paths`` (``RIVUS_DATA_ROOT``, default ``/data``); this
module is not part of that path.

Top-level shape per managed key — the runtime guard in :meth:`append` reports
*that* a key is not a list, never *which* wrapper field to mutate:

- ``task-registry`` (global): ``{"tasks": [...]}``; a legacy ``{"<id>": {...}}`` map is still read.
- ``findings`` (global): TSV via ``read_text``.
- ``worldviews`` (per-user): a bare list; a non-list reads as empty.
- ``backfill-spec`` (per-user): ``{is_start, is_end, oos_start, oos_end, capital, fees_bps}``.
- ``alpha_acceptance`` (global): ``{"version": ..., "gates": {...}}``.
- ``research-campaigns`` (global): ``{"campaigns": [...]}``; the record of a campaign is its own
  ``campaign/<id>`` row on the per-user store.
- ``alpha_pools`` is not a store key: the ``{"alpha_pool": [...]}`` wrapper is the response and
  ``alpha_pools.json`` file shape only.

Other key families are addressed by prefix rather than as singletons — e.g.
``research-configs/``, ``wv/``, ``campaign/``, ``resource-limits``,
``agent-turns`` — and are enumerated by :meth:`StorageBackend.query_prefix`
rather than documented here.

``read`` returns ``None`` on missing or malformed content rather than raising,
mirroring the policy used elsewhere in Rivus (a corrupt record is *not*
overwritten — it may be hand-recoverable).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote

from rivus.core.infra.bounded_lru_cache import BoundedLruCache
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.transactions.caching_transaction import CachingTransaction
from rivus.core.infra.storage.transactions.errors import BackendWithoutTransactionError
from rivus.core.infra.storage.transactions.transactional_backend import TransactionalBackend
from rivus.core.infra.storage.types import CounterRow, PrefixRow

logger = logging.getLogger(__name__)

# Default :class:`CachingBackend` window. 60s matches the sibling server-side
# cache (``rivus.entry.api.server_stores.WORLDVIEW_DAO_CACHE_TTL``) so the layers do not expire
# against each other, and absorbs the UI's few-second
# polling (most views poll every 3-10s) without a backend round-trip per request.
# It does NOT bound how stale a caller can see its OWN writes: every mutating
# method drops the affected entry, so same-process read-after-write is immediate.
# The window only applies to writers outside this process — see :meth:`append`.
_DEFAULT_TTL_SECONDS = 60.0

# Cap on cached keys per :class:`CachingBackend` cache (JSON and text are
# capped separately). The TTL alone does not bound memory: an entry only
# expires when its key is read again, so a key read once and never again is
# retained for the life of the process. 512 is far above the working set a
# server or worker process actually re-reads (worldviews, strategies, campaign
# and alpha-pool documents number in the dozens per active user) while capping
# the retained blobs for processes that touch many one-shot keys.
_DEFAULT_MAX_CACHE_KEYS = 512

# Store keys allow letters, digits, underscores, hyphens, dots, forward
# slashes (for sub-paths like "signals/FA-001"), and percent (to support
# percent-encoded characters in sort-key paths, e.g. %40 for @).
# Double-dots are forbidden as a separate check so ".." never appears as a
# path segment.  % has no path-traversal significance on the filesystem.
_KEY_RE = re.compile(r"^[A-Za-z0-9_%./-]+$")

# Set-once meta fields that ``conditional_set_field`` claims with a FIELD-scoped
# CAS (immune to unrelated ``version`` bumps / ``content`` rewrites). They live in
# ``content``: ``write_with_attrs``, ``conditional_replace_json`` and a campaign
# re-create keep a stored one that the new content lacks, so a write built from an
# earlier read cannot drop it. Only a ``conditional_replace_json`` that compared the
# field (or the whole row) removes it.
#
# ``launched_campaign_id`` — the autoresearch campaign launch marker.
# ``backtest_terminal_recorded_by`` — the set-once marker a backtest reconciler
# claims before writing a job's terminal status, so exactly one of several
# overlapping server processes (ECS rolling deploy) finalizes the job.
BACKTEST_TERMINAL_MARKER_FIELD = "backtest_terminal_recorded_by"
BACKTEST_RETRY_MARKER_FIELD = "backtest_retry_recorded_by"
BACKTEST_BATCH_DISPATCH_FIELD = "backtest_batch_dispatched_child_id"
BACKTEST_BATCH_ADVANCE_FIELD = "backtest_batch_advance"
BACKTEST_BATCH_TERMINAL_FIELD = "backtest_batch_terminal"
CAS_PROMOTED_FIELDS = frozenset(
    {
        "launched_campaign_id",
        BACKTEST_TERMINAL_MARKER_FIELD,
        BACKTEST_RETRY_MARKER_FIELD,
        BACKTEST_BATCH_DISPATCH_FIELD,
        BACKTEST_BATCH_ADVANCE_FIELD,
        BACKTEST_BATCH_TERMINAL_FIELD,
    }
)


# Expiry attribute (epoch seconds, an int) that ``write_if_absent_with_attrs``
# accepts in ``extra_attrs``. It is stored in the ``expires_at`` column, the one the
# coordination claims write. The store purge deletes rows whose value has passed.
STORE_TTL_ATTRIBUTE = "expires_at"


def validate_ttl_attr(extra_attrs: Mapping[str, str | int]) -> None:
    """Raise ``TypeError`` unless a present ``STORE_TTL_ATTRIBUTE`` is a non-bool int.

    Postgres would coerce other types into the ``BIGINT`` column. A bool is an int
    subclass but never an epoch.
    """
    if STORE_TTL_ATTRIBUTE not in extra_attrs:
        return
    value = extra_attrs[STORE_TTL_ATTRIBUTE]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{STORE_TTL_ATTRIBUTE} must be int epoch seconds, got {type(value).__name__}"
        )


def is_valid_store_key(key: str) -> bool:
    """Whether ``key`` is a valid store key (non-raising), sharing ``_KEY_RE`` with
    :func:`validate_store_key`. For read paths where a bad id is simply a miss; write
    paths use :func:`validate_store_key`.
    """
    if not _KEY_RE.match(key):
        return False
    return all(segment != ".." for segment in key.split("/"))


def encode_store_key_segment(value: str) -> str:
    """Percent-encode caller data into one key segment that passes ``_KEY_RE``."""
    return quote(value, safe="").replace("~", "%7E")


def validate_store_key(key: str) -> None:
    """Validate a store key's characters and reject path traversal: the one contract every
    backend shares.
    """
    if not _KEY_RE.match(key):
        raise ValueError(f"Invalid store key {key!r}: only [A-Za-z0-9_%./-] are allowed")
    for segment in key.split("/"):
        if segment == "..":
            raise ValueError(f"Invalid store key {key!r}: '..' segments are not allowed")


def forbid_event_loop_thread(what: str) -> None:
    """Raise if ``what``, a corpus-wide durable read, runs on the event loop.

    Such a read stalls every request for its duration (and retries multiply it). A
    runtime guard because the ``asyncio.to_thread`` convention was repeatedly forgotten.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{what} is a corpus-wide durable read and must not run on the event "
        "loop thread — its cost grows with total corpus size and it stalls "
        "every concurrent request. Offload it with asyncio.to_thread / "
        "run_blocking, or read it through a cache that owns an executor."
    )


@runtime_checkable
class StorageBackend(Protocol):
    """Minimal CRUD contract for a key-addressable store."""

    def read(self, key: str, *, consistent: bool = True) -> JsonValue: ...

    def write(self, key: str, data: object) -> None: ...

    def batch_write(self, items: Mapping[str, object]) -> None:
        """Last-writer-wins upsert of every ``key -> data`` pair, all-or-nothing where the
        backend can (Postgres: one transaction, one statement). Same per-key semantics as
        :meth:`write`; keys are unique by construction (a mapping)."""
        ...

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool: ...

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool: ...

    def append(self, key: str, item: object) -> None: ...

    def exists(self, key: str) -> bool: ...

    def batch_exists(self, keys: list[str]) -> set[str]: ...

    def read_text(self, key: str, *, consistent: bool = True) -> str | None: ...

    def write_text(self, key: str, content: str) -> None: ...

    def invalidate_cache(self, key: str) -> None: ...

    def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]: ...

    def query_prefix(
        self, prefix: str, *, consistent: bool = True, key_suffix: str | None = None
    ) -> list[PrefixRow]: ...

    def query_prefixes(
        self,
        prefixes: Sequence[str],
        *,
        consistent: bool = True,
        key_suffix: str | None = None,
    ) -> list[PrefixRow]: ...

    def query_keys(self, prefix: str, *, consistent: bool = True) -> list[str]: ...

    def delete(self, key: str) -> None: ...

    def delete_or_raise(self, key: str) -> None: ...


@runtime_checkable
class CounterBackend(Protocol):
    """Native atomic-counter contract, implemented by a subset of backends.

    Separate from :class:`StorageBackend` (counters need a native numeric column).
    Callers check support first and otherwise use ``BackendResourceCounterStore``'s CAS
    loop. Implementations MUST raise on driver errors, never return ``0``/``[]``: a
    metering caller would under-bill silently.
    """

    def increment_counter(self, key: str, amount: int) -> int: ...

    def read_counter(self, key: str) -> int: ...

    def query_prefix_counters(
        self, prefix: str, *, consistent: bool = True
    ) -> list[CounterRow]: ...


class CachingBackend:
    """TTL cache wrapper around any :class:`StorageBackend`.

    Separate JSON and text caches, invalidated by writes, each LRU-capped at
    ``max_cache_keys`` (the TTL bounds freshness, not memory). Process-local: another
    process's write is invisible up to ``ttl_seconds`` unless the read is
    ``consistent=True`` or :meth:`invalidate_cache` is called.
    """

    def __init__(
        self,
        backend: StorageBackend,
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
        max_cache_keys: int = _DEFAULT_MAX_CACHE_KEYS,
    ) -> None:
        self.backend = backend
        self.ttl_seconds = float(ttl_seconds)
        # each entry pairs the cached value with its monotonic expiry time
        self._json_cache: BoundedLruCache[tuple[JsonValue, float]] = BoundedLruCache(
            max_entries=max_cache_keys
        )
        self._text_cache: BoundedLruCache[tuple[str | None, float]] = BoundedLruCache(
            max_entries=max_cache_keys
        )

    def read(self, key: str, *, consistent: bool = True) -> JsonValue:
        """Read JSON at ``key``; strongly consistent and uncached by default.
        ``consistent=True`` never serves or populates the TTL cache.
        """
        if consistent:
            return self.backend.read(key, consistent=True)
        now = time.monotonic()
        entry = self._json_cache.get(key)
        if entry is not None and now < entry[1]:
            return entry[0]
        value = self.backend.read(key, consistent=False)
        self._json_cache[key] = (value, now + self.ttl_seconds)
        return value

    def write(self, key: str, data: object) -> None:
        self.backend.write(key, data)
        self._json_cache.discard(key)

    def batch_write(self, items: Mapping[str, object]) -> None:
        self.backend.batch_write(items)
        for key in items:
            self._json_cache.discard(key)

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        """Atomic create-if-absent pass-through; ``True`` only for the creating caller (the
        once-only CAS behind single-use approval codes). Invalidates the cache entry. A
        backend without it raises ``AttributeError``.
        """
        created = self.backend.write_if_absent_with_attrs(key, data, extra_attrs)
        self._json_cache.discard(key)
        return created

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        """Delegate an atomic JSON replacement and invalidate cached state."""

        replaced = self.backend.conditional_replace_json(key, data, extra_attrs, expected_fields)
        self._json_cache.discard(key)
        return replaced

    @contextlib.contextmanager
    def transaction(self, *, read_only: bool = False) -> Iterator[CachingTransaction]:
        """The wrapped backend's transaction, with cache discards strictly AFTER commit.

        A body exception rolls back and leaves the cache; a commit failure still discards,
        since whether it applied is unknown. Backends without ``transaction()`` raise
        ``AttributeError``.
        """
        touched: set[str] = set()
        deleted: set[str] = set()
        body_done = False
        backend = self.backend
        if not isinstance(backend, TransactionalBackend):
            raise BackendWithoutTransactionError(f"{type(backend).__name__} has no transaction()")
        try:
            with backend.transaction(read_only=read_only) as inner:
                yield CachingTransaction(inner, touched, deleted)
                body_done = True
        finally:
            if body_done and not read_only:  # a read-only handle wrote nothing
                # Mirrors the non-transactional ops: writes drop the JSON entry, deletes both.
                for key in touched:
                    self._json_cache.discard(key)
                for key in deleted:
                    self._text_cache.discard(key)

    def append(self, key: str, item: object) -> None:
        """Append to the JSON list at ``key`` and drop this process's cache entry.

        Only for list-valued keys (wrapper-dict keys read, mutate and :meth:`write`).
        ``PostgresBackend.append`` is cross-process safe; ``LocalFileBackend.append`` is
        single-process only.
        """
        self.backend.append(key, item)
        self._json_cache.discard(key)

    def exists(self, key: str) -> bool:
        # Cheap operation — no benefit to caching here.
        return self.backend.exists(key)

    def batch_exists(self, keys: list[str]) -> set[str]:
        return self.backend.batch_exists(keys)

    def read_text(self, key: str, *, consistent: bool = True) -> str | None:
        """Read text at ``key``. Same cache-bypass contract as :meth:`read`."""
        if consistent:
            return self.backend.read_text(key, consistent=True)
        now = time.monotonic()
        entry = self._text_cache.get(key)
        if entry is not None and now < entry[1]:
            return entry[0]
        value = self.backend.read_text(key, consistent=False)
        self._text_cache[key] = (value, now + self.ttl_seconds)
        return value

    def write_text(self, key: str, content: str) -> None:
        self.backend.write_text(key, content)
        self._text_cache.discard(key)

    def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]:
        """Read many JSON keys in one call: cache-first, misses fetched in one backend call and
        cached (``None`` included).
        """
        if consistent:
            return self.backend.batch_read(keys, consistent=True)
        now = time.monotonic()
        out: dict[str, Any | None] = {}
        misses: list[str] = []
        seen: set[str] = set()
        for key in keys:
            if key in seen:
                continue
            seen.add(key)
            entry = self._json_cache.get(key)
            if entry is not None and now < entry[1]:
                out[key] = entry[0]
            else:
                misses.append(key)
                # Preserve insertion order; fill the real value after the
                # batch fetch returns.
                out[key] = None
        if misses:
            fetched = self.backend.batch_read(misses, consistent=False)
            expiry = now + self.ttl_seconds
            for key in misses:
                value = fetched.get(key)
                self._json_cache[key] = (value, expiry)
                out[key] = value
        return out

    def delete(self, key: str) -> None:
        """Delete ``key`` from the backend and drop its cache entries.

        Delegates to ``backend.delete``. A backend without it raises
        ``AttributeError`` loudly rather than silently no-op'ing, surfacing the
        unsupported path.
        """
        self.backend.delete(key)
        self._json_cache.discard(key)
        self._text_cache.discard(key)

    def delete_or_raise(self, key: str) -> None:
        """Strict :meth:`delete`: the backend's failure propagates.

        Cache entries are dropped even when it raises, since a timed-out delete may have
        landed and a cached entry could serve a revoked credential.
        """
        try:
            self.backend.delete_or_raise(key)
        finally:
            self._json_cache.discard(key)
            self._text_cache.discard(key)

    def query_prefix(
        self, prefix: str, *, consistent: bool = True, key_suffix: str | None = None
    ) -> list[PrefixRow]:
        """Pass-through enumeration (uncached) to the underlying backend."""
        return self.backend.query_prefix(prefix, consistent=consistent, key_suffix=key_suffix)

    def query_keys(self, prefix: str, *, consistent: bool = True) -> list[str]:
        """Pass-through key-only enumeration (uncached) to the underlying backend."""
        return self.backend.query_keys(prefix, consistent=consistent)

    def query_prefixes(
        self,
        prefixes: Sequence[str],
        *,
        consistent: bool = True,
        key_suffix: str | None = None,
    ) -> list[PrefixRow]:
        """Pass-through multi-prefix enumeration (uncached) to the underlying backend."""
        return self.backend.query_prefixes(prefixes, consistent=consistent, key_suffix=key_suffix)

    #
    # Not part of the ``StorageBackend`` protocol above -- they are their own
    # ``CounterBackend`` protocol, implemented by ``PostgresBackend`` (see its
    # docstring for why counters need a distinct row shape from the generic
    # JSON-``content`` rows). Never cached
    # -- a counter that changes on every call is a poor fit for this class's
    # JSON/text caches, and callers needing to reduce read volume should
    # cache the result themselves (as ``rivus.entry.mcp.usage`` does). A caller
    # must check ``hasattr(store, "increment_counter")`` (or the same for the
    # other two) before use and fall back to ``BackendResourceCounterStore``
    # on a backend that doesn't support them, e.g. ``LocalFileBackend``.

    def _counter_backend(self) -> CounterBackend:
        """Narrow ``self.backend`` to the counter contract, or fail with a named error."""
        backend = self.backend
        if not isinstance(backend, CounterBackend):
            raise TypeError(
                f"{type(backend).__name__} has no native counter support; "
                "check support before calling and use "
                "BackendResourceCounterStore's CAS loop instead"
            )
        return backend

    def increment_counter(self, key: str, amount: int) -> int:
        return self._counter_backend().increment_counter(key, amount)

    def read_counter(self, key: str) -> int:
        return self._counter_backend().read_counter(key)

    def query_prefix_counters(self, prefix: str, *, consistent: bool = True) -> list[CounterRow]:
        return self._counter_backend().query_prefix_counters(prefix, consistent=consistent)

    def invalidate_cache(self, key: str) -> None:
        self._json_cache.discard(key)
        self._text_cache.discard(key)
