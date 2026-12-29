"""StorageBackend ABC — pluggable bytes-level persistence interface."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import ClassVar, List, Protocol, Tuple, runtime_checkable

from rivus.core.infra.storage.range_reads.types import RangeReadStat
from rivus.core.market_data.errors.code import CodedError

logger = logging.getLogger(__name__)


class StorageWriteConflictError(CodedError):
    """Raised when a conditional write's expected version no longer matches the
    stored version — the CAS-write analog of a lost-update detector."""

    code: ClassVar[str] = "StorageWriteConflict"


# Version token meaning "the key does not exist". Passing it as
# ``expected_version`` turns ``write_bytes_if_match`` into create-if-absent:
# the write succeeds only when the key still does not exist. Every
# ConditionalWriteBackend implementation must honor this sentinel identically
# (LocalStorageBackend compares it against its content-hash-of-missing-file
# token; S3StorageBackend translates it to ``If-None-Match: *``).
ABSENT_VERSION: str = "__absent__"


@runtime_checkable
class ConditionalWriteBackend(Protocol):
    """A ``StorageBackend`` with compare-and-swap writes.

    Opt-in (not on the ABC), so caches with no read-modify-write callers need not
    implement it; CAS callers check ``isinstance``.
    """

    def read_bytes_with_version(self, key: str) -> Tuple[bytes, str]:
        """Read bytes plus an opaque version token. Raises FileNotFoundError if absent."""
        ...

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        """Write iff the stored version equals ``expected_version`` (``ABSENT_VERSION`` means
        create only). Returns the new version; raises ``StorageWriteConflictError`` on a
        mismatch, never silently dropping the write.
        """
        ...


@runtime_checkable
class LastModifiedBackend(Protocol):
    """A ``StorageBackend`` whose objects carry a server-side last-modified time (opt-in).

    A caller needing write times refuses other backends; there is no degraded mode.
    """

    def last_modified(self, key: str) -> datetime:
        """Last-modified time of ``key`` as a tz-aware UTC datetime.

        Raises ``FileNotFoundError`` if the key does not exist.
        """
        ...


@runtime_checkable
class RangeReadBackend(Protocol):
    """A ``StorageBackend`` that can read a byte range (opt-in), so large columnar objects
    can be read one row group at a time instead of whole.
    """

    def stat(self, key: str) -> RangeReadStat:
        """Size and version of ``key`` in one call. Raises ``FileNotFoundError`` if absent."""
        ...

    def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
        """Bytes ``[offset, offset + length)`` of ``key`` iff it still has ``version``.

        Raises ``FileNotFoundError`` if absent and ``RangeReadVersionChangedError`` when the
        stored version is no longer ``version``; never returns bytes of another version.
        """
        ...


class StorageBackend(ABC):
    """Abstract storage backend for reading/writing bytes by key."""

    prefers_prefix_bucketing: bool = False

    @property
    @abstractmethod
    def locator(self) -> str:
        """Stable URI naming where this backend stores keys (e.g. ``s3://bucket/prefix/``).

        Two backends with equal locators read and write the same objects. A
        cross-process contract: a driver records it and a worker
        refuses to run against a different one, so it must never be ``repr``.
        """
        ...

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Read bytes for the given key. Raises FileNotFoundError if not found."""
        ...

    @abstractmethod
    def write_bytes(self, key: str, data: bytes) -> None:
        """Write bytes to the given key. Creates parent dirs/prefixes as needed."""
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if the key exists."""
        ...

    @abstractmethod
    def list_keys(self, prefix: str) -> List[str]:
        """List all keys whose relative path starts with ``prefix`` (a literal string
        prefix, not a directory path — ``prefix`` need not end at ``/`` or at a whole
        path segment). Returns keys relative to backend root."""
        ...

    @abstractmethod
    def list_entries(self, prefix: str) -> dict[str, float]:
        """Same listing as :meth:`list_keys`, as ``{key: last_modified_epoch_seconds}``
        (abstract: every backend's listing already returns write times).
        """
        ...

    def prefetch_read_keys(self, keys: Iterable[str]) -> None:
        """Batch-prepare read access for ``keys`` ahead of bulk reads (no-op by default).

        Overridden by route-backed Azure storage to mint short-lived read-only SAS URLs in
        bounded batches instead of one round trip per key.
        """
        del keys

    def cas_writer(self) -> "ConditionalWriteBackend | None":
        """Compare-and-swap interface if this backend supports it, else ``None``."""
        return None

    def range_reader(self) -> "RangeReadBackend | None":
        """Range-read interface if this backend supports it, else ``None``."""
        return None

    def last_modified_reader(self) -> "LastModifiedBackend | None":
        """Last-modified metadata interface if this backend supports it, else ``None``."""
        return None

    def version_token(self, key: str) -> str | None:
        """Fast metadata-only version token of ``key`` for cache validation.

        Raises ``FileNotFoundError`` when ``key`` does not exist. Returns ``None`` only when the
        backend exposes neither ``range_reader`` nor ``last_modified_reader``; callers must never
        treat ``None == None`` as a cache hit.
        """
        if (reader := self.range_reader()) is not None:
            return reader.stat(key).version
        if (lm_reader := self.last_modified_reader()) is not None:
            return repr(lm_reader.last_modified(key).timestamp())
        return None

    @property
    def version_token_matches_cas(self) -> bool:
        """True iff ``cas_writer()`` versions and ``version_token()`` share one token space."""
        return self.range_reader() is not None and self.cas_writer() is not None

    def version_token_for_cas_write(self, key: str, cas_version: str | None) -> str | None:
        """Return the ``version_token`` matching a committed ``cas_version``, or ``None``.

        Never stats ``key`` outside the write lock: returning ``None`` drops the in-process cache
        entry so the next read fetches an atomic ``(bytes, token)`` instead of risking TOCTOU.
        """
        del key
        if cas_version is not None and self.version_token_matches_cas:
            return cas_version
        return None

    def read_bytes_with_version_token(self, key: str) -> Tuple[bytes, str | None]:
        """Read ``key`` and a cache-safe version token that is never newer than the returned bytes.

        Backends whose CAS version matches ``version_token`` perform a single atomic GET; other
        backends capture ``version_token`` *before* ``read_bytes`` so a concurrent write causes a
        harmless cache miss on the next read rather than poisoning the cache with stale bytes.
        """
        if self.version_token_matches_cas and (cas := self.cas_writer()) is not None:
            return cas.read_bytes_with_version(key)
        version_before = self.version_token(key)
        return self.read_bytes(key), version_before

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete the given key. No error if it does not exist."""
        ...


def merge_json_bytes_with_version(
    backend: StorageBackend,
    key: str,
    merge: Callable[[bytes | None], bytes],
    *,
    max_attempts: int = 4,
    on_conflict: Callable[[int], None] | None = None,
) -> Tuple[bytes, str | None] | None:
    """Read-merge-write ``key`` using CAS when supported, returning ``(bytes, version)``.

    Returns ``None`` if CAS contended past ``max_attempts``.
    """
    cas = backend.cas_writer()
    if cas is not None:
        for attempt in range(max_attempts):
            try:
                raw: bytes | None
                raw, version = cas.read_bytes_with_version(key)
            except FileNotFoundError:
                version = ABSENT_VERSION
                raw = None
            merged = merge(raw)
            try:
                new_version = cas.write_bytes_if_match(key, merged, version)
                return merged, new_version
            except StorageWriteConflictError as exc:
                logger.debug(
                    "storage_cas_conflict_retry",
                    extra={"key": key, "attempt": attempt, "error": str(exc)},
                )
                if on_conflict is not None and attempt + 1 < max_attempts:
                    on_conflict(attempt)
        return None
    try:
        raw = backend.read_bytes(key)
    except FileNotFoundError:
        logger.debug("storage_merge_target_absent", extra={"key": key})
        raw = None
    merged = merge(raw)
    backend.write_bytes(key, merged)
    return merged, None


def merge_json_bytes(
    backend: StorageBackend,
    key: str,
    merge: Callable[[bytes | None], bytes],
    *,
    max_attempts: int = 4,
) -> bytes | None:
    """Read-merge-write ``key`` using CAS when supported, else read-bytes + overwrite.

    Returns the committed payload bytes, or ``None`` if CAS contended past ``max_attempts``.
    """
    result = merge_json_bytes_with_version(backend, key, merge, max_attempts=max_attempts)
    return None if result is None else result[0]
