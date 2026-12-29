"""Version-checked single-object CAS JSON manifest helpers on :class:`StorageBackend`."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from rivus.core.infra.process.state import ProcessCache, ProcessMap
from rivus.core.infra.storage.base import StorageBackend, merge_json_bytes_with_version

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

DEFAULT_MANIFEST_CAS_MAX_ATTEMPTS = 12
DEFAULT_MANIFEST_CAS_BACKOFF_SECONDS = 0.01


class UnsupportedManifestVersionError(RuntimeError):
    """Raised inside a manifest CAS merge when storage holds a newer manifest version."""

    def __init__(self, key: str, found_version: int, max_supported_version: int) -> None:
        self.key = key
        self.found_version = found_version
        self.max_supported_version = max_supported_version
        super().__init__(
            f"Refusing to overwrite manifest {key!r}: stored version {found_version} "
            f"exceeds supported version {max_supported_version}"
        )


def parse_manifest_version(raw_version: object) -> int | None:
    """Return ``raw_version`` as an ``int``, rejecting ``bool`` and non-integer values."""
    if isinstance(raw_version, int) and not isinstance(raw_version, bool):
        return raw_version
    return None


def higher_manifest_version(raw_version: object, max_supported_version: int) -> int | None:
    """Return ``raw_version`` when it is an integer newer than ``max_supported_version``."""
    parsed = parse_manifest_version(raw_version)
    if parsed is not None and parsed > max_supported_version:
        return parsed
    return None


@dataclass(frozen=True)
class VersionedManifestCache(Generic[_T]):
    """Process cache + lock pair guarding one versioned manifest family."""

    cache: ProcessCache[tuple[str, str, str], tuple[str | None, _T]]
    lock: threading.Lock
    flights: ProcessMap[tuple[str, str, str], threading.Lock] = field(default_factory=ProcessMap)


def sleep_cas_conflict(
    attempt: int,
    *,
    backoff_seconds: float = DEFAULT_MANIFEST_CAS_BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Apply bounded jittered backoff between CAS retries on manifest writes."""
    delay = backoff_seconds * (2 ** min(attempt, 3)) * random.uniform(0.5, 1.5)
    sleep(delay)


def post_write_version_token(
    backend: StorageBackend, key: str, cas_version: str | None
) -> str | None:
    """Return the version token atomically matching a committed ``cas_version``, or ``None``.

    Never calls ``backend.version_token(key)`` after a write outside the write lock; returning
    ``None`` drops the cache entry so the next read fetches an atomic ``(bytes, token)``.
    """
    return backend.version_token_for_cas_write(key, cas_version)


@dataclass(frozen=True)
class ManifestWriteOptions:
    """Optional CAS retry and cache-key controls for :func:`write_versioned_manifest`."""

    cache_key: tuple[str, str, str] | None = None
    max_attempts: int = DEFAULT_MANIFEST_CAS_MAX_ATTEMPTS
    on_conflict: Callable[[int], None] | None = None


def read_versioned_manifest(
    backend: StorageBackend,
    key: str,
    store: VersionedManifestCache[_T],
    decode: Callable[[bytes], _T],
    absent: Callable[[], _T],
) -> _T:
    """Read and decode ``key`` with version-token validation and zero ``list_entries`` calls.

    Never treats ``None == None`` as a cache hit so backends without version tokens always re-read.
    """
    resolved_key = (type(backend).__name__, backend.locator, key)
    with store.lock:
        cached = store.cache.get(resolved_key)
    if cached is not None:
        cached_version, cached_value = cached
        if cached_version is not None:
            try:
                current_version = backend.version_token(key)
            except FileNotFoundError:
                logger.debug("versioned_manifest_absent", extra={"key": key})
                with store.lock:
                    store.cache.pop(resolved_key, None)
                return absent()
            if current_version is not None and current_version == cached_version:
                return cached_value
    with store.lock:
        flight = store.flights.setdefault(resolved_key, threading.Lock())
    with flight:
        with store.lock:
            cached_after = store.cache.get(resolved_key)
        if cached_after is not None:
            cached_version, cached_value = cached_after
            if cached_version is not None:
                try:
                    current_version = backend.version_token(key)
                except FileNotFoundError:
                    logger.debug("versioned_manifest_absent", extra={"key": key})
                    with store.lock:
                        store.cache.pop(resolved_key, None)
                    return absent()
                if current_version is not None and current_version == cached_version:
                    return cached_value
        try:
            raw, version = backend.read_bytes_with_version_token(key)
        except FileNotFoundError:
            logger.debug("versioned_manifest_absent", extra={"key": key})
            with store.lock:
                store.cache.pop(resolved_key, None)
            return absent()
        decoded = decode(raw)
        with store.lock:
            if version is not None:
                store.cache[resolved_key] = (version, decoded)
            else:
                store.cache.pop(resolved_key, None)
        return decoded


def write_versioned_manifest(
    backend: StorageBackend,
    key: str,
    store: VersionedManifestCache[_T],
    merge: Callable[[bytes | None], tuple[bytes, _T]],
    options: ManifestWriteOptions | None = None,
) -> _T | None:
    """CAS-merge ``key`` and refresh ``store.cache`` with the committed version token.

    Returns the committed decoded value, or ``None`` if CAS contention exhausted ``max_attempts``.
    """
    cfg = ManifestWriteOptions() if options is None else options
    resolved_key = cfg.cache_key or (type(backend).__name__, backend.locator, key)
    latest_holder: list[_T] = []

    def _merge_bytes(raw: bytes | None) -> bytes:
        payload, value = merge(raw)
        latest_holder.clear()
        latest_holder.append(value)
        return payload

    committed = merge_json_bytes_with_version(
        backend,
        key,
        _merge_bytes,
        max_attempts=cfg.max_attempts,
        on_conflict=sleep_cas_conflict if cfg.on_conflict is None else cfg.on_conflict,
    )
    if committed is None:
        return None
    _merged_bytes, cas_version = committed
    version = post_write_version_token(backend, key, cas_version)
    latest = latest_holder[0]
    with store.lock:
        if version is not None:
            store.cache[resolved_key] = (version, latest)
        else:
            store.cache.pop(resolved_key, None)
    return latest
