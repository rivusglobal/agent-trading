"""Configurable cold-store prefix resolver for series stored outside ``bar/consolidated/``.

By default every bar series resolves to :data:`_BAR_CONSOLIDATED_PREFIX` (``bar/consolidated/``).
An application or extension may register a resolver returning an isolated trailing-slash prefix
for specific instrument IDs or slugs; returning ``None`` falls back to the default prefix.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable

from rivus.core.market_data.bars.compact_shard import BAR_COMPACT_PREFIX
from rivus.core.market_data.bars.market_mirror import is_mirror_excluded_bar_key
from rivus.core.market_data.bars.provider_errors import _BAR_CONSOLIDATED_PREFIX

ColdStorePrefixResolver = Callable[[str], str | None]

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class _ResolverRegistry:
    """Thread-safe container holding registered cold-store prefix resolvers."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: tuple[ColdStorePrefixResolver, ...] = ()


_REGISTRY = _ResolverRegistry()


def _validate_prefix(prefix: str) -> str:
    if not prefix or not prefix.endswith("/") or prefix.startswith("/"):
        raise ValueError(
            f"cold-store prefix must be a clean relative trailing-'/' prefix, got {prefix!r}"
        )
    segments = prefix[:-1].split("/")
    if not segments or any(
        not seg or seg in (".", "..") or _SEGMENT_RE.fullmatch(seg) is None for seg in segments
    ):
        raise ValueError(f"cold-store prefix contains invalid path segments: {prefix!r}")
    return prefix


def register_cold_store_prefix_resolver(resolver: ColdStorePrefixResolver) -> None:
    """Register a resolver mapping an instrument id or series slug to a cold-store prefix."""
    with _REGISTRY.lock:
        if resolver not in _REGISTRY.entries:
            _REGISTRY.entries = (*_REGISTRY.entries, resolver)


def unregister_cold_store_prefix_resolver(resolver: ColdStorePrefixResolver) -> None:
    """Remove a previously registered cold-store prefix resolver (idempotent)."""
    with _REGISTRY.lock:
        _REGISTRY.entries = tuple(
            existing for existing in _REGISTRY.entries if existing is not resolver
        )


def clear_cold_store_prefix_resolvers() -> None:
    """Drop all registered cold-store prefix resolvers (tests)."""
    with _REGISTRY.lock:
        _REGISTRY.entries = ()


def resolve_cold_store_prefix(identifier: str) -> str:
    """Resolve the cold-store shard directory prefix for ``identifier`` (id or slug)."""
    for resolver in _REGISTRY.entries:
        resolved = resolver(identifier)
        if resolved is not None:
            return _validate_prefix(resolved)
    return _BAR_CONSOLIDATED_PREFIX


def uses_custom_cold_store_prefix(identifier: str) -> bool:
    """True when ``identifier`` resolves to a cold-store prefix outside ``bar/consolidated/``."""
    return resolve_cold_store_prefix(identifier) != _BAR_CONSOLIDATED_PREFIX


def cold_store_prefix_of_key(key: str) -> str:
    """Directory prefix (including trailing ``/``) of a cold-store shard key."""
    slash = key.rfind("/")
    return key[: slash + 1] if slash >= 0 else _BAR_CONSOLIDATED_PREFIX


def is_mirror_eligible_bar_key(key: str) -> bool:
    """True only for public ``bar/consolidated/`` or ``bar/compact/`` keys not mirror-excluded."""
    return not is_mirror_excluded_bar_key(key) and key.startswith(
        (_BAR_CONSOLIDATED_PREFIX, BAR_COMPACT_PREFIX)
    )
