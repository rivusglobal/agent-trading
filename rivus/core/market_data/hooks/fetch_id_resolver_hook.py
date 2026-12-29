"""The catalog's canonical-to-fetch-id resolver, installed by the entry point."""

from __future__ import annotations

from collections.abc import Callable

# (canonical instrument id, bar frequency) -> prefixed fetch id; raises ``KeyError`` or
# ``NoAvailableDataClientError`` for a pair no data client serves.
FetchIdResolver = Callable[[str, str], str]

_resolver: FetchIdResolver | None = None


def set_fetch_id_resolver(resolver: FetchIdResolver) -> None:
    """Install the app-side catalog resolver."""
    global _resolver
    _resolver = resolver


def require_fetch_id_resolver() -> FetchIdResolver:
    """The installed resolver; raises when this process never installed it."""
    if _resolver is None:
        raise RuntimeError(
            "fetch id resolver is not installed; the program's start-up code must install it"
        )
    return _resolver
