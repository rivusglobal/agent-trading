"""The per-user store opener, installed by the entry point."""

from __future__ import annotations

from collections.abc import Callable

from rivus.core.infra.storage.store import StorageBackend

UserBackendOpener = Callable[[str], StorageBackend]

_opener: UserBackendOpener | None = None


def set_user_backend_opener(opener: UserBackendOpener) -> None:
    """Install the app-side opener of one user's own store partition."""
    global _opener
    _opener = opener


def require_user_backend_opener() -> UserBackendOpener:
    """The installed opener; raises when this process never installed it."""
    if _opener is None:
        raise RuntimeError(
            "user store opener is not installed; the program's start-up code must install it"
        )
    return _opener
