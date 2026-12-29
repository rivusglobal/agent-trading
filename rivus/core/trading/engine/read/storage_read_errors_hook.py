"""The storage read-error types the entry point installs for library callers."""

from __future__ import annotations

from typing import Callable

_provider: Callable[[], tuple[type[BaseException], ...]] | None = None


def set_storage_read_errors_provider(
    provider: Callable[[], tuple[type[BaseException], ...]],
) -> None:
    """Install the constructor of the storage I/O failures this process's backend can raise."""
    global _provider
    _provider = provider


def require_storage_read_errors() -> tuple[type[BaseException], ...]:
    """The storage read errors; raises when this process never installed a provider."""
    if _provider is None:
        raise RuntimeError(
            "storage read-error provider is not installed; "
            "the program's start-up code must install it"
        )
    return _provider()
