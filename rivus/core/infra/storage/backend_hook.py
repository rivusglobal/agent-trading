"""The process's storage factory, installed by the entry point for library callers."""

from __future__ import annotations

from rivus.core.infra.storage.backend_factory import StorageBackendFactory

_factory: StorageBackendFactory | None = None


def set_storage_backend_factory(factory: StorageBackendFactory) -> None:
    """Install the factory every library storage lookup in this process uses."""
    global _factory
    _factory = factory


def clear_storage_backend_factory() -> None:
    """Forget the installed factory (tests that prove an uninstalled process refuses)."""
    global _factory
    _factory = None


def require_storage_backend_factory() -> StorageBackendFactory:
    """The installed factory; raises when this process never installed it."""
    if _factory is None:
        raise RuntimeError(
            "storage backend factory is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _factory
