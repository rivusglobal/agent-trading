"""Process-wide hook supplying the :class:`DataCoverageStore` implementation.

The library never builds a database store directly: the application installs a factory at
process start-up so library modules stay DB-agnostic and tests can override the store per
context.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from rivus.core.market_data.data_coverage_store import DataCoverageStore

_factory: Callable[[], DataCoverageStore] | None = None
_FACTORY_OVERRIDE: ContextVar[Callable[[], DataCoverageStore] | None] = ContextVar(
    "rivus_data_coverage_store_factory_override", default=None
)


def set_data_coverage_store_factory(factory: Callable[[], DataCoverageStore]) -> None:
    """Install the app-side data-coverage store builder."""
    global _factory
    _factory = factory


@contextmanager
def override_data_coverage_store_factory(
    factory: Callable[[], DataCoverageStore],
) -> Iterator[None]:
    """Temporarily install ``factory`` in the active context and restore on exit."""
    token = _FACTORY_OVERRIDE.set(factory)
    try:
        yield
    finally:
        _FACTORY_OVERRIDE.reset(token)


def optional_data_coverage_store() -> DataCoverageStore | None:
    """Build the store from the active factory, or return ``None`` when unwired."""
    factory = _FACTORY_OVERRIDE.get()
    if factory is None:
        factory = _factory
    if factory is None:
        return None
    return factory()


def require_data_coverage_store() -> DataCoverageStore:
    """Build the store from the active factory, or raise if unwired."""
    store = optional_data_coverage_store()
    if store is None:
        raise RuntimeError(
            "data coverage store factory is not installed; "
            "the program's start-up code must install it"
        )
    return store


def clear_data_coverage_store_factory() -> None:
    """Drop the installed builder (tests)."""
    global _factory
    _factory = None
