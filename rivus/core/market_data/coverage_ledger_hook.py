"""The coverage ledger the bar and field ensure paths read and write.

The library never builds a ledger: the app installs
``rivus.application.market_data.coverage_ledger_postgres.coverage_ledger`` once at process start
(:func:`rivus.entry.compose.compose`). The factory is called when
the ledger is needed, so a process that never ensures never asks for a database.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from rivus.core.market_data.coverage_ledger import CoverageLedger

_factory: Callable[[], CoverageLedger] | None = None
_FACTORY_OVERRIDE: ContextVar[Callable[[], CoverageLedger] | None] = ContextVar(
    "rivus_coverage_ledger_factory_override", default=None
)


def set_coverage_ledger_factory(factory: Callable[[], CoverageLedger]) -> None:
    """Install the app-side ledger builder."""
    global _factory
    _factory = factory


@contextmanager
def override_coverage_ledger_factory(
    factory: Callable[[], CoverageLedger],
) -> Iterator[None]:
    """Temporarily install ``factory`` in the active context and restore on exit."""
    token = _FACTORY_OVERRIDE.set(factory)
    try:
        yield
    finally:
        _FACTORY_OVERRIDE.reset(token)


def require_coverage_ledger() -> CoverageLedger:
    """Build the ledger from the active factory, or raise if unwired."""
    factory = _FACTORY_OVERRIDE.get()
    if factory is None:
        factory = _factory
    if factory is None:
        raise RuntimeError(
            "coverage ledger factory is not installed; the program's start-up code must install it"
        )
    return factory()


def current_series_epoch(series_key: str) -> int:
    """The epoch of ``series_key``: its pin's, or 0 for a series no writer has pinned yet (the
    epoch every shard written before epochs existed belongs to)."""
    pin = require_coverage_ledger().series(series_key)
    return 0 if pin is None else pin.epoch


def clear_coverage_ledger_factory() -> None:
    """Drop the installed builder (tests)."""
    global _factory
    _factory = None
