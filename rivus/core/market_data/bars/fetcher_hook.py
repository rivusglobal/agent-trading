"""The source-backed bar fetcher builder the live-backfill path uses.

The library never imports the fetcher wrapper: the app installs
``rivus.application.market_data.bar_fetcher_factory.create_source_backed_bar_fetcher`` once at
process start
(:func:`rivus.entry.compose.compose`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# (instruments, configured_source, backend, source_by_instrument) -> a ``HistoricalDataFetcher``.
BarFetcherFactory = Callable[..., Any]

_factory: BarFetcherFactory | None = None


def set_bar_fetcher_factory(factory: BarFetcherFactory) -> None:
    """Install the app-side source-backed fetcher builder."""
    global _factory
    _factory = factory


def require_bar_fetcher_factory() -> BarFetcherFactory:
    """Return the installed fetcher builder, or raise if unwired."""
    if _factory is None:
        raise RuntimeError(
            "bar fetcher factory is not installed; the program's start-up code must install it"
        )
    return _factory


def clear_bar_fetcher_factory() -> None:
    """Drop the installed builder (tests)."""
    global _factory
    _factory = None
