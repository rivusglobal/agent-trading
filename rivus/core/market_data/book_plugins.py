"""Discovery and registration of optional book production capabilities."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from importlib import metadata
from threading import RLock
from typing import Any, Protocol

from rivus.core.contracts.market_event import MarketEvent
from rivus.core.market_data.fields.book_snapshot import BookSnapshot


class BookBuilder(Protocol):
    instrument_id: str

    def apply_update(self, event: MarketEvent) -> BookSnapshot | None: ...


BookBuilderFactory = Callable[[str], BookBuilder]
_GROUP = "rivus.book_plugins"
_PLUGIN_PREFIX = "rivus."
_REGISTER_ATTR = "register_plugin"
_lock = RLock()
_factory: BookBuilderFactory | None = None
_snapshot_type: type[Any] | None = None


def set_book_plugin(factory: BookBuilderFactory, snapshot_type: type[Any]) -> None:
    """Install the private implementation of the book capability."""
    global _factory, _snapshot_type
    with _lock:
        if _factory is not None and (
            _factory is not factory or _snapshot_type is not snapshot_type
        ):
            raise ValueError("book capability already registered")
        _factory = factory
        _snapshot_type = snapshot_type


def clear_book_plugin() -> None:
    """Drop the installed book capability (tests)."""
    global _factory, _snapshot_type
    with _lock:
        _factory = None
        _snapshot_type = None


def _parse_plugin_module(raw_entry: str) -> str:
    module = raw_entry.strip()
    parts = module.split(".")
    if not module.startswith(_PLUGIN_PREFIX) or not all(part.isidentifier() for part in parts):
        raise ValueError(f"invalid book plugin module entry: {raw_entry!r}")
    return module


def _private_plugin_modules() -> tuple[str, ...]:
    if importlib.util.find_spec("rivus.core.market_data.private_book_plugins") is None:
        return ()
    module = importlib.import_module("rivus.core.market_data.private_book_plugins")
    plugin_modules: tuple[str, ...] = module.PRIVATE_BOOK_PLUGIN_MODULES
    return plugin_modules


def _private_entry_points() -> tuple[metadata.EntryPoint, ...]:
    return tuple(
        metadata.EntryPoint(
            name=module,
            value=f"{module}:{_REGISTER_ATTR}",
            group=_GROUP,
        )
        for module in (_parse_plugin_module(entry) for entry in _private_plugin_modules())
    )


def ensure_loaded() -> None:
    if _factory is not None and _snapshot_type is not None:
        return
    with _lock:
        if _factory is not None and _snapshot_type is not None:
            return
        for entry in metadata.entry_points(group=_GROUP):
            entry.load()()
        if _factory is None or _snapshot_type is None:
            for entry in _private_entry_points():
                entry.load()()


def new_book_builder(instrument_id: str) -> BookBuilder:
    ensure_loaded()
    if _factory is None:
        raise RuntimeError("book producer capability is not registered")
    return _factory(instrument_id)


def book_snapshot_type() -> type[Any]:
    ensure_loaded()
    if _snapshot_type is None:
        raise RuntimeError("book snapshot checkpoint capability is not registered")
    return _snapshot_type
