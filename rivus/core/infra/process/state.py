"""The single registration point for process-global mutable caches.

A module that owns process-global mutable state also owns its reset and registers it at
import time with ``register_process_cache("qualified.name", reset)``. Test support has one
autouse fixture calling :func:`reset_process_caches`, so a registered cache cannot leak
across tests; only registered names are resettable.

``tests/architecture/test_process_cache_guard.py`` never imports product modules: it matches
those string literals in the owning file. :func:`registered_cache_names` is the runtime view.
"""

from __future__ import annotations

import inspect
import sys
import threading
from collections.abc import Callable
from typing import Protocol, TypeVar, runtime_checkable

__all__ = [
    "GenerationCounter",
    "ProcessCache",
    "ProcessMap",
    "RunOnce",
    "register_process_cache",
    "reset_process_caches",
    "registered_cache_names",
]

# Insertion-ordered so resets run in registration order, which is import order.
# That means a module's own caches clear before anything importing it, which is
# the direction dependencies already point.
_REGISTRY: dict[str, Callable[[], None]] = {}


@runtime_checkable
class _Memoized(Protocol):
    """An ``lru_cache``-wrapped function."""

    def cache_clear(self) -> None: ...


class GenerationCounter:
    """A thread-safe monotonically increasing process-wide generation number."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    def current(self) -> int:
        with self._lock:
            return self._value

    def bump(self) -> None:
        with self._lock:
            self._value += 1


class RunOnce:
    """A thread-safe process-wide once flag: :meth:`first` is True for exactly one caller."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._done = False

    def first(self) -> bool:
        with self._lock:
            if self._done:
                return False
            self._done = True
            return True


def register_process_cache(name: str, clear: Callable[[], None]) -> None:
    """Declare a process-global cache and how to clear it.

    ``name`` is the fully qualified binding (what the AST guard test matches). A
    different cache under an existing name raises (the other would never reset); a reload
    replaces its clear, and a replica module under another ``__name__`` is ignored.
    """
    if not name:
        raise ValueError("process cache name must be non-empty")
    existing = _REGISTRY.get(name)
    # `==`, not `is`: the common registration is a bound method like
    # ``_CACHE.clear``, and attribute access builds a *new* bound-method object
    # every time, so `is` reports a collision for a genuinely identical
    # re-registration. Bound methods compare equal on (__self__, __func__),
    # which is exactly "same clear on the same cache".
    if existing is not None and existing != clear:
        if _is_foreign_module_reregistration(name, clear):
            # Source re-executed under a different ``__name__`` (test replica).
            # Keep the production slot; do not raise and do not overwrite.
            return
        if not _is_reload_reregistration(name, clear):
            raise ValueError(
                f"process cache {name!r} is already registered with a different "
                "clear function; a name must identify exactly one cache"
            )
    _REGISTRY[name] = clear


def _is_foreign_module_reregistration(name: str, clear: Callable[[], None]) -> bool:
    """True when source was exec'd under a different ``__name__`` (test replica), which must
    neither steal the production slot nor raise.
    """
    owner, _sep, _attr = name.rpartition(".")
    clear_module = clear.__module__  # None for a builtin method such as ``dict.clear``
    if not clear_module or not owner or clear_module == owner:
        return False
    return owner.split(".", 1)[0] != clear_module.split(".", 1)[0]


def _is_reload_reregistration(name: str, clear: Callable[[], None]) -> bool:
    """True when the owning module re-executed (``importlib.reload``): same named cache with
    new function objects. Two different containers under one name still raise.
    """
    owner, _sep, attr = name.rpartition(".")
    if not owner or not attr:
        return False
    # Any callable defined in the owning module: ``importlib.reload`` re-executed it.
    if clear.__module__ == owner:
        return True
    module = sys.modules.get(owner)
    current = None if module is None else vars(module).get(attr)
    if current is None:
        return False
    if current is clear:
        return True
    if (inspect.ismethod(clear) or inspect.isbuiltin(clear)) and clear.__self__ is current:
        return True
    return isinstance(current, _Memoized) and current.cache_clear == clear


def reset_process_caches() -> None:
    """Clear every registered cache.

    Deliberately has no failure tolerance: if a clear function raises, that is a
    real defect in the owning module and the test that surfaces it should go red
    loudly rather than proceed on half-reset state and fail somewhere unrelated.
    """
    for clear in list(_REGISTRY.values()):
        clear()


def registered_cache_names() -> frozenset[str]:
    """Return the fully-qualified names of every registered cache."""
    return frozenset(_REGISTRY)


K = TypeVar("K")
V = TypeVar("V")


class ProcessMap(dict[K, V]):
    """A process-wide dict that is deliberately not reset by :func:`reset_process_caches`."""


class ProcessCache(ProcessMap[K, V]):
    """A process-wide dict registered for test reset under its fully-qualified ``name``."""

    def __init__(self, name: str) -> None:
        super().__init__()
        register_process_cache(name, self.clear)

    def memo(self, key: K, compute: Callable[[], V]) -> V:
        """The cached value for ``key``, computing and storing it on first use."""
        if key not in self:
            self[key] = compute()
        return self[key]
