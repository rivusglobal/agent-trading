"""Shared bounded client lease pool and ordered concurrent map helpers for live polling clients.

Provides lock-free client lifecycle pooling (preventing cross-thread ``requests.Session`` sharing
and signal/event-loop teardown deadlocks) and deterministic bounded fan-out over polling targets.
"""

from __future__ import annotations

import asyncio
import collections.abc
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generic, TypeVar

from rivus.core.market_data.bars.ensure.vendor_text import transport_label

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_ItemT = TypeVar("_ItemT")
_R = TypeVar("_R")

__all__ = [
    "BoundedClientLeasePool",
    "MapOutcome",
    "PoolClosedError",
    "map_ordered_bounded",
    "run_coroutine_sync",
]


class PoolClosedError(RuntimeError):
    """Raised when leasing from a :class:`BoundedClientLeasePool` that is closed."""


def run_coroutine_sync(coro: collections.abc.Coroutine[object, object, _T]) -> _T:
    """Run ``coro`` synchronously even when the calling thread already owns a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class BoundedClientLeasePool(Generic[_T]):
    """Thread-safe bounded lease pool guaranteeing exclusive per-thread ownership of each client.

    Both ``factory()`` and ``close(client)`` run outside the internal lock so re-entrant
    ``close()`` (for example from a signal handler or shutdown hook) cannot deadlock. A monotonic
    generation counter ensures clients created before ``close()`` or ``drain()`` are never
    returned to the idle pool.
    """

    def __init__(
        self,
        *,
        factory: Callable[[], _T],
        close: Callable[[_T], None],
        max_size: int,
        name: str = "client_pool",
        initially_open: bool = True,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self._factory = factory
        self._close = close
        self._max_size = max_size
        self._name = name
        self._closed_message = f"{name} is not connected"
        self._lock = threading.Lock()
        self._idle: list[_T] = []
        self._open = initially_open
        self._generation = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    def open(self) -> None:
        """Mark the pool open so subsequent :meth:`borrow` calls may lease clients."""
        with self._lock:
            self._open = True

    def close(self) -> None:
        """Close the pool and all idle clients outside the lock, isolating per-client errors."""
        with self._lock:
            self._open = False
            self._generation += 1
            idle = list(self._idle)
            self._idle.clear()
        for client in idle:
            self._safe_close(client)

    def drain(self) -> None:
        """Close all idle clients and rotate generation while leaving the pool open."""
        with self._lock:
            self._generation += 1
            idle = list(self._idle)
            self._idle.clear()
        for client in idle:
            self._safe_close(client)

    @contextmanager
    def borrow(self) -> Iterator[_T]:
        """Lease one client exclusively for the duration of the ``with`` block."""
        with self._lock:
            if not self._open:
                raise PoolClosedError(self._closed_message)
            generation = self._generation
            client = self._idle.pop() if self._idle else None

        if client is None:
            client = self._factory()
            stale = False
            with self._lock:
                if not self._open or self._generation != generation:
                    stale = True
            if stale:
                self._safe_close(client)
                raise PoolClosedError(self._closed_message)

        try:
            yield client
        finally:
            should_close = False
            with self._lock:
                if (
                    self._open
                    and self._generation == generation
                    and len(self._idle) < self._max_size
                ):
                    self._idle.append(client)
                else:
                    should_close = True
            if should_close:
                self._safe_close(client)

    def _safe_close(self, client: _T) -> None:
        try:
            self._close(client)
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "client_lease_pool_close_failed",
                extra={"pool": self._name, "error": transport_label(exc)},
            )


@dataclass(frozen=True)
class MapOutcome(Generic[_R]):
    """Outcome of one item executed by :func:`map_ordered_bounded`."""

    value: _R | None = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def map_ordered_bounded(
    items: Sequence[_ItemT],
    fn: Callable[[_ItemT], _R],
    max_workers: int,
    *,
    catch: tuple[type[Exception], ...] = (Exception,),
    always_use_pool: bool = False,
) -> list[tuple[_ItemT, MapOutcome[_R]]]:
    """Apply ``fn`` to ``items`` concurrently up to ``max_workers``, preserving input order.

    Per-item exceptions matching ``catch`` are captured into :class:`MapOutcome` instead of
    aborting sibling items. When ``always_use_pool`` is False and there is a single item, runs
    inline without spawning a thread pool.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if not items:
        return []

    def _run_one(item: _ItemT) -> MapOutcome[_R]:
        if not catch:
            return MapOutcome(value=fn(item))
        try:
            return MapOutcome(value=fn(item))
        except catch as exc:
            return MapOutcome(error=exc)

    if len(items) == 1 and not always_use_pool:
        return [(items[0], _run_one(items[0]))]

    workers = min(len(items), max_workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_run_one, items))
    return list(zip(items, outcomes, strict=True))
