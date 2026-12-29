"""Fixed-capacity, access-ordered cache for process-local server caches.

Long-lived Rivus processes (server replicas, workers) keep per-scope and
per-key caches for the life of the process. A plain ``dict`` grows forever:
every distinct key that is ever cached is retained even when it is never read
again, so memory tracks *cumulative* distinct keys rather than the working
set. :class:`BoundedLruCache` caps the entry count and evicts the
least-recently-used key past that cap.

Bounded caching is the goal, not the absence of caching — an entry inside the
cap is retained exactly as a ``dict`` would retain it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Generic, TypeVar

V = TypeVar("V")


class BoundedLruCache(Generic[V]):
    """Mapping of at most ``max_entries`` keys, evicting least-recently-used.

    ``get`` and ``__setitem__`` promote; ``__contains__`` deliberately does not (it is a
    presence probe on hot read paths). Thread-safe; the lock is never held across a
    caller callback.
    """

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries: int = max_entries
        self._entries: OrderedDict[str, V] = OrderedDict()
        self._lock: threading.Lock = threading.Lock()

    @property
    def max_entries(self) -> int:
        """The configured cap — the entry count never exceeds this."""
        return self._max_entries

    def get(self, key: str) -> V | None:
        """Return the cached value for ``key``, or ``None`` when absent."""
        with self._lock:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return self._entries[key]

    def __setitem__(self, key: str, value: V) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def discard(self, key: str) -> None:
        """Drop ``key`` if present. Absent keys are not an error."""
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
