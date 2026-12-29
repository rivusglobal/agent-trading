"""The starter of named daemon threads the entry point installs for library callers.

Library modules never construct a ``threading.Thread``; they start one through
:func:`require_thread_spawner`, which answers from the spawner the application installed via
``rivus.entry.compose.compose``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class StartedThread(Protocol):
    """The handle a spawner returns for a thread that is already running."""

    def is_alive(self) -> bool: ...

    def join(self, timeout: float | None = None) -> None: ...


# Starts ``target`` on a daemon thread called ``name`` and returns the running thread.
ThreadSpawner = Callable[[Callable[[], None], str], StartedThread]

_spawner: ThreadSpawner | None = None


def set_thread_spawner(spawner: ThreadSpawner) -> None:
    """Install the app-side daemon-thread starter."""
    global _spawner
    _spawner = spawner


def require_thread_spawner() -> ThreadSpawner:
    """The installed spawner; raises when this process never installed one."""
    if _spawner is None:
        raise RuntimeError(
            "thread spawner is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _spawner
