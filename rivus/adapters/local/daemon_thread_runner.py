"""App-side :data:`rivus.core.infra.process.spawn_hook.ThreadSpawner`: a started named daemon
thread."""

from __future__ import annotations

import threading
from collections.abc import Callable


def spawn_named_daemon_thread(target: Callable[[], None], name: str) -> threading.Thread:
    """Start ``target`` on a daemon thread called ``name`` and return it."""
    thread = threading.Thread(target=target, daemon=True, name=name)
    thread.start()
    return thread
