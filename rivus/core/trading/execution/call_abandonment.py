"""What a network worker must undo when its caller stops waiting."""

from __future__ import annotations

import threading
from typing import Callable


class CallAbandonment:
    """Closers a worker registers for the resources it opens (its sockets).

    A worker that backs off between retries must wait with ``pause``, never
    ``time.sleep``: a venue's ``Retry-After`` can name an hour, and a sleeping
    worker keeps its slot until it wakes. ``pause`` ends the moment the call is
    abandoned.
    A closer registered after abandonment runs at once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = threading.Event()
        self._closers: list[Callable[[], None]] = []

    def on_abandon(self, closer: Callable[[], None]) -> None:
        with self._lock:
            if not self._abandoned.is_set():
                self._closers.append(closer)
                return
        closer()

    def pause(self, seconds: float) -> None:
        """Wait ``seconds`` between retries; raise ``TimeoutError`` once abandoned."""
        if self._abandoned.wait(seconds):
            raise TimeoutError("call abandoned while waiting to retry")

    def abandon(self) -> None:
        with self._lock:
            self._abandoned.set()
            closers, self._closers = self._closers, []
        for closer in closers:
            closer()
