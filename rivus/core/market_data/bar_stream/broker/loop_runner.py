"""A private asyncio loop on its own thread, so sync engine code can drive nats-py.

nats-py is bound to the loop it connected on, so every broker coroutine of one subscriber runs here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

from rivus.core.infra.process.spawn_hook import require_thread_spawner

T = TypeVar("T")


class NatsLoopRunner:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = require_thread_spawner()(self._loop.run_forever, "nats-bar-stream")

    def run(self, coroutine: Coroutine[Any, Any, T], timeout_seconds: float) -> T:
        """Run ``coroutine`` on the loop and wait; a timeout cancels it and raises
        ``TimeoutError``."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout_seconds)
        except TimeoutError:
            future.cancel()
            raise

    def close(self) -> None:
        """Stop the loop and join the thread. Safe to call twice."""
        if self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()
