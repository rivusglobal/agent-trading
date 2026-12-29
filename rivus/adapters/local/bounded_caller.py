"""Hard wall-clock bound on one blocking network call."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future
from functools import partial
from typing import Callable, TypeVar

from rivus.core.infra.process.handoff import ThreadHandoff
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.execution.call_abandonment import CallAbandonment

logger = logging.getLogger(__name__)

T = TypeVar("T")


class BoundedCaller:
    """Runs a blocking network call in a daemon worker and waits for it at
    most ``timeout_seconds``.

    A socket timeout cannot bound a call: DNS takes no timeout at all, and a
    peer dripping one byte per receive timeout never trips one. The join here
    does. On timeout the caller raises ``unavailable`` and ABANDONS the worker:
    its :class:`CallAbandonment` closers run (shutting the sockets the worker
    registered, so it fails promptly instead of lingering), and its per-call
    result holder is never read again, so a late result is discarded and the
    worker changes no other state.

    At most ``max_live_workers`` workers (in flight or abandoned and still
    blocked) exist at once; the slot is reserved under the lock before the
    worker starts, so concurrent callers cannot exceed it. Past the cap a call
    raises ``saturated`` without starting a thread or touching the network.

    An ``Exception`` the call raises reaches the caller unchanged (the call
    owns its error contract, e.g. a venue's 4xx-vs-ambiguous split). Anything
    else (a ``BaseException`` that is not an ``Exception``), a failed
    ``Thread.start`` and a timeout are all ``unavailable``.
    """

    def __init__(
        self,
        *,
        name: str,
        max_live_workers: int,
        unavailable: type[Exception],
        saturated: type[Exception],
    ) -> None:
        if max_live_workers < 1:
            raise ValueError(f"max_live_workers must be at least 1, got {max_live_workers}")
        self._name = name
        self._max_live_workers = max_live_workers
        self._unavailable = unavailable
        self._saturated = saturated
        self._workers: list[threading.Thread] = []
        self._lock = threading.Lock()

    def live_workers(self) -> int:
        """Workers still alive: in flight, or abandoned and still blocked."""
        with self._lock:
            self._workers[:] = [worker for worker in self._workers if worker.is_alive()]
            return len(self._workers)

    def call(self, fn: Callable[[CallAbandonment], T], timeout_seconds: float) -> T:
        if timeout_seconds <= 0:
            raise self._unavailable(f"{self._name}: no time left in the call budget")
        abandonment = CallAbandonment()
        outcome: Future[T] = Future()
        # The hand-off records the call's result or exception on the per-call future.
        worker = threading.Thread(
            target=ThreadHandoff(outcome, partial(fn, abandonment)), name=self._name, daemon=True
        )
        with self._lock:
            self._workers[:] = [alive for alive in self._workers if alive.is_alive()]
            if len(self._workers) >= self._max_live_workers:
                logger.error(
                    "bounded_call_saturated",
                    extra={"call_name": self._name, "live_workers": len(self._workers)},
                )
                raise self._saturated(
                    f"{self._name}: {len(self._workers)} earlier calls are still blocked on "
                    "the network; refusing to start another"
                )
            try:
                worker.start()
            except RuntimeError as exc:  # sanctioned: OS thread creation (resource limits)
                raise self._unavailable(
                    f"{self._name}: could not start a worker ({stored_class_name(exc)})"
                ) from None
            self._workers.append(worker)
        worker.join(timeout=timeout_seconds)
        if worker.is_alive():
            abandonment.abandon()
            raise self._unavailable(
                f"{self._name}: did not complete within {timeout_seconds:.3f}s (DNS, connect, "
                "headers or body); abandoned"
            )
        failure = outcome.exception()
        if failure is None:
            return outcome.result()
        if isinstance(failure, Exception):
            raise failure
        raise self._unavailable(
            f"{self._name}: worker ended with {stored_class_name(failure)}"
        ) from None
