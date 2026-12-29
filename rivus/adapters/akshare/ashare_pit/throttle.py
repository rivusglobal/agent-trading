"""Serial vendor throttle: min interval + jitter, exponential backoff, bounded retries."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

from rivus.adapters.akshare.ashare_pit.constant import (
    THROTTLE_BACKOFF_BASE_S,
    THROTTLE_CALL_TIMEOUT_S,
    THROTTLE_JITTER_S,
    THROTTLE_MIN_INTERVAL_S,
    THROTTLE_RETRIES,
)
from rivus.adapters.akshare.ashare_pit.errors import VendorTimeoutError
from rivus.core.infra.failures.closed import capture_failure
from rivus.core.infra.failures.lens import FailureLens


@dataclass(frozen=True)
class ThrottlePacing:
    min_interval: float = THROTTLE_MIN_INTERVAL_S
    jitter: float = THROTTLE_JITTER_S
    retries: int = THROTTLE_RETRIES
    backoff_base: float = THROTTLE_BACKOFF_BASE_S


@dataclass(frozen=True)
class ThrottleTimers:
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    rand: Callable[[], float] = random.random


logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


# The worker thread hands whatever its call raised to the caller's thread, which re-raises
# it unchanged; nothing is stored or logged from the exception object.
def _log_vendor_call_failed(exc: BaseException) -> None:
    logger.warning("ashare_pit_vendor_call_failed", extra={"error_type": type(exc).__name__})


_HANDOFF_LENS: FailureLens[BaseException] = FailureLens(
    lambda _exc: "", lambda exc: exc, _log_vendor_call_failed, capture_signals=True, quiet=True
)


_DEFAULT_PACING = ThrottlePacing()
_DEFAULT_TIMERS = ThrottleTimers()


class Throttle:
    """Every vendor call goes through :meth:`call` (pattern of a-stock-data ``em_get``)."""

    def __init__(
        self,
        pacing: ThrottlePacing = _DEFAULT_PACING,
        timers: ThrottleTimers = _DEFAULT_TIMERS,
        timeout: float | None = THROTTLE_CALL_TIMEOUT_S,
    ) -> None:
        self._timeout = timeout
        self._min_interval = pacing.min_interval
        self._jitter = pacing.jitter
        self._retries = pacing.retries
        self._backoff_base = pacing.backoff_base
        self._sleep = timers.sleep
        self._clock = timers.clock
        self._rand = timers.rand
        self._last: float | None = None
        self.calls = 0

    def _wait(self) -> None:
        if self._last is not None:
            gap = self._min_interval + self._rand() * self._jitter - (self._clock() - self._last)
            if gap > 0:
                self._sleep(gap)

    def _run_with_timeout(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """
        Run ``fn`` in a daemon thread; abandon it (it may stay blocked on its socket) on
        timeout.
        """
        if self._timeout is None:
            return fn(*args, **kwargs)
        values: list[R] = []
        errors: list[BaseException] = []

        def work() -> None:
            capture_failure(
                "ashare_pit.throttle.worker",
                lambda: values.append(fn(*args, **kwargs)),
                lens=_HANDOFF_LENS,
                otherwise=lambda record: errors.append(record.detail),
            )

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(self._timeout)
        if worker.is_alive():
            raise VendorTimeoutError(self._timeout)
        if errors:
            raise errors[0]
        return values[0]

    def call(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        for attempt in range(self._retries + 1):
            self._wait()
            self._last = self._clock()
            self.calls += 1
            try:
                return self._run_with_timeout(fn, *args, **kwargs)
            except VendorTimeoutError:
                raise  # a hung socket is not retried: the next try would hang for the same time
            except Exception:  # vendor I/O: retried with backoff, re-raised after the last try
                if attempt == self._retries:
                    raise
                self._sleep(self._backoff_base**attempt)
        raise AssertionError("unreachable")
