"""The two outbound-request pacing primitives, as sibling classes.

:class:`TokenBucketRateLimiter` paces a steady rate with burst;
:class:`RollingWindowRateLimiter` enforces a hard "N per rolling T seconds" cap. They are not
interchangeable and one client may need both (a venue's candles and stricter
history-candles endpoints). A token bucket cannot express a rolling cap: its worst case in a
window is ``burst + rate * T``, over budget for any ``burst > 0``.

Data clients share this token bucket; live order-execution adapters deliberately keep their
own.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque, Optional


class TokenBucketRateLimiter:
    """Pace requests at ``rate`` per second with a burst of ``burst``.

    Thread-safe; ``clock``/``sleep`` are injectable. Cannot express a rolling-window cap:
    use :class:`RollingWindowRateLimiter`.
    """

    def __init__(
        self,
        rate: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {rate}")
        if burst <= 0:
            raise ValueError(f"burst must be positive, got {burst}")
        self.rate = rate
        self.burst = burst
        self._tokens = float(burst)
        self._clock = clock
        self._sleep = sleep
        self._last_time = clock()
        self._lock = threading.Lock()

    def acquire(self, tokens: int = 1, timeout: Optional[float] = None) -> bool:
        """Take ``tokens``, blocking as needed. False only if ``timeout`` would be exceeded.

        Single pass by design: sleep the deficit, then advance the logical clock and grant. A
        sleep-and-recheck loop livelocked on floating-point residue. The lock spans the
        sleep, which costs nothing since the rate is the ceiling.
        """
        if tokens <= 0:
            raise ValueError(f"tokens must be positive, got {tokens}")
        if tokens > self.burst:
            raise ValueError(
                f"cannot acquire {tokens} tokens from a bucket whose burst is {self.burst}: "
                "the request can never be satisfied"
            )
        with self._lock:
            now = self._clock()
            # Clamp to >= 0: after a paced wait ``_last_time`` sits ahead of a
            # frozen or non-monotonic injected clock, and a negative delta must
            # never manufacture or destroy tokens.
            elapsed = max(0.0, now - self._last_time)
            available = min(float(self.burst), self._tokens + elapsed * self.rate)
            if available >= tokens:
                self._tokens = available - tokens
                self._last_time = now
                return True
            wait = (tokens - available) / self.rate
            if timeout is not None and wait > timeout:
                # Caller declined to wait this long: bank the refill, consume nothing.
                self._tokens = available
                self._last_time = now
                return False
            self._sleep(wait)
            # By construction ``available + wait * rate == tokens``, so the balance
            # after granting is exactly zero. Asserting that arithmetic rather than
            # re-deriving it from the clock is what makes this terminate.
            self._tokens = 0.0
            self._last_time = now + wait
            return True

    def wait(self, tokens: int = 1) -> None:
        """Take ``tokens``, waiting as long as necessary."""
        self.acquire(tokens, timeout=None)


class RollingWindowRateLimiter:
    """Cap dispatches at ``max_requests`` per rolling ``window_seconds``. Thread-safe;
    ``clock`` and ``sleep`` are injectable.
    """

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._dispatch_times: Deque[float] = deque(maxlen=max_requests)
        self._lock = threading.Lock()

    def wait(self, sleep: Callable[[float], None] = time.sleep) -> None:
        """Block until dispatching now stays within budget, re-checking the clock after each
        sleep (sleep guarantees only "at least").
        """
        while True:
            with self._lock:
                now = self._clock()
                if len(self._dispatch_times) < self.max_requests:
                    self._dispatch_times.append(now)
                    return
                wait_time = self._dispatch_times[0] + self.window_seconds - now
                if wait_time <= 0:
                    self._dispatch_times.append(now)
                    return
            sleep(wait_time)
