"""A wall-clock deadline shared by the ensurers of one resolve (budgets are
deadlines)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

from rivus.core.market_data.baskets.errors import BasketDeadlineExpiredError


@dataclass(frozen=True)
class EnsureDeadline:
    """``at`` is on ``clock``'s timeline (``time.monotonic`` in production, injected in tests)."""

    at: float
    clock: Callable[[], float]

    @classmethod
    def after(cls, seconds: float, clock: Callable[[], float] = time.monotonic) -> "EnsureDeadline":
        return cls(clock() + seconds, clock)

    def expired(self) -> bool:
        return self.clock() >= self.at

    def remaining(self) -> float:
        return self.at - self.clock()

    def request_timeout(self, configured: float, what: str) -> float:
        """``configured`` clamped to the budget left, so one in-flight call cannot outlive the
        deadline.

        Raises ``BasketDeadlineExpiredError`` when nothing is left.
        """
        remaining = self.remaining()
        if remaining <= 0:
            raise BasketDeadlineExpiredError(f"deadline expired before the next {what} request")
        return min(configured, remaining)

    def sleep_budget(self, seconds: float) -> float:
        """``seconds`` clamped to the budget left (never negative); the next request re-checks."""
        return min(seconds, max(0.0, self.remaining()))


NO_DEADLINE = EnsureDeadline.after(math.inf)
