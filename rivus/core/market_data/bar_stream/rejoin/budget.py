"""Cumulative cap on in-process rejoins of one shared-stream client."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable

from rivus.core.market_data.bar_stream.constant import (
    MAX_REJOINS_PER_WINDOW,
    REJOIN_WINDOW_SECONDS,
)
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class RejoinBudget:
    def __init__(
        self,
        monotonic: Callable[[], float] = time.monotonic,
        limit: int = MAX_REJOINS_PER_WINDOW,
    ) -> None:
        self._monotonic = monotonic
        self._limit = limit
        self._spent: deque[float] = deque()

    def spend(self, cause: SharedBarError) -> None:
        """Count one rejoin; raise ``cause`` when the window already holds the maximum."""
        now = self._monotonic()
        while self._spent and now - self._spent[0] > REJOIN_WINDOW_SECONDS:
            self._spent.popleft()
        if len(self._spent) >= self._limit:
            raise cause
        self._spent.append(now)
