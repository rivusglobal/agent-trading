"""Rate limit for the per-decline log lines of a no-trade order decline."""

from __future__ import annotations

import threading

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.live.constant import DECLINE_LOG_EVERY
from rivus.core.trading.live.types import DeclineCount


class DeclineLogThrottle:
    """Throttle for decline logs.

    ``record`` returns the consecutive count of the declined reason (a new reason restarts at 1)
    and whether to log: a reason logs first time, then at most once per ``DECLINE_LOG_EVERY``
    declines of that instrument (flapping reasons log once per window each). ``clear`` (on
    success) resets it. Past ``max_instruments`` the least recently declined is evicted and
    evicting declines share one global 1-in-N cadence, unless ``first_decline_always_logs``
    (protective exits: size that table at least as large as the book). Internally locked.
    """

    def __init__(self, *, first_decline_always_logs: bool, max_instruments: int) -> None:
        self._first_decline_always_logs = first_decline_always_logs
        self._max_instruments = max_instruments
        # instrument -> (last reason, its consecutive count, declines since
        # clear, reason -> the decline number it was last logged at)
        self._counts: dict[
            str, tuple[OrderDeclineReason, int, int, dict[OrderDeclineReason, int]]
        ] = {}
        self._evicting_declines = 0
        self._lock = threading.Lock()

    def record(self, instrument_id: str, reason: OrderDeclineReason) -> DeclineCount:
        with self._lock:
            previous = self._counts.pop(instrument_id, None)
            evicting = previous is None and len(self._counts) >= self._max_instruments
            if evicting:
                del self._counts[next(iter(self._counts))]
            logged_at: dict[OrderDeclineReason, int]
            if previous is None:
                count, total, logged_at = 1, 1, {}
            else:
                last_reason, last_count, last_total, logged_at = previous
                count = last_count + 1 if last_reason is reason else 1
                total = last_total + 1
            if evicting and self._first_decline_always_logs:
                due = True
            elif evicting:
                self._evicting_declines += 1
                due = self._evicting_declines % DECLINE_LOG_EVERY == 1 or DECLINE_LOG_EVERY == 1
            else:
                last_logged = logged_at.get(reason)
                due = last_logged is None or total - last_logged >= DECLINE_LOG_EVERY
            if due:
                logged_at[reason] = total
            self._counts[instrument_id] = (reason, count, total, logged_at)
        return DeclineCount(count=count, due=due)

    def clear(self, instrument_id: str) -> None:
        with self._lock:
            self._counts.pop(instrument_id, None)
