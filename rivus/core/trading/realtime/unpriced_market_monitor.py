"""Observes followed markets the engine cannot price.

Observational only. Stall and zero-intent alarms fire once per episode and re-arm when the condition
clears.
It never creates a bar, quote or intent. A market is unpriced while it has neither a valid two-sided
quote nor a sealed bar. Stall: unpriced for ``stall_seconds`` (clock tick). Zero intents:
``zero_intent_ticks`` consecutive evaluations with no intent while a followed market is unpriced.
"""

from __future__ import annotations

from datetime import datetime


class UnpricedMarketMonitor:
    """Pure state machine; the caller supplies the clock and the unpriced set."""

    def __init__(self, *, stall_seconds: float, zero_intent_ticks: int) -> None:
        self._stall_seconds = stall_seconds
        self._zero_intent_ticks = zero_intent_ticks
        self._unpriced_since: dict[str, datetime] = {}
        self._stalled: frozenset[str] = frozenset()
        self._zero_intent_streak = 0
        self._zero_intent_alarm = False

    @property
    def stalled(self) -> frozenset[str]:
        """Markets currently past the stall threshold."""
        return self._stalled

    @property
    def zero_intent_alarm(self) -> bool:
        return self._zero_intent_alarm

    def observe_clock(self, now: datetime, unpriced: frozenset[str]) -> tuple[str, ...]:
        """Markets that crossed the stall threshold on this tick (sorted)."""
        self._unpriced_since = {
            instrument_id: self._unpriced_since.get(instrument_id, now)
            for instrument_id in unpriced
        }
        stalled = frozenset(
            instrument_id
            for instrument_id, since in self._unpriced_since.items()
            if (now - since).total_seconds() >= self._stall_seconds
        )
        newly = tuple(sorted(stalled - self._stalled))
        self._stalled = stalled
        return newly

    def observe_evaluation(self, n_intents: int, unpriced: frozenset[str]) -> bool:
        """True on the evaluation that raises the zero-intent alarm."""
        if n_intents > 0 or not unpriced:
            self._zero_intent_streak = 0
            self._zero_intent_alarm = False
            return False
        self._zero_intent_streak += 1
        if self._zero_intent_streak >= self._zero_intent_ticks and not self._zero_intent_alarm:
            self._zero_intent_alarm = True
            return True
        return False
