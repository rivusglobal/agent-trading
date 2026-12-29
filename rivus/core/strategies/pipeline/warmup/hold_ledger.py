"""WarmupHoldLedger: counts a strategy's warmup holds vs built books for the whole run."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from rivus.core.contracts.types import DatetimeSpan
from rivus.core.strategies.pipeline.error.errors import BookNeverFormedError


class WarmupHoldLedger:
    """Held decision bars vs bars that got past warmup, plus what the last hold waited on.

    One ledger per strategy instance, which is built per run.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        self.held = 0
        self.built = 0
        self._first_held_at: datetime | None = None
        self._last_held_at: datetime | None = None
        self._waiting_on: dict[str, str] = {}

    def record_hold(self, at: datetime, waiting_on: Mapping[str, str]) -> None:
        self.held += 1
        if self._first_held_at is None:
            self._first_held_at = at
        self._last_held_at = at
        self._waiting_on = dict(waiting_on)

    def record_built(self) -> None:
        self.built += 1

    def assert_formed(self, window_start: datetime, window_end: datetime) -> None:
        """Raise BookNeverFormedError when the run held for warmup and never built."""
        if self.built > 0 or self._first_held_at is None or self._last_held_at is None:
            return
        raise BookNeverFormedError(
            source=self.source,
            window=DatetimeSpan(window_start, window_end),
            held_bars=self.held,
            held=DatetimeSpan(self._first_held_at, self._last_held_at),
            waiting_on=self._waiting_on,
        )
