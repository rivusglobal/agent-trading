"""Replay-driven :class:`~rivus.core.contracts.clock.Clock`."""

from __future__ import annotations

from datetime import datetime, timezone


class SimulatedClock:
    """A :class:`Clock` positioned by the replay loop, never the wall clock.

    Monotonic: :meth:`advance_to` raises on a backwards timestamp (out-of-order replay);
    re-advancing to the current one is a no-op, since instruments share bar timestamps.
    """

    def __init__(self, start: datetime) -> None:
        if start.tzinfo is None:
            raise ValueError("SimulatedClock start must be timezone-aware")
        self._now = start.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self._now

    def advance_to(self, timestamp: datetime) -> None:
        """Move the replay position forward to ``timestamp``."""
        if timestamp.tzinfo is None:
            raise ValueError("SimulatedClock.advance_to requires a timezone-aware timestamp")
        target = timestamp.astimezone(timezone.utc)
        if target < self._now:
            raise ValueError(
                "SimulatedClock cannot move backwards: "
                f"current={self._now.isoformat()} requested={target.isoformat()}"
            )
        self._now = target
