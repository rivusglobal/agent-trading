"""Clock contract: the single "what time is it" seam.

Realtime uses :class:`SystemClock`; backtest uses
:class:`rivus.core.backtesting.simulated_clock.SimulatedClock` driven by replayed
events.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Source of the current instant.

    Implementations MUST return a timezone-aware UTC ``datetime``.
    """

    def now(self) -> datetime:
        """Return the current instant as a tz-aware UTC ``datetime``."""
        ...


class SystemClock:
    """Wall-clock :class:`Clock` — the realtime default."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)
