"""Low-rate ``engine_heartbeat`` log line that tells a quiet engine from a stuck one."""

from __future__ import annotations

import logging
import threading
from datetime import datetime

logger = logging.getLogger(__name__)


class EngineHeartbeat:
    """Counts events consumed and bars sealed, and logs one structured line per ``emit``.

    ``record_event`` runs on the event-loop thread, ``record_clock_seal`` on the clock-seal
    thread and ``emit`` on the heartbeat timer thread; a lock keeps each emitted line a
    consistent snapshot. A line whose ``events_total`` has not moved while
    ``seconds_since_last_event`` grows is a quiet or stuck feed; the timer thread still
    emits, so the process itself is alive.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events_total = 0
        self._sealed_bars_total = 0
        self._last_event_at: datetime | None = None

    def record_event(self, sealed_bar_count: int, now: datetime) -> None:
        with self._lock:
            self._events_total += 1
            self._sealed_bars_total += sealed_bar_count
            self._last_event_at = now

    def record_clock_seal(self, sealed_bar_count: int) -> None:
        """Count bars the clock sealed; they are not feed events."""
        with self._lock:
            self._sealed_bars_total += sealed_bar_count

    def emit(self, now: datetime) -> None:
        with self._lock:
            events_total = self._events_total
            sealed_bars_total = self._sealed_bars_total
            last_event_at = self._last_event_at
        logger.info(
            "engine_heartbeat",
            extra={
                "events_total": events_total,
                "sealed_bars_total": sealed_bars_total,
                "seconds_since_last_event": (
                    None if last_event_at is None else (now - last_event_at).total_seconds()
                ),
            },
        )
