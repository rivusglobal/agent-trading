"""Feed liveness from the venue connection's own frames (the producer owns
it)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Optional

from rivus.core.market_data.bar_stream.constant import (
    FRAME_CLOCK_RACE_SECONDS,
    MAX_CONNECTION_SILENCE_SECONDS,
)


class ConnectionFeedHealth:
    """Alive while a frame (data, ping or pong) arrived within ``max_silence_seconds`` of ``now``.

    The connection's receive path calls ``record_frame`` for EVERY frame it reads and
    ``record_closed`` when the socket drops, so the producer's heartbeat can only advance on
    evidence the connection produced, never on a caller asserting it. No evidence, evidence
    from beyond ``FRAME_CLOCK_RACE_SECONDS`` in the future and a closed connection are all dead.
    One attribute holds the state, so the receive thread and the producer thread need no lock.

    ``at`` is ALWAYS the local clock at the moment the frame was read, the same clock the
    producer passes as ``now``; never a venue timestamp inside the frame. The latest recorded
    frame wins (not the latest time): a backward step of the local clock cannot stall liveness,
    and one future-stamped frame is dead only until the clock catches up, then replaced by the
    next frame.
    """

    def __init__(self, max_silence_seconds: float) -> None:
        if not math.isfinite(max_silence_seconds) or not (
            0 < max_silence_seconds <= MAX_CONNECTION_SILENCE_SECONDS
        ):
            raise ValueError(
                f"max_silence_seconds must be finite and in (0, {MAX_CONNECTION_SILENCE_SECONDS}], "
                f"got {max_silence_seconds}"
            )
        self._max_silence_seconds = max_silence_seconds
        self._last_frame_at: Optional[datetime] = None

    def record_frame(self, at: datetime) -> None:
        """A frame was read at local time ``at`` (timezone-aware, local receive clock)."""
        if at.tzinfo is None:
            raise ValueError("a frame time must be timezone-aware")
        self._last_frame_at = at

    def record_closed(self) -> None:
        self._last_frame_at = None

    def is_alive(self, now: datetime) -> bool:
        last = self._last_frame_at
        if last is None:
            return False
        return (
            -FRAME_CLOCK_RACE_SECONDS <= (now - last).total_seconds() <= self._max_silence_seconds
        )
