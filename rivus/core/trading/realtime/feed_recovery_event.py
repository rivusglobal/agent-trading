"""Structured payload emitted once when a primary-feed silence episode ends."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class FeedRecoveryEvent:
    """Fires exactly once per silence episode, when a live primary bar seals."""

    instrument_id: str
    episode_id: int
    silence_started_at: datetime
    recovered_at: datetime
    total_silence_seconds: float
    recovered_bar_timestamp: datetime
