"""Structured payload for a repeated primary-feed silence heartbeat."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rivus.core.trading.realtime.feed_outage_classification import FeedOutageClassification


@dataclass(frozen=True)
class FeedSilenceEvent:
    """One heartbeat emitted while a primary-feed silence episode is open.

    Repeats every poll tick while the episode is open.
    ``silence_duration_seconds`` grows across events of one ``episode_id``; log-based alerting keys
    recency on that.
    """

    instrument_id: str
    active_instrument_ids: tuple[str, ...]
    primary_frequency: str
    silence_started_at: datetime
    last_sealed_bar_at: Optional[datetime]
    checked_at: datetime
    silence_duration_seconds: float
    classification: FeedOutageClassification
    episode_id: int
