"""Where a producer records that its feed is alive."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class FeedHeartbeatSink(Protocol):
    def record_heartbeat(self, feed: str, at: datetime) -> None:
        """Record that ``feed``'s producer was alive at ``at`` (timezone-aware). Raises
        ``FeedHeartbeatWriteError`` when the store cannot be written."""
        ...
