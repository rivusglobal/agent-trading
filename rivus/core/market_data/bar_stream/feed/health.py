"""Whether the venue feed under a producer shard is alive."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class FeedHealth(Protocol):
    def is_alive(self, now: datetime) -> bool:
        """Per feed or shard, never per instrument: a quiet instrument is normal."""
        ...
