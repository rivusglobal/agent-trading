"""A bucket the streaming producer joined mid-way and so never publishes (shared bar stream)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bar_stream.stream.key import StreamKey


@dataclass(frozen=True)
class NeededFillRange:
    """The bucket ``[start, end)`` of ``stream`` began before the producer started observing the
    series (start, add or recovery), so the producer drops it and the seeder / gap fill must
    supply it from vendor candles. A join exactly on a bucket boundary has none."""

    stream: StreamKey
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"fill range ends before it starts: {self.start} >= {self.end}")
