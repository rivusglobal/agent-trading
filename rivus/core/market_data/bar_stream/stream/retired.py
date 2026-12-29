"""A stream that will never produce another bar.

A resolved prediction-market contract is retired, not dead: the producer says so on the stream's
own subject, after its last bar, so a consumer can tell the two apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bar_stream.stream.key import StreamKey


@dataclass(frozen=True)
class StreamRetired:
    stream: StreamKey
    retired_at: datetime
    producer_epoch: int

    def __post_init__(self) -> None:
        if self.retired_at.tzinfo is None:
            raise ValueError("StreamRetired retired_at must be timezone-aware")
