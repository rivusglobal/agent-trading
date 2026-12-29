"""One stream a consumer wants and where its history must begin."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bar_stream.stream.key import StreamKey


@dataclass(frozen=True)
class StreamStart:
    """``from_time`` is matched against entry event time (bar start). A stream may deliver
    earlier entries as well; the consumer de-duplicates by ``(instrument, start)``."""

    stream: StreamKey
    from_time: datetime

    def __post_init__(self) -> None:
        if self.from_time.tzinfo is None:
            raise ValueError(f"StreamStart {self.stream} from_time must be timezone-aware")
