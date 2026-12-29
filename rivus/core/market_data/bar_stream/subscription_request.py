"""What a consumer asks a bar stream for."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.start import StreamStart


@dataclass(frozen=True)
class SubscriptionRequest:
    starts: tuple[StreamStart, ...]

    def __post_init__(self) -> None:
        if not self.starts:
            raise ValueError("a subscription needs at least one stream")
        streams = [start.stream for start in self.starts]
        if len(set(streams)) != len(streams):
            raise ValueError(f"a stream is requested twice: {streams}")

    @property
    def streams(self) -> tuple[StreamKey, ...]:
        return tuple(start.stream for start in self.starts)
