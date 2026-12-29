"""One typed frame of the parent-staged bar stream pipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Mapping, TypeAlias

from rivus.core.market_data.bar_stream.bar.types import BarStreamFrameKind
from rivus.core.market_data.bar_stream.constant import BAR_STREAM_MAX_FAILURE_CHARS
from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.status import StreamStatus
from rivus.core.market_data.bar_stream.subscription_request import SubscriptionRequest


@dataclass(frozen=True)
class RequestFrame:
    kind: ClassVar[BarStreamFrameKind] = BarStreamFrameKind.REQUEST
    request: SubscriptionRequest


@dataclass(frozen=True)
class StatusesFrame:
    kind: ClassVar[BarStreamFrameKind] = BarStreamFrameKind.STATUSES
    statuses: Mapping[StreamKey, StreamStatus]


@dataclass(frozen=True)
class EntryFrame:
    kind: ClassVar[BarStreamFrameKind] = BarStreamFrameKind.ENTRY
    entry: StreamEntry


@dataclass(frozen=True)
class CaughtUpFrame:
    kind: ClassVar[BarStreamFrameKind] = BarStreamFrameKind.CAUGHT_UP


@dataclass(frozen=True)
class FailureFrame:
    kind: ClassVar[BarStreamFrameKind] = BarStreamFrameKind.FAILURE
    message: str

    def __post_init__(self) -> None:
        if len(self.message) > BAR_STREAM_MAX_FAILURE_CHARS:
            raise ValueError(f"failure text is over {BAR_STREAM_MAX_FAILURE_CHARS} characters")


BarStreamFrame: TypeAlias = RequestFrame | StatusesFrame | EntryFrame | CaughtUpFrame | FailureFrame
