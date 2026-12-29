"""One entry a bar stream delivers: a sealed bar, a shard watermark, a claim or a retired
stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, TypeAlias

from rivus.core.market_data.bar_stream.bar.stream_subject import bar_subject, watermark_subject
from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import EntryKind


def _check_position(subject: object, stream_seq: object) -> None:
    if type(subject) is not str:
        raise ValueError(f"subject must be a str, got {safe_log_text(subject)}")
    if type(stream_seq) is not int or stream_seq < 1:
        raise ValueError(f"stream_seq must be a positive int, got {stream_seq!r}")


def _check_stream_subject(subject: str, stream: StreamKey) -> None:
    if subject != bar_subject(stream):
        raise ValueError(f"subject {safe_log_text(subject)} is not the subject of {stream}")


@dataclass(frozen=True)
class BarEntry:
    kind: ClassVar[EntryKind] = EntryKind.BAR
    subject: str
    stream_seq: int
    bar: SealedBarRecord

    def __post_init__(self) -> None:
        _check_position(self.subject, self.stream_seq)
        _check_stream_subject(self.subject, self.bar.stream)

    @property
    def event_time(self) -> datetime:
        """The time replay selects by: the bar start."""
        return self.bar.start


@dataclass(frozen=True)
class WatermarkEntry:
    kind: ClassVar[EntryKind] = EntryKind.WATERMARK
    subject: str
    stream_seq: int
    watermark: FeedWatermark

    def __post_init__(self) -> None:
        _check_position(self.subject, self.stream_seq)
        w = self.watermark
        if self.subject != watermark_subject(w.feed, w.frequency, w.shard_index):
            raise ValueError(f"subject {safe_log_text(self.subject)} is not the subject of {w}")

    @property
    def event_time(self) -> datetime:
        return self.watermark.sealed_through


@dataclass(frozen=True)
class RetiredEntry:
    kind: ClassVar[EntryKind] = EntryKind.RETIRED
    subject: str
    stream_seq: int
    retired: StreamRetired

    def __post_init__(self) -> None:
        _check_position(self.subject, self.stream_seq)
        _check_stream_subject(self.subject, self.retired.stream)

    @property
    def event_time(self) -> datetime:
        return self.retired.retired_at


@dataclass(frozen=True)
class ClaimEntry:
    kind: ClassVar[EntryKind] = EntryKind.CLAIM
    subject: str
    stream_seq: int
    claim: StreamClaim

    def __post_init__(self) -> None:
        _check_position(self.subject, self.stream_seq)
        _check_stream_subject(self.subject, self.claim.stream)

    @property
    def event_time(self) -> datetime:
        return self.claim.claimed_at


StreamEntry: TypeAlias = BarEntry | WatermarkEntry | RetiredEntry | ClaimEntry
