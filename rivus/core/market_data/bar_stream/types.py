"""Small value types and enums of ``rivus.core.market_data.bar_stream``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, StrEnum
from typing import Optional

from rivus.core.market_data.bar_stream.bar.errors import BarStreamDecodeError
from rivus.core.market_data.bar_stream.errors import (
    WriterFencedAfterEvictionError,
    WriterFencedError,
)


class EntryKind(StrEnum):
    BAR = "bar"
    WATERMARK = "watermark"
    RETIRED = "retired"
    CLAIM = "claim"


class LatchReason(str, Enum):
    """Closed set; every latch is counted under exactly one."""

    PUBLISH_TIMEOUT = "publish_timeout"
    FENCED = "fenced"
    FENCED_AFTER_EVICTION = "fenced_after_eviction"
    DECODE = "decode"
    FLAPPING = "flapping"
    REREAD_FAILED = "reread_failed"
    OTHER = "other"

    @classmethod
    def of(cls, exc: Exception) -> LatchReason:
        """The reason a publish error carries: by type, the eviction subclass first."""
        if isinstance(exc, WriterFencedAfterEvictionError):
            return cls.FENCED_AFTER_EVICTION
        if isinstance(exc, WriterFencedError):
            return cls.FENCED
        if isinstance(exc, BarStreamDecodeError):
            return cls.DECODE
        if isinstance(exc, TimeoutError):
            return cls.PUBLISH_TIMEOUT
        return cls.OTHER


class NumericKind(StrEnum):
    FLOAT = "float"
    DECIMAL = "decimal"


class PriceAdjustment(StrEnum):
    RAW = "raw"
    SPLIT_ADJUSTED = "split_adjusted"


class PrintQuarantineReason(str, Enum):
    """Closed set; every quarantined event is counted under exactly one."""

    UNKNOWN_INSTRUMENT = "unknown_instrument"
    EVENT_TYPE_NOT_TRADE = "event_type_not_trade"
    MALFORMED_PAYLOAD = "malformed_payload"
    TIMESTAMP_NOT_AWARE = "timestamp_not_aware"
    TIMESTAMP_TOO_FAR_AHEAD = "timestamp_too_far_ahead"
    TIMESTAMP_TOO_FAR_BEHIND = "timestamp_too_far_behind"
    BEHIND_PUBLISHED_BARS = "behind_published_bars"
    DUPLICATE_EVENT_ID = "duplicate_event_id"
    STALE_PRINT_WHILE_NOT_LIVE = "stale_print_while_not_live"
    PRICE_NOT_A_NUMBER_TYPE = "price_not_a_number_type"
    PRICE_NOT_FINITE = "price_not_finite"
    PRICE_NOT_POSITIVE = "price_not_positive"
    PRICE_OUT_OF_RANGE = "price_out_of_range"
    SIZE_NOT_A_NUMBER_TYPE = "size_not_a_number_type"
    SIZE_NOT_FINITE = "size_not_finite"
    SIZE_NEGATIVE = "size_negative"
    SIZE_ZERO = "size_zero"
    SIZE_OUT_OF_RANGE = "size_out_of_range"


@dataclass(frozen=True)
class RestartGap:
    """Nothing was folded for the shard between ``gap_start`` (predecessor's last heartbeat)
    and ``gap_end`` (successor start); bars missing there are lost, not quiet.

    ``gap_start`` is ``None`` when the heartbeat is untrusted: a real gap of unknown
    start, never zero width.
    """

    shard_index: int
    previous_epoch: int
    new_epoch: int
    gap_start: Optional[datetime]
    gap_end: datetime

    def __post_init__(self) -> None:
        if self.new_epoch <= self.previous_epoch:
            raise ValueError(f"epoch must rise: {self.previous_epoch} -> {self.new_epoch}")
        if self.gap_start is not None and self.gap_end < self.gap_start:
            raise ValueError(f"gap ends before it starts: {self.gap_start} > {self.gap_end}")
