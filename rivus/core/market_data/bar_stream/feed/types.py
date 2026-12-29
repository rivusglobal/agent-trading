"""Small value types and enums of ``rivus.core.market_data.bar_stream.feed``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rivus.core.market_data.bar_stream.shared.bar_record import (
    SHARED_BAR_SCHEMA_VERSION,
    VENDOR_BAR_SCHEMA_VERSION,
)
from rivus.core.market_data.bar_stream.types import PriceAdjustment


@dataclass(frozen=True)
class FeedWatermark:
    """``sealed_through``: every interval of the shard's streams ending at or before it is final.

    A vendor watermark also declares the bars' ``adjustment``; a trade-folded one carries none.
    """

    feed: str
    frequency: str  # ``Frequency.value``
    shard_index: int
    shard_count: int
    sealed_through: datetime
    heartbeat_at: datetime
    producer_epoch: int
    fold_version: int
    schema_version: int = SHARED_BAR_SCHEMA_VERSION
    adjustment: Optional[PriceAdjustment] = None

    def __post_init__(self) -> None:
        if (self.schema_version == VENDOR_BAR_SCHEMA_VERSION) != (self.adjustment is not None):
            raise ValueError(
                f"schema_version {self.schema_version}: adjustment must be declared exactly on "
                f"vendor watermarks, got {self.adjustment!r}"
            )
        if not self.feed:
            raise ValueError("FeedWatermark needs a feed")
        if self.shard_count < 1 or not 0 <= self.shard_index < self.shard_count:
            raise ValueError(f"shard {self.shard_index} of {self.shard_count} is not a valid shard")
        for name, stamp in (
            ("sealed_through", self.sealed_through),
            ("heartbeat_at", self.heartbeat_at),
        ):
            if stamp.tzinfo is None:
                raise ValueError(f"FeedWatermark {name} must be timezone-aware")
