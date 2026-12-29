"""One vendor feed: its instrument prefix, JetStream stream and bar
semantics."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from rivus.core.market_data.bar_stream.types import PriceAdjustment
from rivus.core.market_data.bar_stream.vendor.constant import (
    TIINGO_IEX_FEED,
    TIINGO_IEX_STREAM,
    VENDOR_BAR_FREQUENCY,
)


@dataclass(frozen=True)
class VendorFeedConfig:
    feed: str
    stream: str
    frequency: str
    adjustment: PriceAdjustment

    def __post_init__(self) -> None:
        if not self.feed or not self.stream:
            raise ValueError("a vendor feed needs a feed prefix and a stream name")
        if self.frequency != VENDOR_BAR_FREQUENCY:
            raise ValueError(
                f"vendor feed {self.feed}: frequency {self.frequency!r} is unsupported, "
                f"only {VENDOR_BAR_FREQUENCY!r} is fetched"
            )

    @property
    def stream_for_feed(self) -> Mapping[str, str]:
        """The ``NatsBarStreamPublisherConfig.stream_for_feed`` entry of this feed."""
        return MappingProxyType({self.feed: self.stream})


TIINGO_IEX = VendorFeedConfig(
    feed=TIINGO_IEX_FEED,
    stream=TIINGO_IEX_STREAM,
    frequency=VENDOR_BAR_FREQUENCY,
    adjustment=PriceAdjustment.RAW,
)

VENDOR_FEEDS: Mapping[str, VendorFeedConfig] = MappingProxyType({TIINGO_IEX.feed: TIINGO_IEX})
