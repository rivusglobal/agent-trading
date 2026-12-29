"""What one bar stream client pins: the ``(fold_version, adjustment)`` it accepts.

Derived from a feed, never defaulted (tick feed: fold 1, no adjustment; vendor feed:
fold 2 with its declared adjustment; anything else raises). Mixed feeds use one
client per pin (``partition_by_pin``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bar_stream.bar.stream_subject import feed_of
from rivus.core.market_data.bar_stream.constant import BAR_FOLD_VERSION, VENDOR_FETCH_FOLD_VERSION
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import PriceAdjustment
from rivus.core.market_data.bar_stream.vendor.feed_config import VENDOR_FEEDS


@dataclass(frozen=True)
class BarStreamPin:
    fold_version: int
    adjustment: Optional[PriceAdjustment]

    @classmethod
    def of_feed(cls, feed: str) -> BarStreamPin:
        if feed in VENDOR_FEEDS:
            return cls(VENDOR_FETCH_FOLD_VERSION, VENDOR_FEEDS[feed].adjustment)
        descriptors = require_venue_descriptors()
        venue = descriptors.venue_for_prefix(feed)
        if venue is not None and descriptors.require(venue).tick_folded_feed:
            return cls(BAR_FOLD_VERSION, None)
        raise SharedBarError(f"feed {safe_log_text(feed)} has no bar stream producer")

    @classmethod
    def partition_by_pin(cls, instruments: Iterable[str]) -> dict[BarStreamPin, tuple[str, ...]]:
        """Instruments grouped by the pin of their feed, in first-seen order."""
        grouped: dict[BarStreamPin, list[str]] = {}
        for instrument_id in instruments:
            grouped.setdefault(cls.of_feed(feed_of(instrument_id)), []).append(instrument_id)
        if not grouped:
            raise SharedBarError("an engine on the bar stream needs at least one feed")
        return {pin: tuple(held) for pin, held in grouped.items()}
