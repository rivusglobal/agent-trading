"""Market Event Contract (Truth Tape)"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

if TYPE_CHECKING:
    from rivus.core.market_data.bars.bar_builder import Frequency, Numeric

# Tolerance for clock skew between exchange and local clocks.
# Exchange timestamps can be ahead due to network latency and clock differences.
_CLOCK_SKEW_TOLERANCE = timedelta(seconds=10)


class _LazyEventIdSentinel(str):
    """Identity-only sentinel marking a MarketEvent whose event_id is computed on first read."""


_LAZY_EVENT_ID: str = _LazyEventIdSentinel()


class EventType(str, Enum):
    """Types of market events"""

    TRADE = "trade"
    BOOK_L2 = "book_l2"
    BOOK_L1 = "book_l1"  # Top of book (BBO)
    QUOTE = "quote"
    BAR = "bar"  # Sealed OHLCV bar; timestamp is the interval START


@dataclass(frozen=True)
class EventHeader:
    """Where and when one event happened: the fields every event factory stamps."""

    instrument_id: str
    timestamp: datetime
    sequence: int
    provider: str = "unknown"
    arrival_timestamp: Optional[datetime] = None


@dataclass(frozen=True)
class BarValues:
    """One sealed bar's OHLCV, plus the taker split, trade count and VWAP when carried."""

    open: "Numeric"
    high: "Numeric"
    low: "Numeric"
    close: "Numeric"
    volume: "Numeric"
    buy_volume: Optional["Numeric"] = None
    sell_volume: Optional["Numeric"] = None
    trade_count: Optional[int] = None
    vwap: Optional["Numeric"] = None
    split_factor: Optional["Numeric"] = None
    price_scale_factor: Optional["Numeric"] = None


@dataclass(frozen=True)
class MarketEvent:
    """Immutable market data event (truth tape)."""

    # Identity
    event_id: str  # Content-based hash for idempotency
    instrument_id: str  # Format: "market:feedcode" (e.g., "<venue>_spot:BTC-USD")

    # Type and payload
    event_type: EventType
    payload: Dict[str, Any]  # Event-specific data

    # Ordering
    timestamp: datetime  # Exchange timestamp (when event occurred)
    # The venue's ordering id where the feed sends one, else a local ordinal. It orders
    # events of one type only and is not contiguous; the venue adapter checks continuity.
    sequence: int

    # Metadata
    arrival_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    provider: str = "unknown"

    # Out-of-band per-event metadata (e.g. NBA gamestate). NOT part of the
    # content-addressed event_id — two events with identical price/payload but
    # different metadata are the same event for dedup purposes.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate event invariants"""
        # Validate instrument_id format
        if ":" not in self.instrument_id:
            raise ValueError(
                f"instrument_id must be 'market:feedcode' format, got: {self.instrument_id}"
            )

        # Validate sequence
        if self.sequence < 0:
            raise ValueError(f"sequence must be >= 0, got: {self.sequence}")

        # Validate timestamp (allow clock skew for exchange timestamps)
        # Exchange timestamps can be slightly ahead due to network latency and clock differences
        if self.timestamp > self.arrival_timestamp + _CLOCK_SKEW_TOLERANCE:
            raise ValueError(
                f"timestamp {self.timestamp} is >{_CLOCK_SKEW_TOLERANCE.total_seconds()}s after "
                f"arrival_timestamp {self.arrival_timestamp}"
            )

        if self.event_id is _LAZY_EVENT_ID:
            object.__delattr__(self, "event_id")

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> str:
            if name == "event_id":
                computed = self.compute_event_id(
                    self.instrument_id, self.timestamp, self.event_type, self.payload
                )
                object.__setattr__(self, "event_id", computed)
                return computed
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @staticmethod
    def compute_event_id(
        instrument_id: str,
        timestamp: datetime,
        event_type: EventType,
        payload: Dict[str, object],
    ) -> str:
        """Compute content-based event ID for idempotency."""
        content = {
            "instrument_id": instrument_id,
            "timestamp": timestamp.isoformat(),
            "event_type": event_type.value,
            "payload": payload,
        }
        # default=str: BAR payloads carry Decimal OHLCV values (for
        # exact high-precision price round-tripping) which json.dumps cannot
        # serialize natively. Existing TRADE/BOOK_L2 payloads are already
        # float/list/str, so this is additive — their hashes are unchanged
        # (see tests/v3/contracts/test_market_event.py golden-hash regression).
        content_str = json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(content_str.encode()).hexdigest()[:16]

    @classmethod
    def _from_payload(
        cls, header: EventHeader, event_type: EventType, payload: Dict[str, Any]
    ) -> "MarketEvent":
        """The event of ``payload`` under ``header``; ``event_id`` hashes content on first read."""
        return cls(
            event_id=_LAZY_EVENT_ID,
            instrument_id=header.instrument_id,
            event_type=event_type,
            payload=payload,
            timestamp=header.timestamp,
            sequence=header.sequence,
            provider=header.provider,
            arrival_timestamp=header.arrival_timestamp or datetime.now(timezone.utc),
        )

    @classmethod
    def create_trade_event(
        cls,
        header: EventHeader,
        price: float,
        size: float,
        side: str,
        trade_id: str,
    ) -> "MarketEvent":
        """Factory for trade events"""
        payload = {
            "price": price,
            "size": size,
            "side": side,
            "trade_id": trade_id,
        }
        return cls._from_payload(header, EventType.TRADE, payload)

    @classmethod
    def create_book_l2_event(
        cls,
        header: EventHeader,
        bids: list,  # [[price, size], ...]
        asks: list,  # [[price, size], ...]
        checksum: Optional[str] = None,
    ) -> "MarketEvent":
        """Factory for L2 order book events"""
        payload: Dict[str, Union[list, str]] = {
            "bids": bids,
            "asks": asks,
        }
        if checksum:
            payload["checksum"] = checksum
        return cls._from_payload(header, EventType.BOOK_L2, payload)

    @classmethod
    def create_bar_event(
        cls,
        header: EventHeader,
        frequency: Union["Frequency", str],
        values: BarValues,
    ) -> "MarketEvent":
        """Factory for sealed-bar events.

        ``header.timestamp`` is the bar's interval START, matching
        ``rivus.core.market_data.bars.bar_builder.Bar.timestamp`` semantics
        (``TIMESTAMP_CONVENTION = "interval_start"``) — there is no separate
        close-time field; the close instant is the derived
        ``Bar.end_ts``. Passing ``end_ts`` here shifts the bar one interval
        forward. OHLCV values may be ``float`` or
        ``Decimal``; ``compute_event_id`` serializes either exactly via
        ``json.dumps(..., default=str)``.
        """

        # Accepts either the Frequency enum or its raw string value (documented Union param).
        frequency_value = frequency.value if isinstance(frequency, Enum) else frequency
        payload = {
            "frequency": frequency_value,
            "open": values.open,
            "high": values.high,
            "low": values.low,
            "close": values.close,
            "volume": values.volume,
        }
        # The taker split rides in the payload only when the bar carries it, so every other
        # bar keeps its payload and event id unchanged.
        if values.buy_volume is not None and values.sell_volume is not None:
            payload["buy_volume"] = values.buy_volume
            payload["sell_volume"] = values.sell_volume
        # Same rule for the trade count and VWAP: present only when the source has them.
        if values.trade_count is not None:
            payload["trade_count"] = values.trade_count
        if values.vwap is not None:
            payload["vwap"] = values.vwap
        if values.split_factor is not None and math.isfinite(float(values.split_factor)):
            payload["split_factor"] = values.split_factor
        if values.price_scale_factor is not None and math.isfinite(
            float(values.price_scale_factor)
        ):
            payload["price_scale_factor"] = values.price_scale_factor
        return cls._from_payload(header, EventType.BAR, payload)

    @property
    def is_trade(self) -> bool:
        return self.event_type == EventType.TRADE

    @property
    def is_book(self) -> bool:
        return self.event_type in (EventType.BOOK_L2, EventType.BOOK_L1)

    @property
    def is_bar(self) -> bool:
        return self.event_type == EventType.BAR

    def validate_payload(self) -> bool:
        """Validate event payload matches event_type expectations."""
        if self.event_type == EventType.TRADE:
            required = {"price", "size", "side", "trade_id"}
            return required.issubset(self.payload.keys())

        elif self.event_type == EventType.BOOK_L2:
            required = {"bids", "asks"}
            if not required.issubset(self.payload.keys()):
                return False
            # Validate bids/asks are lists of [price, size]
            for side in ["bids", "asks"]:
                levels = self.payload[side]
                if not isinstance(levels, list):
                    return False
                for level in levels:
                    if not isinstance(level, list) or len(level) != 2:
                        return False
            return True

        elif self.event_type == EventType.BAR:
            required = {"frequency", "open", "high", "low", "close", "volume"}
            return required.issubset(self.payload.keys())

        return True  # Unknown event types pass (forward compatibility)


def top_n_book_checksum(bids: list, asks: list, depth: int = 3) -> str:
    """The 8-hex SHA-256 checksum over the top ``depth`` levels of ``[[price, size], ...]`` books,
    carried in an L2 event's ``checksum`` payload field."""
    checksum_str = ""
    for price, size in bids[:depth]:
        checksum_str += f"b{price}{size}"
    for price, size in asks[:depth]:
        checksum_str += f"a{price}{size}"
    return hashlib.sha256(checksum_str.encode()).hexdigest()[:8]
