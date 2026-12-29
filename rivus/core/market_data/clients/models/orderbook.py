"""OrderBookSnapshot + OrderBookLevel — L2 depth snapshot."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Tuple


@dataclass(frozen=True)
class OrderBookLevel:
    """A single price level in an order book."""

    price: Decimal
    size: Decimal


@dataclass(frozen=True)
class OrderBookSnapshot:
    """L2 order book snapshot at a single point in time."""

    instrument_id: str
    timestamp: datetime
    bids: Tuple[OrderBookLevel, ...]
    asks: Tuple[OrderBookLevel, ...]
