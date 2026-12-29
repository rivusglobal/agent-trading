"""Small value types and enums of ``rivus.core.market_data.clients.models``."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional


@dataclass(frozen=True)
class Quote:
    """A single top-of-book bid/ask snapshot.

    Prices use ``Decimal`` because quotes are executable prices and flow into
    accounting logic (order pricing, portfolio marking). Sizes are optional to
    support venues that only publish prices.
    """

    instrument_id: str
    timestamp: datetime
    bid: Decimal
    ask: Decimal
    bid_size: Optional[Decimal] = None
    ask_size: Optional[Decimal] = None
