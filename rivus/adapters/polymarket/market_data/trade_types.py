"""Small value types and enums of ``rivus.core.prediction_markets.data.polymarket``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class PolymarketTrade:
    """One validated YES-token trade with exact API numeric values."""

    condition_id: str
    asset_id: str
    timestamp: datetime
    price: Decimal
    size: Decimal
    side: str
    transaction_hash: str
    proxy_wallet: str
    stable_identity: str
