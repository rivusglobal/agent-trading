"""A Polymarket US limit order request: LIMIT only, long-only.

No MARKET order, ``slippageTolerance``, ``synchronousExecution`` or client order id (the API has
none). Price and quantity must already sit on the market's own tick and quantity step: the venue
rejects an off-tick price and silently cuts extra quantity decimals. Wire body (``to_body``):
``type`` is ``ORDER_TYPE_LIMIT``; ``price`` is a fixed-point string in USD; ``quantity`` is a JSON
number (``/v1/orders`` types it double; decimal strings are ``/v2/orders`` only) produced by
``float(Decimal)`` and only accepted when that float round-trips to the identical Decimal;
``manualOrderIndicator`` is always automatic. ``idempotency_key`` is the header of this one
placement, not part of the body.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from rivus.adapters.polymarket_us.orders.types import PolymarketUsOrderIntent
from rivus.adapters.polymarket_us.trading.constant import (
    VENUE_US_CURRENCY,
    VENUE_US_IDEMPOTENCY_KEY_MAX_BYTES,
    VENUE_US_MAX_PRICE,
    VENUE_US_MIN_PRICE,
    VENUE_US_ORDER_INDICATOR_AUTOMATIC,
    VENUE_US_ORDER_TYPE_LIMIT,
)
from rivus.adapters.polymarket_us.trading.types import (
    PolymarketUsMarketRules,
    PolymarketUsTimeInForce,
)
from rivus.adapters.polymarket_us.trading.wire import checked_slug
from rivus.core.infra.storage.json_value import JsonValue


@dataclass(frozen=True)
class PolymarketUsOrderRequest:
    market_slug: str
    intent: PolymarketUsOrderIntent
    tif: PolymarketUsTimeInForce
    price: Decimal
    quantity: Decimal
    rules: PolymarketUsMarketRules
    idempotency_key: str

    def __post_init__(self) -> None:
        checked_slug(self.market_slug)
        if not isinstance(self.intent, PolymarketUsOrderIntent):
            raise TypeError("intent must be a PolymarketUsOrderIntent")
        if not isinstance(self.tif, PolymarketUsTimeInForce):
            raise TypeError("tif must be a PolymarketUsTimeInForce")
        if not self.price.is_finite() or not (
            VENUE_US_MIN_PRICE <= self.price <= VENUE_US_MAX_PRICE
        ):
            raise ValueError(f"price {self.price} outside the venue range")
        if self.price % self.rules.tick != 0:
            raise ValueError(f"price {self.price} is off the market tick {self.rules.tick}")
        if not self.quantity.is_finite() or self.quantity <= 0:
            raise ValueError(f"quantity must be finite and positive, got {self.quantity}")
        if self.quantity % self.rules.quantity_step != 0:
            raise ValueError(
                f"quantity {self.quantity} is not a multiple of {self.rules.quantity_step}"
            )
        if Decimal(str(float(self.quantity))) != self.quantity:
            raise ValueError(f"quantity {self.quantity} is not exactly representable as a double")
        if not 0 < len(self.idempotency_key.encode()) <= VENUE_US_IDEMPOTENCY_KEY_MAX_BYTES:
            raise ValueError("idempotency_key must be 1 to 255 bytes")

    def to_body(self) -> dict[str, JsonValue]:
        return {
            "marketSlug": self.market_slug,
            "type": VENUE_US_ORDER_TYPE_LIMIT,
            "price": {
                "value": format(self.price.normalize(), "f"),
                "currency": VENUE_US_CURRENCY,
            },
            "quantity": float(self.quantity),
            "tif": self.tif.value,
            "intent": self.intent.value,
            "manualOrderIndicator": VENUE_US_ORDER_INDICATOR_AUTOMATIC,
        }
