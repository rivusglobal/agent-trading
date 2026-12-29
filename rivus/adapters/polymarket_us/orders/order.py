"""One Polymarket US order as returned by ``GET /v1/orders/open`` and ``GET /v1/order/{id}``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.adapters.polymarket_us.orders.types import PolymarketUsOrderSide, PolymarketUsOrderState
from rivus.adapters.polymarket_us.trading.constant import VENUE_US_COMMISSION_KEY
from rivus.adapters.polymarket_us.trading.types import (
    PolymarketUsReportedIntent,
    PolymarketUsReportedTimeInForce,
)
from rivus.adapters.polymarket_us.trading.wire import (
    amount,
    aware_time,
    json_string,
    number_decimal,
    optional_amount,
    optional_signed_amount,
)


@dataclass(frozen=True)
class PolymarketUsOrder:
    id: str
    market_slug: str
    side: PolymarketUsOrderSide
    type: str
    price: Decimal
    quantity: Decimal
    cum_quantity: Decimal
    leaves_quantity: Decimal
    tif: PolymarketUsReportedTimeInForce
    intent: PolymarketUsReportedIntent
    state: PolymarketUsOrderState
    avg_px: Decimal | None
    commission_notional_total_collected: Decimal | None
    insert_time: datetime
    create_time: datetime

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsOrder:
        order_id = raw["id"]
        if not isinstance(order_id, str):
            raise TypeError(f"order id must be a string, got {type(order_id).__name__}")
        if not order_id:
            raise ValueError("order id must be non-empty")
        quantity = number_decimal(raw["quantity"], "quantity")
        cum_quantity = number_decimal(raw["cumQuantity"], "cumQuantity")
        if cum_quantity > quantity:
            raise ValueError(f"cumQuantity {cum_quantity} exceeds quantity {quantity}")
        return cls(
            id=order_id,
            market_slug=json_string(raw["marketSlug"], "marketSlug"),
            side=PolymarketUsOrderSide(json_string(raw["side"], "side")),
            type=json_string(raw["type"], "type"),
            price=amount(raw["price"]),
            quantity=quantity,
            cum_quantity=cum_quantity,
            leaves_quantity=number_decimal(raw["leavesQuantity"], "leavesQuantity"),
            tif=PolymarketUsReportedTimeInForce(json_string(raw["tif"], "tif")),
            intent=PolymarketUsReportedIntent(json_string(raw["intent"], "intent")),
            state=PolymarketUsOrderState(json_string(raw["state"], "state")),
            avg_px=optional_amount(raw, "avgPx"),
            # Signed on purpose: a negative value (rebate?) must not make the whole order
            # unreadable; only ``get_fills`` consumes it and refuses a negative one.
            commission_notional_total_collected=optional_signed_amount(
                raw, VENUE_US_COMMISSION_KEY
            ),
            insert_time=aware_time(raw["insertTime"], "insertTime"),
            create_time=aware_time(raw["createTime"], "createTime"),
        )
