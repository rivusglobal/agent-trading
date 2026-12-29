"""One order of Robinhood's own listing, read for confirm matching and settlement.

``BrokerOrder`` (the display view) carries no filled quantity, and a cancelled order can have
executed part of its size, so settlement reads the raw listing row through this boundary parse.
The status and the filled/average fields are ``normalize_order_response``'s, the one
interpretation of a Robinhood order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from rivus.adapters.robinhood.trading.constant import VENUE_FILLED_QUANTITY_KEYS
from rivus.adapters.robinhood.trading.order_status import (
    RobinhoodOrderStatus,
    normalize_order_response,
)
from rivus.core.trading.brokers.errors import BrokerDataError

_PROVIDER = "robinhood_mcp"


def _required_text(row: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise BrokerDataError(f"Listed order is missing required field {keys[0]}.", provider=_PROVIDER)


def _decimal(row: Mapping[str, Any], *keys: str) -> Decimal | None:
    for key in keys:
        value = row.get(key)
        if value is not None:
            try:
                parsed = Decimal(str(value))
            except InvalidOperation as exc:
                raise BrokerDataError(
                    f"Listed order field {key} is not numeric.", provider=_PROVIDER
                ) from exc
            if not parsed.is_finite():
                raise BrokerDataError(
                    f"Listed order field {key} is not finite.", provider=_PROVIDER
                )
            return parsed
    return None


def _created_at(row: Mapping[str, Any]) -> datetime | None:
    value = row.get("created_at")
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise BrokerDataError(
            "Listed order field created_at is not a timestamp.", provider=_PROVIDER
        ) from exc
    if parsed.tzinfo is None:
        raise BrokerDataError(
            "Listed order field created_at carries no timezone.", provider=_PROVIDER
        )
    return parsed


@dataclass(frozen=True)
class RobinhoodListedOrder:
    """``created_at`` is None when the listing states none: such an order is never matched to a
    send by time. ``filled_quantity`` is None when the row states none (not zero)."""

    order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: Decimal
    limit_price: Decimal | None
    created_at: datetime | None
    status: RobinhoodOrderStatus
    filled_quantity: Decimal | None
    average_fill_price: Decimal | None

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> "RobinhoodListedOrder":
        record = normalize_order_response(row)
        quantity = _decimal(row, "quantity", "asset_quantity")
        if quantity is None:
            raise BrokerDataError(
                "Listed order is missing required field quantity.", provider=_PROVIDER
            )
        return cls(
            order_id=_required_text(row, "id", "order_id"),
            symbol=_required_text(row, "symbol").upper(),
            side=_required_text(row, "side").lower(),
            order_type=_required_text(row, "type").lower(),
            quantity=quantity,
            limit_price=_decimal(row, "price", "limit_price"),
            created_at=_created_at(row),
            status=record.status,
            filled_quantity=_decimal(row, *VENUE_FILLED_QUANTITY_KEYS),
            average_fill_price=record.average_fill_price,
        )
