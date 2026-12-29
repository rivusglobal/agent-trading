"""Parse one private-stream text frame into a typed event (shapes: phase3_api_facts.md).

Envelope: ``requestId``, ``subscriptionType`` and exactly one payload key. Anything else is a
``PolymarketUsWsProtocolError`` whose message is structural only (never the frame text).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from rivus.adapters.polymarket_us.orders.types import PolymarketUsOrderSide, PolymarketUsOrderState
from rivus.adapters.polymarket_us.stream.errors import PolymarketUsWsProtocolError
from rivus.adapters.polymarket_us.stream.types import PolymarketUsWsSubscriptionType
from rivus.adapters.polymarket_us.trading.types import (
    PolymarketUsBalance,
    PolymarketUsReportedIntent,
    PolymarketUsReportedTimeInForce,
)
from rivus.adapters.polymarket_us.trading.wire import (
    amount,
    aware_time,
    json_object,
    json_string,
    number_decimal,
    signed_amount,
    signed_string_decimal,
)
from rivus.core.market_data.errors.code import stored_class_name


@dataclass(frozen=True)
class PolymarketUsWsBalanceSnapshot:
    balances: tuple[PolymarketUsBalance, ...]

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsBalanceSnapshot:
        balances = raw["balances"]
        if not isinstance(balances, list):
            raise TypeError(f"balances must be a JSON array, got {type(balances).__name__}")
        return cls(
            balances=tuple(
                PolymarketUsBalance.from_json(json_object(b, "balances")) for b in balances
            )
        )


@dataclass(frozen=True)
class PolymarketUsWsBalanceUpdate:
    before_balance: Decimal
    after_balance: Decimal
    description: str
    update_time: datetime
    entry_type: str

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsBalanceUpdate:
        description = raw["description"]
        entry_type = raw["entryType"]
        if not isinstance(description, str) or not isinstance(entry_type, str):
            raise TypeError("description and entryType must be strings")
        return cls(
            before_balance=number_decimal(raw["beforeBalance"], "beforeBalance"),
            after_balance=number_decimal(raw["afterBalance"], "afterBalance"),
            description=description,
            update_time=aware_time(raw["updateTime"], "updateTime"),
            entry_type=entry_type,
        )


class PolymarketUsWsExecutionType(StrEnum):
    PARTIAL_FILL = "EXECUTION_TYPE_PARTIAL_FILL"


@dataclass(frozen=True)
class PolymarketUsWsOrder:
    id: str
    market_slug: str
    side: PolymarketUsOrderSide
    type: str
    price: Decimal
    quantity: Decimal
    leaves_quantity: Decimal
    state: PolymarketUsOrderState
    intent: PolymarketUsReportedIntent
    tif: PolymarketUsReportedTimeInForce

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsOrder:
        order_id = raw["id"]
        if not isinstance(order_id, str) or not order_id:
            raise TypeError("order id must be a non-empty string")
        market_slug = raw["marketSlug"]
        order_type = raw["type"]
        if not isinstance(market_slug, str) or not isinstance(order_type, str):
            raise TypeError("marketSlug and type must be strings")
        return cls(
            id=order_id,
            market_slug=market_slug,
            side=PolymarketUsOrderSide(json_string(raw["side"], "side")),
            type=order_type,
            price=amount(raw["price"]),
            quantity=number_decimal(raw["quantity"], "quantity"),
            leaves_quantity=number_decimal(raw["leavesQuantity"], "leavesQuantity"),
            state=PolymarketUsOrderState(json_string(raw["state"], "state")),
            intent=PolymarketUsReportedIntent(json_string(raw["intent"], "intent")),
            tif=PolymarketUsReportedTimeInForce(json_string(raw["tif"], "tif")),
        )


@dataclass(frozen=True)
class PolymarketUsWsOrderExecutionUpdate:
    id: str
    trade_id: str
    last_shares: Decimal
    last_px: Decimal
    type: PolymarketUsWsExecutionType
    order: PolymarketUsWsOrder

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsOrderExecutionUpdate:
        execution_id = raw["id"]
        trade_id = raw["tradeId"]
        if not isinstance(execution_id, str) or not execution_id:
            raise TypeError("execution id must be a non-empty string")
        if not isinstance(trade_id, str) or not trade_id:
            raise TypeError("tradeId must be a non-empty string")
        last_shares = signed_string_decimal(raw["lastShares"], "lastShares")
        if last_shares <= 0:
            raise ValueError(f"lastShares must be positive, got {last_shares}")
        return cls(
            id=execution_id,
            trade_id=trade_id,
            last_shares=last_shares,
            last_px=amount(raw["lastPx"]),
            type=PolymarketUsWsExecutionType(json_string(raw["type"], "type")),
            order=PolymarketUsWsOrder.from_json(json_object(raw["order"], "order")),
        )


@dataclass(frozen=True)
class PolymarketUsWsOrderSnapshot:
    orders: tuple[PolymarketUsWsOrder, ...]
    eof: bool

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsOrderSnapshot:
        eof = raw["eof"]
        if not isinstance(eof, bool):
            raise TypeError(f"snapshot eof must be a JSON boolean, got {type(eof).__name__}")
        orders = raw["orders"]
        if not isinstance(orders, list):
            raise TypeError(f"snapshot orders must be a JSON array, got {type(orders).__name__}")
        return cls(
            orders=tuple(PolymarketUsWsOrder.from_json(json_object(o, "orders")) for o in orders),
            eof=eof,
        )


@dataclass(frozen=True)
class PolymarketUsWsPositionUpdate:
    before_net_position: Decimal
    before_cost: Decimal
    after_net_position: Decimal
    after_cost: Decimal
    update_time: datetime
    entry_type: str
    trade_id: str

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsWsPositionUpdate:
        entry_type = raw["entryType"]
        trade_id = raw["tradeId"]
        if not isinstance(entry_type, str) or not isinstance(trade_id, str):
            raise TypeError("entryType and tradeId must be strings")
        before = json_object(raw["beforePosition"], "beforePosition")
        after = json_object(raw["afterPosition"], "afterPosition")
        return cls(
            before_net_position=signed_string_decimal(
                before["netPositionDecimal"], "beforePosition.netPositionDecimal"
            ),
            before_cost=signed_amount(before, "cost"),
            after_net_position=signed_string_decimal(
                after["netPositionDecimal"], "afterPosition.netPositionDecimal"
            ),
            after_cost=signed_amount(after, "cost"),
            update_time=aware_time(raw["updateTime"], "updateTime"),
            entry_type=entry_type,
            trade_id=trade_id,
        )


PolymarketUsWsDataEvent = (
    PolymarketUsWsOrderSnapshot
    | PolymarketUsWsOrderExecutionUpdate
    | PolymarketUsWsPositionUpdate
    | PolymarketUsWsBalanceSnapshot
    | PolymarketUsWsBalanceUpdate
)

_ENVELOPE_KEYS = frozenset({"requestId", "subscriptionType"})
_PAYLOAD_PARSERS: dict[str, Callable[[Mapping[str, object]], PolymarketUsWsDataEvent]] = {
    "orderSubscriptionSnapshot": PolymarketUsWsOrderSnapshot.from_json,
    "orderSubscriptionUpdate": lambda p: PolymarketUsWsOrderExecutionUpdate.from_json(
        json_object(p["execution"], "execution")
    ),
    "positionSubscription": PolymarketUsWsPositionUpdate.from_json,
    "accountBalancesSnapshot": PolymarketUsWsBalanceSnapshot.from_json,
    "accountBalancesUpdate": lambda p: PolymarketUsWsBalanceUpdate.from_json(
        json_object(p["balanceChange"], "balanceChange")
    ),
}


def parse_frame(text: str) -> PolymarketUsWsDataEvent:
    try:
        frame = json.loads(text)
    except ValueError:
        raise PolymarketUsWsProtocolError("frame is not valid JSON") from None
    if not isinstance(frame, dict):
        raise PolymarketUsWsProtocolError(
            f"frame must be a JSON object, got {type(frame).__name__}"
        )
    if not isinstance(frame.get("requestId"), str):
        raise PolymarketUsWsProtocolError("frame has no string requestId")
    try:
        PolymarketUsWsSubscriptionType(str(frame.get("subscriptionType")))
    except ValueError:
        raise PolymarketUsWsProtocolError("frame has an unsupported subscriptionType") from None
    payload_keys = [key for key in frame if key not in _ENVELOPE_KEYS]
    key_names = ", ".join(sorted(frame))
    if len(payload_keys) != 1:
        raise PolymarketUsWsProtocolError(
            f"frame must carry exactly one payload key, got {len(payload_keys)}; "
            f"top-level keys: {key_names}"
        )
    payload_key = payload_keys[0]
    parser = _PAYLOAD_PARSERS.get(payload_key)
    if parser is None:
        raise PolymarketUsWsProtocolError(
            f"frame carries an unknown payload key; top-level keys: {key_names}"
        )
    payload = frame[payload_key]
    if not isinstance(payload, dict):
        raise PolymarketUsWsProtocolError(
            f"payload must be a JSON object, got {type(payload).__name__}"
        )
    try:
        return parser(payload)
    except (ValueError, TypeError, KeyError, InvalidOperation) as exc:
        raise PolymarketUsWsProtocolError(
            f"payload {payload_key} failed to parse: {stored_class_name(exc)}"
        ) from None
