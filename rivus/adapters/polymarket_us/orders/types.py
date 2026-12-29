"""Small value types and enums of ``rivus.adapters.polymarket_us.orders``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class PolymarketUsOrderAck:
    order_id: str


class PolymarketUsOrderIntent(StrEnum):
    BUY_LONG = "ORDER_INTENT_BUY_LONG"
    SELL_LONG = "ORDER_INTENT_SELL_LONG"


class PolymarketUsOrderSide(StrEnum):
    BUY = "ORDER_SIDE_BUY"
    SELL = "ORDER_SIDE_SELL"


class PolymarketUsOrderState(StrEnum):
    NEW = "ORDER_STATE_NEW"
    PARTIALLY_FILLED = "ORDER_STATE_PARTIALLY_FILLED"
    FILLED = "ORDER_STATE_FILLED"
    CANCELED = "ORDER_STATE_CANCELED"
    REPLACED = "ORDER_STATE_REPLACED"
    REJECTED = "ORDER_STATE_REJECTED"
    EXPIRED = "ORDER_STATE_EXPIRED"
    PENDING_NEW = "ORDER_STATE_PENDING_NEW"
    PENDING_REPLACE = "ORDER_STATE_PENDING_REPLACE"
    PENDING_CANCEL = "ORDER_STATE_PENDING_CANCEL"
    PENDING_RISK = "ORDER_STATE_PENDING_RISK"
