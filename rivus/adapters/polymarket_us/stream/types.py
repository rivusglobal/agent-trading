"""Small value types and enums of ``rivus.adapters.polymarket_us.stream``."""

from __future__ import annotations

from enum import StrEnum


class PolymarketUsWsSubscriptionType(StrEnum):
    ORDER = "SUBSCRIPTION_TYPE_ORDER"
    ORDER_SNAPSHOT = "SUBSCRIPTION_TYPE_ORDER_SNAPSHOT"
    POSITION = "SUBSCRIPTION_TYPE_POSITION"
    ACCOUNT_BALANCE = "SUBSCRIPTION_TYPE_ACCOUNT_BALANCE"
