"""Small value types and enums of ``rivus.adapters.polymarket_us.trading``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from rivus.adapters.polymarket_us.trading.constant import VENUE_US_CURRENCY
from rivus.adapters.polymarket_us.trading.wire import number_decimal


@dataclass(frozen=True)
class PolymarketUsKeys:
    """One owner's connected API key id and its Ed25519 secret (never rendered)."""

    key_id: str
    secret: str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.key_id.strip() or not self.secret.strip():
            raise ValueError("Polymarket US key id and secret must be non-empty")


@dataclass(frozen=True)
class PolymarketUsMarketRules:
    """One market's ``orderPriceMinTickSize`` (dollars) and ``minimumTradeQty`` (contracts: the
    smallest order, and what every order size is a multiple of)."""

    tick: Decimal
    quantity_step: Decimal

    def __post_init__(self) -> None:
        if self.tick <= 0 or self.quantity_step <= 0:
            raise ValueError(f"market tick and quantity step must be positive, got {self}")

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsMarketRules:
        return cls(
            tick=number_decimal(raw["orderPriceMinTickSize"], "orderPriceMinTickSize"),
            quantity_step=number_decimal(raw["minimumTradeQty"], "minimumTradeQty"),
        )


@dataclass(frozen=True)
class PolymarketUsBalance:
    """``asset_notional`` is ``None`` when the venue sends none: the connection test needs only
    the cash fields, the account snapshot refuses without it."""

    current_balance: Decimal
    buying_power: Decimal
    currency: str
    asset_notional: Decimal | None

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> PolymarketUsBalance:
        currency = raw["currency"]
        if not isinstance(currency, str):
            raise TypeError(f"balance currency must be a string, got {type(currency).__name__}")
        if currency != VENUE_US_CURRENCY:
            raise ValueError(f"balance currency must be {VENUE_US_CURRENCY}, got {currency!r}")
        return cls(
            current_balance=number_decimal(raw["currentBalance"], "currentBalance"),
            buying_power=number_decimal(raw["buyingPower"], "buyingPower"),
            currency=currency,
            asset_notional=(
                number_decimal(raw["assetNotional"], "assetNotional")
                if "assetNotional" in raw
                else None
            ),
        )


class PolymarketUsReportedIntent(StrEnum):
    BUY_LONG = "ORDER_INTENT_BUY_LONG"
    SELL_LONG = "ORDER_INTENT_SELL_LONG"
    BUY_SHORT = "ORDER_INTENT_BUY_SHORT"
    SELL_SHORT = "ORDER_INTENT_SELL_SHORT"


class PolymarketUsReportedTimeInForce(StrEnum):
    DAY = "TIME_IN_FORCE_DAY"
    GOOD_TILL_CANCEL = "TIME_IN_FORCE_GOOD_TILL_CANCEL"
    GOOD_TILL_DATE = "TIME_IN_FORCE_GOOD_TILL_DATE"
    IMMEDIATE_OR_CANCEL = "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL"
    FILL_OR_KILL = "TIME_IN_FORCE_FILL_OR_KILL"


class PolymarketUsTimeInForce(StrEnum):
    GOOD_TILL_CANCEL = "TIME_IN_FORCE_GOOD_TILL_CANCEL"
    IMMEDIATE_OR_CANCEL = "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL"
