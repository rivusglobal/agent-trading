"""Small value types and enums of ``rivus.adapters.robinhood.trading``."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Optional


class RobinhoodOrderMatchKind(StrEnum):
    """How many listed orders could be the one a confirm send placed."""

    NONE = "none"  # nothing in the listing is the send
    ONE = "one"  # exactly one dated order matches
    MANY = "many"  # more than one dated order matches
    UNDATED = "undated"  # a field-for-field match states no creation time: unknown, never a match


@dataclass(frozen=True)
class RobinhoodOrderRequest:
    """Equity order fields sent to Robinhood MCP review/place order tools."""

    symbol: str
    side: str
    quantity: int
    order_type: str
    limit_price: Optional[Decimal] = None
    account_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.account_id is not None and not self.account_id.strip():
            raise ValueError("account_id must be non-empty when provided")

    def to_wire_arguments(self) -> dict[str, object]:
        arguments: dict[str, object] = {
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "order_type": self.order_type,
        }
        if self.limit_price is not None:
            arguments["limit_price"] = str(self.limit_price)
        if self.account_id is not None:
            arguments["account_id"] = self.account_id.strip()
        return arguments


@dataclass(frozen=True)
class RobinhoodSentOrder:
    """What a confirm send stated to Robinhood: the fields the matcher looks for in the listing."""

    symbol: str
    side: str
    quantity: Decimal
    limit_price: Decimal
