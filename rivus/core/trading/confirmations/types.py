"""Small value types and enums of ``rivus.core.trading.confirmations``."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Dict, FrozenSet


class ProposalSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class ProposalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    # Legacy: proposals no longer expire and nothing moves to EXPIRED, but rows written before
    # migration 095 may hold it, and they must still load.
    EXPIRED = "EXPIRED"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"


class TransitionActor(StrEnum):
    USER = "USER"
    ENGINE = "ENGINE"
    SYSTEM = "SYSTEM"


@dataclass(frozen=True)
class ConfirmAccountState:
    """Broker positions and open orders read across the confirm proposal port."""

    account_quantities: Dict[str, Decimal]
    explained_orders: FrozenSet[str]
    customer_open_orders: FrozenSet[str]
    customer_open_buys: FrozenSet[str]
