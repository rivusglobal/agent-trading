"""Small value types and enums of ``rivus.core.trading.engine.event``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Optional

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError


class ExchangeEventKind(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    PARTIAL_FILL = "partial_fill"
    FILL = "fill"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    CANCEL_HELD = "cancel_held"


@dataclass(frozen=True)
class ExchangeEvent:
    """``at`` is event time (the bar end or step end the exchange acted on), never wall-clock.

    ``trade`` is set for FILL and PARTIAL_FILL only. ``remaining_quantity`` is the signed
    unfilled size left on the order. A PARTIAL_FILL's remainder rests in the book under REST
    and is dropped under DROP; an EXPIRED or CANCELLED event carries the size that never filled.
    ``error`` is the adapter's own ``OrderCancelHeldError`` (cause and venue quantity intact) on a
    CANCEL_HELD event, for the caller to re-raise. ``order`` is the order record the engine's
    release and cancel paths still need until the exchange owns that state.
    """

    kind: ExchangeEventKind
    order_id: str
    at: datetime
    order: PendingOrder
    trade: Optional[Trade] = None
    remaining_quantity: Decimal = Decimal("0")
    reason: Optional[OrderDeclineReason] = None
    error: Optional[OrderCancelHeldError] = None

    def __post_init__(self) -> None:
        is_fill = self.kind in (ExchangeEventKind.FILL, ExchangeEventKind.PARTIAL_FILL)
        if is_fill != (self.trade is not None):
            raise ValueError(f"{self.kind} event {'requires' if is_fill else 'forbids'} a trade")
        if (self.kind is ExchangeEventKind.CANCEL_HELD) != (self.error is not None):
            raise ValueError("only a CANCEL_HELD event carries (and requires) the adapter's error")
