"""Small value types and enums of ``rivus.core.trading.engine.risk``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.wire_adapter import JsonObject
from rivus.core.trading.exchange import Order


@dataclass(frozen=True)
class ProtectiveExitNotSubmitted:
    """One position whose exit did not protect it: a triggered protective exit or live stop order
    that did not finish closing its position, or a live stop order with no price to watch.

    ``consecutive_bars`` counts bars in a row this held (reset when the exit fills whole, stops
    triggering, the position closes, or a new stop order waits for its price); the position has no
    working stop for that whole run.

    The rest describes an exit that was sent and is not through. ``refused_since`` is when it was
    first tried and names it: one message per exit is due once it is ``unprotected``. ``refusals``
    counts the tries that traded nothing, ``unsold_quantity`` is the unsigned size it still has to
    trade (``None`` when nothing was sent), and ``blocked_by`` is the customer's own order that
    stands in its way.
    """

    instrument_id: str
    position_quantity: Decimal
    decline_reason: OrderDeclineReason
    consecutive_bars: int
    refusals: int = 0
    refused_since: Optional[datetime] = None
    unprotected: bool = False
    unsold_quantity: Optional[Decimal] = None
    blocked_by: Optional[Order] = None

    def to_record(self) -> dict[str, object]:
        """The JSON shape published on the engine run record."""
        return {
            "instrument_id": self.instrument_id,
            "position_quantity": str(self.position_quantity),
            "decline_reason": self.decline_reason.value,
            "consecutive_bars": self.consecutive_bars,
            "refusals": self.refusals,
            "refused_since": None if self.refused_since is None else self.refused_since.isoformat(),
            "unprotected": self.unprotected,
            "unsold_quantity": None if self.unsold_quantity is None else str(self.unsold_quantity),
            "blocked_by": None if self.blocked_by is None else _order_record(self.blocked_by),
        }


def _order_record(order: Order) -> JsonObject:
    return {
        "order_id": order.order_id,
        "order_type": order.order_type.value,
        "side": order.side,
        "quantity": str(order.quantity),
        "limit_price": None if order.limit_price is None else str(order.limit_price),
    }
