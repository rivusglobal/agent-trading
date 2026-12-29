"""``PendingOrderView`` -- the read-only pending-order view a pipeline strategy may query.

A pipeline ``Strategy`` sees only a settled ``Portfolio``: ``target_intents`` runs BEFORE the
engine fills last bar's order, so that order is neither a position yet nor visible anywhere
else. A strategy that manages resting passive quotes or latches state when it emits an intent
can inspect both whether any order is in flight (``has_pending``) and the immutable snapshots
of resting/pending orders (``pending_orders`` / ``all_pending_orders``) with no write path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional, Protocol, Tuple

from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side


@dataclass(frozen=True)
class PendingOrderInfo:
    """Immutable read-only snapshot of a single resting or pending order."""

    order_id: str
    instrument_id: str
    side: Side
    order_type: OrderType
    remaining_quantity: Decimal
    limit_price: Optional[Decimal]
    stop_price: Optional[Decimal]
    post_only: bool
    bars_resting: int
    created_at: datetime
    ttl_bars: Optional[int]
    expires_at: Optional[datetime]
    reduce_only: bool

    @property
    def signed_quantity(self) -> Decimal:
        """Signed remaining quantity (positive for ``Side.LONG``, negative for ``Side.SHORT``)."""
        if self.side is Side.LONG:
            return self.remaining_quantity
        if self.side is Side.SHORT:
            return -self.remaining_quantity
        return Decimal("0")


class PendingOrderView(Protocol):
    """Read-only view over the engine's not-yet-filled orders."""

    def has_pending(self, instrument_id: str) -> bool:
        """True while the engine holds at least one unfilled order for ``instrument_id``."""
        ...

    def pending_orders(
        self,
        instrument_id: str,
        *,
        side: Optional[Side] = None,
        order_type: Optional[OrderType] = None,
    ) -> Tuple[PendingOrderInfo, ...]:
        """Resting/pending orders for ``instrument_id`` in queue order, optionally filtered."""
        ...

    def all_pending_orders(self) -> Tuple[PendingOrderInfo, ...]:
        """All resting/pending orders across instruments in queue order."""
        ...
