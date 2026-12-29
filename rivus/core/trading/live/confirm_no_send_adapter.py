"""The exchange adapter a confirm-mode engine runs on: it can never reach its venue.

A venue's own ``from_env`` adapter loads the owner's token
and builds an in-process credentialed order path. A confirm engine's
process receives the owner's integration env, so it must not build that adapter at all. This class
holds no broker client and no token: an order that reaches it is declined, and every read or
cancel raises. The venue is sent only by a parent-side submitter that holds the credential.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import TYPE_CHECKING, Dict, List, Optional

from rivus.core.contracts.confirm_types import ConfirmVenueSpec
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.trading.engine.venue.instrument import is_equity_instrument
from rivus.core.trading.exchange import Fill, Order
from rivus.core.trading.live.execution_engine import (
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest

logger = logging.getLogger(__name__)


class ConfirmNoSendAdapter:
    """``account_id`` is the account the launch declared (read from the broker in the parent); the
    parent-side submitter must check it against the broker before any send."""

    def __init__(self, *, spec: ConfirmVenueSpec, account_id: str) -> None:
        if not account_id.strip():
            raise ValueError("ConfirmNoSendAdapter requires a non-empty account_id")
        self._spec = spec
        self.execution_venue = spec.execution_venue
        self.account_id = account_id.strip()

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        """The engine's ``LiveAdapter`` admission gate: every order is declined before anything
        is persisted or submitted, with the decline ``submit_order`` would give."""
        logger.error(
            "confirm_engine_order_declined",
            extra={"venue": self._spec.venue_id, "instrument_id": request.instrument_id},
        )
        return OrderDeclineReason.CONFIRM_ENGINE_CANNOT_SEND

    def submit_order(self, order: Order) -> OrderSubmission:
        logger.error(
            "confirm_engine_order_declined",
            extra={
                "venue": self._spec.venue_id,
                "instrument_id": order.instrument_id,
                "order_id": order.order_id,
            },
        )
        return OrderSubmission(
            order_id=order.order_id,
            success=False,
            decline_reason=OrderDeclineReason.CONFIRM_ENGINE_CANNOT_SEND,
        )

    def cancel_order(self, order_id: str) -> bool:
        raise NotImplementedError(self._no_venue_access("cancel_order"))

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        raise NotImplementedError(self._no_venue_access("get_order_status"))

    def get_positions(self) -> Dict[str, VenuePosition]:
        raise NotImplementedError(self._no_venue_access("get_positions"))

    def supports_broker_position_reads(self) -> bool:
        return False

    def get_fills(self, order_id: str) -> List[Fill]:
        raise NotImplementedError(self._no_venue_access("get_fills"))

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def order_step(self, instrument_id: str) -> Decimal:
        """Equities use a one-share order step for record-against-account comparison."""
        return Decimal("1") if is_equity_instrument(instrument_id) else Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return self._spec.limit_time_in_force

    def _no_venue_access(self, operation: str) -> str:
        return (
            f"a {self._spec.venue_id} confirm engine holds no venue access: "
            f"{operation} is unavailable"
        )
