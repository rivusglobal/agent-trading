"""What Robinhood's own order record PROVES about how a confirm proposal ended, never a guess.

The proven-outcome evidence rules, read off a Robinhood listing row: FILLED on a filled order or a
cancelled one that executed something; FAILED only
when the record agrees nothing executed. An open, unknown or contradictory record proves nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rivus.adapters.robinhood.trading.listed_order import RobinhoodListedOrder
from rivus.adapters.robinhood.trading.order_status import RobinhoodOrderStatus
from rivus.core.trading.brokers.constant import (
    CONFIRM_REASON_VENUE_FILLED,
    CONFIRM_REASON_VENUE_ORDER_ENDED,
    CONFIRM_REASON_VENUE_PARTIALLY_FILLED,
)
from rivus.core.trading.confirmations.types import ProposalStatus

_ENDED_UNFILLED = frozenset({RobinhoodOrderStatus.CANCELLED, RobinhoodOrderStatus.REJECTED})


@dataclass(frozen=True)
class RobinhoodProvenOutcome:
    status: ProposalStatus
    reason: str

    @staticmethod
    def ended_without_proof(order: RobinhoodListedOrder) -> bool:
        """The broker says the order ended but ``of`` cannot prove how: worth an alert."""
        return order.status in _ENDED_UNFILLED

    @classmethod
    def of(cls, order: RobinhoodListedOrder) -> Optional["RobinhoodProvenOutcome"]:
        if order.status is RobinhoodOrderStatus.FILLED:
            return cls(ProposalStatus.FILLED, CONFIRM_REASON_VENUE_FILLED)
        if order.status not in _ENDED_UNFILLED:
            return None
        filled = order.filled_quantity
        if filled is not None and filled.is_signed():
            return None
        if filled is not None and filled > 0:
            return cls(ProposalStatus.FILLED, CONFIRM_REASON_VENUE_PARTIALLY_FILLED)
        if order.average_fill_price is not None:
            return None
        if order.status is RobinhoodOrderStatus.CANCELLED and filled is None:
            return None  # a cancel can follow a partial fill: nothing says none happened
        return cls(ProposalStatus.FAILED, CONFIRM_REASON_VENUE_ORDER_ENDED)
