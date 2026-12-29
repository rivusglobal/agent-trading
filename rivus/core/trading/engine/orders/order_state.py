"""The venue-order lifecycle as one typed transition table.

``PENDING -> SENT -> {RESTING, REFUSED, UNKNOWN}``; a resting order is partially filled, filled,
cancelled or expires; an order whose outcome the venue never acknowledged (``UNKNOWN``,
``CANCEL_UNKNOWN``) leaves that state only on lookup evidence from the venue. ``advance`` is the
only way a state changes: a move the table does not list raises.
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import Mapping


class OrderState(StrEnum):
    PENDING = "pending"
    SENT = "sent"
    RESTING = "resting"
    PARTIAL = "partial"
    CANCEL_SENT = "cancel_sent"
    UNKNOWN = "unknown"
    CANCEL_UNKNOWN = "cancel_unknown"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REFUSED = "refused"
    EXPIRED = "expired"


class IllegalOrderTransitionError(ValueError):
    """A move between two order states that the lifecycle does not allow."""


_NONE: frozenset[OrderState] = frozenset()

ORDER_TRANSITIONS: Mapping[OrderState, frozenset[OrderState]] = MappingProxyType(
    {
        OrderState.PENDING: frozenset({OrderState.SENT}),
        OrderState.SENT: frozenset({OrderState.RESTING, OrderState.REFUSED, OrderState.UNKNOWN}),
        OrderState.RESTING: frozenset(
            {
                OrderState.PARTIAL,
                OrderState.FILLED,
                OrderState.CANCEL_SENT,
                OrderState.EXPIRED,
                OrderState.UNKNOWN,
            }
        ),
        OrderState.PARTIAL: frozenset(
            {OrderState.PARTIAL, OrderState.FILLED, OrderState.CANCEL_SENT}
        ),
        OrderState.CANCEL_SENT: frozenset(
            {OrderState.CANCELLED, OrderState.FILLED, OrderState.CANCEL_UNKNOWN}
        ),
        OrderState.UNKNOWN: frozenset(
            {OrderState.RESTING, OrderState.FILLED, OrderState.CANCELLED, OrderState.REFUSED}
        ),
        OrderState.CANCEL_UNKNOWN: frozenset({OrderState.CANCELLED, OrderState.FILLED}),
        OrderState.FILLED: _NONE,
        OrderState.CANCELLED: _NONE,
        OrderState.REFUSED: _NONE,
        OrderState.EXPIRED: _NONE,
    }
)


def advance(current: OrderState, new: OrderState) -> OrderState:
    if new not in ORDER_TRANSITIONS[current]:
        raise IllegalOrderTransitionError(f"order cannot move from {current} to {new}")
    return new
