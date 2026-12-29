"""Venue-conditional order admission seam.

The shared ``LiveAdapter`` stack is transport-only: it submits, polls, cancels
and reconciles, but it holds no policy about whether an order MAY be sent. Some
venues need such a policy at the last possible moment — a confirm venue must re-read
the owner's standing authorization and caps immediately before the send
 — and that check needs three things the venue transport
(``ExchangeAdapter.submit_order(Order)``) does not carry:

* the ENGINE'S bar mark, which only the ``try_fill_*`` methods have;
* the broker-reported position baseline ``LiveAdapter`` already reads;
* the typed decline vocabulary, so a refusal is returned (never raised) and
  the engine keeps running with its protective exits intact.

The gate itself lives broker-side (``rivus.adapters.local.brokers.trading_authorization_gate``)
because it reads the owner's stored authorization; this module owns only the
framework-side request shape so ``live_adapter`` never imports broker code.
The gate is a REQUIRED collaborator of ``LiveAdapter``: every venue passes one through
``RealtimeRuntimeComponents.live()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional, Protocol

from rivus.core.contracts.types import OrderDeclineReason


@dataclass(frozen=True)
class OrderAdmissionRequest:
    """Everything a gate may decide from, gathered at the submit chokepoint.

    ``signed_quantity`` is the REQUEST (>0 buy, <0 sell), not any venue-side
    clamped size: the gate runs before the venue adapter applies its own
    reduce-only clamp, so it must never mistake an un-clamped protective exit
    for a position-increasing order.

    ``venue_position`` is the broker-reported quantity for the instrument read
    just before this submission; ``None`` means THE READ FAILED, which is not
    "flat" and is never treated as one.

    ``mark_price`` is the close of the bar that produced the order; ``None``
    means the caller has no price reference (a gate that needs one declines
    ``PRICE_UNAVAILABLE`` rather than inventing a price).
    """

    instrument_id: str
    signed_quantity: Decimal
    limit_price: Optional[Decimal]
    mark_price: Optional[Decimal]
    reduce_only: bool
    venue_position: Optional[Decimal]


def opens_risk(held: Decimal, signed_quantity: Decimal) -> bool:
    """Whether an order of ``signed_quantity`` against the venue position ``held`` adds risk: it
    grows the position, or flips it through zero (a new position on the other side). An order
    that only shrinks the position is an exit, never new risk."""
    resulting = held + signed_quantity
    if resulting == 0:
        return False
    if held != 0 and (resulting > 0) != (held > 0):
        return True
    return abs(resulting) > abs(held)


class OrderAdmissionGate(Protocol):
    """A venue's last-moment admission policy for one prospective order.

    ``admit`` returns ``None`` when the order may be sent, or the typed decline
    that refuses it. It must not raise for a venue or storage condition: a
    raised error here ends the engine run and takes every protective exit with
    it, so an unreadable authorization is a decline
    (``TRADING_AUTHORIZATION_UNAVAILABLE``), not an exception.
    """

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]: ...


@dataclass(frozen=True)
class AllAdmissionGates:
    """Admits an order only when every gate does; the first refusal, in order, is the answer."""

    gates: tuple[OrderAdmissionGate, ...]

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        for gate in self.gates:
            decline = gate.admit(request)
            if decline is not None:
                return decline
        return None
