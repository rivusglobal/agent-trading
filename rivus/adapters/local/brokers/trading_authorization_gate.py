"""The owner-authorization admission gate.

Both halves of the order-authorization layer:

1. **The boot backstop** — ``require_trading_authorization(user_id, venue, store)``.
   A live engine on this venue cannot boot without the owner's standing
   authorization. It is called by the adapter's ``from_env`` BEFORE any
   credential read, and because takeover and restart build the adapter there
   too, it covers launch, takeover and restart alike.
2. **The admission callable** — ``TradingAuthorizationGate.admit``, run by
   ``LiveAdapter`` immediately before the submit (``order_admission``).

Why a separate object at all: the check needs the engine's bar mark and the
broker's reported position, neither of which a venue transport
(``ExchangeAdapter.submit_order(Order)``) carries — see
``rivus.core.trading.engine.orders.admission``. Keeping it here also keeps
``LiveAdapter`` free of any broker import.

Three load-bearing properties to preserve:

* **Every refusal maps to exactly one typed decline.** The mapping below is
  exhaustive by assertion, so a new ``TradingAuthorizationRefusal`` member fails
  at import rather than silently letting an order through.
* **Exits are never blocked.** A position-reducing order returns before pause,
  revocation and caps are even read: those govern new risk only, and a cap that
  blocks a protective exit strands the position it exists to bound.
* **An unreadable store declines, never raises.** Raising out of the submit
  path ends the engine run with every protective exit; declining closes new
  risk and the next bar re-reads.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from rivus.adapters.local.brokers.trading_authorization import (
    TradingAuthorizationRefusal,
    TradingAuthorizationStore,
)
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.brokers.errors import BrokerDataError, TradingAuthorizationUnavailableError
from rivus.core.trading.engine.orders.admission import opens_risk

if TYPE_CHECKING:
    from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest

logger = logging.getLogger(__name__)

# One refusal from the owner's authorization becomes one typed decline. Written
# as an exhaustive mapping so a new refusal member fails here rather than
# silently letting an order through.
_AUTHORIZATION_DECLINES: dict[TradingAuthorizationRefusal, OrderDeclineReason] = {
    TradingAuthorizationRefusal.NOT_AUTHORIZED: OrderDeclineReason.TRADING_NOT_AUTHORIZED,
    TradingAuthorizationRefusal.PAUSED: OrderDeclineReason.TRADING_PAUSED,
    TradingAuthorizationRefusal.ORDER_NOTIONAL_EXCEEDED: OrderDeclineReason.ORDER_CAP_EXCEEDED,
    TradingAuthorizationRefusal.POSITION_NOTIONAL_EXCEEDED: (
        OrderDeclineReason.POSITION_CAP_EXCEEDED
    ),
}

# A new refusal member must be classified here, not discovered at submit time.
assert set(TradingAuthorizationRefusal) == set(_AUTHORIZATION_DECLINES), (
    "every TradingAuthorizationRefusal needs one OrderDeclineReason"
)


def require_trading_authorization(
    user_id: str, venue: str, store: TradingAuthorizationStore
) -> None:
    """Refuse to boot a live engine for ``venue`` without the owner's consent.

    Call BEFORE any credential read: a missing authorization must not
    be discoverable only after a token has been loaded. Raises
    ``TradingNotAuthorizedError`` when there is no record.
    """
    store.require(user_id, venue)


class TradingAuthorizationGate:
    """The venue-neutral admission gate backed by one owner's authorization.

    ``store`` is injected, never defaulted: a gate with no store would be a gate
    with no limits.
    """

    def __init__(
        self,
        *,
        user_id: str,
        venue: str,
        store: TradingAuthorizationStore,
    ) -> None:
        if not user_id.strip():
            raise ValueError("TradingAuthorizationGate requires a non-empty user_id")
        if not venue.strip():
            raise ValueError("TradingAuthorizationGate requires a non-empty venue")
        self._user_id = user_id.strip()
        self._venue = venue
        self._store = store

    @property
    def user_id(self) -> str:
        """The owner this gate reads the authorization for."""
        return self._user_id

    @property
    def venue(self) -> str:
        """The venue this gate reads the authorization for."""
        return self._venue

    def admit(self, request: "OrderAdmissionRequest") -> Optional[OrderDeclineReason]:
        """The owner's authorization and caps, read immediately before the send.

        Order of checks matters. A position-reducing order returns FIRST: pause, revocation and caps
        govern new risk only, and a cap that blocks a protective exit strands the
        position it exists to bound. ``reduce_only`` short-circuits even earlier:
        the venue adapter clamps such an order to the broker's own position, so
        it can never increase exposure, and evaluating the UNCLAMPED request
        here would misclassify an oversized exit as new risk.

        The order is valued at its limit price when it carries one; the existing
        position is always valued at the engine's mark. Valuing inventory at an
        order's own limit would let a low limit buy slip under a position cap
        the position already breaches.
        """
        if request.reduce_only:
            return None
        held = request.venue_position
        if held is None:
            # The broker position read failed. Nothing is known about the book,
            # so this is not "flat" and the order must not be sized against it
            # (a failed read is never "flat"); nothing is sent and the next bar reads.
            return OrderDeclineReason.HOLDINGS_UNRECONCILED
        if not opens_risk(held, request.signed_quantity):
            return None
        if held < 0:
            # Short-to-open is refused by the venue adapter; a short book here is
            # inventory this engine never opened. Never size a cap check from it.
            return OrderDeclineReason.HOLDINGS_UNRECONCILED
        mark_price = request.mark_price
        if mark_price is None or not mark_price.is_finite() or mark_price <= 0:
            return OrderDeclineReason.PRICE_UNAVAILABLE
        reference = request.limit_price if request.limit_price is not None else mark_price
        if not reference.is_finite() or reference <= 0:
            return OrderDeclineReason.PRICE_UNAVAILABLE
        try:
            verdict = self._store.evaluate_order(
                self._user_id,
                self._venue,
                order_notional=abs(request.signed_quantity) * reference,
                current_position_notional=abs(held) * mark_price,
                increases_position=True,
            )
        except (BrokerDataError, TradingAuthorizationUnavailableError):
            # An unreadable or malformed record must not raise out of submit:
            # raising ends the engine run with every protective exit. Decline
            # instead — nothing is sent, and the next bar re-reads.
            logger.exception(
                "trading_authorization_read_failed",
                extra={"user_id": self._user_id, "instrument_id": request.instrument_id},
            )
            return OrderDeclineReason.TRADING_AUTHORIZATION_UNAVAILABLE
        if verdict is None:
            return None
        return _AUTHORIZATION_DECLINES[verdict]
