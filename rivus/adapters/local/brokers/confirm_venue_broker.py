"""What the parent-side confirm submitter needs from a venue's broker, for ONE user.

The port every confirm venue implements; a venue's reconciler may need more of its
broker (``RobinhoodConfirmBroker`` adds the order listing). Every method is one broker call and
none retries. Errors are ``BrokerError`` (or an ``httpx.HTTPError`` the adapter did not wrap).
"""

from decimal import Decimal
from typing import Protocol

from rivus.core.contracts.types import ProposalTimeInForce


class ConfirmVenueBroker(Protocol):
    def account_ids(self) -> tuple[str, ...]:
        """Every account the user's credential can trade at this venue."""
        ...

    def previewed_time_in_force(
        self,
        symbol: str,
        side: str,
        quantity: int,
        limit_price: Decimal,
        *,
        account_id: str | None = None,
    ) -> ProposalTimeInForce | None:
        """The time in force the venue's order preview states for this limit order (nothing is
        sent), or None when the preview states none or one this system does not know."""
        ...

    def place(
        self,
        symbol: str,
        side: str,
        quantity: int,
        limit_price: Decimal,
        *,
        account_id: str | None = None,
    ) -> str | None:
        """Send ONE limit order. The broker order id the answer names, or None when it names
        none."""
        ...
