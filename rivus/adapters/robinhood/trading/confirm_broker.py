"""What the Robinhood confirm submitter and reconciler need from the broker, for ONE user.

``ConfirmVenueBroker`` plus the account's order listing, which only the reconciler reads. Every
method is one broker call and none retries. Implemented over the official MCP adapter by
``RobinhoodMcpConfirmBroker``; tests use a fake. Errors are ``BrokerError`` (or an
``httpx.HTTPError`` the adapter did not wrap).
"""

from typing import Protocol

from rivus.adapters.local.brokers.confirm_venue_broker import ConfirmVenueBroker
from rivus.adapters.robinhood.trading.listed_order import RobinhoodListedOrder


class RobinhoodConfirmBroker(ConfirmVenueBroker, Protocol):
    def listed_orders(self, account_id: str) -> tuple[RobinhoodListedOrder, ...]:
        """The account's open and recent orders."""
        ...
