"""Abstract protocol for broker adapters.

All broker integrations must satisfy this protocol so consuming code
can depend on the interface, not the implementation.
"""

from typing import List, Protocol, runtime_checkable

from rivus.adapters.local.brokers.models import BrokerAccount, PortfolioData


@runtime_checkable
class BrokerAdapter(Protocol):
    """Protocol for broker integrations. All adapters must implement this."""

    def get_accounts(self) -> List[BrokerAccount]:
        """List connected brokerage accounts."""
        ...

    def get_portfolio(self, account_id: str) -> PortfolioData:
        """Fetch complete portfolio data for an account."""
        ...

    @property
    def provider_name(self) -> str:
        """Name of the broker provider (e.g., 'robinhood_direct')."""
        ...


@runtime_checkable
class AsyncBrokerAdapter(Protocol):
    """Async variant for adapters that use async I/O (e.g., one using httpx)."""

    async def get_accounts(self) -> List[BrokerAccount]:
        """List connected brokerage accounts."""
        ...

    async def get_portfolio(self, account_id: str) -> PortfolioData:
        """Fetch complete portfolio data for an account."""
        ...

    @property
    def provider_name(self) -> str:
        """Name of the broker provider."""
        ...
