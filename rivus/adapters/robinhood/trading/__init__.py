"""Shared broker integrations for all projects."""

from rivus.adapters.local.brokers.base import AsyncBrokerAdapter, BrokerAdapter
from rivus.adapters.local.brokers.models import (
    AccountBalance,
    BrokerAccount,
    Holding,
    PortfolioData,
)
from rivus.core.trading.brokers.errors import (
    BrokerAccountNotFoundError,
    BrokerAuthError,
    BrokerConnectionError,
    BrokerDataError,
    BrokerError,
    BrokerRateLimitError,
)

__all__ = [
    # Protocols
    "BrokerAdapter",
    "AsyncBrokerAdapter",
    # Models
    "AccountBalance",
    "BrokerAccount",
    "Holding",
    "PortfolioData",
    # Exceptions
    "BrokerError",
    "BrokerConnectionError",
    "BrokerAuthError",
    "BrokerRateLimitError",
    "BrokerAccountNotFoundError",
    "BrokerDataError",
]
