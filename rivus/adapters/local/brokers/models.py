"""Broker-agnostic data models used by all adapters."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import List, Optional


@dataclass(frozen=True)
class BrokerAccount:
    """A connected brokerage account."""

    account_id: str
    account_name: str
    brokerage_name: str  # "Robinhood", "Fidelity", "Schwab", etc.
    account_type: str  # "individual", "ira", "401k", etc.
    is_active: bool = True


@dataclass(frozen=True)
class Holding:
    """A single position in a brokerage account."""

    symbol: str
    name: str
    quantity: Decimal
    current_price: Decimal
    average_cost: Optional[Decimal]
    market_value: Decimal
    unrealized_pnl: Optional[Decimal]
    unrealized_pnl_pct: Optional[float]
    asset_class: str  # "stock", "crypto", "etf", "option", "bond"
    currency: str = "USD"


@dataclass(frozen=True)
class AccountBalance:
    """Account balance summary."""

    total_value: Decimal
    cash: Decimal
    buying_power: Optional[Decimal] = None


@dataclass(frozen=True)
class PortfolioData:
    """Complete portfolio data from a brokerage account."""

    account: BrokerAccount
    balance: AccountBalance
    holdings: List[Holding]
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class BrokerOrder:
    """A broker order read back for display: an allowlist of fields, never the raw payload.

    ``side``, ``order_type`` and ``state`` are the broker's own vocabulary, validated as identifiers
    at parse so no broker free text reaches the model.
    """

    order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: Decimal
    limit_price: Optional[Decimal]
    state: str
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
