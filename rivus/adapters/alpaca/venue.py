"""Alpaca behind the framework venue contract
(``rivus.core.trading.engine.venue.registry.VenueAdapter``): orders on the engine owner's own
Alpaca account, paper or live.

Market data for an equity engine comes from the US-equity bar sources, not from this venue.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional

from rivus.adapters.alpaca.descriptor import alpaca_venue_id
from rivus.adapters.alpaca.trading.exchange import AlpacaExchangeAdapter, AlpacaOwnerAccount
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.brokers.trading_authorization_gate import (
    TradingAuthorizationGate,
    require_trading_authorization,
)
from rivus.core.contracts.errors import RunnerError
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import MarketDataClient
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate
from rivus.core.trading.engine.venue.registry import (
    VenueCapability,
    VenueCapabilityError,
)
from rivus.core.trading.live.execution_engine import ExchangeAdapter


@dataclass(frozen=True)
class AlpacaVenue:
    """One Alpaca env. The env alone picks the host; ``token_for_user`` reads only that env's
    OAuth record of the engine owner, and ``authorization_store`` holds the owner's live-trading
    enablement (read for live only)."""

    env: AlpacaEnv
    token_for_user: Callable[[str], str]
    authorization_store: TradingAuthorizationStore

    @property
    def name(self) -> str:
        return alpaca_venue_id(self.env)

    @property
    def instrument_prefixes(self) -> frozenset[str]:
        return frozenset()

    @property
    def capabilities(self) -> frozenset[VenueCapability]:
        return frozenset({VenueCapability.OWNER_ACCOUNT_EXECUTION})

    def live_feed(
        self,
        on_reconnect: Optional[Callable[[], None]],
        credentials: Optional[Mapping[str, str]] = None,
    ) -> MarketDataClient:
        del credentials
        raise VenueCapabilityError(self.name, VenueCapability.LIVE_FEED)

    def bar_history(self, client: MarketDataClient) -> BarFetchSource:
        raise VenueCapabilityError(self.name, VenueCapability.BAR_HISTORY)

    def execution(
        self, credentials: Mapping[str, str], http_client: object | None
    ) -> ExchangeAdapter:
        raise VenueCapabilityError(self.name, VenueCapability.EXECUTION)

    def owner_account_execution(
        self,
        *,
        user_id: str,
        instrument_ids: list[str],
        declared_account_id: Optional[str],
    ) -> AlpacaExchangeAdapter:
        """The adapter on the account the owner declared at launch. Live refuses before the
        token is read unless the owner enabled live trading; its caps then gate every order."""
        owner = user_id.strip()
        if not owner:
            raise RunnerError(f"{self.name} orders need the engine owner's user id")
        if declared_account_id is None:
            raise RunnerError(f"{self.name} orders need the account declared at launch")
        admissions: tuple[OrderAdmissionGate, ...] = ()
        if self.env is AlpacaEnv.LIVE:
            require_trading_authorization(owner, self.name, self.authorization_store)
            admissions = (
                TradingAuthorizationGate(
                    user_id=owner, venue=self.name, store=self.authorization_store
                ),
            )
        return AlpacaExchangeAdapter(
            account=AlpacaOwnerAccount(
                env=self.env,
                access_token=self.token_for_user(owner),
                account_number=declared_account_id,
                instrument_ids=tuple(instrument_ids),
                admissions=admissions,
            )
        )

    def fee_rates(self) -> FeeRateSource:
        raise VenueCapabilityError(self.name, VenueCapability.FEE_SCHEDULE)
