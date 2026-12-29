"""Robinhood equities behind the framework venue contract: order execution on the engine
owner's declared connected account (no instrument prefix, no market data)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.robinhood.descriptor import ROBINHOOD_EQUITY_EXCHANGE
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import MarketDataClient
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.venue.registry import (
    OwnerAccountExecution,
    VenueCapability,
    VenueCapabilityError,
)
from rivus.core.trading.live.execution_engine import ExchangeAdapter


@dataclass(frozen=True)
class RobinhoodVenue:
    """``token_for_user`` and ``authorization_store`` are the entry point's owner-credential source
    and owner-authorization store."""

    token_for_user: Callable[[str], str]
    authorization_store: TradingAuthorizationStore

    @property
    def name(self) -> str:
        return ROBINHOOD_EQUITY_EXCHANGE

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
    ) -> OwnerAccountExecution:
        if declared_account_id is None:
            return RobinhoodExchangeAdapter.from_env_grandfathered(
                user_id=user_id,
                instrument_ids=instrument_ids,
                token_for_user=self.token_for_user,
                authorization_store=self.authorization_store,
            )
        return RobinhoodExchangeAdapter.from_env(
            user_id=user_id,
            instrument_ids=instrument_ids,
            declared_account_id=declared_account_id,
            token_for_user=self.token_for_user,
            authorization_store=self.authorization_store,
        )

    def fee_rates(self) -> FeeRateSource:
        raise VenueCapabilityError(self.name, VenueCapability.FEE_SCHEDULE)
