"""Polymarket US behind the framework venue contract: order execution on the engine owner's own
connected key only (no instrument prefix, no market data)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US_VENUE_ID
from rivus.adapters.polymarket_us.trading.exchange_adapter import PolymarketUsExchangeAdapter
from rivus.adapters.polymarket_us.trading.types import PolymarketUsKeys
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
class PolymarketUsVenue:
    """``keys_for_user`` reads only the owner's own ``user-creds/polymarket_us`` record;
    ``authorization_store`` holds the owner's "Enable live trading" record and caps."""

    keys_for_user: Callable[[str], PolymarketUsKeys]
    authorization_store: TradingAuthorizationStore

    @property
    def name(self) -> str:
        return POLYMARKET_US_VENUE_ID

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
            raise ValueError("a Polymarket US live engine needs the key its launch declared")
        return PolymarketUsExchangeAdapter.for_owner(
            user_id=user_id,
            instrument_ids=instrument_ids,
            declared_account_id=declared_account_id,
            keys_for_user=self.keys_for_user,
            authorization_store=self.authorization_store,
        )

    def fee_rates(self) -> FeeRateSource:
        raise VenueCapabilityError(self.name, VenueCapability.FEE_SCHEDULE)
