"""Coinbase behind the framework venue contract
(``rivus.core.trading.engine.venue.registry.VenueAdapter``)."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional, cast

import requests

from rivus.adapters.coinbase.client import CoinbaseClient
from rivus.adapters.coinbase.descriptor import COINBASE_INSTRUMENT_PREFIXES, COINBASE_VENUE_ID
from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter
from rivus.core.contracts.errors import RunnerError
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.sources.client_bar_source import ClientBarSource
from rivus.core.market_data.client import MarketDataClient
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.venue.registry import (
    OwnerAccountExecution,
    VenueCapability,
    VenueCapabilityError,
)
from rivus.core.trading.live.execution_engine import ExchangeAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
# No ``FEE_SCHEDULE``: Coinbase publishes no per-instrument fee schedule the engine reads.
class CoinbaseVenue:
    """Market data, bar history and live orders for Coinbase spot."""

    @property
    def name(self) -> str:
        return COINBASE_VENUE_ID

    @property
    def instrument_prefixes(self) -> frozenset[str]:
        return COINBASE_INSTRUMENT_PREFIXES

    @property
    def capabilities(self) -> frozenset[VenueCapability]:
        return frozenset(
            {
                VenueCapability.LIVE_FEED,
                VenueCapability.BAR_HISTORY,
                VenueCapability.EXECUTION,
            }
        )

    def live_feed(
        self,
        on_reconnect: Optional[Callable[[], None]],
        credentials: Optional[Mapping[str, str]] = None,
    ) -> MarketDataClient:
        del credentials
        api_key = os.environ.get("COINBASE_API_KEY")
        api_secret = os.environ.get("COINBASE_API_SECRET")
        if not api_key or not api_secret:
            logger.warning(
                "COINBASE_API_KEY / COINBASE_API_SECRET not set. "
                "Data client will have limited functionality."
            )
        return CoinbaseClient(api_key=api_key, api_secret=api_secret)

    def bar_history(self, client: MarketDataClient) -> BarFetchSource:
        return ClientBarSource(client)

    def execution(
        self, credentials: Mapping[str, str], http_client: object | None
    ) -> ExchangeAdapter:
        api_key = credentials.get("COINBASE_API_KEY")
        api_secret = credentials.get("COINBASE_API_SECRET")
        oauth_token = credentials.get("COINBASE_OAUTH_ACCESS_TOKEN")
        if api_key and api_secret:
            return CoinbaseExchangeAdapter(
                api_key=api_key,
                api_secret=api_secret,
                # VenueAdapter.execution uses object | None because core cannot import requests.
                http_client=cast(Optional[requests.Session], http_client),
            )
        if oauth_token:
            raise RunnerError(
                "Coinbase OAuth access tokens expire after 1 hour and cannot serve long-running "
                "live engines from a static COINBASE_OAUTH_ACCESS_TOKEN snapshot without a "
                "refreshing token_provider; connect a Coinbase API key for live Coinbase engines."
            )
        raise RunnerError(
            "COINBASE_API_KEY and COINBASE_API_SECRET are required for live trading "
            "(the engine owner's stored Coinbase API key credentials when launched by the worker)."
        )

    def owner_account_execution(
        self,
        *,
        user_id: str,
        instrument_ids: list[str],
        declared_account_id: Optional[str],
    ) -> OwnerAccountExecution:
        raise VenueCapabilityError(self.name, VenueCapability.OWNER_ACCOUNT_EXECUTION)

    def fee_rates(self) -> FeeRateSource:
        raise VenueCapabilityError(self.name, VenueCapability.FEE_SCHEDULE)
