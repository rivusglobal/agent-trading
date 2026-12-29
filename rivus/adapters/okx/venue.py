"""OKX behind the framework venue contract
(``rivus.core.trading.engine.venue.registry.VenueAdapter``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional, cast

import requests

from rivus.adapters.okx import client as okx_client
from rivus.adapters.okx.bar_source import _OKXBarSource
from rivus.adapters.okx.constant import okx_endpoints_for_region
from rivus.adapters.okx.descriptor import OKX_INSTRUMENT_PREFIXES, OKX_VENUE_ID
from rivus.adapters.okx.market_data import exchange as okx_exchange
from rivus.adapters.okx.types import OkxConnection, OkxConnectionSettings
from rivus.core.contracts.errors import RunnerError
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import MarketDataClient
from rivus.core.trading.brokers.types import BROKER_REGION_ENV_VAR, BrokerAccountRegion
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.venue.registry import (
    OwnerAccountExecution,
    VenueCapability,
    VenueCapabilityError,
)
from rivus.core.trading.live.execution_engine import ExchangeAdapter

_CREDENTIAL_KEYS = ("OKX_API_KEY", "OKX_SECRET_KEY", "OKX_PASSPHRASE")


def _require_okx_region(credentials: Mapping[str, str]) -> BrokerAccountRegion:
    try:
        return BrokerAccountRegion.from_stored(credentials.get(BROKER_REGION_ENV_VAR))
    except ValueError as exc:
        raise RunnerError(str(exc)) from exc


@dataclass(frozen=True)
# No ``FEE_SCHEDULE``: OKX fees come from the run's configured rates.
class OkxVenue:
    """Public market data, history and live orders for OKX spot and derivatives."""

    @property
    def name(self) -> str:
        return OKX_VENUE_ID

    @property
    def instrument_prefixes(self) -> frozenset[str]:
        return OKX_INSTRUMENT_PREFIXES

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
        if credentials is None:
            return okx_client.OKXClient(on_reconnect=on_reconnect)
        region = _require_okx_region(credentials)
        endpoints = okx_endpoints_for_region(region)
        return okx_client.OKXClient(
            settings=OkxConnectionSettings(
                websocket_url=endpoints.websocket_url,
                rest_base_url=endpoints.rest_base_url,
            ),
            on_reconnect=on_reconnect,
        )

    def bar_history(self, client: MarketDataClient) -> BarFetchSource:
        # The contract redesign hands bar_history the venue's own feed, which removes this cast.
        return _OKXBarSource(cast(okx_client.OKXClient, client))

    def execution(
        self, credentials: Mapping[str, str], http_client: object | None
    ) -> ExchangeAdapter:
        api_key, secret_key, passphrase = (credentials.get(key) for key in _CREDENTIAL_KEYS)
        if not api_key or not secret_key or not passphrase:
            raise RunnerError(
                "OKX_API_KEY, OKX_SECRET_KEY, and OKX_PASSPHRASE are required for live "
                "trading (the engine owner's stored OKX credentials when launched by "
                "the worker)."
            )
        region = _require_okx_region(credentials)
        endpoints = okx_endpoints_for_region(region)
        return okx_exchange.OKXExchangeAdapter(
            api_key=api_key,
            api_secret=secret_key,
            passphrase=passphrase,
            connection=OkxConnection(endpoints.rest_base_url, okx_exchange.OKX_DEFAULT_RATE_LIMIT),
            # VenueAdapter.execution uses object | None because core cannot import requests.
            http_client=cast(Optional[requests.Session], http_client),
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
