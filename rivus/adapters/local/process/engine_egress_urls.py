"""The vendor and venue URLs a user-submitted engine's egress allowlist derives from.

Each is the client's OWN constant so the allowlist cannot drift, read without importing the
market-data clients. ``rivus.entry.compose`` installs :data:`ENGINE_EGRESS_URL_SOURCE`.
"""

from __future__ import annotations

from rivus.adapters.alpaca.constant import (
    ALPACA_LIVE_TRADING_URL,
    ALPACA_PAPER_TRADING_URL,
    VENUE_STOCK_BARS_URL,
)
from rivus.adapters.alpaca.descriptor import ALPACA_LIVE_VENUE_ID, ALPACA_PAPER_VENUE_ID
from rivus.adapters.binance.constant import (
    BINANCE_FUTURES_REST_BASE_URL,
    BINANCE_REST_BASE_URL,
    BINANCE_WEBSOCKET_URL,
)
from rivus.adapters.binance.descriptor import BINANCE_VENUE_ID
from rivus.adapters.coinbase.constant import (
    COINBASE_REST_API_URL,
    COINBASE_WEBSOCKET_URL,
)
from rivus.adapters.coinbase.descriptor import COINBASE_VENUE_ID
from rivus.adapters.databento.constant import VENUE_TIMESERIES_URL
from rivus.adapters.espn.constant import ESPN_CORE_ODDS_HOST
from rivus.adapters.espn.descriptor import ESPN_VENUE_ID
from rivus.adapters.espn.market_data.constant import ESPN_NBA_SCOREBOARD_URL, ESPN_NBA_SUMMARY_URL
from rivus.adapters.kalshi.descriptor import KALSHI_VENUE_ID
from rivus.adapters.massive.constant import MASSIVE_API_BASE_URL
from rivus.adapters.okx.constant import OKX_REGION_ENDPOINTS
from rivus.adapters.okx.descriptor import OKX_VENUE_ID
from rivus.adapters.polygon.constant import POLYGON_API_BASE_URL
from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.nba_helpers import _CLOB_API, _GAMMA_API
from rivus.adapters.polymarket.market_data.constant import (
    POLYMARKET_DATA_API_URL,
    POLYMARKET_MARKET_WS_URL,
)
from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US_VENUE_ID
from rivus.adapters.polymarket_us.trading.constant import (
    POLYMARKET_US_API_BASE_URL,
    POLYMARKET_US_GATEWAY_BASE_URL,
    POLYMARKET_US_WEBSOCKET_URL,
)
from rivus.adapters.sec.xbrl_client import SEC_COMPANYFACTS_URL_TEMPLATE, SEC_TICKERS_URL
from rivus.adapters.tiingo.constant import TIINGO_EOD_PRICES_URL_TEMPLATE
from rivus.adapters.twelve_data.constant import TWELVE_DATA_TIME_SERIES_URL
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.market_data.hooks.egress_urls_hook import EngineEgressUrlSource
from rivus.core.trading.live.constant import KALSHI_PRODUCTION_URL


def venue_urls(venue: VenueId) -> tuple[str, ...]:
    """Market-data and, for venues an engine can place live orders through, execution URLs."""
    if venue == OKX_VENUE_ID:
        return tuple(
            url
            for endpoints in OKX_REGION_ENDPOINTS.values()
            for url in (endpoints.websocket_url, endpoints.rest_base_url)
        )
    elif venue == BINANCE_VENUE_ID:
        return (
            BINANCE_WEBSOCKET_URL,
            BINANCE_REST_BASE_URL,
            BINANCE_FUTURES_REST_BASE_URL,
        )
    elif venue == COINBASE_VENUE_ID:
        return (
            COINBASE_WEBSOCKET_URL,
            COINBASE_REST_API_URL,
        )
    elif venue == KALSHI_VENUE_ID:
        return (KALSHI_PRODUCTION_URL,)
    elif venue == POLYMARKET_US_VENUE_ID:
        return (
            POLYMARKET_US_GATEWAY_BASE_URL,
            POLYMARKET_US_API_BASE_URL,
            POLYMARKET_US_WEBSOCKET_URL,
        )
    elif venue == POLYMARKET_VENUE_ID:
        return (_CLOB_API, _GAMMA_API, POLYMARKET_DATA_API_URL, POLYMARKET_MARKET_WS_URL)
    elif venue == ALPACA_PAPER_VENUE_ID:
        return (ALPACA_PAPER_TRADING_URL,)
    elif venue == ALPACA_LIVE_VENUE_ID:
        return (ALPACA_LIVE_TRADING_URL,)
    elif venue == ESPN_VENUE_ID:
        return (
            ESPN_NBA_SCOREBOARD_URL,
            ESPN_NBA_SUMMARY_URL,
            f"https://{ESPN_CORE_ODDS_HOST}",
        )
    else:
        raise ValueError(f"no egress hosts declared for engine venue {venue!r}")


def public_market_data_urls(venue: VenueId) -> tuple[str, ...]:
    """Broker-venue URLs that carry only public market data and stay unchained."""
    if venue != POLYMARKET_VENUE_ID:
        return ()
    return (POLYMARKET_MARKET_WS_URL,)


def vendor_urls() -> tuple[str, ...]:
    """URLs of every market-data vendor the job-token route serves a key for."""

    return (
        VENUE_STOCK_BARS_URL,
        VENUE_TIMESERIES_URL,
        MASSIVE_API_BASE_URL,
        POLYGON_API_BASE_URL,
        TIINGO_EOD_PRICES_URL_TEMPLATE,
        TWELVE_DATA_TIME_SERIES_URL,
        SEC_TICKERS_URL,
        SEC_COMPANYFACTS_URL_TEMPLATE,
    )


ENGINE_EGRESS_URL_SOURCE = EngineEgressUrlSource(
    venue_urls=venue_urls,
    public_market_data_urls=public_market_data_urls,
    vendor_urls=vendor_urls,
)
