"""Constants for the Lighter perpetual-swap adapter."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.market_data.catalog.canonical import DataClient
from rivus.core.market_data.fetch.retry import VenueRetryPolicy

LIGHTER_VENUE_ID: Final[VenueId] = VenueId("lighter")
LIGHTER_DATA_CLIENT: Final[DataClient] = DataClient("lighter")
LIGHTER_PERP_PREFIX: Final[str] = "lighter_perp"
LIGHTER_EXCHANGE: Final[str] = "LIGHTER"
LIGHTER_SYMBOL_SUFFIX: Final[str] = "-LIGHTER"

LIGHTER_API_BASE_URL: Final[str] = "https://mainnet.zklighter.elliot.ai/api/v1"
LIGHTER_PROVIDER_NAME: Final[str] = "lighter"
LIGHTER_USER_AGENT: Final[str] = "rivus-lighter"

LIGHTER_HTTP_TIMEOUT_SECONDS: Final[float] = 20.0
# Lighter /api/v1/candles caps each response at 500 bars; chunking at 450 stays strictly below it.
LIGHTER_CANDLE_PAGE_LIMIT: Final[int] = 500
LIGHTER_CANDLE_CHUNK_BARS: Final[int] = 450
# Lighter /api/v1/fundings caps each response at 750 hourly rows; chunking at 500h stays below it.
LIGHTER_FUNDING_PAGE_LIMIT: Final[int] = 750
LIGHTER_FUNDING_CHUNK_HOURS: Final[int] = 500
# Lighter funding_clamp_big is 4.0% per hour (0.04 fractional).
LIGHTER_FUNDING_RATE_CEILING: Final[float] = 0.04

LIGHTER_INTERVALS: Final[dict[str, str]] = {
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}
LIGHTER_INTERVAL_DELTAS: Final[dict[str, timedelta]] = {
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}

LIGHTER_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=5,
    rate_limit_backoff_seconds=(2.0, 5.0, 15.0, 30.0),
    transient_backoff_seconds=(0.5, 1.0, 2.0, 4.0),
    retry_after_cap_seconds=120.0,
)

CLIENT_LIGHTER_BARS: Final[str] = "lighter_bars"
CLIENT_LIGHTER_FUNDING: Final[str] = "lighter_funding"
LIGHTER_FUNDING_FETCH_FIELD_ID: Final[str] = "api.v1.fundings.rate"
LIGHTER_INGEST_FREQUENCIES: Final[tuple[str, ...]] = ("1h", "15m")
LIGHTER_BARS_TAIL_LOOKBACK_DAYS: Final[int] = 30
