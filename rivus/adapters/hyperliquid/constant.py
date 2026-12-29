"""Constants for the Hyperliquid perpetual-swap adapter."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.market_data.catalog.canonical import DataClient
from rivus.core.market_data.fetch.retry import VenueRetryPolicy

HYPERLIQUID_VENUE_ID: Final[VenueId] = VenueId("hyperliquid")
HYPERLIQUID_DATA_CLIENT: Final[DataClient] = DataClient("hyperliquid")
HYPERLIQUID_PERP_PREFIX: Final[str] = "hyperliquid_perp"
HYPERLIQUID_EXCHANGE: Final[str] = "HYPERLIQUID"
HYPERLIQUID_SYMBOL_SUFFIX: Final[str] = "-HL"

HYPERLIQUID_INFO_URL: Final[str] = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_PROVIDER_NAME: Final[str] = "hyperliquid"
HYPERLIQUID_USER_AGENT: Final[str] = "rivus-hyperliquid"

HYPERLIQUID_HTTP_TIMEOUT_SECONDS: Final[float] = 20.0
# Hyperliquid candleSnapshot returns at most the 5,000 most recent candles per interval.
HYPERLIQUID_CANDLE_WINDOW_LIMIT: Final[int] = 5000
# Request chunks stay safely under the 5,000-candle cap.
HYPERLIQUID_CANDLE_CHUNK_BARS: Final[int] = 4800
# Hyperliquid fundingHistory returns at most 500 hourly rows per page (ascending).
HYPERLIQUID_FUNDING_PAGE_LIMIT: Final[int] = 500
HYPERLIQUID_MAX_FUNDING_PAGES: Final[int] = 200
# Hyperliquid caps hourly perp funding at 4% per hour (0.04).
HYPERLIQUID_FUNDING_RATE_CEILING: Final[float] = 0.04

HYPERLIQUID_INTERVALS: Final[dict[str, str]] = {
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}
HYPERLIQUID_INTERVAL_DELTAS: Final[dict[str, timedelta]] = {
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}

HYPERLIQUID_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=5,
    rate_limit_backoff_seconds=(2.0, 5.0, 15.0, 30.0),
    transient_backoff_seconds=(0.5, 1.0, 2.0, 4.0),
    retry_after_cap_seconds=120.0,
)

CLIENT_HYPERLIQUID_BARS: Final[str] = "hyperliquid_bars"
CLIENT_HYPERLIQUID_FUNDING: Final[str] = "hyperliquid_funding"
HYPERLIQUID_FUNDING_FETCH_FIELD_ID: Final[str] = "info.fundingHistory.fundingRate"
HYPERLIQUID_INGEST_FREQUENCIES: Final[tuple[str, ...]] = ("1h", "15m")
HYPERLIQUID_CRYPTO_PERP_INGEST_FREQUENCIES: Final[tuple[str, ...]] = ("1d", "4h", "1h")
HYPERLIQUID_BARS_TAIL_LOOKBACK_DAYS: Final[int] = 30
