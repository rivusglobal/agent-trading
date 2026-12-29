"""Constants for the Gate.io USDT perpetual-swap adapter."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.market_data.catalog.canonical import DataClient
from rivus.core.market_data.fetch.retry import VenueRetryPolicy

GATE_VENUE_ID: Final[VenueId] = VenueId("gate")
GATE_DATA_CLIENT: Final[DataClient] = DataClient("gate")
GATE_PERP_PREFIX: Final[str] = "gate_perp"
GATE_EXCHANGE: Final[str] = "GATE"
GATE_SYMBOL_SUFFIX: Final[str] = "-GATE"

GATE_FUTURES_USDT_BASE_URL: Final[str] = "https://api.gateio.ws/api/v4/futures/usdt"
GATE_PROVIDER_NAME: Final[str] = "gate"
GATE_USER_AGENT: Final[str] = "rivus-gate"

GATE_HTTP_TIMEOUT_SECONDS: Final[float] = 20.0
# Gate candlesticks caps each call at 2,000 points and total recency at 10,000 points.
GATE_CANDLE_PAGE_LIMIT: Final[int] = 1900
GATE_CANDLE_MAX_POINTS: Final[int] = 10000
GATE_CANDLE_RECENCY_MARGIN_POINTS: Final[int] = 10
# Gate funding_rate enforces a 180-day lookback limit on `from` and returns up to 1,000 rows/page.
GATE_FUNDING_PAGE_LIMIT: Final[int] = 1000
GATE_FUNDING_MAX_LOOKBACK_DAYS: Final[int] = 179
GATE_MAX_FUNDING_PAGES: Final[int] = 50
GATE_FUNDING_RATE_CEILING: Final[float] = 0.05

GATE_INTERVALS: Final[dict[str, str]] = {
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}
GATE_INTERVAL_DELTAS: Final[dict[str, timedelta]] = {
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}

GATE_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=5,
    rate_limit_backoff_seconds=(2.0, 5.0, 15.0, 30.0),
    transient_backoff_seconds=(0.5, 1.0, 2.0, 4.0),
    retry_after_cap_seconds=120.0,
)

CLIENT_GATE_BARS: Final[str] = "gate_bars"
CLIENT_GATE_FUNDING: Final[str] = "gate_funding"
GATE_FUNDING_FETCH_FIELD_ID: Final[str] = "futures.usdt.funding_rate.r"
GATE_INGEST_FREQUENCIES: Final[tuple[str, ...]] = ("1h", "15m")
GATE_BARS_TAIL_LOOKBACK_DAYS: Final[int] = 30
