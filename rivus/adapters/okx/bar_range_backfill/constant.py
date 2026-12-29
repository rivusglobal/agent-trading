"""Constants for the ``bar_range_backfill`` job."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Final

from rivus.core.market_data.constant import (
    BASE_UNIT_CUTOVER_BY_SYMBOL as BASE_UNIT_CUTOVER_BY_SYMBOL,
)

JOB_NAME: Final[str] = "bar_range_backfill"
VENUE_OKX: Final[str] = "okx"
OKX_SPOT_PREFIX: Final[str] = "okx_spot:"
OKX_PERP_PREFIX: Final[str] = "okx_perp:"
INSTRUMENT_PATTERN: Final[str] = r"^(?:okx_perp:[A-Z0-9]+-USDT-SWAP|okx_spot:[A-Z0-9]+-USDT)$"
# OKX spot candles are always denominated in base units (no historical contract-unit cutover).
SPOT_BASE_UNIT_CUTOVER: Final[datetime] = datetime(1970, 1, 1, tzinfo=timezone.utc)
# Stored frequency -> OKX ``bar``. ``1Dutc``: OKX's plain ``1D`` opens at UTC+8.
OKX_BARS: Final[dict[str, str]] = {"1h": "1H", "1d": "1Dutc", "15m": "15m", "1m": "1m"}
# The only frequency of the daily tail, ``join_columns`` and the gap check.
SUPPORTED_FREQUENCY: Final[str] = "1h"
BAR_DELTA: Final[timedelta] = timedelta(hours=1)

OKX_BASE_URL: Final[str] = "https://www.okx.com"
OKX_HISTORY_CANDLES_PATH: Final[str] = "/api/v5/market/history-candles"
# history-candles caps a page at 100 rows (verified by the quote-volume dry run).
PAGE_LIMIT: Final[int] = 100
# ~8 req/s, under the documented 20 req / 2 s ceiling.
MIN_REQUEST_INTERVAL_SECONDS: Final[float] = 0.125
HTTP_TIMEOUT_SECONDS: Final[float] = 30.0
MAX_RETRIES: Final[int] = 5
BACKOFF_BASE_SECONDS: Final[float] = 1.0
BACKOFF_MAX_SECONDS: Final[float] = 60.0
HTTP_TOO_MANY_REQUESTS: Final[int] = 429

# OKX candle row: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
IDX_TS: Final[int] = 0
IDX_OPEN: Final[int] = 1
IDX_HIGH: Final[int] = 2
IDX_LOW: Final[int] = 3
IDX_CLOSE: Final[int] = 4
IDX_VOL_CONTRACTS: Final[int] = 5
IDX_VOL_BASE: Final[int] = 6
IDX_VOL_QUOTE: Final[int] = 7
IDX_CONFIRM: Final[int] = 8
CANDLE_MIN_LEN: Final[int] = 9
CONFIRMED: Final[str] = "1"

# Same immutability lag the cold-store write-back applies (BAR_COMPLETENESS_LAG).
IMMUTABILITY_LAG: Final[timedelta] = timedelta(hours=24)
# Start hour (UTC) of the daily field-ingestion cron that runs the okx_bars tail
# (rivus.entry.jobs.market_data.field_ingestion.ingestion_schedule.DEFAULT_FIELD_INGESTION_CRON,
# pinned by a test).
TAIL_CRON_HOUR_UTC: Final[int] = 6

COL_TIMESTAMP: Final[str] = "timestamp"
COL_VOLUME: Final[str] = "volume"
COL_QUOTE_VOLUME: Final[str] = "quote_volume"
COL_BASE_VOLUME: Final[str] = "base_volume"
PRICE_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
# Columns whose existing values a run must leave byte-for-byte unchanged.
UNTOUCHED_COLUMNS: Final[tuple[str, ...]] = (
    *PRICE_COLUMNS,
    COL_VOLUME,
    COL_QUOTE_VOLUME,
    COL_BASE_VOLUME,
)
VOLUME_REL_TOL: Final[float] = 1e-12

MANIFEST_PREFIX: Final[str] = "bar_range_backfill/manifests/"
RESULT_MARKER: Final[str] = "BAR_RANGE_BACKFILL_RESULT"
MAX_MISMATCH_EXAMPLES: Final[int] = 5

# BASE_UNIT_CUTOVER_BY_SYMBOL (first BASE-unit bar per coin, measurements and rationale) is defined
# once in rivus.core.market_data.constant and re-exported here for this package.

# Typed ShardAbortError reasons that also get their own log event (an operator alert keys on them).
UNIT_MISMATCH_REASON: Final[str] = "unit_mismatch"
UNIT_UNVERIFIABLE_REASON: Final[str] = "unit_unverifiable"
