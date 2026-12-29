"""Constants of ``rivus.adapters.alpaca``."""

from datetime import timedelta
from decimal import Decimal
from typing import Final

VENUE_STOCK_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
"""Alpaca US equity bar fetch source."""

# Trading API hosts. Each is chosen only by its own ``AlpacaEnv``; neither is read from a record
# or from config, so a paper token can never be sent to the live host.
ALPACA_PAPER_TRADING_URL: Final[str] = "https://paper-api.alpaca.markets"
ALPACA_LIVE_TRADING_URL: Final[str] = "https://api.alpaca.markets"

ALPACA_PROVIDER: Final[str] = "alpaca"

ALPACA_ORDERS_PATH: Final[str] = "/v2/orders"
ALPACA_ORDER_BY_CLIENT_ID_PATH: Final[str] = "/v2/orders:by_client_order_id"
ALPACA_POSITIONS_PATH: Final[str] = "/v2/positions"
ALPACA_ACCOUNT_PATH: Final[str] = "/v2/account"
ALPACA_ACTIVITIES_FILL_PATH: Final[str] = "/v2/account/activities/FILL"
ALPACA_DATA_BASE_URL: Final[str] = "https://data.alpaca.markets"
ALPACA_QUOTE_TIMEOUT_SECONDS: Final[float] = 0.5

# Alpaca refuses a longer client_order_id.
ALPACA_CLIENT_ORDER_ID_MAX_LENGTH: Final[int] = 128

# The open-order list is read in pages: a full page is not proof that nothing else rests.
ALPACA_OPEN_ORDERS_PAGE_LIMIT: Final[int] = 500
ALPACA_OPEN_ORDERS_MAX_PAGES: Final[int] = 10
# ``until`` is exclusive, orders can share one submission time, and Alpaca may sort by a time a few
# milliseconds off it, so the next page starts a second after the last row's time and repeats rows.
ALPACA_OPEN_ORDERS_PAGE_OVERLAP: Final[timedelta] = timedelta(seconds=1)

# Sub-penny rule: limit prices step 0.01 at or above $1 and 0.0001 below.
ALPACA_PENNY_TICK: Final[Decimal] = Decimal("0.01")
ALPACA_SUB_DOLLAR_TICK: Final[Decimal] = Decimal("0.0001")
ALPACA_PENNY_TICK_FROM_PRICE: Final[Decimal] = Decimal("1")

# Whole shares only (owner decision): orders are floored to this lot.
ALPACA_SHARE_LOT: Final[Decimal] = Decimal("1")

# Reads (never the place POST) retry a 429, a 5xx or a timeout this many times in all.
ALPACA_READ_ATTEMPTS: Final[int] = 3
ALPACA_READ_BACKOFF_SECONDS: Final[float] = 1.0
ALPACA_CONNECT_TIMEOUT_SECONDS: Final[float] = 5.0
# Between two fill reads of a sent order. An account may ask 200 times a minute, for all its bots.
ALPACA_FILL_READ_SECONDS: Final[float] = 1.0
ALPACA_READ_TIMEOUT_SECONDS: Final[float] = 10.0
# An exit's one position read before its send, per wait (connect, then answer).
ALPACA_EXIT_READ_SECONDS: Final[float] = 0.25
# The furthest an exit's limit goes below the market when it must stay above a customer's buy. It
# fills at once in a falling market, and a thin book cannot fill it at any price. Five seconds
# later the next try follows the market.
ALPACA_EXIT_BELOW_MARKET: Final[Decimal] = Decimal("0.02")
# How far Alpaca's clock may be behind ours when an order is matched by its creation time.
ALPACA_CLOCK_SKEW: Final[timedelta] = timedelta(seconds=5)
# The place POST waits longer for its answer: an unanswered POST is held, never re-sent.
ALPACA_PLACE_TIMEOUT_SECONDS: Final[float] = 30.0
# How long after its send a close call can have made its order.
ALPACA_CLOSE_LANDS_WITHIN: Final[timedelta] = ALPACA_CLOCK_SKEW + timedelta(
    seconds=ALPACA_CONNECT_TIMEOUT_SECONDS + ALPACA_PLACE_TIMEOUT_SECONDS
)
