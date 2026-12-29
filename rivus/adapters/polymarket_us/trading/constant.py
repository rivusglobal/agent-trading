"""Polymarket US live-adapter constants: REST and WS endpoints, fees, price bounds, statuses."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Final

POLYMARKET_US_GATEWAY_BASE_URL: Final[str] = "https://gateway.polymarket.us"

POLYMARKET_US_API_BASE_URL: Final[str] = "https://api.polymarket.us"

POLYMARKET_US_WEBSOCKET_URL: Final[str] = "wss://api.polymarket.us/v1/ws"

# Documented two ways: 20/s per API key (orders overview) and 25/s per source IP (rate limits
# page). The lower one binds.
POLYMARKET_US_MAX_REQUESTS_PER_SECOND: Final[int] = 20

# On HTTP 429 wait at least this long, doubling per retry, at most MAX_ATTEMPTS requests.
POLYMARKET_US_RATE_LIMIT_BASE_BACKOFF_SECONDS: Final[float] = 1.0

POLYMARKET_US_MAX_ATTEMPTS: Final[int] = 3

POLYMARKET_US_SLUG_PATTERN: Final[str] = r"[A-Za-z0-9][A-Za-z0-9._-]*"

POLYMARKET_US_REQUEST_TIMEOUT_SECONDS: Final[float] = 10.0


# Fee model: taker fee = market feeCoefficient * contracts * p * (1 - p); maker rebate = this tier
# rate * contracts * p * (1 - p).
VENUE_US_MAKER_REBATE_RATE_BY_TIER = {
    1: Decimal("0"),
    2: Decimal("0.0035"),
    3: Decimal("0.0070"),
    4: Decimal("0.0104"),
}


# The documented limits of POST /v1/orders: outside them the venue still returns an order id, then
# rejects. Public books also quote 0.001 and 0.999; whether such an order is accepted is
# UNVERIFIED, so none is sent.
VENUE_US_MIN_PRICE = Decimal("0.01")


VENUE_US_MAX_PRICE = Decimal("0.99")


VENUE_US_FEE_QUANTUM = Decimal("0.01")


VENUE_US_PATH_CREATE_ORDER = "/v1/orders"


VENUE_US_PATH_OPEN_ORDERS = "/v1/orders/open"


VENUE_US_PATH_POSITIONS = "/v1/portfolio/positions"


VENUE_US_PATH_BALANCES = "/v1/account/balances"


VENUE_US_ORDER_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]*"


VENUE_US_POSITIONS_PAGE_LIMIT = 100


VENUE_US_MAX_POSITION_PAGES = 20


# A POST is never retried; this single-shot timeout stays under the venue's 5 s processing window.
VENUE_US_POST_TIMEOUT_SECONDS = 5.0


VENUE_US_REJECT_MESSAGE_MAX_CHARS = 200


VENUE_US_IDEMPOTENCY_HEADER = "Idempotency-Key"


VENUE_US_IDEMPOTENCY_KEY_MAX_BYTES = 255


VENUE_US_ORDER_INDICATOR_AUTOMATIC = "MANUAL_ORDER_INDICATOR_AUTOMATIC"


VENUE_US_HTTP_TOO_MANY_REQUESTS = 429


VENUE_US_HTTP_REDIRECT = 300


VENUE_US_HTTP_BAD_REQUEST = 400


VENUE_US_HTTP_UNAUTHORIZED = 401


VENUE_US_ORDER_TYPE_LIMIT = "ORDER_TYPE_LIMIT"


VENUE_US_CURRENCY = "USD"


# The documented order total, parsed as a USD amount when present. Whether it is sent as zero and
# how a maker rebate is signed are UNVERIFIED against a real account.
VENUE_US_COMMISSION_KEY = "commissionNotionalTotalCollected"


# Secondary check only: an ambiguous create may be adopted only from an open order whose
# insertTime and createTime are at or after the POST start minus this window. The primary guard
# is the pre-POST open-orders snapshot (an id listed before the POST is never adopted). 30 s
# tolerates modest host/venue clock skew; a larger skew makes a genuine order unadoptable, which
# latches the market (the safe direction), never adopts a wrong one.
VENUE_US_AMBIGUOUS_MATCH_SKEW = timedelta(seconds=30)


# Private WebSocket (corroboration only). The URL in data/constant.py
# (POLYMARKET_US_WEBSOCKET_URL, ".../v1/ws") is the markets stream; the account stream is this one.
VENUE_US_PRIVATE_WS_URL = "wss://api.polymarket.us/v1/ws/private"


VENUE_US_PRIVATE_WS_PATH = "/v1/ws/private"


VENUE_US_WS_MAX_SLUGS_PER_SUBSCRIPTION = 100


# Socket recv timeout and handshake timeout. The docs give no heartbeat, and a quiet account
# legitimately sends nothing, so silence this long is NOT a drop: the client sends a websocket
# ping and keeps waiting (UNVERIFIED that the venue answers pings).
VENUE_US_WS_IDLE_PING_SECONDS = 60.0


VENUE_US_WS_RECONNECT_BASE_SECONDS = 1.0


VENUE_US_WS_RECONNECT_FACTOR = 2


VENUE_US_WS_RECONNECT_MAX_ATTEMPTS = 5


VENUE_US_WS_HTTP_UNAUTHORIZED = 401


VENUE_US_WS_HTTP_FORBIDDEN = 403
