"""Polymarket CLOB live-adapter constants: call budgets, holdings retry, drift, position quantum."""

from __future__ import annotations

from decimal import Decimal

# CLOB trade-record ``status`` values that are real executions (Polymarket
# trade lifecycle). RETRYING is not yet final (may become MATCHED or FAILED)
# and FAILED never settled, so neither may be priced as a fill.
VENUE_TRADE_STATUSES_EXECUTED = frozenset({"MATCHED", "MINED", "CONFIRMED"})
# The OpenAPI example spells the status with this prefix (``TRADE_STATUS_CONFIRMED``);
# the lifecycle tokens above are the same values without it.
POLYMARKET_TRADE_STATUS_PREFIX = "TRADE_STATUS_"
# ``GET /data/trades`` is scoped to the order's market, token and a start time this
# far before submission (venue/host clock skew); each page is one bounded read.
POLYMARKET_TRADES_LOOKBACK_SECONDS = 300
POLYMARKET_TRADES_MAX_PAGES = 10
# The SDK's ``END_CURSOR``: the ``next_cursor`` of a last page.
POLYMARKET_TRADES_END_CURSOR = "LTE="
POLYMARKET_COLLATERAL_ASSET = "COLLATERAL"


# An instrument registered mid-run whose venue holding cannot be read
# stays unreconciled and is re-read with exponential backoff from this first
# delay, capped here (bounded: a 5-minute outage is retried ~6 times).
VENUE_HOLDINGS_RETRY_INITIAL_SECONDS = 5.0


VENUE_HOLDINGS_RETRY_MAX_SECONDS = 300.0


# Exponent clamp so a long outage cannot overflow the float (2 ** 6 * 5 > 300).
VENUE_HOLDINGS_RETRY_MAX_EXPONENT = 6


# Detect-only holdings drift re-read (routing state is never written by
# it). The data API lags a fill, so an instrument with a fill, a live order or a
# reconcile inside the quiescence window is not compared; the re-read itself is
# rate-limited to one venue read per interval.
VENUE_DRIFT_QUIESCENCE_SECONDS = 120.0


VENUE_DRIFT_REREAD_INTERVAL_SECONDS = 60.0


# Sanity bound on a venue-reported Polymarket position size (shares). Real
# holdings here are thousands of shares; a size above this is corrupt data
# (e.g. "1e30"), refused as an unreadable record rather than seeded.
VENUE_MAX_POSITION_SHARES = Decimal("100000000")


# The CLOB collateral balance is the raw on-chain integer of a 6-decimal token (pUSD).
VENUE_COLLATERAL_UNITS_PER_PUSD = Decimal("1000000")


# Total budget for the two order-book reads behind the dust exemption's
# venue-minimum check; overrunning it counts as an unknown minimum
# (refuse). Each read is cut off by the CLOB read lane at what remains of this
# budget, and a read returning past it is refused as well.
VENUE_DUST_MINIMUM_READ_BUDGET_SECONDS = 3.0


# Lanes of ``PolymarketClobClient``: connect and per-receive timeouts
# of every CLOB call, read and post alike. A READ's whole exchange, DNS included,
# is cut off at the total; a post never is. Not measured against the live venue.
VENUE_CLOB_CONNECT_TIMEOUT_SECONDS = 5.0


VENUE_CLOB_READ_TIMEOUT_SECONDS = 5.0


VENUE_CLOB_CALL_TOTAL_SECONDS = 10.0


# Read-lane workers alive at once PER ADAPTER (in flight, or abandoned and still
# blocked). An abandoned read's socket is its own and is shut on abandonment, so
# it normally ends within one receive; one still inside ``getaddrinfo`` lives
# until the resolver answers. Per adapter, so one engine's stuck reads cannot
# refuse another engine's protective-exit read.
POLYMARKET_CLOB_MAX_LIVE_CALLS = 8


# ``polymarket_clob_read_failed`` logs ERROR on the first consecutive failure of
# one (method, endpoint, token) read and again every this many, carrying the exact
# count: a connection outage fails every read, and one ERROR per read is costly log spam. A success
# resets the count.
VENUE_CLOB_READ_FAILED_LOG_EVERY = 100


# Distinct (method, endpoint, token) failure counters kept per client; the least
# recently failed is evicted past this, so the counters cannot grow without bound.
VENUE_CLOB_READ_FAILED_MAX_KEYS = 256


# The Polymarket data-API positions read reports ``size`` to 4 decimal places,
# while the fills endpoint (hence the fills-derived expected position) carries
# 6. Observed: fills -212.756667
# against a venue read of -212.7566, consistent with truncation toward zero
# (not documented in the adapter code). Only the Polymarket adapter declares
# this quantum (``position_quantum``); every other venue compares strictly.
# A difference of one quantum or more is still a real position move.
VENUE_POSITION_DECIMAL_PLACES = 4


VENUE_POSITION_QUANTUM = Decimal(1).scaleb(-VENUE_POSITION_DECIMAL_PLACES)


# A venue-supplied Polymarket id (order or trade) outside the closed
# shape is reported as this prefix plus this many hex chars of its sha256, so it
# stays unique (fill ids derive from it) without carrying the venue's text.
VENUE_MALFORMED_VENUE_ID_PREFIX = "malformed-"


VENUE_MALFORMED_VENUE_ID_DIGEST_CHARS = 16


# CLOB routes (https://clob.polymarket.com).
CLOB_API_KEY_PATH = "/auth/api-key"
CLOB_DERIVE_API_KEY_PATH = "/auth/derive-api-key"
CLOB_API_KEYS_PATH = "/auth/api-keys"
CLOB_ORDER_PATH = "/order"
CLOB_ORDER_STATUS_PATH = "/data/order/"
CLOB_OPEN_ORDERS_PATH = "/data/orders"
CLOB_TRADES_PATH = "/data/trades"
CLOB_BALANCE_ALLOWANCE_PATH = "/balance-allowance"
CLOB_BOOK_PATH = "/book"
CLOB_MIDPOINT_PATH = "/midpoint"
CLOB_TICK_SIZE_PATH = "/tick-size"
CLOB_NEG_RISK_PATH = "/neg-risk"
CLOB_MARKET_BY_TOKEN_PATH = "/markets-by-token/"
# The first page of a CLOB list; ``POLYMARKET_TRADES_END_CURSOR`` ends it.
CLOB_INITIAL_CURSOR = "MA=="
CLOB_MAX_LIST_PAGES = 50
