"""Constants for generic Polymarket trade-derived historical bars."""

from __future__ import annotations

from decimal import Decimal
from types import MappingProxyType
from typing import Final, Mapping

from rivus.core.market_data.bars.bar_builder import Frequency

# Data API v2 base (v1 answers HTTP 410).
POLYMARKET_DATA_API_URL: Final = "https://data-api.polymarket.com/v2"

# Max ``condition_ids`` per Gamma ``/markets`` batch request. Gamma answers HTTP 414
# at 101 repeated ids (URL length), and its default page is 20 rows, so a batch
# also always sends ``limit=len(batch)``.
POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE: Final = 50

# Data API v2 ``/prices-history`` refuses a longer ``start``..``end`` span.
POLYMARKET_PRICES_MAX_SPAN_SECONDS: Final = 15 * 24 * 60 * 60

# Generic-Polymarket frequency -> price sample spacing in MINUTES for the baseline producer, one
# per minute-and-above frequency the trade-aggregated default supports. Sub-minute frequencies
# (``1s``/``5s``/``15s``) are intentionally ABSENT: ``/prices-history`` serves 60s at finest, so the
# baseline source fails loud on them rather than silently up-sampling.
POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES: Final[Mapping[str, int]] = MappingProxyType(
    {
        "60s": 1,
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "2h": 120,
        "6h": 360,
        "1d": 1440,
    }
)

# Data API v2 paging: every list endpoint (``/trades``,
# ``/activity``, ``/positions``) is keyset-paged: ``limit`` (max 1000, first page
# only) + an opaque signed ``cursor`` from ``pagination.next_cursor``; ``offset``
# answers HTTP 400. There is no reachable-row ceiling, so completeness is proven
# by ``has_more == false``. ``/trades?condition=`` ignores ``start``/``end`` (a
# fixed three-year window, newest-first), so a time window is bounded client-side.
POLYMARKET_DATA_API_PAGE_LIMIT: Final = 1_000
# ``condition`` on /positions and /activity accepts at most 20 distinct ids (25
# answers HTTP 400 "accepts at most 20 distinct values", 150 ids a 414), so a
# market-filtered read goes out in chunks of at most this many.
POLYMARKET_DATA_API_MAX_CONDITIONS: Final = 20
# A /positions row whose ``last_event_at`` is later than the client clock by more than this is
# invalid (clock skew between the venue and this host is seconds, not minutes).
POLYMARKET_HOLDING_MAX_FUTURE_SKEW_SECONDS: Final = 120
# The condition/event trade feed serves a fixed three-year window (v2 OpenAPI); a
# ``start_ts`` older than this would silently return a short history, so it raises.
POLYMARKET_TRADES_FEED_HORIZON_SECONDS: Final = 3 * 365 * 24 * 60 * 60
# Hard cap on pages per paged read. The largest legitimate window seen is ~5,300 trades
# (a BTC 15m market, ~6 pages at 1000/page); 1,000 pages is ~1M rows, far beyond any
# real read yet finite, so a server that keeps minting fresh cursors cannot loop forever.
POLYMARKET_DATA_API_MAX_PAGES: Final = 1_000
# Trade-page transport-retry budget. A live paper engine crash-looped when a
# transient Polymarket Data API blip exhausted the old 4-attempt / 8s-cap
# schedule (total backoff of only 0.5 + 1 + 2 = 3.5s before giving up). These
# values widen the exponential-backoff window to ~150s of cumulative sleep so a
# normal few-second-to-two-minute outage is ridden out, matching the ballpark of
# the CLOB price-history path's shared ``HTTP_RETRY_BUDGET_SECONDS = 150.0``
# (rivus.adapters.local.http_retry). The 11-attempt cap still fails loud with the same
# transport-exhausted RuntimeError once the budget is spent — a genuinely-down
# endpoint is not retried forever. Backoff sequence (base 0.5, cap 30) across the
# 10 pre-final sleeps: 0.5, 1, 2, 4, 8, 16, 30, 30, 30, 30 = 151.5s.
#
# TRADEOFF (worst-case latency, sustained-outage case): the caller chain
# ``PolymarketBarSource.fetch_window`` -> ``get_trades`` runs synchronously
# (``asyncio.run``), and paper-engine warmup (``paper_runner.py``) fetches
# instruments x frequencies x sides SEQUENTIALLY with no parallelism. This widens
# the worst-case blocking time for a single page from ~10.5s (old 4-attempt/8s-cap)
# to ~151.5s per instrument/side during a *sustained* (not transient) outage —
# ~14x. For the transient blip this fix targets, warmup completes fast on the
# recovering attempt; the long block only occurs if the API is genuinely down for
# minutes, in which case a slow warmup is preferable to the fast crash-loop this
# replaces. Parallelizing warmup fetches is a deliberate fast-follow, out of scope
# here. This is safe for the trading-worker lease supervisor
# (``rivus/application/compute/workers/supervisor.py`` / ``watchdog.py``): lease renewal runs on
# a SEPARATE daemon thread at a 25s cadence (a Postgres write, independent of
# Polymarket reachability), so a healthy engine blocked in a longer warmup keeps
# its lease fresh inside the 90s TTL and the takeover watchdog — which only acts on
# EXPIRED leases, with no progress/bar-based liveness kill — will not restart it.
POLYMARKET_TRADES_MAX_ATTEMPTS: Final = 11
POLYMARKET_TRADES_REQUEST_TIMEOUT_SECONDS: Final = 30
POLYMARKET_TRADES_RETRY_BASE_SECONDS: Final = 0.5
POLYMARKET_TRADES_RETRY_MAX_SECONDS: Final = 30.0

POLYMARKET_ACTIVITY_TYPE_TRADE: Final = "TRADE"
# A CONVERSION activity row names no legs: the legs are the wallet's ERC-1155 balance changes in
# the row's transaction, read from the Polygon receipt (conditional-tokens contract logs).
#
# The ordered, keyless public Polygon JSON-RPC endpoints a receipt is requested from: the first one
# that answers wins, and when every one fails the read raises naming each endpoint's status.
# publicnode (only) answers 403 from the Azure Batch egress; it serves callers elsewhere.
# polygon-rpc.com is not listed: it answers 401 "API key disabled".
POLYGON_RPC_URLS: Final[tuple[str, ...]] = (
    "https://gateway.tenderly.co/public/polygon",
    "https://1rpc.io/matic",
    "https://polygon.drpc.org",
    "https://polygon-bor-rpc.publicnode.com",
    "https://rpc-mainnet.matic.quiknode.pro",
)
POLYGON_RPC_TIMEOUT_SECONDS: Final = 30
# Attempts per endpoint on a transient failure (HTTP 429/5xx, timeout, connection error); the wait
# before attempt n+1 is base * 2**(n-1). Any other failure (403, 401, a JSON-RPC error, no receipt)
# moves to the next endpoint without a retry.
POLYGON_RPC_ATTEMPTS_PER_ENDPOINT: Final = 3
POLYGON_RPC_RETRY_BASE_SECONDS: Final = 1.0
# Hex digits without the 0x prefix: the receipt reader compares prefix-stripped values, and a
# 0x-prefixed 40-digit literal would read as a hardcoded wallet address to the identity guard.
POLYGON_CTF_CONTRACT: Final = "4d97dcd97ec945f40cf65f87097ace5ea0476045"
ERC1155_TRANSFER_SINGLE_TOPIC: Final = (
    "c3d58168c5ae7397731d063d5bbf3d657854427343f4c083240f7aacaa2d0f62"
)
ERC1155_TRANSFER_BATCH_TOPIC: Final = (
    "4a39dc06d4c0dbc64b70af90fd698a233a518aa5d07e595d983b8c0526c8f7fb"
)
CTF_SHARE_UNITS_PER_SHARE: Final = 1_000_000
POLYMARKET_ACTIVITY_TYPE_REDEEM: Final = "REDEEM"
# A 4xx on a filtered read is the request itself (deterministic: raised at once, typed)
# EXCEPT these: a geo / WAF layer in front of the Data API can answer 401/403
# intermittently, so they stay on the counted-failure path (retried, five in a row stop
# the engine) instead of stopping a trading engine on one flap of a safety-only read.
POLYMARKET_FILTERED_READ_TRANSIENT_4XX: Final = frozenset({401, 403})

POLYMARKET_FREQUENCY_TO_STAGE_A: Final[Mapping[str, Frequency]] = MappingProxyType(
    {
        "1s": Frequency.S_1,
        "5s": Frequency.S_5,
        "15s": Frequency.S_15,
        "60s": Frequency.M_1,
        "1m": Frequency.M_1,
        "5m": Frequency.M_5,
        "15m": Frequency.M_15,
        "30m": Frequency.M_30,
        "1h": Frequency.H_1,
        "2h": Frequency.H_2,
        "6h": Frequency.H_6,
        "1d": Frequency.D_1,
    }
)


# Input bounds on one wallet-holdings read: a wallet reporting more rows than this
# fails the read loudly; a size or price above the value bound is an invalid row (dropped and
# counted); one within it is rounded to the place bound. Together they keep every sum and
# complement over a snapshot exact under the default Decimal precision.
POLYMARKET_WALLET_HOLDINGS_MAX_ROWS: Final = 50_000
# A holding row whose condition id is not this is an invalid row (dropped and counted).
POLYMARKET_CONDITION_ID_PATTERN: Final = r"0x[0-9a-f]{64}"
POLYMARKET_HOLDING_MAX_SHARES: Final = Decimal("1000000000000")
POLYMARKET_HOLDING_MAX_DECIMAL_PLACES: Final = 8

POLYMARKET_MARKET_WS_URL: Final[str] = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
