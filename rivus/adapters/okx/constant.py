"""Shared OKX JSON-body error codes, defined once so the market-data client and the live exchange
adapter classify identically. OKX signals throttling with code ``"50011"`` inside an HTTP 200 body.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from rivus.core.market_data.catalog.canonical import DataClient
from rivus.core.market_data.fetch.retry import VenueRetryPolicy
from rivus.core.trading.brokers.types import BrokerAccountRegion

# Read lane of ``OKXExchangeAdapter`` (the bounded-call rule, applied to OKX): every call
# except place-order runs in a ``BoundedCaller`` worker. Connect and per-receive timeouts
# are applied by the transport; the whole call (DNS and the retry loop included) is cut off
# at the total. Not measured against the live venue. Workers alive at once per adapter
# (in flight, or abandoned and still blocked); past it a call is refused.
OKX_READ_LANE_CONNECT_TIMEOUT_SECONDS: Final[float] = 5.0
OKX_READ_LANE_READ_TIMEOUT_SECONDS: Final[float] = 5.0
OKX_READ_LANE_TOTAL_SECONDS: Final[float] = 20.0
OKX_READ_LANE_MAX_LIVE_CALLS: Final[int] = 8

# OKX error codes (top-level JSON ``code`` / per-item ``sCode``).
OKX_CODE_SUCCESS: Final[str] = "0"
OKX_CODE_INSUFFICIENT_BALANCE: Final[str] = "51008"
OKX_CODE_INVALID_INSTRUMENT: Final[str] = "51001"
OKX_CODE_INDEX_NOT_FOUND: Final[str] = "51014"
OKX_INSTRUMENT_UNAVAILABLE_CODES: Final[frozenset[str]] = frozenset(
    {OKX_CODE_INVALID_INSTRUMENT, OKX_CODE_INDEX_NOT_FOUND}
)
# "Too Many Requests" — OKX returns this in an HTTP 200 body when throttling, so
# it must be treated as a transient/retryable fault, not a permanent error.
OKX_CODE_RATE_LIMIT: Final[str] = "50011"
# Transient OKX v5 server/timeout body error codes on public read endpoints:
# 50001 service unavailable, 50004 endpoint request timeout, 50013 systems busy,
# 50026 system error, 51054 request timed out.
OKX_TRANSIENT_BODY_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {"50001", "50004", "50013", "50026", "51054"}
)
# Single-order query: "Order does not exist" — the venue definitively holds no
# order under the queried ordId/clOrdId.
OKX_CODE_ORDER_NOT_FOUND: Final[str] = "51603"
# Place order: "Duplicated clOrdId" — the venue already holds an order under it.
OKX_CODE_DUPLICATE_CLIENT_ORDER_ID: Final[str] = "51016"
# Generic failure: with a per-order sCode it is that order's verdict, without one it is none.
OKX_CODE_OPERATION_FAILED: Final[str] = "1"
# Place order: codes that do not say whether the order was placed, per the OKX v5 error table:
# 50001 service unavailable, 50004 and 51149 ("does not mean that the request was successful or
# failed"), 50013 systems busy, 50026 system error, 51054 request timed out; and the rate limits
# 50011 and 50061, which the owner rules unclear. Looked up by clOrdId, never a refusal.
OKX_PLACE_OUTCOME_UNKNOWN_CODES: Final[frozenset[str]] = OKX_TRANSIENT_BODY_ERROR_CODES | {
    "51149",
    OKX_CODE_RATE_LIMIT,
    "50061",
}
# Authentication error codes (50110, 50111, 50112, 50113, 50114, 50119).
# 50110 is "Your IP ... is not included in your API key's IP whitelist" and 50119 is
# "API key doesn't exist": both are verdicts on the credential, not outages.
OKX_CODE_IP_NOT_IN_WHITELIST: Final[str] = "50110"
OKX_AUTH_ERROR_CODES: Final[set[str]] = {
    OKX_CODE_IP_NOT_IN_WHITELIST,
    "50111",
    "50112",
    "50113",
    "50114",
    "50119",
}


def is_okx_ip_whitelist_error(detail: str) -> bool:
    """Whether an OKX rejection text indicates an IP-whitelist rejection (code 50110)."""
    lowered = detail.lower()
    return (
        OKX_CODE_IP_NOT_IN_WHITELIST in lowered
        or "ip whitelist" in lowered
        or "ip not in whitelist" in lowered
    )


# Most ``args`` entries of one WebSocket subscribe frame (a 64 KB frame limit at ~60 bytes per entry
# leaves wide headroom). Not measured against the venue; OKX's per-connection subscription count
# limit is unverified (see the bar producer host's declared-instrument cap).
OKX_SUBSCRIBE_ARGS_PER_MESSAGE: Final[int] = 100

# The catalog data client that serves OKX instruments (a stored client id).
OKX_DATA_CLIENT: Final[DataClient] = DataClient("okx")

# OKX 429 / body code 50011: persistent penalty windows have exhausted the default short
# budget (ETH OOS batch children on okx_perp:ETH-USDT-SWAP). Escalate to a 4h final delay and
# honor Retry-After up to the same 4h cap. Worst-case wait sum for rate-limit retries is
# ~7.7h, inside the backtest in-child wall (~104400s).
OKX_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=8,
    rate_limit_backoff_seconds=(60.0, 300.0, 900.0, 1800.0, 3600.0, 7200.0, 14400.0),
    transient_backoff_seconds=(0.5, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0),
    retry_after_cap_seconds=14400.0,
)

# Retries one history-candles page in place, so a throttle on the shared egress IP does not
# discard the pages already fetched. OKX_RETRY_POLICY still applies once these run out.
OKX_HISTORY_PAGE_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=6,
    rate_limit_backoff_seconds=(1.0, 2.0, 4.0, 8.0, 16.0),
    transient_backoff_seconds=(1.0, 2.0, 4.0, 8.0, 16.0),
    retry_after_cap_seconds=60.0,
)

# Public market-data endpoints; the engine egress allowlist reads them too.
OKX_WEBSOCKET_URL: Final[str] = "wss://ws.okx.com/ws/v5/public"
OKX_DEMO_WEBSOCKET_URL: Final[str] = "wss://wspap.okx.com/ws/v5/public"
OKX_SIMULATED_TRADING_HEADER: Final[str] = "x-simulated-trading"
OKX_REST_BASE_URL: Final[str] = "https://www.okx.com"
OKX_PUBLIC_INSTRUMENTS_URL: Final[str] = f"{OKX_REST_BASE_URL}/api/v5/public/instruments"
OKX_INDEX_CANDLES_URL: Final[str] = f"{OKX_REST_BASE_URL}/api/v5/market/index-candles"
OKX_HISTORY_INDEX_CANDLES_URL: Final[str] = (
    f"{OKX_REST_BASE_URL}/api/v5/market/history-index-candles"
)


@dataclass(frozen=True)
class OkxRegionEndpoints:
    """REST, public WebSocket (port 443), and OAuth web base URLs for one OKX region."""

    rest_base_url: str
    websocket_url: str
    oauth_web_base_url: str


OKX_REGION_ENDPOINTS: Final[Mapping[BrokerAccountRegion, OkxRegionEndpoints]] = MappingProxyType(
    {
        BrokerAccountRegion.GLOBAL: OkxRegionEndpoints(
            rest_base_url=OKX_REST_BASE_URL,
            websocket_url=OKX_WEBSOCKET_URL,
            oauth_web_base_url="https://www.okx.com",
        ),
        BrokerAccountRegion.EEA: OkxRegionEndpoints(
            rest_base_url="https://eea.okx.com",
            websocket_url="wss://wseea.okx.com/ws/v5/public",
            oauth_web_base_url="https://my.okx.com",
        ),
        BrokerAccountRegion.US: OkxRegionEndpoints(
            rest_base_url="https://us.okx.com",
            websocket_url="wss://wsus.okx.com/ws/v5/public",
            oauth_web_base_url="https://app.okx.com",
        ),
    }
)


def okx_endpoints_for_region(region: BrokerAccountRegion) -> OkxRegionEndpoints:
    """Return the verified REST, WebSocket, and OAuth web URLs for ``region``."""
    return OKX_REGION_ENDPOINTS[region]


# OKX public/instruments ``instCategory`` values: "1" = crypto, "3" = equity, "4" = commodity.
OKX_INST_CATEGORY_CRYPTO: Final[str] = "1"
OKX_INST_CATEGORY_EQUITY: Final[str] = "3"
OKX_INST_CATEGORY_COMMODITY: Final[str] = "4"
