"""Coinbase Exchange Adapter for Live Trading

Reference:
- Coinbase Advanced Trade API: https://docs.cdp.coinbase.com/advanced-trade/docs/rest-api-overview
"""

import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional

from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.account_comparison import (
    InstrumentAccountState,
    split_shared_spot_coin_quantities,
)
from rivus.core.trading.engine.structured_logger import scrub_telemetry_text
from rivus.core.trading.engine.venue.own_orders import is_own_client_order_id
from rivus.core.trading.engine.venue.reconciliation import (
    UnbookedHoldingError,
    cancel_own_resting_orders,
    dust_of_listed,
    instruments_to_reconcile,
    is_first_start_bot,
    reconcile_delisted_coins,
    reconcile_flat_instruments,
    reconcile_perp_positions,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine

import requests

from rivus.adapters.coinbase.constant import (
    COINBASE_ACCOUNTS_MAX_PAGES,
    COINBASE_LIST_ORDERS_MAX_PAGES,
)
from rivus.adapters.coinbase.instrument_id_parsing import parse_coinbase_instrument_id
from rivus.adapters.coinbase.jwt_auth import CoinbaseKeyError, coinbase_rest_jwt
from rivus.adapters.coinbase.types import CoinbaseRequest
from rivus.adapters.local.abandonable_http_adapter import AbandonableHTTPAdapter, never_sent
from rivus.adapters.local.bounded_caller import BoundedCaller
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER, parse_retry_after_seconds
from rivus.core.trading.brokers.errors import BrokerError
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.execution.call_abandonment import CallAbandonment
from rivus.core.trading.execution.types import HttpCallBudget
from rivus.core.trading.live.execution_engine import (
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.place_settlement import ListedPlacement, PlaceAnswer, settle_place

logger = logging.getLogger(__name__)


# Coinbase Advanced Trade API base URL
COINBASE_PRODUCTION_URL = "https://api.coinbase.com"

# Rate limit for Coinbase Advanced Trade API (requests per second)
COINBASE_DEFAULT_RATE_LIMIT = 10

# HTTP request timeout in seconds
COINBASE_REQUEST_TIMEOUT = 30.0

# Read lane (venue read-lane rule, applied to Coinbase): every call except place-order
# runs in a ``BoundedCaller`` worker. Connect and per-receive timeouts are applied by the
# transport; the whole call (DNS and the retry loop included) is cut off at the total.
# Not measured against the live venue. The cap is the workers alive at once per adapter
# (in flight, or abandoned and still blocked); past it a call is refused.
COINBASE_READ_LANE_CONNECT_TIMEOUT_SECONDS = 5.0
COINBASE_READ_LANE_READ_TIMEOUT_SECONDS = 5.0
COINBASE_READ_LANE_TOTAL_SECONDS = 20.0
COINBASE_READ_LANE_MAX_LIVE_CALLS = 8
COINBASE_READ_LANE_BUDGET = HttpCallBudget(
    connect_seconds=COINBASE_READ_LANE_CONNECT_TIMEOUT_SECONDS,
    read_seconds=COINBASE_READ_LANE_READ_TIMEOUT_SECONDS,
    total_seconds=COINBASE_READ_LANE_TOTAL_SECONDS,
)

# Maximum retries for transient HTTP errors
COINBASE_MAX_RETRIES = 3
# One POST per place-order: a lost response is an unknown outcome, never a retry.
COINBASE_PLACE_ORDER_ATTEMPTS = 1

# Backoff used on a 429 when the venue sends no parseable Retry-After hint.
# 1.0 preserves the value the previous inline ``int(..., "1")`` default produced.
COINBASE_RATE_LIMIT_DEFAULT_RETRY_AFTER_SECONDS = 1.0

# Advanced Trade list-orders endpoint, filtered to orders still resting.
COINBASE_PORTFOLIOS_PATH = "/api/v3/brokerage/portfolios"
COINBASE_DEFAULT_PORTFOLIO_TYPE = "DEFAULT"
COINBASE_BEST_BID_ASK_PATH = "/api/v3/brokerage/best_bid_ask"
# Tight fail-open timeout for opt-in BBO lookup: never blocks or declines an order.
COINBASE_BBO_TIMEOUT_SECONDS = 0.5
# Maximum monotonic age for cached send-time BBO entries populated by refresh_best_bid_ask().
COINBASE_BBO_CACHE_MAX_AGE_SECONDS = 30.0
COINBASE_LIST_ORDERS_PATH = "/api/v3/brokerage/orders/historical/batch"
COINBASE_BATCH_CANCEL_PATH = "/api/v3/brokerage/orders/batch_cancel"
COINBASE_OPEN_ORDER_STATUS = "OPEN"
COINBASE_OPEN_ORDERS_PAGE_LIMIT = 100
# List-accounts is paged (default 49 per page, at most 250):
# https://docs.cdp.coinbase.com/advanced-trade/reference/retailbrokerageapi_getaccounts
COINBASE_ACCOUNTS_PATH = "/api/v3/brokerage/accounts"
COINBASE_ACCOUNTS_PAGE_LIMIT = 250
# One order's fills; a listing that does not end within this is a failed read.
COINBASE_FILL_MAX_PAGES = 50


@dataclass(frozen=True)
class CoinbasePendingOrder:
    """An order resting at Coinbase, as the venue reports it.

    ``size`` and ``price`` stay the venue's own strings (``base_size`` /
    ``limit_price`` from ``order_configuration``): this record exists to be
    cancelled and logged, not priced. Either is ``""`` when the order's
    configuration carries none (a market order has no limit price).
    """

    instrument_id: str
    exchange_order_id: str
    client_order_id: str
    side: str
    size: str
    price: str


class CoinbaseApiError(Exception):
    """Base exception for Coinbase API errors."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class CoinbaseRateLimitError(CoinbaseApiError):
    """Raised when Coinbase rate limit is exceeded."""

    def __init__(self, retry_after: float = 1.0):
        super().__init__(
            f"Rate limit exceeded. Retry after {retry_after}s.",
            status_code=429,
        )
        self.retry_after = retry_after


class CoinbaseInsufficientFundsError(CoinbaseApiError):
    """Raised when account has insufficient funds for an order."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message, status_code=status_code)


class CoinbaseInvalidProductError(CoinbaseApiError):
    """Raised when an invalid product ID is used."""

    def __init__(self, product_id: str, status_code: int):
        super().__init__(
            f"Invalid product: {product_id}",
            status_code=status_code,
        )
        self.product_id = product_id


class CoinbaseAuthenticationError(CoinbaseApiError):
    """Raised when API authentication fails."""

    def __init__(self, message: str = "Authentication failed"):
        super().__init__(message, status_code=401)


class CoinbaseSigningError(Exception):
    """The request could not be signed: it never left the process."""


def _place_answer(response: requests.Response) -> PlaceAnswer:
    """What a place-order's 200 body proves: an order the venue named, an explicit refusal (an
    error code and message naming no order), or nothing."""
    status = response.status_code
    cause = f"HTTP {status}: {response.text[:200]}"
    try:
        data = response.json()
    except ValueError:
        return PlaceAnswer(None, status, None, cause)
    if not isinstance(data, Mapping):
        return PlaceAnswer(None, status, None, cause)
    succeeded = data.get("success")
    if succeeded is True:
        success_response = data.get("success_response")
        order_id = (
            success_response.get("order_id") if isinstance(success_response, Mapping) else None
        )
        if isinstance(order_id, str) and order_id.strip() and "error_response" not in data:
            return PlaceAnswer(order_id, status, None, cause)
    elif succeeded is False:
        error_response = data.get("error_response")
        if isinstance(error_response, Mapping):
            code = error_response.get("error")
            message = error_response.get("message")
            if (
                isinstance(code, str)
                and isinstance(message, str)
                and code
                and not _names_an_order(data)
            ):
                return PlaceAnswer(None, status, f"{code}: {message}", cause)
    return PlaceAnswer(None, status, None, cause)


def _base_coin(instrument_id: str) -> str:
    return parse_coinbase_instrument_id(instrument_id)[1].split("-")[0]


def _client_error_fields(body: object) -> tuple[str, str] | None:
    """``(message, code)`` of a 4xx body, nested under ``error_response`` or at the top level."""
    if not isinstance(body, Mapping):
        return None
    nested = body.get("error_response")
    if isinstance(nested, Mapping):
        nested_message = nested.get("message")
        nested_code = nested.get("error")
        if isinstance(nested_message, str) and isinstance(nested_code, str):
            return nested_message, nested_code
    message = body.get("message")
    code = body.get("error")
    if isinstance(message, str):
        return message, code if isinstance(code, str) else ""
    return None


def _names_an_order(data: Mapping[str, Any]) -> bool:
    """A failure body that still carries an order id: the order may exist."""
    if data.get("order_id"):
        return True
    success_response = data.get("success_response")
    return isinstance(success_response, Mapping) and bool(success_response.get("order_id"))


@dataclass(frozen=True)
class CoinbaseIncrements:
    """A product's size and price steps; Coinbase refuses anything finer
    (``INVALID_SIZE_PRECISION`` / ``INVALID_PRICE_PRECISION``)."""

    base: Decimal
    price: Decimal

    def __post_init__(self) -> None:
        if not (self.base > 0 and self.price > 0):
            raise CoinbaseApiError(f"product increments must be positive, got {self}")


def _account_balance(account: Dict[str, Any], field: str) -> Decimal:
    """``account[field]["value"]`` (``available_balance`` or ``hold``, per the pinned SDK's
    ``Account``). A missing field raises ``KeyError``, and an unparseable, non-finite or negative
    one ``CoinbaseApiError``: startup reads a balance it does not see as a flat venue."""
    text = account[field]["value"]
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise CoinbaseApiError(
            f"{field} of {account['currency']!r} has an unparseable amount (value={text!r})"
        ) from exc
    if not (amount.is_finite() and amount >= 0):
        raise CoinbaseApiError(
            f"{field} of {account['currency']!r} is not a finite non-negative amount "
            f"(value={text!r})"
        )
    return amount


class _RateLimiter:
    """Token bucket rate limiter for thread-safe API call throttling."""

    def __init__(self, rate: float, burst: int):
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, deadline: float | None) -> None:
        """Block until a token is available; ``Timeout`` once ``deadline`` (``time.monotonic``)
        passes without one. ``None`` (place-order) never raises."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
                self._last_refill = now

                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return

            if deadline is not None and now >= deadline:
                raise requests.exceptions.Timeout("no rate-limit token before the deadline")
            # Sleep briefly before retrying; avoids busy-waiting
            time.sleep(1.0 / self._rate)


class CoinbaseExchangeAdapter:
    """Exchange adapter for Coinbase Advanced Trade API (``ExchangeAdapter`` protocol).

    All methods are thread-safe.
    """

    execution_venue = EXCHANGE_ADAPTER

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        rate_limit_per_second: int = COINBASE_DEFAULT_RATE_LIMIT,
        http_client: Optional[requests.Session] = None,
        *,
        token_provider: Optional[Callable[[], str]] = None,
    ):
        """Initialize Coinbase exchange adapter.

        Pass either ``(api_key, api_secret)`` for HMAC API-key auth or
        ``token_provider`` for OAuth 2.0 Bearer auth — never both or neither.
        """
        has_key_pair = bool(api_key or api_secret)
        if token_provider is not None and has_key_pair:
            raise ValueError("Provide either (api_key, api_secret) or token_provider, not both")
        if token_provider is None and (not api_key or not api_secret):
            raise ValueError("api_key and api_secret are required")

        self._api_key = api_key
        self._api_secret = api_secret
        self._token_provider = token_provider
        self._base_url = COINBASE_PRODUCTION_URL

        # Place-order lane: one long-lived session, never abandoned.
        self._owns_session = http_client is None
        self._session = http_client or requests.Session()
        # Read lane (every other call): its own bounded worker per call on a fresh
        # abandonable session. ``http_client`` (a test seam) serves this lane too.
        self._read_session_override = http_client
        self._reads = BoundedCaller(
            name="coinbase-read",
            max_live_workers=COINBASE_READ_LANE_MAX_LIVE_CALLS,
            unavailable=requests.exceptions.Timeout,
            saturated=requests.exceptions.ConnectionError,
        )

        # Thread-safe rate limiter
        self._rate_limiter = _RateLimiter(
            rate=float(rate_limit_per_second),
            burst=rate_limit_per_second,
        )

        # Lock for thread safety on shared mutable state
        self._lock = threading.Lock()

        # Map our internal order IDs to Coinbase order IDs for lookups
        self._order_id_map: Dict[str, str] = {}
        self._increments_by_product: Dict[str, CoinbaseIncrements] = {}

        # Every instrument asked for so far: a balance names a coin, not the pair it trades in.
        self._instruments: set[str] = set()

        # Non-blocking live L2 book reader and local cached BBO snapshot for send-time telemetry.
        # Kept off the hot path: submit_order never issues a blocking per-order REST GET.
        self._book_quote_provider: Optional[Callable[[str], BookQuote]] = None
        self._cached_bbo: Dict[
            str, tuple[tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]], float]
        ] = {}

        logger.info(f"CoinbaseExchangeAdapter initialized (rate_limit={rate_limit_per_second}/s)")

    def close(self) -> None:
        """Close the adapter-owned place-order session without closing a caller-supplied one."""
        if self._owns_session:
            self._session.close()

    def set_book_quote_provider(self, provider: Optional[Callable[[str], BookQuote]]) -> None:
        """Bind a non-blocking L2 book-quote reader for send-time BBO telemetry."""
        with self._lock:
            self._book_quote_provider = provider

    @property
    def base_url(self) -> str:
        """The base URL being used for API calls."""
        return self._base_url

    def submit_order(self, order: Order) -> OrderSubmission:
        """Submit an order to Coinbase Advanced Trade, once.

        A failure before the POST could reach Coinbase is a typed decline; ``settle_place``
        decides every answer, listing by client id through ``find_placed``.
        """
        # Building reads the product's increments: nothing is sent yet, so every failure
        # here is a decline.
        try:
            product_id = self._instrument_to_product_id(order.instrument_id)
            payload = self._build_order_payload(order, product_id, order.order_id)
        except CoinbaseSigningError as e:
            return self._unsigned(order, e)
        except (
            CoinbaseApiError,
            requests.exceptions.RequestException,
            KeyError,
            InvalidOperation,
        ) as e:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message=f"product read failed, order not sent ({type(e).__name__})",
                decline_reason=OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
            )
        except ValueError as e:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message=scrub_telemetry_text(str(e)) or "local validation failed",
                decline_reason=OrderDeclineReason.LOCAL_VALIDATION_FAILED,
            )

        best_bid, best_ask, quote_as_of = self._capture_send_bbo(order.instrument_id, product_id)
        sent_at = datetime.now(timezone.utc)
        try:
            response = self._post(
                "/api/v3/brokerage/orders",
                json_body=payload,
                bounded=False,
            )
        except CoinbaseSigningError as e:
            return self._unsigned(order, e)
        except CoinbaseApiError as e:
            answer = PlaceAnswer(None, e.status_code, None, scrub_telemetry_text(str(e)) or "")
        except requests.exceptions.RequestException as e:
            if never_sent(e):
                return OrderSubmission(
                    order_id=order.order_id,
                    success=False,
                    error_message=f"Coinbase unreachable, order not sent ({type(e).__name__})",
                    decline_reason=OrderDeclineReason.VENUE_UNREACHABLE,
                    sent_at=sent_at,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    quote_as_of=quote_as_of,
                )
            answer = PlaceAnswer(None, None, None, type(e).__name__)
        else:
            answer = _place_answer(response)
        submission = settle_place(order, answer, self, sent_at=sent_at, clock=time)
        submission = replace(
            submission,
            error_message=scrub_telemetry_text(submission.error_message),
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        if submission.exchange_order_id is not None:
            with self._lock:
                self._order_id_map[order.order_id] = submission.exchange_order_id
        return submission

    def _capture_send_bbo(
        self, instrument_id: str, product_id: str
    ) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
        """Non-blocking BBO snapshot from ``book_quote_provider`` or local BBO cache."""
        with self._lock:
            provider = self._book_quote_provider
        if provider is not None:
            try:
                quote = provider(instrument_id)
            except Exception as exc:
                logger.exception(
                    "coinbase_send_bbo_provider_failed_open",
                    exc_info=False,
                    extra={
                        "instrument_id": instrument_id,
                        "error_type": type(exc).__name__,
                    },
                )
                quote = BookQuote.no_quote()
            if isinstance(quote, BookQuote) and quote.state is not BookQuoteState.NO_QUOTE:
                normalized = _normalize_bbo(quote.best_bid, quote.best_ask, quote.as_of)
                if normalized[0] is not None or normalized[1] is not None:
                    return normalized
        with self._lock:
            entry = self._cached_bbo.get(product_id)
        if entry is not None:
            cached_bbo, cached_at = entry
            if (time.monotonic() - cached_at) <= COINBASE_BBO_CACHE_MAX_AGE_SECONDS:
                return _normalize_bbo(*cached_bbo)
            with self._lock:
                if self._cached_bbo.get(product_id) is entry:
                    self._cached_bbo.pop(product_id, None)
        return None, None, None

    def refresh_best_bid_ask(
        self, product_id: str
    ) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
        """Opt-in off-hot-path BBO refresh on the bounded read lane; fail-open and secret-free."""
        url = self._base_url + COINBASE_BEST_BID_ASK_PATH
        request = CoinbaseRequest(
            "GET",
            url,
            COINBASE_BEST_BID_ASK_PATH,
            {"product_ids": product_id},
            "",
        )
        deadline = time.monotonic() + COINBASE_BBO_TIMEOUT_SECONDS
        timeout = (COINBASE_BBO_TIMEOUT_SECONDS, COINBASE_BBO_TIMEOUT_SECONDS)
        try:
            self._rate_limiter.acquire(deadline)
            wait_seconds = min(COINBASE_BBO_TIMEOUT_SECONDS, deadline - time.monotonic())
            response = self._reads.call(
                partial(self._read_exchange, request, timeout=timeout, attempts=1),
                wait_seconds,
            )
            payload = response.json()
        except Exception as exc:
            logger.exception(
                "coinbase_bbo_lookup_failed_open",
                exc_info=False,
                extra={
                    "product_id": product_id,
                    "error_type": type(exc).__name__,
                },
            )
            return None, None, None
        parsed = _normalize_bbo(*_parse_coinbase_bbo(payload, product_id))
        if parsed[0] is not None or parsed[1] is not None:
            with self._lock:
                self._cached_bbo[product_id] = (parsed, time.monotonic())
        return parsed

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """``settle_place``'s listing: every order in the product's list, all states, carrying our
        client id. Every page is read, each by ``deadline`` (``time.monotonic``); a failed, partial
        or late read raises, and ``ExecutionEngine.submit_order`` holds the order."""
        product_id = self._instrument_to_product_id(order.instrument_id)
        return [
            ListedPlacement(
                raw["order_id"],
                venue_failed=self._map_coinbase_status(raw["status"]) is OrderStatus.REJECTED,
            )
            for raw in self._listed_orders({"product_ids": [product_id]}, deadline)
            if raw["client_order_id"] == order.order_id and raw["product_id"] == product_id
        ]

    @staticmethod
    def _unsigned(order: Order, error: CoinbaseSigningError) -> OrderSubmission:
        return OrderSubmission(
            order_id=order.order_id,
            success=False,
            error_message=scrub_telemetry_text(f"signing failed: {error}") or "signing failed",
            decline_reason=OrderDeclineReason.ORDER_BUILD_FAILED,
        )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order on Coinbase.

        Args:
            order_id: Internal order ID
        Returns ``True`` only when the cancel succeeded.
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)

        if exchange_order_id is None:
            logger.warning(f"Cannot cancel order {order_id}: no exchange order ID found")
            return False

        return self._cancel_on_venue(exchange_order_id, order_id)

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel an order this adapter instance never submitted, by venue id.

        Used at startup for orders a previous process left resting. Returns
        True only when Coinbase confirms the cancel. ``instrument_id`` is
        unused (Coinbase cancels by order id alone); it keeps the call shape
        shared with ``OKXExchangeAdapter.cancel_venue_order``.
        """
        return self._cancel_on_venue(exchange_order_id, exchange_order_id)

    def get_pending_orders(self, instrument_ids: Iterable[str]) -> List[CoinbasePendingOrder]:
        """List every OPEN Coinbase order for ``instrument_ids``, and this engine's own elsewhere.

        Raises:
            CoinbaseApiError: the venue answered with an error. An unanswered
                listing is not "nothing is resting".
            requests.exceptions.RequestException: the venue was never reached.
        Other orders on other products are dropped: they belong to something else on the account.
        """
        wanted = {self._instrument_to_product_id(i): i for i in instrument_ids}
        orders: List[CoinbasePendingOrder] = []
        for raw in self._listed_orders({"order_status": [COINBASE_OPEN_ORDER_STATUS]}):
            instrument_id = wanted.get(raw["product_id"])
            if instrument_id is None:
                if not is_own_client_order_id(raw["client_order_id"]):
                    continue
                instrument_id = f"coinbase_spot:{raw['product_id']}"
            (order_config,) = raw["order_configuration"].values()
            orders.append(
                CoinbasePendingOrder(
                    instrument_id=instrument_id,
                    exchange_order_id=raw["order_id"],
                    client_order_id=raw["client_order_id"],
                    side=raw["side"],
                    size=order_config.get("base_size", ""),
                    price=order_config.get("limit_price", ""),
                )
            )
        return orders

    def _listed_orders(
        self, filters: Dict[str, Any], deadline: float = math.inf
    ) -> Iterator[Dict[str, Any]]:
        """Every row of every page of the account's order list matching ``filters``.

        Raises:
            CoinbaseApiError: the list does not end within ``COINBASE_LIST_ORDERS_MAX_PAGES`` pages.
        """
        params = {**filters, "limit": str(COINBASE_OPEN_ORDERS_PAGE_LIMIT)}
        for _ in range(COINBASE_LIST_ORDERS_MAX_PAGES):
            data = self._get(COINBASE_LIST_ORDERS_PATH, params=params, deadline=deadline).json()
            yield from data["orders"]
            if not data["has_next"]:
                return
            params = {**params, "cursor": data["cursor"]}
        raise CoinbaseApiError(
            f"the order list does not end within {COINBASE_LIST_ORDERS_MAX_PAGES} pages"
        )

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]:
        """Cold lookup by our client id over the product's order list, all states (Coinbase has no
        by-client-id read). ``None`` means every page of the product's history was read and none
        carries the id; a failed read raises. A found order is tracked, so status, fills and cancel
        work on it.
        """
        product_id = self._instrument_to_product_id(instrument_id)
        matches = [
            raw
            for raw in self._listed_orders({"product_ids": [product_id]})
            if raw["client_order_id"] == client_order_id and raw["product_id"] == product_id
        ]
        if not matches:
            return None
        if len(matches) > 1:
            raise CoinbaseApiError(
                f"{len(matches)} Coinbase orders carry client id {client_order_id}"
            )
        (raw,) = matches
        (order_config,) = raw["order_configuration"].values()
        with self._lock:
            self._order_id_map[client_order_id] = raw["order_id"]
        limit_price = order_config.get("limit_price")
        return RecoveredVenueOrder(
            exchange_order_id=raw["order_id"],
            instrument_id=instrument_id,
            side=raw["side"].lower(),
            quantity=Decimal(order_config["base_size"]),
            limit_price=None if limit_price is None else Decimal(limit_price),
            status=self._recovered_status(raw),
            filled_quantity=Decimal(raw["filled_size"]),
        )

    def _recovered_status(self, raw: Dict[str, Any]) -> OrderStatus:
        """Coinbase keeps a part-filled order OPEN: with fills it is part-filled, not unfilled."""
        status = self._map_coinbase_status(raw["status"])
        if status is OrderStatus.OPEN and Decimal(raw["filled_size"]) > 0:
            return OrderStatus.PARTIALLY_FILLED
        return status

    def _cancel_on_venue(self, exchange_order_id: str, order_id: str) -> bool:
        """POST batch_cancel for one order; True only on a venue-confirmed cancel."""
        try:
            response = self._post(
                COINBASE_BATCH_CANCEL_PATH,
                json_body={"order_ids": [exchange_order_id]},
                bounded=True,
            )

            data = response.json()
            results = data.get("results", [])

            if results and results[0].get("success", False):
                logger.info(f"Order {order_id} cancelled on Coinbase")
                return True

            failure_reason = ""
            if results:
                failure_reason = results[0].get("failure_reason", "unknown")
            logger.warning(f"Failed to cancel order {order_id}: {failure_reason}")
            return False

        except CoinbaseApiError as e:
            logger.exception(f"API error cancelling order {order_id}: {e}", exc_info=None)
            return False

        except requests.exceptions.RequestException as e:
            logger.exception(f"HTTP error cancelling order {order_id}: {e}", exc_info=None)
            return False

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        """Current status of an order by internal order id, or None if not found.

        Raises:
            CoinbaseApiError: the venue answered with an API error other than HTTP 404 or an
                unexpected response shape.
            requests.exceptions.RequestException: the venue could not be reached.
            ValueError: the HTTP 200 response body is not valid JSON.
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)

        if exchange_order_id is None:
            return None

        try:
            response = self._get(f"/api/v3/brokerage/orders/historical/{exchange_order_id}")
        except CoinbaseApiError as exc:
            if exc.status_code == 404:
                return None
            raise

        data = response.json()
        if not isinstance(data, Mapping) or "order" not in data:
            raise CoinbaseApiError(
                f"order status response for {exchange_order_id} is missing 'order'",
                status_code=response.status_code,
            )

        order_data = data["order"]
        if order_data is None:
            return None
        if not isinstance(order_data, Mapping):
            raise CoinbaseApiError(
                f"order status response for {exchange_order_id} has non-object 'order'",
                status_code=response.status_code,
            )
        if not order_data:
            return None

        status = self._map_coinbase_status(order_data.get("status", ""))
        filled_qty = Decimal(order_data["filled_size"])
        avg_price_str = order_data.get("average_filled_price", "")
        avg_price = Decimal(avg_price_str) if avg_price_str else None

        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=exchange_order_id,
            status=status,
            filled_quantity=filled_qty,
            average_fill_price=avg_price,
        )

    def get_positions(self) -> Dict[str, VenuePosition]:
        """Get current positions from Coinbase account balances.

        Raises:
            CoinbaseApiError: the venue answered but did not succeed.
            requests.exceptions.RequestException: the venue was never
                reached (connection refused, timeout, TLS failure, proxy failure). "I could not ask"
                is not "the account is flat": neither failure returns {}.
        Spot ``available_balance`` only (non-zero), so ``entry_price`` / ``mark_price`` are always
        None. Every page is read, and a missing balance field raises rather than reading as zero.
        Each instrument asked for so far shows its coin's whole balance, also when two share the
        coin; a coin none of them trades shows as its USD pair.
        """
        with self._lock:
            instruments = sorted(self._instruments)
        positions: Dict[str, VenuePosition] = {}
        for account in self._listed_accounts():
            currency = account["currency"]
            balance = _account_balance(account, "available_balance")
            if balance <= 0:
                continue
            traded = [i for i in instruments if _base_coin(i) == currency]
            for instrument_id in traded or [f"coinbase_spot:{currency}-USD"]:
                positions[instrument_id] = VenuePosition(
                    instrument_id=instrument_id,
                    quantity=balance,
                    entry_price=None,
                    mark_price=None,
                )

        return positions

    def _held_coins(self) -> dict[str, Decimal]:
        """What the account holds of every coin, available or on hold (an open order or a pending
        transfer): coins on hold are still the account's."""
        held: dict[str, Decimal] = {}
        for account in self._listed_accounts():
            coin = account["currency"]
            quantity = _account_balance(account, "available_balance") + _account_balance(
                account, "hold"
            )
            if quantity > 0:
                held[coin] = held.get(coin, Decimal("0")) + quantity
        return held

    def total_position(self, instrument_id: str) -> Decimal:
        """Units held, ``available_balance`` plus ``hold`` (what open orders lock)."""
        return self._held_coins().get(_base_coin(instrument_id), Decimal("0"))

    def _listed_accounts(self) -> Iterator[Dict[str, Any]]:
        """Every account of every page of the account list.

        Raises:
            CoinbaseApiError: the list does not end within ``COINBASE_ACCOUNTS_MAX_PAGES`` pages.
        """
        params = {"limit": str(COINBASE_ACCOUNTS_PAGE_LIMIT)}
        for _ in range(COINBASE_ACCOUNTS_MAX_PAGES):
            data = self._get(COINBASE_ACCOUNTS_PATH, params=params).json()
            yield from data["accounts"]
            if not data["has_next"]:
                return
            params = {**params, "cursor": data["cursor"]}
        raise CoinbaseApiError(
            f"the account list does not end within {COINBASE_ACCOUNTS_MAX_PAGES} pages"
        )

    def read_account_snapshot(self) -> AccountSnapshot:
        """The default portfolio's own equity and gross exposure in USD, read now: ``total_balance``
        and ``total_crypto_balance`` of its breakdown. Spot only, so gross never exceeds equity; the
        check still runs, so a venue that later gains leverage is covered. Two venue reads
        (portfolio list, breakdown).

        Raises:
            CoinbaseApiError: no single default portfolio.
            InvalidOperation, KeyError: a missing or unparseable field, never read as zero.
        """
        portfolios = self._get(COINBASE_PORTFOLIOS_PATH).json()["portfolios"]
        defaults = [row for row in portfolios if row["type"] == COINBASE_DEFAULT_PORTFOLIO_TYPE]
        if len(defaults) != 1:
            raise CoinbaseApiError(
                f"expected exactly one {COINBASE_DEFAULT_PORTFOLIO_TYPE} portfolio, "
                f"found {len(defaults)}"
            )
        path = f"{COINBASE_PORTFOLIOS_PATH}/{defaults[0]['uuid']}"
        balances = self._get(path).json()["breakdown"]["portfolio_balances"]
        return AccountSnapshot(
            equity=Decimal(balances["total_balance"]["value"]),
            gross_exposure=abs(Decimal(balances["total_crypto_balance"]["value"])),
        )

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """Smallest holding ``get_positions`` can report; this venue reports all of them."""
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        """No evidenced position precision gap for this venue: compare strictly."""
        return Decimal("0")

    def order_step(self, instrument_id: str) -> Decimal:
        """One order step of the pair: ``base_increment``."""
        return self.unplaceable_below(instrument_id)

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """Limit orders go out as ``limit_limit_gtc``."""
        return ProposalTimeInForce.GTC

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """The product's ``base_increment``: ``_build_order_payload`` floors the size to it."""
        return self._increments(self._instrument_to_product_id(instrument_id)).base

    def _increments(self, product_id: str) -> CoinbaseIncrements:
        cached = self._increments_by_product.get(product_id)
        if cached is None:
            product = self._get(f"/api/v3/brokerage/products/{product_id}").json()
            cached = CoinbaseIncrements(
                base=Decimal(product["base_increment"]), price=Decimal(product["price_increment"])
            )
            self._increments_by_product[product_id] = cached
        return cached

    def get_fills(self, order_id: str) -> List[Fill]:
        """Get fills for a specific order from Coinbase.

        A failed read raises: answered as ``[]`` it would read as "nothing filled".

        Args:
            order_id: Internal order ID
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)

        if exchange_order_id is None:
            return []

        fills: List[Fill] = []
        for raw_fill in self._fill_rows(exchange_order_id):
            fill = self._parse_fill(raw_fill, order_id)
            if fill is not None:
                fills.append(fill)

        return fills

    def _fill_rows(self, exchange_order_id: str) -> List[Dict[str, Any]]:
        """Every page of one order's fill rows. A row naming another order is dropped.

        ``order_ids`` and the ``cursor`` paging are the pinned SDK's (coinbase-advanced-py 1.8.2
        ``get_fills`` / ``ListFillsResponse``).
        """
        params = {"order_ids": exchange_order_id}
        rows: List[Dict[str, Any]] = []
        for _ in range(COINBASE_FILL_MAX_PAGES):
            data = self._get("/api/v3/brokerage/orders/historical/fills", params=params).json()
            page = data.get("fills", [])
            rows.extend(
                row for row in page if row.get("order_id", exchange_order_id) == exchange_order_id
            )
            cursor = data.get("cursor", "")
            if not cursor or not page:
                return rows
            params = {**params, "cursor": cursor}
        raise CoinbaseApiError(f"fills of venue order {exchange_order_id} do not end")

    def _sellable(self, order: Order, product_id: str) -> Decimal:
        """The size to send: a reduce-only sell takes at most the coins no other open order holds,
        because Coinbase refuses the whole order over that. An unread balance caps nothing, and
        neither does an empty one: Coinbase then refuses the order and the owner hears of it."""
        step = self._increments(product_id).base
        # Floored, never up, to the product's step.
        quantity = order.quantity // step * step
        if not (order.reduce_only and order.side == "sell"):
            return quantity
        currency = product_id.split("-")[0]
        try:
            accounts = [a for a in self._listed_accounts() if a["currency"] == currency]
            free = sum((_account_balance(a, "available_balance") for a in accounts), Decimal("0"))
        except (
            CoinbaseApiError,
            requests.exceptions.RequestException,
            LookupError,
            TypeError,
        ) as exc:
            logger.warning(
                "coinbase_exit_sent_uncapped_balance_unread",
                extra={"product_id": product_id, "error_type": type(exc).__name__},
            )
        else:
            quantity = min(quantity, free // step * step) or quantity
        return quantity

    def _build_order_payload(
        self,
        order: Order,
        product_id: str,
        client_order_id: str,
    ) -> Dict[str, Any]:
        """Build the Coinbase create-order JSON payload."""
        side = "BUY" if order.side == "buy" else "SELL"
        order_config: dict[str, dict[str, str | bool]]

        increments = self._increments(product_id)
        size = self._sellable(order, product_id)
        if size <= 0:
            raise ValueError(f"size {order.quantity} is below base_increment {increments.base}")
        # ``f`` keeps small sizes out of 1E-8 form.
        base_size = format(size.normalize(), "f")

        if order.order_type == SignalOrderType.MARKET:
            # ``Order.quantity`` is base units on both sides. ``quote_size`` is money to
            # spend: never send the quantity there.
            order_config = {"market_market_ioc": {"base_size": base_size}}
        elif order.order_type == SignalOrderType.LIMIT:
            if order.limit_price is None:
                raise ValueError("Limit order requires limit_price")
            price = limit_price_on_tick(order.limit_price, increments.price, order.side)
            order_config = {
                "limit_limit_gtc": {
                    "base_size": base_size,
                    "limit_price": format(price.normalize(), "f"),
                    "post_only": False,
                }
            }
        else:
            raise ValueError(f"Unsupported order type: {order.order_type}")

        return {
            "client_order_id": client_order_id,
            "product_id": product_id,
            "side": side,
            "order_configuration": order_config,
        }

    def _instrument_to_product_id(self, instrument_id: str) -> str:
        """The Coinbase product id. Remembers the instrument for ``get_positions``."""
        if not instrument_id.startswith("coinbase_spot:"):
            raise ValueError(
                f"Invalid instrument format: {instrument_id}. Must be 'coinbase_spot:PRODUCT-ID'"
            )
        with self._lock:
            self._instruments.add(instrument_id)
        return instrument_id.split(":", 1)[1]

    def _map_coinbase_status(self, coinbase_status: str) -> OrderStatus:
        """Map Coinbase order status string to our internal OrderStatus."""
        status_map = {
            "PENDING": OrderStatus.PENDING,
            "OPEN": OrderStatus.OPEN,
            "FILLED": OrderStatus.FILLED,
            "CANCELLED": OrderStatus.CANCELLED,
            "EXPIRED": OrderStatus.EXPIRED,
            "FAILED": OrderStatus.REJECTED,
        }
        return status_map.get(coinbase_status.upper(), OrderStatus.PENDING)

    def _parse_fill(self, raw_fill: Dict[str, Any], order_id: str) -> Optional[Fill]:
        """Parse a Coinbase fill response into our Fill dataclass."""
        try:
            fill_id = raw_fill.get("trade_id", str(uuid.uuid4()))
            product_id = raw_fill.get("product_id", "")
            instrument_id = f"coinbase_spot:{product_id}"

            # Parse timestamp
            trade_time_str = raw_fill.get("trade_time", "")
            if trade_time_str:
                timestamp = datetime.fromisoformat(trade_time_str.replace("Z", "+00:00"))
            else:
                timestamp = datetime.now(timezone.utc)

            quantity = Decimal(raw_fill.get("size", "0"))
            price = Decimal(raw_fill.get("price", "0"))
            fees = Decimal(raw_fill.get("commission", "0"))
            raw_liquidity = raw_fill.get("liquidity_indicator")
            if isinstance(raw_liquidity, str):
                normalized_liquidity = raw_liquidity.upper()
                if normalized_liquidity == "MAKER":
                    is_maker: Optional[bool] = True
                elif normalized_liquidity == "TAKER":
                    is_maker = False
                else:
                    is_maker = None
            else:
                is_maker = None

            return Fill(
                fill_id=fill_id,
                order_id=order_id,
                instrument_id=instrument_id,
                timestamp=timestamp,
                quantity=quantity,
                price=price,
                fees=fees,
                is_maker=is_maker,
            )

        except (KeyError, InvalidOperation, ValueError) as e:
            logger.warning(f"Failed to parse fill {raw_fill}: {e}")
            return None

    def _get(
        self,
        path: str,
        params: Optional[Dict[str, str]] = None,
        deadline: float = math.inf,
    ) -> requests.Response:
        """Make an authenticated GET request to the Coinbase API."""
        return self._request("GET", path, params=params, deadline=deadline)

    def _post(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        *,
        bounded: bool,
    ) -> requests.Response:
        """Make an authenticated POST request to the Coinbase API.

        Args:
            path: API path (e.g., "/api/v3/brokerage/orders")
            json_body: JSON request body
            bounded: True for an idempotent post (cancel): it runs on the read lane. False
                only for place-order, which is never abandoned (it may still reach Coinbase)
        """
        deadline = math.inf if bounded else None
        return self._request("POST", path, json_body=json_body, deadline=deadline)

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        *,
        deadline: float | None,
    ) -> requests.Response:
        """Make an authenticated HTTP request with rate limiting and retry.

        With a ``deadline`` (``time.monotonic``, ``math.inf`` for none: every read and cancel)
        the whole retry loop runs in one ``BoundedCaller`` worker; the caller waits at most
        ``COINBASE_READ_LANE_TOTAL_SECONDS``, or the time left after the rate limiter if that is
        less, and an overrun worker has its sockets shut. ``None`` is place-order only: it runs
        on the long-lived session and is never abandoned.

        Raises:
            CoinbaseRateLimitError: On persistent rate limiting
            CoinbaseAuthenticationError: On auth failure
            CoinbaseInsufficientFundsError: On insufficient funds
            CoinbaseInvalidProductError: On invalid product
            CoinbaseApiError: On other API errors
            requests.exceptions.Timeout: A bounded call did not finish within its budget, or
                its ``deadline`` passed
            requests.exceptions.ConnectionError: The read lane is saturated
        """
        # Enforce rate limit before sending
        self._rate_limiter.acquire(deadline)

        url = self._base_url + path
        body_str = json.dumps(json_body) if json_body else ""

        request = CoinbaseRequest(method, url, path, params, body_str)
        if deadline is None:
            return self._exchange(
                self._session,
                request,
                timeout=COINBASE_REQUEST_TIMEOUT,
                pause=time.sleep,
                attempts=COINBASE_PLACE_ORDER_ATTEMPTS,
            )
        # With no time left ``BoundedCaller`` raises ``Timeout`` without sending.
        wait_seconds = min(COINBASE_READ_LANE_BUDGET.total_seconds, deadline - time.monotonic())
        return self._reads.call(partial(self._read_exchange, request), wait_seconds)

    def _read_exchange(
        self,
        request: CoinbaseRequest,
        abandonment: CallAbandonment,
        *,
        timeout: Optional[tuple[float, float]] = None,
        attempts: int = COINBASE_MAX_RETRIES,
    ) -> requests.Response:
        """One bounded call inside a worker, on a session whose sockets abandonment shuts."""
        effective_timeout = (
            timeout
            if timeout is not None
            else (
                COINBASE_READ_LANE_BUDGET.connect_seconds,
                COINBASE_READ_LANE_BUDGET.read_seconds,
            )
        )
        if self._read_session_override is not None:
            return self._exchange(
                self._read_session_override,
                request,
                timeout=effective_timeout,
                pause=abandonment.pause,
                attempts=attempts,
            )
        with requests.Session() as session:
            transport = AbandonableHTTPAdapter(abandonment)
            session.mount("https://", transport)
            session.mount("http://", transport)
            return self._exchange(
                session,
                request,
                timeout=effective_timeout,
                pause=abandonment.pause,
                attempts=attempts,
            )

    def _exchange(
        self,
        session: requests.Session,
        request: CoinbaseRequest,
        *,
        timeout: float | tuple[float, float],
        pause: Callable[[float], None],
        attempts: int,
    ) -> requests.Response:
        """Sign, send and retry one request on ``session`` (see ``_request``).

        ``attempts`` is ``COINBASE_PLACE_ORDER_ATTEMPTS`` for a place-order POST: its outcome
        is classified by ``submit_order``, never retried here.
        Every back-off waits through ``pause``, so a bounded call's abandonment ends a long
        ``Retry-After`` with the call budget.
        """
        method, url, path, params, body_str = (
            request.method,
            request.url,
            request.path,
            request.params,
            request.body_str,
        )
        last_error: Optional[Exception] = None

        for attempt in range(attempts):
            headers = self._auth_headers(method, path)

            try:
                if method == "GET":
                    response = session.get(url, headers=headers, params=params, timeout=timeout)
                else:
                    response = session.post(url, headers=headers, data=body_str, timeout=timeout)

                handled = self._response_or_retry(response, attempt, attempts, pause)
                if handled is not None:
                    return handled

            except (
                CoinbaseAuthenticationError,
                CoinbaseInsufficientFundsError,
                CoinbaseInvalidProductError,
                CoinbaseRateLimitError,
            ):
                # These are not retryable; re-raise immediately
                raise

            except CoinbaseApiError:
                raise

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                # Kept as raised: ``never_sent`` tells a connect timeout from a read timeout.
                last_error = e
                if attempt < attempts - 1:
                    pause(2**attempt)
                    continue

        # All retries exhausted
        if last_error:
            raise last_error
        raise CoinbaseApiError("All retry attempts failed")

    def _response_or_retry(
        self,
        response: requests.Response,
        attempt: int,
        attempts: int,
        pause: Callable[[float], None],
    ) -> Optional[requests.Response]:
        """Classify one response: return it on 200, ``None`` to retry, or raise."""
        # Handle response status codes
        if response.status_code == 200:
            return response

        if response.status_code == 401:
            raise CoinbaseAuthenticationError(f"Authentication failed: {response.text}")

        if response.status_code == 429:
            # The venue's hint goes through the one shared parser. The previous
            # inline ``int(...)`` raised ValueError outright on the HTTP-date
            # header form -- crashing an order-path retry on a malformed header
            # instead of backing off -- and invented a 1s wait when the header
            # was absent. ``None`` now means "no hint", and the explicit default
            # below is the fallback.
            parsed_retry_after = parse_retry_after_seconds(response.headers.get(RETRY_AFTER_HEADER))
            retry_after = (
                parsed_retry_after
                if parsed_retry_after is not None
                else COINBASE_RATE_LIMIT_DEFAULT_RETRY_AFTER_SECONDS
            )
            if attempt < attempts - 1:
                logger.warning(f"Rate limited, waiting {retry_after}s (attempt {attempt + 1})")
                pause(retry_after)
                return None
            raise CoinbaseRateLimitError(retry_after=retry_after)

        if response.status_code >= 500:
            if attempt < attempts - 1:
                delay = 2**attempt
                logger.warning(
                    f"Server error {response.status_code}, "
                    f"retrying in {delay}s (attempt {attempt + 1})"
                )
                pause(delay)
                return None
            raise CoinbaseApiError(
                f"Server error: {response.text}",
                status_code=response.status_code,
            )
        # Parse 400-level errors for specific conditions
        self._handle_client_error(response)
        return None

    def _handle_client_error(self, response: requests.Response) -> None:
        """Parse a 4xx response and raise an appropriate typed exception."""
        try:
            error_data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise CoinbaseApiError(
                f"Client error {response.status_code}: {response.text}",
                status_code=response.status_code,
            ) from exc

        error_fields = _client_error_fields(error_data)
        if error_fields is None:
            raise CoinbaseApiError(
                f"Client error {response.status_code}: {response.text}",
                status_code=response.status_code,
            )
        error_msg, error_code = error_fields

        lower_msg = error_msg.lower()

        if "insufficient" in lower_msg or "nsf" in lower_msg:
            raise CoinbaseInsufficientFundsError(error_msg, response.status_code)

        if "product" in lower_msg and ("not found" in lower_msg or "invalid" in lower_msg):
            raise CoinbaseInvalidProductError(error_msg, response.status_code)

        raise CoinbaseApiError(
            f"{error_code}: {error_msg}",
            status_code=response.status_code,
        )

    def _auth_headers(self, method: str, path: str) -> Dict[str, str]:
        if self._token_provider is not None:
            try:
                token = self._token_provider()
            except (BrokerError, OSError, RuntimeError, TypeError, ValueError) as exc:
                raise CoinbaseSigningError(type(exc).__name__) from exc
            if not token or not token.strip():
                raise CoinbaseSigningError("empty_oauth_token")
            return {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
        if self._api_key is None or self._api_secret is None:
            raise CoinbaseSigningError("missing_api_key")
        try:
            token = coinbase_rest_jwt(method, path, self._api_key, self._api_secret)
        except CoinbaseKeyError as exc:
            raise CoinbaseSigningError(str(exc)) from None
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def reconcile_at_startup(self, engine: "TradingEngine", instrument_ids: List[str]) -> None:
        """Coinbase's startup reconciliation: cancel the engine's own leftover
        orders (the customer's stay), then reconcile positions.
        Spot balances carry no entry price, so position reconciliation never seeds them.
        Coinbase has no cost-basis reconstruction (no analogue of OKX ``get_spot_holdings``).
        The book is brought to flat only for a currency with nothing available and nothing on hold.

        Raises:
            UnbookedHoldingError: the account holds a coin the book holds nothing of.
        """
        cancel_own_resting_orders(
            engine, self.get_pending_orders, self.cancel_venue_order, instrument_ids, "coinbase"
        )
        dust = dust_of_listed(instrument_ids, self.unplaceable_below)
        held = self._held_coins()
        followed = instruments_to_reconcile(engine, instrument_ids)
        with self._lock:
            self._instruments.update(followed)
        positions = self.get_positions()
        if is_first_start_bot(engine):
            reconcile_perp_positions(engine, positions, dust=dust)
            reconcile_flat_instruments(
                engine, followed, {i for i in followed if _base_coin(i) in held}, dust=dust
            )
            self._refuse_unbooked_holdings(engine, instrument_ids, held)
        listed_set = set(instrument_ids)
        delisted_coins: dict[str, Decimal] = {}
        active_pairs: list[str] = []
        raw_accounts: dict[str, Decimal] = {}
        raw_frees: dict[str, Decimal] = {}
        records: dict[str, Decimal] = {}
        steps: dict[str, Decimal] = {}
        for pair in followed:
            account_qty = held.get(_base_coin(pair), Decimal("0"))
            pair_record = engine._tracker.get_position_quantity(pair)
            if pair_record == 0 and account_qty == 0:
                step = Decimal("0")
            else:
                try:
                    step = self.order_step(pair)
                except CoinbaseApiError as exc:
                    if exc.status_code == 404 and pair not in listed_set:
                        delisted_coins[pair] = account_qty
                        continue
                    raise
            free_pos = positions.get(pair)
            active_pairs.append(pair)
            records[pair] = pair_record
            raw_accounts[pair] = account_qty
            raw_frees[pair] = Decimal("0") if free_pos is None else free_pos.quantity
            steps[pair] = step
        eff_accounts, eff_frees = split_shared_spot_coin_quantities(
            active_pairs, records, raw_accounts, raw_frees
        )
        for pair in active_pairs:
            engine.record_account_comparison_sample(
                InstrumentAccountState(
                    instrument_id=pair,
                    record_quantity=records[pair],
                    account_quantity=eff_accounts[pair],
                    free_quantity=eff_frees[pair],
                    order_step=steps[pair],
                    is_contract=False,
                    is_equity=False,
                ),
                force_confirm=True,
            )
        if delisted_coins:
            reconcile_delisted_coins(engine, delisted_coins)

    def _refuse_unbooked_holdings(
        self, engine: "TradingEngine", instrument_ids: Collection[str], held: Mapping[str, Decimal]
    ) -> None:
        """An empty book over a coin the account holds would buy that coin a second time. The coin
        is accounted for when the book holds it in any pair the strategy names, or when such a pair
        has a recovered order, whose fills decide."""
        accounted = {
            _base_coin(i)
            for i in instrument_ids
            if engine._tracker.get_position_quantity(i) != 0
            or i in engine.recovered_working.instruments
        }
        unbooked = {
            i: held[_base_coin(i)]
            for i in instrument_ids
            if _base_coin(i) in held.keys() - accounted
            and held[_base_coin(i)] >= self.unplaceable_below(i)
        }
        if unbooked:
            raise UnbookedHoldingError("Coinbase", unbooked)


def _normalize_bbo(
    best_bid: Optional[Decimal],
    best_ask: Optional[Decimal],
    quote_as_of: Optional[datetime],
) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
    bid = (
        best_bid
        if isinstance(best_bid, Decimal) and best_bid.is_finite() and best_bid > 0
        else None
    )
    ask = (
        best_ask
        if isinstance(best_ask, Decimal) and best_ask.is_finite() and best_ask > 0
        else None
    )
    if (bid is None and ask is None) or (bid is not None and ask is not None and bid > ask):
        return None, None, None
    as_of: Optional[datetime] = None
    if (
        isinstance(quote_as_of, datetime)
        and quote_as_of == quote_as_of
        and quote_as_of.tzinfo is not None
        and quote_as_of.utcoffset() is not None
    ):
        as_of = quote_as_of.astimezone(timezone.utc)
    return bid, ask, as_of


def _positive_decimal_or_none(raw: object) -> Optional[Decimal]:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        logger.debug("coinbase_decimal_unparseable", extra={"error_type": type(exc).__name__})
        return None
    if not value.is_finite() or value <= 0:
        return None
    return value


def _parse_coinbase_bbo(
    payload: object, product_id: str
) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
    if not isinstance(payload, Mapping):
        return None, None, None
    books = payload.get("pricebooks")
    if not isinstance(books, list) or not books:
        return None, None, None
    selected: Optional[Mapping[object, object]] = None
    for entry in books:
        if isinstance(entry, Mapping) and entry.get("product_id") == product_id:
            selected = entry
            break
    if selected is None and isinstance(books[0], Mapping):
        selected = books[0]
    if selected is None:
        return None, None, None
    bids = selected.get("bids")
    asks = selected.get("asks")
    best_bid = (
        _positive_decimal_or_none(bids[0].get("price"))
        if isinstance(bids, list) and bids and isinstance(bids[0], Mapping)
        else None
    )
    best_ask = (
        _positive_decimal_or_none(asks[0].get("price"))
        if isinstance(asks, list) and asks and isinstance(asks[0], Mapping)
        else None
    )
    if best_bid is None and best_ask is None:
        return None, None, None
    raw_time = selected.get("time")
    quote_as_of: Optional[datetime] = None
    if isinstance(raw_time, str) and raw_time.strip():
        try:
            parsed = datetime.fromisoformat(raw_time.strip().replace("Z", "+00:00"))
            quote_as_of = (
                parsed.replace(tzinfo=timezone.utc)
                if parsed.tzinfo is None or parsed.utcoffset() is None
                else parsed.astimezone(timezone.utc)
            )
        except ValueError:
            quote_as_of = None
    if quote_as_of is None:
        quote_as_of = datetime.now(timezone.utc)
    return best_bid, best_ask, quote_as_of
