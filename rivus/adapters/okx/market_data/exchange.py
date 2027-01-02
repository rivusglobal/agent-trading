"""OKX Exchange Adapter for Live Trading

Reference:
- OKX API: https://www.okx.com/docs-v5/en/
OKX quirks: errors return HTTP 200 with a non-"0" ``code``; cancel and status need ``instId`` with
``ordId``; fill fees arrive negative and are converted to positive.
"""

import base64
import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    Underflow,
    localcontext,
)
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NoReturn,
    Optional,
    TypedDict,
    Unpack,
)
from urllib.parse import parse_qsl, urlencode, urlsplit

from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.market_data.errors.code import stored_class_name, stored_repr
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.structured_logger import scrub_telemetry_text
from rivus.core.trading.engine.venue.own_orders import is_own_client_order_id
from rivus.core.trading.engine.venue.reconciliation import (
    AccountStartupSnapshot,
    cancel_own_resting_orders,
    instruments_to_reconcile,
    reconcile_delisted_coins,
    reconcile_flat_instruments,
    reconcile_instruments_against_account,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine

import requests

from rivus.adapters.local.abandonable_http_adapter import AbandonableHTTPAdapter, never_sent
from rivus.adapters.local.bounded_caller import BoundedCaller
from rivus.adapters.okx.client import parse_instrument_id
from rivus.adapters.okx.constant import (
    OKX_AUTH_ERROR_CODES,
    OKX_CODE_DUPLICATE_CLIENT_ORDER_ID,
    OKX_CODE_INSUFFICIENT_BALANCE,
    OKX_CODE_INVALID_INSTRUMENT,
    OKX_CODE_OPERATION_FAILED,
    OKX_CODE_ORDER_NOT_FOUND,
    OKX_CODE_RATE_LIMIT,
    OKX_CODE_SUCCESS,
    OKX_PLACE_OUTCOME_UNKNOWN_CODES,
    OKX_READ_LANE_CONNECT_TIMEOUT_SECONDS,
    OKX_READ_LANE_MAX_LIVE_CALLS,
    OKX_READ_LANE_READ_TIMEOUT_SECONDS,
    OKX_READ_LANE_TOTAL_SECONDS,
    OKX_SIMULATED_TRADING_HEADER,
)
from rivus.adapters.okx.trading.gateway_port import (
    OKX_PATH_TO_READ_KIND,
    OKX_PUBLIC_GET_PATHS,
    ManagedEnvSigningDeniedError,
    OkxGatewayAuthorityLostError,
    OkxGatewayCancelOrderRequest,
    OkxGatewayMutationStatus,
    OkxGatewayReadRequest,
    OkxGatewaySubmitOrderRequest,
    OkxGatewayTransportError,
    OkxMutationGateway,
    adopted_okx_mutation_gateway,
    require_unmanaged_okx_direct_signing,
)
from rivus.adapters.okx.types import OkxConnection, OkxRequest
from rivus.adapters.okx.volume_units import (
    OKX_INST_TYPE_FUTURES,
    OKX_INST_TYPE_SPOT,
    OKX_INST_TYPE_SWAP,
)
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.execution.call_abandonment import CallAbandonment
from rivus.core.trading.execution.types import HttpCallBudget
from rivus.core.trading.live.execution_engine import (
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.place_settlement import (
    ListedPlacement,
    PlaceAnswer,
    definite_refusal_status,
    settle_place,
)

# trade_id prefix of the tracker adjustment that books the difference between a
# recovered spot balance and the venue's reported balance at live startup.
SPOT_STARTUP_RECONCILE_TRADE_PREFIX = "startup-spot-reconcile:"

logger = logging.getLogger(__name__)

# OKX API base URL (same for demo and production; demo uses a header)
OKX_BASE_URL = "https://www.okx.com"

# Rate limit for OKX API (requests per second)
OKX_DEFAULT_RATE_LIMIT = 10
DEFAULT_OKX_CONNECTION = OkxConnection(OKX_BASE_URL, OKX_DEFAULT_RATE_LIMIT)

# Place-order lane: per-receive HTTP timeout in seconds. The post is never cut off by
# a worker (it may still reach OKX); the read lane has its own budget below.
OKX_REQUEST_TIMEOUT = 30.0

OKX_READ_LANE_BUDGET = HttpCallBudget(
    connect_seconds=OKX_READ_LANE_CONNECT_TIMEOUT_SECONDS,
    read_seconds=OKX_READ_LANE_READ_TIMEOUT_SECONDS,
    total_seconds=OKX_READ_LANE_TOTAL_SECONDS,
)

# Maximum retries for transient HTTP errors
OKX_MAX_RETRIES = 3

# Place-order (POST) and single-order query (GET) share one path.
OKX_ORDER_PATH = "/api/v5/trade/order"
OKX_ACCOUNT_CONFIG_PATH = "/api/v5/account/config"
OKX_BALANCE_PATH = "/api/v5/account/balance"
OKX_POSITIONS_PATH = "/api/v5/account/positions"
OKX_TICKER_PATH = "/api/v5/market/ticker"

# get_positions maps each bare currency balance onto its pair against this
# quote currency; the quote currency itself is cash, never a spot position.
OKX_SPOT_QUOTE_CCY = "USDT"

# The only OKX position mode this adapter can trade derivatives in: it sends no
# posSide, which long_short_mode requires on every derivatives order.
OKX_POS_MODE_NET = "net_mode"
OKX_POS_MODE_LONG_SHORT = "long_short_mode"

# Trade modes: cross margin for derivatives, cash for spot.
OKX_TD_MODE_CROSS = "cross"
OKX_TD_MODE_CASH = "cash"

# HTTP statuses at or above this are infrastructure failures. For a POST they
# are ambiguous: the venue may have acted before the error was produced.
HTTP_SERVER_ERROR_MIN_STATUS = 500

DERIVATIVE_INST_TYPES = (OKX_INST_TYPE_SWAP, OKX_INST_TYPE_FUTURES)

# GET /api/v5/trade/orders-pending: every live/partially_filled order on the
# account, newest first, paged by ``after=<ordId>``. 100 is the venue maximum.
OKX_PENDING_ORDERS_PATH = "/api/v5/trade/orders-pending"
OKX_PENDING_ORDERS_PAGE_LIMIT = 100

# GET /api/v5/trade/fills: up to 100 fills per page, newest first, paged by ``after=<billId>``.
OKX_FILLS_PATH = "/api/v5/trade/fills"
OKX_FILLS_PAGE_LIMIT = 100
OKX_FILLS_MAX_PAGES = 100

# OKX instType -> internal instrument prefix, for every type this adapter trades.
OKX_INST_TYPE_PREFIX = {
    OKX_INST_TYPE_SPOT: "okx_spot",
    OKX_INST_TYPE_SWAP: "okx_perp",
    OKX_INST_TYPE_FUTURES: "okx_futures",
}

# Fields every OKX fill must carry. None has a safe default: an empty tradeId
# collapses distinct fills under dedupe, a zero size or a now() timestamp books
# a fill that never happened that way.
OKX_FILL_REQUIRED_FIELDS = (
    "tradeId",
    "instId",
    "instType",
    "fillPx",
    "fillSz",
    "fee",
    "feeCcy",
    "ts",
)

# OKX error codes are the single source of truth in rivus.adapters.okx.constant
# (imported above) so the rate-limit literal "50011" is never duplicated across the
# live adapter and the market-data client.


class OKXApiError(Exception):
    """Base exception for OKX API errors."""

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.code = code


class OKXRateLimitError(OKXApiError):
    """Raised when OKX rate limit is exceeded."""

    def __init__(self, message: str = "Rate limit exceeded"):
        super().__init__(message, code=OKX_CODE_RATE_LIMIT)


class OKXInsufficientFundsError(OKXApiError):
    """Raised when account has insufficient funds for an order."""

    def __init__(self, message: str = "Insufficient balance"):
        super().__init__(message, code=OKX_CODE_INSUFFICIENT_BALANCE)


class OKXInvalidInstrumentError(OKXApiError):
    """Raised when an invalid instrument ID is used."""

    def __init__(self, message: str = "Invalid instrument"):
        super().__init__(message, code=OKX_CODE_INVALID_INSTRUMENT)


class OKXAuthenticationError(OKXApiError):
    """Raised when API authentication fails."""

    def __init__(self, message: str = "Authentication failed", code: str = "50111"):
        super().__init__(message, code=code)


class OKXServerError(OKXApiError):
    """Raised on an HTTP 5xx from OKX or its infrastructure."""


class OKXPositionModeError(OKXApiError):
    """Raised when the account's position mode is one this adapter cannot trade."""


class OkxInstrumentNotListedError(ValueError):
    """OKX answered with no such instrument: delisted, expired or never there."""


class OkxCoinMarginedContractError(ValueError):
    """A contract sized in money, not in coins: this adapter never trades one."""


# A pre-send read that did not answer, or answered a body of the wrong shape.
_PRE_SEND_READ_FAILURES = (
    OKXApiError,
    OkxGatewayTransportError,
    requests.exceptions.RequestException,
    AttributeError,
    TypeError,
    LookupError,
    ArithmeticError,
)


@dataclass(frozen=True)
class _GatewayJsonResponse:
    """Minimal response wrapper exposing ``json()`` for gateway-proxied OKX reads."""

    _payload: Mapping[str, object]
    status_code: int = 200

    def json(self) -> dict[str, Any]:
        return dict(self._payload)


class _OkxAdapterGatewayOption(TypedDict, total=False):
    mutation_gateway: Optional[OkxMutationGateway]


@dataclass(frozen=True)
class OKXPendingOrder:
    """An order resting at OKX, as the venue reports it.

    ``size`` and ``price`` stay the venue's own strings: this record exists to
    be cancelled and logged, not priced. ``size`` is in contracts for
    derivatives; ``price`` is ``""`` for a market order.
    """

    instrument_id: str
    exchange_order_id: str
    client_order_id: str
    side: str
    size: str
    price: str


class _RateLimiter:
    """Token bucket rate limiter for thread-safe API call throttling."""

    def __init__(self, rate: float, burst: int):
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
                self._last_refill = now

                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return

            # Sleep briefly before retrying; avoids busy-waiting
            time.sleep(1.0 / self._rate)


def _detail_amounts(details: list[Dict[str, str]], field: str) -> Dict[str, Decimal]:
    """``field`` of every balance detail, by ``ccy``. A detail without ``ccy`` or ``field``, or
    with an amount that is unparseable or not finite, raises: startup reads a currency missing
    from the result as a flat venue, and an unparseable balance is a venue data defect, not an
    absent one."""
    amounts: Dict[str, Decimal] = {}
    for detail in details:
        currency = detail["ccy"]
        amount_str = detail[field]
        try:
            amount = Decimal(amount_str)
        except InvalidOperation as exc:
            raise OKXApiError(
                f"spot balance for {currency!r} has an unparseable amount ({field}={amount_str!r})"
            ) from exc
        if not amount.is_finite():
            raise OKXApiError(
                f"spot balance for {currency!r} is not a finite amount ({field}={amount_str!r})"
            )
        amounts[currency] = amount
    return amounts


@dataclass(frozen=True)
class OkxSpotHolding:
    """The account's coins of one spot instrument's base currency, and that instrument's price."""

    free: Decimal
    frozen: Decimal
    """Locked by an open order or a transfer: still the account's, and no sell can take them."""
    price: Decimal


def _base_coin(instrument_id: str) -> str:
    return parse_instrument_id(instrument_id)[2].split("-")[0]


def _parse_positive_venue_decimal(raw: object, okx_inst_id: str, field: str) -> Decimal:
    if not isinstance(raw, str):
        raise OKXApiError(f"instrument {okx_inst_id} has non-string {field}={raw!r}")
    text = raw.strip()
    if not text or "_" in text:
        raise OKXApiError(f"instrument {okx_inst_id} has invalid {field}={raw!r}")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise OKXApiError(f"instrument {okx_inst_id} has unparseable {field}={raw!r}") from exc
    if not value.is_finite() or value <= 0:
        raise OKXApiError(
            f"instrument {okx_inst_id} has non-positive or non-finite {field}={raw!r}"
        )
    return value


def _require_decimal(value: object, name: str, *, allow_zero: bool) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal, got {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0 or (not allow_zero and value == 0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


def _floor_to_lot(quantity: Decimal, lot_sz: Decimal) -> Decimal:
    """Whole lots, never rounded up, so an order is never larger than intended. ``//`` would send
    0.5 as ``0.5000``."""
    qty = _require_decimal(quantity, "quantity", allow_zero=True)
    lot = _require_decimal(lot_sz, "lot_sz", allow_zero=False)
    prec = max(28, len(qty.as_tuple().digits), len(lot.as_tuple().digits)) + 16
    try:
        with localcontext() as ctx:
            ctx.prec = prec
            ctx.rounding = ROUND_FLOOR
            lots = (qty / lot).to_integral_value(rounding=ROUND_FLOOR)
            ctx.prec = max(prec, len(lots.as_tuple().digits) + len(lot.as_tuple().digits) + 8)
            result = lots * lot
    except (InvalidOperation, Overflow, Underflow, DivisionByZero) as exc:
        raise ValueError(
            f"Cannot floor quantity={qty} to lot_sz={lot}: arithmetic failure"
        ) from exc
    if not result.is_finite() or result < 0 or result > qty:
        raise ValueError(f"Floored quantity {result} violates bounds for quantity={qty}")
    return result


def _signed_contracts(row: Mapping[str, str]) -> Decimal:
    """A position row's contracts, negative for a short. A quantity that cannot be read raises: read
    as flat, it would drop a real open position."""
    inst_id, pos_str = row["instId"], row["pos"]
    try:
        contracts = Decimal(pos_str)
    except InvalidOperation as exc:
        raise OKXApiError(
            f"perpetual position for {inst_id} has an unparseable quantity (pos={pos_str!r})"
        ) from exc
    if not contracts.is_finite():
        raise OKXApiError(
            f"perpetual position for {inst_id} has a non-finite quantity (pos={pos_str!r})"
        )
    # Long/short mode: ``pos`` is always positive, the side is in ``posSide``.
    return -abs(contracts) if row.get("posSide", "net") == "short" else contracts


@dataclass(frozen=True)
class _DeclineTelemetry:
    sent_at: Optional[datetime] = None
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    quote_as_of: Optional[datetime] = None


class OKXExchangeAdapter:
    """Exchange adapter for the OKX Trading API (``ExchangeAdapter`` protocol).

    All methods are thread-safe. Order cancel and status calls require ``instId``.
    """

    execution_venue = EXCHANGE_ADAPTER

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        passphrase: str = "",
        connection: OkxConnection = DEFAULT_OKX_CONNECTION,
        http_client: Optional[requests.Session] = None,
        **options: Unpack[_OkxAdapterGatewayOption],
    ):
        """Initialize OKX exchange adapter."""
        mutation_gateway = options.pop("mutation_gateway", None)
        if options:
            unexpected = ", ".join(sorted(options))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}")
        adopted_gateway = None if mutation_gateway is not None else adopted_okx_mutation_gateway()
        self._mutation_gateway: Optional[OkxMutationGateway] = (
            mutation_gateway if mutation_gateway is not None else adopted_gateway
        )
        built = False
        try:
            if self._mutation_gateway is None:
                if not api_key:
                    raise ValueError("api_key is required")
                if not api_secret:
                    raise ValueError("api_secret is required")
                if not passphrase:
                    raise ValueError("passphrase is required")
                self._api_key = api_key
                self._api_secret = api_secret
                self._passphrase = passphrase
            else:
                self._api_key = ""
                self._api_secret = ""
                self._passphrase = ""
            self._base_url = connection.base_url
            self._simulated = connection.simulated

            # Place-order lane: one long-lived session, never abandoned.
            self._session = http_client or requests.Session()
            # Read lane (every other call): its own bounded worker per call on a fresh
            # abandonable session. ``http_client`` (a test seam) serves this lane too.
            self._read_session_override = http_client
            self._reads = BoundedCaller(
                name="okx-read",
                max_live_workers=OKX_READ_LANE_MAX_LIVE_CALLS,
                unavailable=requests.exceptions.Timeout,
                saturated=requests.exceptions.ConnectionError,
            )

            # Thread-safe rate limiter
            self._rate_limiter = _RateLimiter(
                rate=float(connection.rate_limit_per_second),
                burst=connection.rate_limit_per_second,
            )

            # Lock for thread safety on shared mutable state
            self._lock = threading.Lock()

            # Map our internal order IDs to OKX order IDs for lookups
            self._order_id_map: Dict[str, str] = {}

            # Map our internal order IDs to instId (OKX requires instId for
            # cancel and status queries)
            self._order_inst_map: Dict[str, str] = {}

            # Lazy cache: okx_inst_id -> {lotSz, minSz, tickSz[, ctVal]} (public endpoint, no auth)
            self._instrument_info_cache: Dict[str, Dict[str, Decimal]] = {}

            # Every spot instrument asked for so far: a balance names a coin, not the pair.
            self._spot_instruments: set[str] = set()

            # Set once GET /api/v5/account/config has confirmed net_mode.
            self._net_position_mode_verified = False

            # Optional live L2 book reader and non-blocking ticker BBO cache for telemetry.
            self._book_quote_provider: Optional[Callable[[str], BookQuote]] = None
            self._ticker_bbo: Dict[
                str, tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]
            ] = {}
            built = True
        finally:
            if not built and adopted_gateway is not None:
                adopted_gateway.close()

        logger.info(
            f"OKXExchangeAdapter initialized (rate_limit={connection.rate_limit_per_second}/s)"
        )

    def close(self) -> None:
        """Release the signing gateway socket (if any) and the place-order HTTP session."""
        gateway = self._mutation_gateway
        try:
            if gateway is not None:
                gateway.close()
        finally:
            self._session.close()

    def set_book_quote_provider(self, provider: Optional[Callable[[str], BookQuote]]) -> None:
        """Bind a non-blocking L2 book-quote reader for send-time BBO telemetry."""
        with self._lock:
            self._book_quote_provider = provider

    @property
    def base_url(self) -> str:
        """The base URL being used for API calls."""
        return self._base_url

    @property
    def simulated(self) -> bool:
        """Whether REST requests include the OKX simulated-trading header."""
        return self._simulated

    def submit_order(self, order: Order) -> OrderSubmission:
        """Submit an order to OKX."""
        if self._mutation_gateway is None:
            require_unmanaged_okx_direct_signing("OKXExchangeAdapter.submit_order")
        # Before the POST nothing was sent, so every failure here is a decline, never
        # unknown state. Only a wrong position mode or refused credentials need the owner.
        try:
            inst_id = self._instrument_to_inst_id(order.instrument_id)
            payload = self._build_order_payload(order, inst_id)
            if self._get_instrument_type(order.instrument_id) in DERIVATIVE_INST_TYPES:
                self._require_net_position_mode()
        except (OKXPositionModeError, OKXAuthenticationError) as e:
            return self._pre_send_decline(order, e, OrderDeclineReason.VENUE_REJECTED)
        except _PRE_SEND_READ_FAILURES as e:
            return self._pre_send_decline(order, e, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE)
        except ValueError as e:
            return self._pre_send_decline(order, e, OrderDeclineReason.LOCAL_VALIDATION_FAILED)

        # Tracked before the POST so an order held as unknown can still be cancelled by clOrdId.
        self._track_unknown_order(order.order_id, inst_id)
        best_bid, best_ask, quote_as_of = self._capture_send_bbo(order.instrument_id, inst_id)
        sent_at = datetime.now(timezone.utc)
        if self._mutation_gateway is not None:
            return self._submit_via_gateway(
                order,
                inst_id,
                payload,
                telemetry=_DeclineTelemetry(
                    sent_at=sent_at,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    quote_as_of=quote_as_of,
                ),
            )
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter.submit_order")
        try:
            response = self._request(
                "POST", OKX_ORDER_PATH, json_body=payload, retry_ambiguous=False
            )
            if isinstance(response, _GatewayJsonResponse):
                raise ManagedEnvSigningDeniedError(
                    "OKXExchangeAdapter.submit_order", reason="gateway_mode_no_local_signing"
                )
        except OKXAuthenticationError as exc:
            answer = PlaceAnswer(None, None, str(exc), stored_repr(exc))
        except (OKXServerError, requests.exceptions.RequestException) as exc:
            if never_sent(exc):
                return self._pre_send_decline(
                    order,
                    exc,
                    OrderDeclineReason.VENUE_UNREACHABLE,
                    telemetry=_DeclineTelemetry(
                        sent_at=sent_at,
                        best_bid=best_bid,
                        best_ask=best_ask,
                        quote_as_of=quote_as_of,
                    ),
                )
            answer = PlaceAnswer(None, None, None, stored_repr(exc))
        else:
            answer = _place_answer(response)
        listing = _ClientIdListing(self, inst_id, payload)
        submission = settle_place(order, answer, listing, sent_at=sent_at, clock=time)
        submission = replace(
            submission,
            error_message=scrub_telemetry_text(submission.error_message),
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        if submission.success and submission.exchange_order_id is not None:
            self._track_venue_order(order.order_id, submission.exchange_order_id, inst_id)
        return submission

    def _submit_via_gateway(
        self,
        order: Order,
        inst_id: str,
        payload: Mapping[str, Any],
        *,
        telemetry: _DeclineTelemetry,
    ) -> OrderSubmission:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._submit_via_gateway", reason="gateway_missing"
            )
        request = OkxGatewaySubmitOrderRequest(
            operation_id=f"sub-{order.order_id}-{uuid.uuid4().hex[:12]}",
            client_order_id=order.order_id,
            inst_id=payload["instId"],
            td_mode=payload["tdMode"],
            side=payload["side"],
            ord_type=payload["ordType"],
            sz=payload["sz"],
            px=payload.get("px"),
            tgt_ccy=payload.get("tgtCcy"),
            reduce_only=payload.get("reduceOnly"),
            simulated=self._simulated,
        )
        self._rate_limiter.acquire()
        outcome = gateway.submit_mutation(request)
        detail = scrub_telemetry_text(outcome.detail) or ""
        if outcome.status is OkxGatewayMutationStatus.AUTHORITY_LOST:
            raise OkxGatewayAuthorityLostError(detail, quarantined=outcome.quarantined)
        if outcome.status is OkxGatewayMutationStatus.AMBIGUOUS:
            raise OrderStateUnknownError(
                f"OKX gateway submit outcome ambiguous for {order.order_id} ({detail})"
            )
        if outcome.status is OkxGatewayMutationStatus.DECLINED:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message=detail,
                decline_reason=OrderDeclineReason.VENUE_REJECTED,
                sent_at=telemetry.sent_at,
                best_bid=telemetry.best_bid,
                best_ask=telemetry.best_ask,
                quote_as_of=telemetry.quote_as_of,
            )
        if not outcome.venue_order_id:
            raise OrderStateUnknownError(
                f"OKX gateway accepted submit for {order.order_id} without venue_order_id"
            )
        self._track_venue_order(order.order_id, outcome.venue_order_id, inst_id)
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=outcome.venue_order_id,
            sent_at=telemetry.sent_at,
            best_bid=telemetry.best_bid,
            best_ask=telemetry.best_ask,
            quote_as_of=telemetry.quote_as_of,
        )

    def _capture_send_bbo(
        self, instrument_id: str, inst_id: str
    ) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
        """Non-blocking BBO snapshot from ``current_books`` or already-fetched ticker cache."""
        with self._lock:
            provider = self._book_quote_provider
        if provider is not None:
            try:
                quote = provider(instrument_id)
            except Exception as exc:
                logger.exception(
                    "okx_send_bbo_provider_failed_open",
                    exc_info=False,
                    extra={"instrument_id": instrument_id, "error_type": type(exc).__name__},
                )
                quote = BookQuote.no_quote()
            if isinstance(quote, BookQuote) and quote.state is not BookQuoteState.NO_QUOTE:
                normalized = _normalize_bbo(quote.best_bid, quote.best_ask, quote.as_of)
                if normalized[0] is not None or normalized[1] is not None:
                    return normalized
        with self._lock:
            cached = self._ticker_bbo.get(inst_id)
        if cached is not None:
            return _normalize_bbo(*cached)
        return None, None, None

    def _pre_send_decline(
        self,
        order: Order,
        exc: Exception,
        reason: OrderDeclineReason,
        *,
        telemetry: Optional[_DeclineTelemetry] = None,
    ) -> OrderSubmission:
        logger.warning(
            "Skipping order %s for %s: %s", order.order_id, order.instrument_id, stored_repr(exc)
        )
        snap = telemetry or _DeclineTelemetry()
        return OrderSubmission(
            order_id=order.order_id,
            success=False,
            error_message=scrub_telemetry_text(str(exc)),
            decline_reason=reason,
            sent_at=snap.sent_at,
            best_bid=snap.best_bid,
            best_ask=snap.best_ask,
            quote_as_of=snap.quote_as_of,
        )

    def _find_order_by_client_id(
        self, inst_id: str, client_order_id: str, cause: str, budget: float
    ) -> Optional[Dict[str, Any]]:
        """Look up an order by clOrdId in one read ended within ``budget`` seconds.

        Returns the venue order, or ``None`` only when OKX definitively reports
        that no such order exists. Any other outcome raises
        ``OrderStateUnknownError``, because the order may be live.
        """
        request = _okx_request(
            self._base_url,
            "GET",
            OKX_ORDER_PATH,
            {"instId": inst_id, "clOrdId": client_order_id},
            None,
        )
        try:
            data = self._read(request, budget).json()
        except (OKXApiError, OkxGatewayTransportError, requests.exceptions.RequestException) as exc:
            raise OrderStateUnknownError(
                f"Order {client_order_id} ({inst_id}): {cause} "
                f"and the clOrdId lookup failed ({stored_repr(exc)}); it may be live at OKX"
            ) from exc

        code = data.get("code", "")
        if code == OKX_CODE_ORDER_NOT_FOUND:
            return None
        results = data.get("data", [])
        if code != OKX_CODE_SUCCESS or not results:
            raise OrderStateUnknownError(
                f"Order {client_order_id} ({inst_id}): {cause} "
                f"and the clOrdId lookup returned code={code!r} msg={data.get('msg', '')!r}; "
                "it may be live at OKX"
            )
        return results[0]

    def _track_venue_order(self, order_id: str, exchange_order_id: str, inst_id: str) -> None:
        with self._lock:
            self._order_id_map[order_id] = exchange_order_id
            self._order_inst_map[order_id] = inst_id

    def _track_unknown_order(self, order_id: str, inst_id: str) -> None:
        """Remember the instId of a submission whose outcome is unknown.

        OKX cancels by clOrdId + instId, so no ordId is needed.
        """
        with self._lock:
            self._order_inst_map[order_id] = inst_id

    def _require_net_position_mode(self) -> None:
        """Refuse to trade derivatives unless the account is in net position mode.

        No ``posSide`` is sent, so only net_mode works.
        """
        if self._net_position_mode_verified:
            return
        data = self._get(OKX_ACCOUNT_CONFIG_PATH).json()
        results = data.get("data", [])
        if data.get("code", "") != OKX_CODE_SUCCESS or not results:
            raise OKXApiError(
                f"account config query returned code {data.get('code', '')!r}: "
                f"{data.get('msg', '')}"
            )
        pos_mode = results[0].get("posMode")
        if pos_mode != OKX_POS_MODE_NET:
            mode_label = (
                "hedge (long/short)" if pos_mode == OKX_POS_MODE_LONG_SHORT else repr(pos_mode)
            )
            raise OKXPositionModeError(
                f"Your OKX account is set to {mode_label} mode. "
                "Switch your OKX account to one-way (net) mode in OKX settings before starting "
                "this bot."
            )
        self._net_position_mode_verified = True

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order on OKX.

        Args:
            order_id: Internal order ID (the clOrdId)

        Returns:
            True if cancelled successfully, or (unknown-state orders only) if
            OKX reports it holds no such order
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)
            inst_id = self._order_inst_map.get(order_id)

        if inst_id is None:
            logger.warning(f"Cannot cancel order {order_id}: not tracked")
            return False
        if exchange_order_id is None:
            return self._cancel_unknown_order(inst_id, order_id)

        return self._cancel_on_venue(inst_id, {"ordId": exchange_order_id}, order_id)

    def _cancel_unknown_order(self, inst_id: str, client_order_id: str) -> bool:
        """Cancel, by clOrdId, a submission whose venue outcome was unknown.

        True when OKX confirms the cancel, or when a clOrdId lookup then reports
        no such order: nothing of ours rests there. Any other outcome (order
        still found in any state, lookup failed) is False, since it may be live.
        """
        if self._cancel_on_venue(inst_id, {"clOrdId": client_order_id}, client_order_id):
            return True
        try:
            existing = self._find_order_by_client_id(
                inst_id,
                client_order_id,
                "unconfirmed clOrdId cancel",
                OKX_READ_LANE_BUDGET.total_seconds,
            )
        except OrderStateUnknownError as exc:
            logger.warning(f"Order {client_order_id} ({inst_id}) may be live: {exc}")
            return False
        if existing is None:
            logger.info(f"Order {client_order_id} ({inst_id}): OKX holds no such order")
            return True
        logger.warning(
            f"Order {client_order_id} ({inst_id}) is still at OKX "
            f"(state={existing.get('state')!r}) after an unconfirmed cancel"
        )
        return False

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel an order this adapter instance never submitted, by venue id.

        Used at startup for orders a previous process left resting. Returns
        True only when OKX confirms the cancel (``sCode == "0"``).
        """
        return self._cancel_on_venue(
            self._instrument_to_inst_id(instrument_id),
            {"ordId": exchange_order_id},
            exchange_order_id,
        )

    def get_pending_orders(self, instrument_ids: Iterable[str]) -> List[OKXPendingOrder]:
        """List every order resting at OKX for ``instrument_ids``, and this engine's own elsewhere.

        Raises:
            OKXApiError: the venue answered with a non-success code. An
                unanswered listing is not "nothing is resting".
            requests.exceptions.RequestException: the venue was never reached.
        """
        wanted = {self._instrument_to_inst_id(i): i for i in instrument_ids}
        orders: List[OKXPendingOrder] = []
        params = {"limit": str(OKX_PENDING_ORDERS_PAGE_LIMIT)}
        while True:
            data = self._get(OKX_PENDING_ORDERS_PATH, params=params).json()
            code = data["code"]
            if code != OKX_CODE_SUCCESS:
                raise OKXApiError(
                    f"pending orders query returned code {code}: {data['msg']}",
                    code=code,
                )
            page = data["data"]
            for raw in page:
                instrument_id = wanted.get(raw["instId"])
                if instrument_id is None:
                    if not is_own_client_order_id(raw["clOrdId"]):
                        continue
                    instrument_id = f"{OKX_INST_TYPE_PREFIX[raw['instType']]}:{raw['instId']}"
                orders.append(
                    OKXPendingOrder(
                        instrument_id=instrument_id,
                        exchange_order_id=raw["ordId"],
                        client_order_id=raw["clOrdId"],
                        side=raw["side"],
                        size=raw["sz"],
                        price=raw["px"],
                    )
                )
            if len(page) < OKX_PENDING_ORDERS_PAGE_LIMIT:
                return orders
            params = {"limit": str(OKX_PENDING_ORDERS_PAGE_LIMIT), "after": page[-1]["ordId"]}

    def _cancel_on_venue(self, inst_id: str, venue_id: Dict[str, str], order_id: str) -> bool:
        """POST cancel-order for ``venue_id`` ({"ordId": ...} or {"clOrdId": ...}).

        True only on a venue-confirmed cancel.
        """
        if self._mutation_gateway is not None:
            return self._cancel_via_gateway(inst_id, venue_id, order_id)
        failure: str | None = None
        try:
            response = self._post(
                "/api/v5/trade/cancel-order",
                json_body={"instId": inst_id, **venue_id},
            )

            data = response.json()

            # Check top-level code
            if data.get("code", "") != OKX_CODE_SUCCESS:
                logger.warning(f"Failed to cancel order {order_id}: {data.get('msg', '')}")
                return False

            # Check per-order result
            results = data.get("data", [])
            if results and results[0].get("sCode", "") == OKX_CODE_SUCCESS:
                logger.info(f"Order {order_id} cancelled on OKX")
                return True

            s_msg = results[0].get("sMsg", "unknown") if results else "no data"
            logger.warning(f"Failed to cancel order {order_id}: {s_msg}")
            return False

        except OKXApiError as e:
            failure = f"API error cancelling order {order_id}: {stored_class_name(e)} code={e.code}"

        except requests.exceptions.RequestException as e:
            failure = f"HTTP error cancelling order {order_id}: {stored_class_name(e)}"

        logger.error(failure)
        return False

    def _cancel_via_gateway(self, inst_id: str, venue_id: Mapping[str, str], order_id: str) -> bool:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._cancel_via_gateway", reason="gateway_missing"
            )
        request = OkxGatewayCancelOrderRequest(
            operation_id=f"cxl-{order_id}-{uuid.uuid4().hex[:12]}",
            inst_id=inst_id,
            client_order_id=venue_id.get("clOrdId", ""),
            venue_order_id=venue_id.get("ordId"),
            simulated=self._simulated,
        )
        self._rate_limiter.acquire()
        outcome = gateway.cancel_mutation(request)
        detail = scrub_telemetry_text(outcome.detail) or ""
        if outcome.status is OkxGatewayMutationStatus.AUTHORITY_LOST:
            raise OkxGatewayAuthorityLostError(detail, quarantined=outcome.quarantined)
        if outcome.status is OkxGatewayMutationStatus.AMBIGUOUS:
            raise OrderStateUnknownError(
                f"OKX gateway cancel outcome ambiguous for {order_id} ({detail})"
            )
        if outcome.status is OkxGatewayMutationStatus.ACCEPTED:
            logger.info(f"Order {order_id} cancelled on OKX via gateway")
            return True
        logger.warning(f"Failed to cancel order {order_id} via gateway: {detail}")
        return False

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        """Current status of an order by internal order id, or None if not found.

        Raises:
            OKXApiError: On a non-success venue code other than order-not-found (51603).
            requests.exceptions.RequestException: On HTTP/network transport failures.
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)
            inst_id = self._order_inst_map.get(order_id)

        if exchange_order_id is None or inst_id is None:
            return None

        response = self._get(
            OKX_ORDER_PATH,
            params={
                "instId": inst_id,
                "ordId": exchange_order_id,
            },
        )
        data = response.json()
        code = data.get("code", "")
        if code == OKX_CODE_ORDER_NOT_FOUND:
            return None
        if code != OKX_CODE_SUCCESS:
            raise OKXApiError(
                f"Failed to get status for order {order_id}: {data.get('msg', '')}",
                code=code,
            )

        results = data.get("data", [])
        if not results:
            return None

        order_data = results[0]
        status = self._map_okx_status(order_data.get("state", ""))
        # accFillSz is the order's accumulated fill; fillSz is only its last fill.
        filled_qty = self._to_base_units(
            order_data["instType"], inst_id, Decimal(order_data["accFillSz"])
        )

        avg_price_str = order_data.get("avgPx", "")
        avg_price = Decimal(avg_price_str) if avg_price_str else None

        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=exchange_order_id,
            status=status,
            filled_quantity=filled_qty,
            average_fill_price=avg_price,
        )

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]:
        """Look up an order by clOrdId cold, for startup in-flight recovery: unlike
        ``get_order_status`` this needs no prior ``_track_venue_order``/``_track_unknown_order``
        call, so it also resolves a clOrdId a PREVIOUS process minted that this instance never
        submitted or tracked.

        Returns None only for the definitive case; an ambiguous lookup raises
        ``OrderStateUnknownError``.

        A found order is also recorded via ``_track_venue_order`` — exactly
        what a normal submission does on acceptance — so this instance's
        ``get_fills`` / ``get_order_status`` / ``cancel_order`` (all keyed by
        client order id, via ``_order_id_map``) work for the rest of this
        order's life, not only this one cold lookup.
        """
        inst_id = self._instrument_to_inst_id(instrument_id)
        row = self._find_order_by_client_id(
            inst_id, client_order_id, "startup recovery", OKX_READ_LANE_BUDGET.total_seconds
        )
        if row is None:
            return None
        exchange_order_id = row.get("ordId", "")
        if exchange_order_id:
            self._track_venue_order(client_order_id, exchange_order_id, inst_id)
        inst_type = row.get("instType", "")
        venue_sz = row.get("sz")
        quantity = (
            self._to_base_units(inst_type, inst_id, Decimal(venue_sz)) if venue_sz else Decimal("0")
        )
        px = row.get("px")
        return RecoveredVenueOrder(
            exchange_order_id=exchange_order_id,
            instrument_id=instrument_id,
            side=row.get("side", ""),
            quantity=quantity,
            limit_price=Decimal(px) if px else None,
            status=self._map_okx_status(row.get("state", "")),
            filled_quantity=self._to_base_units(inst_type, inst_id, Decimal(row["accFillSz"])),
        )

    def get_positions(self) -> Dict[str, VenuePosition]:
        """Current spot balances and derivative (SWAP, FUTURES) positions as one typed result.

        Spot rows have ``entry_price`` and ``mark_price`` None (no cost basis for a raw balance).
        Each spot instrument asked for so far shows its coin's whole balance; a coin none of them
        trades shows as its USDT pair.
        Derivative rows (``okx_perp:`` / ``okx_futures:``) carry real prices, and quantity is
        already converted from contracts to base units with ``ctVal``.

        A failure is never reported as "the account is flat" (``{}``): credential verification and
        reconciliation would read it as success or drift.

        Raises:
            OKXAuthenticationError: the venue rejected the credential.
            OKXApiError: a business-level failure (50013, 50001, 50026), which OKX returns as
                HTTP 200 with a top-level code.
            requests.exceptions.RequestException: the venue was never reached (refused, timeout,
                TLS, proxy error, or a 407 whose body is not JSON).
        """
        positions: Dict[str, VenuePosition] = {}
        with self._lock:
            spot = sorted(self._spot_instruments)

        for currency, balance in self._spot_balances().items():
            traded = [i for i in spot if _base_coin(i) == currency]
            if balance <= 0 or (currency == OKX_SPOT_QUOTE_CCY and not traded):
                continue
            for instrument_id in traded or [f"okx_spot:{currency}-{OKX_SPOT_QUOTE_CCY}"]:
                positions[instrument_id] = VenuePosition(
                    instrument_id=instrument_id,
                    quantity=balance,
                    entry_price=None,
                    mark_price=None,
                )

        for inst_type in DERIVATIVE_INST_TYPES:
            perp_response = self._get(
                "/api/v5/account/positions",
                params={"instType": inst_type},
            )
            perp_data = perp_response.json()

            if perp_data.get("code", "") != OKX_CODE_SUCCESS:
                # Symmetric with the balance query above, and for a sharper
                # reason: this feeds reconcile_perp_positions, the default
                # startup reconciler for every OKX live engine, which reads a
                # falsy result as "no existing perpetual positions". Returning
                # {} for a business-level failure (50013 system busy, 50001,
                # 50026 — all delivered over HTTP 200, so no exception is
                # involved) seeded a flat book while real perpetual exposure was
                # open, and the engine traded against a phantom position set.
                raise OKXApiError(
                    f"perpetual positions query returned code {perp_data.get('code', '')}: "
                    f"{perp_data.get('msg', '')}"
                )

            # A success answer without ``data``, or a row without ``instId``/``pos``, raises:
            # startup reads an instrument missing from the result as a flat venue.
            for pos in perp_data["data"]:
                mgn_mode = pos.get("mgnMode")
                if mgn_mode not in (None, "", "cross"):
                    continue
                inst_id = pos["instId"]
                pos_qty = _signed_contracts(pos)

                # Skip flat positions
                if pos_qty == 0:
                    continue

                # Contracts to base units: callers never see contract units.
                try:
                    contract_value = self._get_instrument_info(inst_id, inst_type)["ctVal"]
                except OkxCoinMarginedContractError:
                    # The customer's own: no engine can open one here.
                    logger.info("okx_coin_margined_position_left_out", extra={"inst_id": inst_id})
                    continue

                avg_px_str = pos.get("avgPx", "")
                last_str = pos.get("last", "")

                # A non-flat position needs a genuine (positive) entry AND mark
                # price to have a usable cost basis. Validating the STRING shape
                # (empty vs non-empty) is not enough — a venue-reported "0" is a
                # non-empty string that parses cleanly to a fabricated zero
                # price, and substituting/accepting Decimal("0") here would make
                # reconcile_perp_positions's entry_price is None filter
                # (the only thing standing between a real position and one
                # seeded with a fabricated cost basis) silently miss it:
                # unrealized_pnl = qty * (mark_price - entry_price) books the
                # entire notional as profit or loss, distorting live equity at
                # startup. Parse first, then validate the PARSED value — this is
                # also what VenuePosition.__post_init__ enforces as the
                # single-source-of-truth backstop for every producer, not just
                # this one.
                try:
                    entry_price = Decimal(avg_px_str)
                    current_price = Decimal(last_str)
                except InvalidOperation as exc:
                    raise OKXApiError(
                        f"perpetual position for {inst_id} has an unparseable "
                        f"avgPx={avg_px_str!r} or last={last_str!r}"
                    ) from exc
                if entry_price <= 0 or current_price <= 0:
                    raise OKXApiError(
                        f"perpetual position for {inst_id} reports a non-positive "
                        f"price (avgPx={avg_px_str!r}, last={last_str!r}) — no "
                        "usable cost basis"
                    )

                instrument_id = f"{OKX_INST_TYPE_PREFIX[inst_type]}:{inst_id}"
                if instrument_id in positions:
                    raise OKXPositionModeError(
                        f"Your OKX account returned more than one cross position for {inst_id}. "
                        "Switch your OKX account to one-way (net) mode before starting this bot."
                    )
                positions[instrument_id] = VenuePosition(
                    instrument_id=instrument_id,
                    quantity=pos_qty * contract_value,
                    entry_price=entry_price,
                    mark_price=current_price,
                )

        return positions

    def get_spot_holdings(self, instrument_ids: Iterable[str]) -> Dict[str, OkxSpotHolding]:
        """Base-currency balance of each ``okx_spot`` instrument, for startup seeding.

        Only the BASE currency of the given spot instruments is read: the quote
        currency and coins the engine does not trade never become positions. Free and
        frozen coins come from one answer: between two reads an order can end, and its
        coins would be in neither.

        Cost basis: OKX's account balance carries no reliable per-position spot
        cost (``accAvgPx``/``openAvgPx`` are only populated in some account
        modes), so ``price`` is the ticker's last trade price at startup and is
        used as both entry and mark — the quantity is recovered, PnL history is
        reset (logged). A balance below the instrument's ``minSz`` cannot be
        sold and is treated as flat (logged).

        Raises:
            OKXApiError / requests.exceptions.RequestException: any failed
                balance, instrument, or ticker read — never read as flat.
        """
        spot = [
            (instrument_id, parse_instrument_id(instrument_id)[2])
            for instrument_id in instrument_ids
            if parse_instrument_id(instrument_id)[1] == OKX_INST_TYPE_SPOT
        ]
        if not spot:
            return {}
        base_ccys = [inst_id.split("-")[0] for _, inst_id in spot]
        shared = sorted({ccy for ccy in base_ccys if base_ccys.count(ccy) > 1})
        if shared:
            # One account balance cannot be attributed to two pairs; seeding it
            # into each would double the believed holding.
            raise ValueError(
                f"spot instruments share base currency {shared}; their balance "
                "cannot be reconciled per instrument"
            )
        free, frozen = self._coin_balances(base_ccys)
        for coin in free:
            if free[coin] < 0 or frozen[coin] < 0:
                raise OKXApiError(
                    f"spot balance for {coin!r} is negative (availBal={free[coin]}, "
                    f"frozenBal={frozen[coin]})"
                )
        holdings: Dict[str, OkxSpotHolding] = {}
        for instrument_id, inst_id in spot:
            base_ccy = inst_id.split("-")[0]
            # OKX omits zero-balance currencies from ``details``, so absent is a
            # genuine zero (a failed read already raised in _spot_balances).
            quantity = free.get(base_ccy, Decimal("0"))
            locked = frozen.get(base_ccy, Decimal("0"))
            min_sz = self._get_instrument_info(inst_id, OKX_INST_TYPE_SPOT)["minSz"]
            if 0 < quantity < min_sz:
                logger.warning(
                    "live_startup_spot_dust_treated_as_flat",
                    extra={
                        "instrument_id": instrument_id,
                        "balance": str(quantity),
                        "min_sz": str(min_sz),
                    },
                )
                quantity = Decimal("0")
            # A flat instrument is still returned (quantity 0, with a price): a
            # recovered snapshot position the venue no longer holds must be
            # closed by the caller, not left standing.
            price = self._spot_last_price(inst_id)
            if quantity > 0:
                logger.warning(
                    "live_startup_spot_balance_recovered_pnl_reset",
                    extra={
                        "instrument_id": instrument_id,
                        "quantity": str(quantity),
                        "cost_basis_price": str(price),
                    },
                )
            holdings[instrument_id] = OkxSpotHolding(quantity, locked, price)
        return holdings

    def total_position(self, instrument_id: str) -> Decimal | None:
        """Spot units held, ``availBal`` plus ``frozenBal`` (what open orders lock). ``None`` for
        a derivative: an open order does not change its position."""
        _, inst_type, inst_id = parse_instrument_id(instrument_id)
        if inst_type in DERIVATIVE_INST_TYPES:
            return None
        base = inst_id.split("-")[0]
        details = [detail for detail in self._balance_details() if detail["ccy"] == base]
        amounts = [_detail_amounts(details, field) for field in ("availBal", "frozenBal")]
        return sum((amount.get(base, Decimal("0")) for amount in amounts), Decimal("0"))

    def _spot_balances(self) -> Dict[str, Decimal]:
        """Every currency's ``availBal`` from the account balance, by ``ccy``."""
        return _detail_amounts(self._balance_details(), "availBal")

    def _balance_details(self) -> list[Dict[str, str]]:
        balance_data = self._get(OKX_BALANCE_PATH).json()
        if balance_data.get("code", "") != OKX_CODE_SUCCESS:
            # OKX answers HTTP 200 for everything, so a business-level
            # failure (50013 system busy, 50001 service unavailable, 50026
            # system error) arrives here rather than as an HTTP error.
            # Returning {} made it indistinguishable from a flat account —
            # the one that let credential verification report a REVOKED key
            # as valid and approve a live launch.
            raise OKXApiError(
                f"balance query returned code {balance_data.get('code', '')}: "
                f"{balance_data.get('msg', '')}"
            )
        # Startup reads a currency missing from the result as a flat venue, so a success answer
        # without its one account row raises.
        balance_results = balance_data["data"]
        if len(balance_results) != 1:
            raise OKXApiError(
                f"balance query returned {len(balance_results)} account rows, expected 1"
            )
        return balance_results[0]["details"]

    def read_account_snapshot(self) -> AccountSnapshot:
        """The account's own equity and gross exposure in USD, read now (ceiling option B).

        Raises:
            OKXApiError: a non-success code, or no single account row.
            InvalidOperation, KeyError: a missing or unparseable field, never read as zero.
        """
        (account,) = self._success_rows(OKX_BALANCE_PATH)
        gross = sum(
            (
                abs(Decimal(detail["eqUsd"]))
                for detail in account["details"]
                if detail["ccy"] != OKX_SPOT_QUOTE_CCY
            ),
            Decimal("0"),
        )
        for inst_type in DERIVATIVE_INST_TYPES:
            for position in self._success_rows(OKX_POSITIONS_PATH, {"instType": inst_type}):
                gross += abs(Decimal(position["notionalUsd"]))
        return AccountSnapshot(equity=Decimal(account["totalEq"]), gross_exposure=gross)

    def _success_rows(
        self, path: str, params: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """The ``data`` rows of a successful GET; OKX answers HTTP 200 for a business failure,
        so the top-level ``code`` is checked."""
        body = self._get(path, params=params).json()
        if body["code"] != OKX_CODE_SUCCESS:
            raise OKXApiError(f"{path} returned code {body['code']}: {body['msg']}")
        rows: List[Dict[str, Any]] = body["data"]
        return rows

    def _spot_last_price(self, inst_id: str) -> Decimal:
        """Last trade price for a spot instId; raises rather than guess one."""
        data = self._get(OKX_TICKER_PATH, params={"instId": inst_id}).json()
        if data.get("code", "") != OKX_CODE_SUCCESS:
            raise OKXApiError(
                f"ticker query for {inst_id} returned code {data.get('code', '')}: "
                f"{data.get('msg', '')}"
            )
        results = data.get("data") or [{}]
        row = results[0]
        self._cache_ticker_bbo(inst_id, row)
        last_str = row.get("last", "")
        try:
            price = Decimal(last_str)
            usable = price.is_finite() and price > 0
        except InvalidOperation:
            usable = False
        if not usable:
            raise OKXApiError(f"ticker for {inst_id} has no usable last price (last={last_str!r})")
        return price

    def _cache_ticker_bbo(self, inst_id: str, row: Mapping[str, Any]) -> None:
        """Record bidPx/askPx from an already-fetched ticker response without blocking."""
        best_bid = _parse_positive_decimal(row.get("bidPx"))
        best_ask = _parse_positive_decimal(row.get("askPx"))
        if best_bid is None and best_ask is None:
            return
        quote_as_of = _parse_okx_ms_timestamp(row.get("ts")) or datetime.now(timezone.utc)
        with self._lock:
            self._ticker_bbo[inst_id] = (best_bid, best_ask, quote_as_of)

    def get_fills(self, order_id: str) -> List[Fill]:
        """Get all fills for a specific order from OKX, paging past the 100-fill page cap.

        Args:
            order_id: Internal order ID

        Raises:
            OKXApiError: If OKX cannot answer, pagination fails to advance or exceeds the
                page cap, or a fill cannot be parsed. An empty list would read as "not
                filled", which on a money path is a different, wrong answer.
        """
        with self._lock:
            exchange_order_id = self._order_id_map.get(order_id)

        if exchange_order_id is None:
            # Unknown here is not "no fills": the order may have filled at OKX.
            raise OKXApiError(f"Cannot get fills for order {order_id}: not tracked")

        fills: List[Fill] = []
        seen_trade_ids: set[str] = set()
        seen_cursors: set[str] = set()
        params: Dict[str, str] = {
            "ordId": exchange_order_id,
            "limit": str(OKX_FILLS_PAGE_LIMIT),
        }

        for _ in range(OKX_FILLS_MAX_PAGES):
            page = self._fetch_fills_page(order_id, params)
            for raw_fill in page:
                trade_id = raw_fill.get("tradeId")
                if isinstance(trade_id, str) and trade_id:
                    if trade_id in seen_trade_ids:
                        continue
                    seen_trade_ids.add(trade_id)
                fills.append(self._parse_fill(raw_fill, order_id))
            if len(page) < OKX_FILLS_PAGE_LIMIT:
                return fills
            cursor = page[-1].get("billId")
            if not isinstance(cursor, str) or not cursor.strip():
                raise OKXApiError(
                    f"OKX fills page for order {order_id} lacks a usable billId cursor"
                )
            if cursor in seen_cursors:
                raise OKXApiError(
                    f"OKX fills pagination for order {order_id} repeated billId cursor {cursor!r}"
                )
            seen_cursors.add(cursor)
            params = {
                "ordId": exchange_order_id,
                "limit": str(OKX_FILLS_PAGE_LIMIT),
                "after": cursor,
            }

        raise OKXApiError(
            f"OKX fills pagination for order {order_id} exceeded {OKX_FILLS_MAX_PAGES} pages"
        )

    def _fetch_fills_page(self, order_id: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
        try:
            response = self._get(OKX_FILLS_PATH, params=params)
        except (OkxGatewayTransportError, requests.exceptions.RequestException) as e:
            raise OKXApiError(f"HTTP error getting fills for order {order_id}: {e}") from e

        data = response.json()
        code = data.get("code", "")
        if code != OKX_CODE_SUCCESS:
            raise OKXApiError(
                f"Failed to get fills for order {order_id}: {data.get('msg', '')}",
                code=code,
            )

        # A success response always carries "data"; its absence is malformed, not "no fills".
        if "data" not in data:
            raise OKXApiError(f"OKX fills response for order {order_id} has no data: {data}")
        page = data["data"]
        if not isinstance(page, list):
            raise OKXApiError(f"OKX fills response for order {order_id} has invalid data: {data}")
        return page

    def _fetch_instrument_info(self, okx_inst_id: str, inst_type: str) -> Dict[str, Decimal]:
        """Fetch instrument metadata from OKX public API (no auth required).

        Raises:
            OkxInstrumentNotListedError: OKX answered and knows no such instrument.
            OKXApiError: any other error answer; it says nothing about the instrument.
        """
        response = self._request(
            "GET",
            "/api/v5/public/instruments",
            params={"instType": inst_type, "instId": okx_inst_id},
            retry_ambiguous=True,
        )
        data = response.json()
        code = data["code"]
        if code not in (OKX_CODE_SUCCESS, OKX_CODE_INVALID_INSTRUMENT):
            raise OKXApiError(
                f"instrument query for {okx_inst_id} returned code {code}: {data['msg']}", code=code
            )
        results = data.get("data", [])
        if not results:
            raise OkxInstrumentNotListedError(
                f"Instrument not found in OKX public info: {okx_inst_id}"
            )
        info = results[0]
        normalised = {
            "lotSz": Decimal(info["lotSz"]),
            "minSz": Decimal(info["minSz"]),
            "tickSz": Decimal(info["tickSz"]),
        }
        if inst_type in DERIVATIVE_INST_TYPES:
            # An inverse contract's ``ctVal`` is USD, so the base-unit conversion below would
            # trade and book dollars as coins.
            if info["ctType"] != "linear":
                raise OkxCoinMarginedContractError(
                    f"{okx_inst_id} is a {info['ctType']} contract; only linear (coin-sized) "
                    "contracts are supported"
                )
            if "ctVal" not in info or "ctMult" not in info:
                raise OKXApiError(f"instrument {okx_inst_id} is missing required ctVal or ctMult")
            ct_val = _parse_positive_venue_decimal(info["ctVal"], okx_inst_id, "ctVal")
            ct_mult = _parse_positive_venue_decimal(info["ctMult"], okx_inst_id, "ctMult")
            try:
                product = ct_val * ct_mult
            except (InvalidOperation, Overflow, Underflow) as exc:
                raise OKXApiError(
                    f"instrument {okx_inst_id} ctVal*ctMult failed "
                    f"(ctVal={ct_val}, ctMult={ct_mult})"
                ) from exc
            if not product.is_finite() or product <= 0:
                raise OKXApiError(
                    f"instrument {okx_inst_id} ctVal*ctMult underflowed or is non-finite "
                    f"(ctVal={ct_val}, ctMult={ct_mult}, product={product})"
                )
            normalised["ctVal"] = product
        return normalised

    def _get_instrument_info(self, okx_inst_id: str, inst_type: str) -> Dict[str, Decimal]:
        """Get instrument metadata with lazy caching."""
        if okx_inst_id not in self._instrument_info_cache:
            self._instrument_info_cache[okx_inst_id] = self._fetch_instrument_info(
                okx_inst_id, inst_type
            )
        return self._instrument_info_cache[okx_inst_id]

    def _to_contracts(
        self,
        base_qty: Decimal,
        ct_val: Decimal,
        lot_sz: Decimal,
    ) -> Decimal:
        """Convert a base-currency quantity to OKX SWAP contracts (``sz``), FLOORED to ``lot_sz``
        (never rounded up into a larger order). ``ct_val`` is base units per contract.
        """
        qty = _require_decimal(base_qty, "base_qty", allow_zero=True)
        ct = _require_decimal(ct_val, "ct_val", allow_zero=False)
        lot = _require_decimal(lot_sz, "lot_sz", allow_zero=False)
        step_digits = len(ct.as_tuple().digits) + len(lot.as_tuple().digits)
        prec = max(28, len(qty.as_tuple().digits), step_digits) + 16
        try:
            with localcontext() as ctx:
                ctx.prec = prec
                ctx.rounding = ROUND_FLOOR
                step_base = ct * lot
                if not step_base.is_finite() or step_base <= 0:
                    raise ValueError(
                        f"Contract lot step ct_val*lot_sz underflowed or is non-finite "
                        f"(ct_val={ct}, lot_sz={lot})"
                    )
                lots = (qty / step_base).to_integral_value(rounding=ROUND_FLOOR)
                ctx.prec = max(prec, len(lots.as_tuple().digits) + len(lot.as_tuple().digits) + 8)
                result = lots * lot
            with localcontext() as verify_ctx:
                verify_ctx.prec = (
                    max(28, len(result.as_tuple().digits) + len(ct.as_tuple().digits)) + 8
                )
                verify_ctx.rounding = ROUND_CEILING
                executed_base = result * ct
        except (InvalidOperation, Overflow, Underflow, DivisionByZero) as exc:
            raise ValueError(
                f"Cannot convert base_qty={qty} to contracts (ct_val={ct}, lot_sz={lot})"
            ) from exc
        if not result.is_finite() or result < 0 or executed_base > qty:
            raise ValueError(
                f"Converted contracts {result} violates bounds for base_qty={qty} "
                f"(ct_val={ct}, lot_sz={lot})"
            )
        return result

    def _spot_size(self, order: Order, inst_id: str) -> Decimal:
        """The size to send: a reduce-only sell takes at most the coins no other open order locks,
        because OKX refuses the whole order over that. An unread balance caps nothing, and neither
        does one too small to sell from: OKX then refuses the order and the owner hears of it."""
        info = self._get_instrument_info(inst_id, OKX_INST_TYPE_SPOT)
        lot_sz, min_sz = info["lotSz"], info["minSz"]
        quantity = _floor_to_lot(abs(order.quantity), lot_sz)
        if not (order.reduce_only and order.side == "sell"):
            return quantity
        try:
            free = self._spot_balances().get(inst_id.split("-")[0], Decimal("0"))
        except _PRE_SEND_READ_FAILURES as exc:
            logger.warning(
                "okx_exit_sent_uncapped_balance_unread",
                extra={"inst_id": inst_id, "error_type": type(exc).__name__},
            )
        else:
            sellable = min(quantity, _floor_to_lot(free, lot_sz))
            if sellable >= min_sz:
                quantity = sellable
        return quantity

    def _build_order_payload(
        self,
        order: Order,
        inst_id: str,
    ) -> Dict[str, Any]:
        """Build the OKX create-order JSON payload.

        For spot:
            - tdMode: "cash"
            - Market orders: tgtCcy=base_ccy, sz in base currency
        For perpetual futures (SWAP/FUTURES):
            - tdMode: "cross" (cross-margin mode)
            - sz is in contracts (NOT base currency); tgtCcy not applicable
            - Long = buy, Short = sell
        """
        inst_type = self._get_instrument_type(order.instrument_id)
        is_derivatives = inst_type in DERIVATIVE_INST_TYPES

        td_mode = OKX_TD_MODE_CROSS if is_derivatives else OKX_TD_MODE_CASH

        info = self._get_instrument_info(inst_id, inst_type)
        lot_sz = info["lotSz"]
        min_sz = info["minSz"]
        if is_derivatives:
            ct_val = info["ctVal"]
            sz = self._to_contracts(abs(order.quantity), ct_val, lot_sz)
            if sz < min_sz:
                raise ValueError(
                    f"Order too small: {sz} contracts < minSz {min_sz} for {inst_id} "
                    f"(base_qty={abs(order.quantity)}, ctVal={ct_val})"
                )
        else:
            sz = self._spot_size(order, inst_id)
            if sz < min_sz:
                raise ValueError(
                    f"Order too small: {sz} < minSz {min_sz} for {inst_id} "
                    f"(base_qty={abs(order.quantity)}, lotSz={lot_sz})"
                )

        payload: Dict[str, Any] = {
            "instId": inst_id,
            "tdMode": td_mode,
            "side": order.side,
            "ordType": order.order_type.value,
            # Plain notation: str(Decimal) switches to scientific below 1e-6.
            "sz": format(sz, "f"),
            "clOrdId": order.order_id,
        }

        if is_derivatives and order.reduce_only:
            # Exchange-side guarantee that an exit can never open or flip a
            # position. OKX supports it only for derivatives in net mode.
            payload["reduceOnly"] = True

        if order.order_type == SignalOrderType.MARKET and not is_derivatives:
            # SPOT market orders: sz is in base currency, specify with tgtCcy
            payload["tgtCcy"] = "base_ccy"
        elif order.order_type == SignalOrderType.LIMIT:
            if order.limit_price is None:
                raise ValueError("Limit order requires limit_price")
            tick_sz = info["tickSz"]
            px = limit_price_on_tick(order.limit_price, tick_sz, order.side)
            if px <= 0:
                raise ValueError(
                    f"Limit price {order.limit_price} rounds to {px} at tickSz {tick_sz} "
                    f"for {inst_id}"
                )
            payload["px"] = format(px, "f")

        return payload

    def _instrument_to_inst_id(self, instrument_id: str) -> str:
        """The OKX instId. Remembers a spot instrument for ``get_positions``."""
        try:
            provider, inst_type, okx_inst_id = parse_instrument_id(instrument_id)
        except ValueError as exc:
            raise ValueError(
                f"Invalid instrument format: {instrument_id}. "
                "Must be 'okx_spot:INST-ID', 'okx_perp:INST-ID-SWAP', "
                "or 'okx_futures:INST-ID-DATE'"
            ) from exc
        if inst_type == OKX_INST_TYPE_SPOT:
            with self._lock:
                self._spot_instruments.add(instrument_id)
        return okx_inst_id

    def _get_instrument_type(self, instrument_id: str) -> str:
        """Get OKX instrument type from internal instrument ID."""
        try:
            provider, inst_type, okx_inst_id = parse_instrument_id(instrument_id)
            return inst_type
        except ValueError as exc:
            raise ValueError(
                f"Invalid instrument format: {instrument_id}. "
                "Must be 'okx_spot:INST-ID', 'okx_perp:INST-ID-SWAP', "
                "or 'okx_futures:INST-ID-DATE'"
            ) from exc

    def _map_okx_status(self, okx_state: str) -> OrderStatus:
        """Map OKX order state string to our internal OrderStatus.

        Raises:
            ValueError: On any other state. Reading an unknown state as PENDING
                would hide a venue change behind a plausible answer.
        """
        status_map = {
            "live": OrderStatus.OPEN,
            "partially_filled": OrderStatus.PARTIALLY_FILLED,
            "filled": OrderStatus.FILLED,
            "canceled": OrderStatus.CANCELLED,
            "mmp_canceled": OrderStatus.CANCELLED,
        }
        status = status_map.get(okx_state)
        if status is None:
            raise ValueError(f"Unknown OKX order state: {okx_state!r}")
        return status

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """Smallest holding ``get_positions`` can report; this venue reports all of them."""
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        """No evidenced position precision gap for this venue: compare strictly."""
        return Decimal("0")

    def order_step(self, instrument_id: str) -> Decimal:
        """One order step of the instrument: ``lotSz`` (multiplied by ``ctVal`` for derivatives)."""
        _, inst_type, inst_id = parse_instrument_id(instrument_id)
        info = self._get_instrument_info(inst_id, inst_type)
        return self._to_base_units(inst_type, inst_id, info["lotSz"])

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """OKX limit orders carry no time-in-force field: ``ordType=limit`` rests until
        cancelled."""
        return ProposalTimeInForce.GTC

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """Base-unit size below which no order can be placed: the larger of one lot (a remainder
        below it floors to nothing) and ``minSz`` (an order under it is refused, and on spot
        ``minSz`` can exceed ``lotSz``)."""
        _, inst_type, inst_id = parse_instrument_id(instrument_id)
        info = self._get_instrument_info(inst_id, inst_type)
        return self._to_base_units(inst_type, inst_id, max(info["lotSz"], info["minSz"]))

    def _to_base_units(self, inst_type: str, inst_id: str, venue_size: Decimal) -> Decimal:
        """Convert a size OKX reports back into the engine's base units.

        Raises:
            OKXApiError: On an instType this adapter does not trade.
        SWAP/FUTURES sizes are contracts; spot sizes are already base units.
        """
        if inst_type not in OKX_INST_TYPE_PREFIX:
            raise OKXApiError(f"Unsupported OKX instType {inst_type!r} for {inst_id}")
        if inst_type == OKX_INST_TYPE_SPOT:
            return venue_size
        return venue_size * self._get_instrument_info(inst_id, inst_type)["ctVal"]

    def _parse_fill(self, raw_fill: Dict[str, Any], order_id: str) -> Fill:
        """Parse an OKX fill response into our Fill dataclass.

        Raises:
            OKXApiError: If a required field is missing or empty, the instType
                is unsupported, or a value cannot be parsed.
        """
        missing = [f for f in OKX_FILL_REQUIRED_FIELDS if raw_fill.get(f) in (None, "")]
        if missing:
            raise OKXApiError(f"OKX fill for order {order_id} lacks {missing}: {raw_fill}")

        inst_id = raw_fill["instId"]
        inst_type = raw_fill["instType"]
        try:
            timestamp = datetime.fromtimestamp(int(raw_fill["ts"]) / 1000.0, tz=timezone.utc)
            venue_size = Decimal(raw_fill["fillSz"])
            price = Decimal(raw_fill["fillPx"])
            fees = abs(Decimal(raw_fill["fee"]))
        except (InvalidOperation, ValueError) as e:
            raise OKXApiError(f"Unparseable OKX fill for order {order_id}: {raw_fill}") from e

        # inst_id is always "BASE-QUOTE" or "BASE-QUOTE-SWAP"/"...-FUTURES"
        # (see module docstrings above): the quote/settlement currency is
        # always the second hyphen-separated segment. A fee charged in any
        # other currency (e.g. OKX spot fee-token or base-currency fees)
        # cannot be summed into a quote-currency total without a conversion
        # rate this adapter has no business guessing, so it is a hard error
        # rather than a silent, wrong sum.
        base_ccy, quote_ccy = inst_id.split("-")[:2]
        fee_ccy = raw_fill["feeCcy"]
        base_fee = Decimal("0")
        # A spot buy is charged in the coin bought (OKX's default ``feeType``): the account
        # receives that much less than it bought, and the fee's quote value is at the fill price.
        # A base-currency rebate (positive ``fee``) is not handled and raises with the rest.
        if (
            inst_type == OKX_INST_TYPE_SPOT
            and fee_ccy == base_ccy
            and Decimal(raw_fill["fee"]) <= 0
        ):
            base_fee, fees = fees, fees * price
        elif fee_ccy != quote_ccy:
            raise OKXApiError(
                f"OKX fill {raw_fill['tradeId']} for order {order_id} ({inst_id}) charged its "
                f"fee in {fee_ccy!r}, not the quote currency {quote_ccy!r}; refusing to sum it "
                "into a quote-currency fee total"
            )

        quantity = self._to_base_units(inst_type, inst_id, venue_size)
        raw_exec_type = raw_fill.get("execType")
        if raw_exec_type == "M":
            is_maker: Optional[bool] = True
        elif raw_exec_type == "T":
            is_maker = False
        else:
            is_maker = None
        return Fill(
            fill_id=raw_fill["tradeId"],
            order_id=order_id,
            instrument_id=f"{OKX_INST_TYPE_PREFIX[inst_type]}:{inst_id}",
            timestamp=timestamp,
            quantity=quantity,
            price=price,
            fees=fees,
            base_fee=base_fee,
            is_maker=is_maker,
        )

    def _get(
        self,
        path: str,
        params: Optional[Dict[str, str]] = None,
    ) -> requests.Response | _GatewayJsonResponse:
        """Make a GET request to the OKX API (authenticated unless ``path`` is public)."""
        if path not in OKX_PUBLIC_GET_PATHS and self._mutation_gateway is None:
            require_unmanaged_okx_direct_signing("OKXExchangeAdapter._get")
        # GETs are idempotent: retrying an ambiguous failure is safe.
        return self._request("GET", path, params=params, retry_ambiguous=True)

    def _post(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> requests.Response:
        """Make an authenticated POST request to the OKX API."""
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._post", reason="direct_post_blocked_with_gateway"
            )
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter._post")
        # Only cancel-order posts through here. A cancel is idempotent: a repeat is
        # refused as already cancelled. Place-order calls _request directly with
        # retry_ambiguous=False.
        response = self._request("POST", path, json_body=json_body, retry_ambiguous=True)
        if isinstance(response, _GatewayJsonResponse):
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._post", reason="gateway_mode_no_local_signing"
            )
        return response

    def _post_direct(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        *,
        retry_ambiguous: bool,
    ) -> requests.Response:
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._post_direct", reason="direct_post_blocked_with_gateway"
            )
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter._post_direct")
        request = _okx_request(self._base_url, "POST", path, None, json_body)
        if not retry_ambiguous:
            self._rate_limiter.acquire()
            return self._exchange(
                self._session,
                request,
                retry_ambiguous=False,
                timeout=OKX_REQUEST_TIMEOUT,
                pause=time.sleep,
            )
        started = time.monotonic()
        self._rate_limiter.acquire()
        return self._reads.call(
            partial(self._read_exchange, request),
            OKX_READ_LANE_BUDGET.total_seconds - (time.monotonic() - started),
        )

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        *,
        retry_ambiguous: bool,
    ) -> requests.Response | _GatewayJsonResponse:
        """Make an HTTP request with rate limiting and retry.

        ``retry_ambiguous=False`` raises on the first timeout, connection error,
        or 5xx instead of retrying. Use it for non-idempotent requests (placing
        an order): the venue may have acted before the failure, so the caller
        has to find out what happened rather than re-send. It is also the place
        lane: that call runs on the long-lived session and is never abandoned.
        Every other call (``retry_ambiguous=True``) is a bounded read: the whole
        retry loop runs in one ``BoundedCaller`` worker and the caller waits at
        most ``OKX_READ_LANE_TOTAL_SECONDS``.

        The read lane retries on HTTP 5xx, network/timeout errors and the OKX rate
        limit code (50011). The place lane retries nothing: a throttled place-order
        answer is returned for the caller to settle by clOrdId.

        Raises:
            OKXRateLimitError: On persistent rate limiting
            OKXAuthenticationError: On auth failure
            OKXApiError: On other API errors
            requests.exceptions.Timeout: A read did not finish within its budget
            requests.exceptions.ConnectionError: The read lane is saturated
        Authentication, insufficient-funds, invalid-instrument and other 4xx errors are not retried.
        """
        if method != "GET":
            if self._mutation_gateway is not None:
                raise ManagedEnvSigningDeniedError(
                    "OKXExchangeAdapter._request", reason="direct_post_blocked_with_gateway"
                )
            require_unmanaged_okx_direct_signing("OKXExchangeAdapter._request")
            return self._post_direct(path, json_body=json_body, retry_ambiguous=retry_ambiguous)
        request = _okx_request(self._base_url, method, path, params, json_body)
        if not retry_ambiguous:
            if path not in OKX_PUBLIC_GET_PATHS:
                if self._mutation_gateway is not None:
                    raise ManagedEnvSigningDeniedError(
                        "OKXExchangeAdapter._request", reason="gateway_mode_no_local_signing"
                    )
                require_unmanaged_okx_direct_signing("OKXExchangeAdapter._request")
            self._rate_limiter.acquire()
            return self._exchange(
                self._session,
                request,
                retry_ambiguous=False,
                timeout=OKX_REQUEST_TIMEOUT,
                pause=time.sleep,
            )
        return self._read(request, OKX_READ_LANE_BUDGET.total_seconds)

    def _read(self, request: OkxRequest, budget: float) -> requests.Response | _GatewayJsonResponse:
        """One read-lane call; the rate-limiter wait counts against ``budget`` seconds."""
        path = urlsplit(request.request_path).path
        if request.method == "GET" and path in OKX_PUBLIC_GET_PATHS:
            started = time.monotonic()
            self._rate_limiter.acquire()
            return self._reads.call(
                partial(self._read_exchange, request),
                budget - (time.monotonic() - started),
            )
        if self._mutation_gateway is not None:
            return self._read_via_gateway(request, path)
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter._read")
        started = time.monotonic()
        self._rate_limiter.acquire()
        return self._reads.call(
            partial(self._read_exchange, request),
            budget - (time.monotonic() - started),
        )

    def _read_via_gateway(self, request: OkxRequest, path: str) -> _GatewayJsonResponse:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._read_via_gateway", reason="gateway_missing"
            )
        kind = OKX_PATH_TO_READ_KIND.get(path)
        if kind is None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._read_via_gateway", reason="disallowed_read_path"
            )
        query = urlsplit(request.request_path).query
        params = dict(parse_qsl(query, keep_blank_values=True)) if query else {}
        self._rate_limiter.acquire()
        reply = gateway.read(
            OkxGatewayReadRequest(kind=kind, params=params, simulated=self._simulated)
        )
        top_code = reply.payload.get("code", "0")
        if isinstance(top_code, str) and top_code in OKX_AUTH_ERROR_CODES:
            msg = scrub_telemetry_text(str(reply.payload.get("msg", ""))) or ""
            raise OKXAuthenticationError(
                f"Authentication failed (OKX error {top_code}): {msg}",
                code=top_code,
            )
        return _GatewayJsonResponse(reply.payload)

    def _read_exchange(
        self,
        request: OkxRequest,
        abandonment: CallAbandonment,
    ) -> requests.Response:
        """One bounded read inside a worker, on a session whose sockets abandonment shuts."""
        timeout = (OKX_READ_LANE_BUDGET.connect_seconds, OKX_READ_LANE_BUDGET.read_seconds)
        if self._read_session_override is not None:
            return self._exchange(
                self._read_session_override,
                request,
                retry_ambiguous=True,
                timeout=timeout,
                pause=abandonment.pause,
            )
        with requests.Session() as session:
            transport = AbandonableHTTPAdapter(abandonment)
            session.mount("https://", transport)
            session.mount("http://", transport)
            return self._exchange(
                session,
                request,
                retry_ambiguous=True,
                timeout=timeout,
                pause=abandonment.pause,
            )

    def _require_direct_signing_allowed(self, caller: str) -> None:
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(caller, reason="gateway_mode_no_local_signing")
        require_unmanaged_okx_direct_signing(caller)

    @staticmethod
    def _handle_okx_rate_limit(
        data: Mapping[str, Any],
        attempt: int,
        retry_ambiguous: bool,
        pause: Callable[[float], None],
    ) -> bool:
        if data.get("code", "0") != OKX_CODE_RATE_LIMIT or not retry_ambiguous:
            return False
        if attempt < OKX_MAX_RETRIES - 1:
            delay = 2**attempt
            logger.warning(f"Rate limited by OKX, retrying in {delay}s (attempt {attempt + 1})")
            pause(delay)
            return True
        raise OKXRateLimitError(f"Rate limit exceeded: {data.get('msg', '')}")

    def _exchange(
        self,
        session: requests.Session,
        request: OkxRequest,
        *,
        retry_ambiguous: bool,
        timeout: float | tuple[float, float],
        pause: Callable[[float], None],
    ) -> requests.Response:
        """Sign (if authenticated), send and retry one request on ``session``."""
        is_public = (
            request.method == "GET" and urlsplit(request.request_path).path in OKX_PUBLIC_GET_PATHS
        )
        authenticated = not is_public
        if authenticated:
            self._require_direct_signing_allowed("OKXExchangeAdapter._exchange")
        last_error: Optional[Exception] = None

        for attempt in range(OKX_MAX_RETRIES):
            headers = (
                self._build_auth_headers(request) if authenticated else self._build_public_headers()
            )

            try:
                response = self._send(session, request, headers, timeout)

                if self._backoff_server_error(response, attempt, retry_ambiguous, pause):
                    continue

                data = response.json()
                top_code = data.get("code", "0")
                if top_code in OKX_AUTH_ERROR_CODES:
                    msg = scrub_telemetry_text(str(data.get("msg", ""))) or ""
                    raise OKXAuthenticationError(
                        f"Authentication failed (OKX error {top_code}): {msg}",
                        code=top_code,
                    )
                if self._handle_okx_rate_limit(data, attempt, retry_ambiguous, pause):
                    continue
                return response

            except (
                OKXAuthenticationError,
                OKXInsufficientFundsError,
                OKXInvalidInstrumentError,
                OKXRateLimitError,
                OKXApiError,
            ):
                raise

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if not retry_ambiguous:
                    raise
                last_error = (
                    requests.exceptions.Timeout(f"Request timeout (attempt {attempt + 1})")
                    if isinstance(exc, requests.exceptions.Timeout)
                    else exc
                )
                if attempt < OKX_MAX_RETRIES - 1:
                    pause(2**attempt)

        self._raise_retries_exhausted(last_error)

    def _build_public_headers(self) -> Dict[str, str]:
        """Build headers for unauthenticated OKX public REST requests."""
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self._simulated:
            headers[OKX_SIMULATED_TRADING_HEADER] = "1"
        return headers

    def _build_auth_headers(self, request: OkxRequest) -> Dict[str, str]:
        """Build signed authentication headers for one OKX REST request."""
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._build_auth_headers", reason="gateway_mode_no_local_signing"
            )
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter._build_auth_headers")
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        signature = self._sign_request(
            timestamp, request.method, request.request_path, request.body_str
        )
        headers: Dict[str, str] = {
            "OK-ACCESS-KEY": self._api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self._passphrase,
            "Content-Type": "application/json",
        }
        if self._simulated:
            headers[OKX_SIMULATED_TRADING_HEADER] = "1"
        return headers

    @staticmethod
    def _raise_retries_exhausted(last_error: Optional[Exception]) -> NoReturn:
        """Raise the last transport error, or ``OKXApiError`` when there was none."""
        if last_error:
            raise last_error
        raise OKXApiError("All retry attempts failed")

    @staticmethod
    def _send(
        session: requests.Session,
        request: OkxRequest,
        headers: Dict[str, str],
        timeout: float | tuple[float, float],
    ) -> requests.Response:
        """Send one signed request on ``session``."""
        if request.method == "GET":
            return session.get(request.url, headers=headers, timeout=timeout)
        return session.post(request.url, headers=headers, data=request.body_str, timeout=timeout)

    @staticmethod
    def _backoff_server_error(
        response: requests.Response,
        attempt: int,
        retry_ambiguous: bool,
        pause: Callable[[float], None],
    ) -> bool:
        """Back off and return True to retry a 5xx; False for any other status; else raise."""
        # OKX returns HTTP 200 for everything, but check for
        # actual HTTP errors from proxies/infrastructure
        if response.status_code >= HTTP_SERVER_ERROR_MIN_STATUS:
            if retry_ambiguous and attempt < OKX_MAX_RETRIES - 1:
                delay = 2**attempt
                logger.warning(
                    f"Server error {response.status_code}, "
                    f"retrying in {delay}s (attempt {attempt + 1})"
                )
                pause(delay)
                return True
            raise OKXServerError(
                f"Server error: {response.text}",
                code=str(response.status_code),
            )
        return False

    def _sign_request(
        self,
        timestamp: str,
        method: str,
        path: str,
        body: str,
    ) -> str:
        """Create Base64(HMAC-SHA256) signature for OKX API authentication."""
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(
                "OKXExchangeAdapter._sign_request", reason="gateway_mode_no_local_signing"
            )
        require_unmanaged_okx_direct_signing("OKXExchangeAdapter._sign_request")
        message = timestamp + method + path + body
        mac = hmac.new(
            self._api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        )
        return base64.b64encode(mac.digest()).decode("utf-8")

    def reconcile_at_startup(self, engine: "TradingEngine", instrument_ids: List[str]) -> None:
        """OKX's startup reconciliation: cancel the engine's own leftover orders
        (the customer's stay), then seed the tracker from real venue state (perpetual
        positions, then spot balances) instead of an empty tracker.

        Order matters: orders are cancelled BEFORE positions are read, so a
        fill racing the cancel is reflected in the seeded book rather than
        missed.

        Raises:
            RenamedHoldingError: the book holds a coin the strategy now trades in another currency.
        """
        if any(
            parse_instrument_id(instrument_id)[1] != OKX_INST_TYPE_SPOT
            for instrument_id in instrument_ids
        ):
            self._require_net_position_mode()
        cancel_own_resting_orders(
            engine, self.get_pending_orders, self.cancel_venue_order, instrument_ids, "okx"
        )
        reconciled_ids = instruments_to_reconcile(engine, instrument_ids)
        if not self._net_position_mode_verified and any(
            parse_instrument_id(instrument_id)[1] != OKX_INST_TYPE_SPOT
            for instrument_id in reconciled_ids
        ):
            self._require_net_position_mode()
        removed = set(reconciled_ids) - set(instrument_ids)
        reconciled = [*instrument_ids, *sorted(removed)]
        positions = self.get_positions()
        delisted = self._delisted_instruments(removed)
        spot_listed = [
            i
            for i in reconciled
            if i not in delisted and parse_instrument_id(i)[1] == OKX_INST_TYPE_SPOT
        ]
        spot_free, spot_frozen = (
            self._coin_balances({_base_coin(i) for i in spot_listed}) if spot_listed else ({}, {})
        )
        account_quantities: dict[str, Decimal] = {}
        free_quantities: dict[str, Decimal] = {}
        for iid in reconciled:
            if iid in delisted:
                continue
            _, inst_type, _ = parse_instrument_id(iid)
            if inst_type == OKX_INST_TYPE_SPOT:
                coin = _base_coin(iid)
                free = spot_free.get(coin, Decimal("0"))
                frozen = spot_frozen.get(coin, Decimal("0"))
                account_quantities[iid] = free + frozen
                free_quantities[iid] = free
            elif iid in positions:
                account_quantities[iid] = positions[iid].quantity
                free_quantities[iid] = positions[iid].quantity
        reconcile_instruments_against_account(
            engine,
            instrument_ids,
            AccountStartupSnapshot(
                account_quantities=account_quantities,
                free_quantities=free_quantities,
                order_step=self.order_step,
                is_contract=lambda i: parse_instrument_id(i)[1] != OKX_INST_TYPE_SPOT,
                is_equity=lambda _i: False,
                excluded=delisted,
            ),
        )
        if delisted:
            spot_delisted = [i for i in delisted if parse_instrument_id(i)[1] == OKX_INST_TYPE_SPOT]
            coins = self._coins_still_held(spot_delisted)
            for iid in delisted:
                if parse_instrument_id(iid)[1] != OKX_INST_TYPE_SPOT:
                    coins[iid] = positions[iid].quantity if iid in positions else Decimal("0")
            reconcile_delisted_coins(engine, coins)
            short = [
                i
                for i in delisted
                if coins.get(i, Decimal("0")) == 0 and engine._tracker.get_position_quantity(i) < 0
            ]
            if short:
                reconcile_flat_instruments(engine, short, set(), dust=lambda _i: Decimal("0"))

    def _delisted_instruments(self, instrument_ids: Iterable[str]) -> set[str]:
        """The removed instruments OKX no longer lists, so there is no price or step for them."""
        delisted: set[str] = set()
        for instrument_id in instrument_ids:
            _, inst_type, inst_id = parse_instrument_id(instrument_id)
            try:
                self._get_instrument_info(inst_id, inst_type)
            except OkxInstrumentNotListedError:
                logger.warning(
                    "live_startup_spot_pair_not_listed", extra={"instrument_id": instrument_id}
                )
                delisted.add(instrument_id)
        return delisted

    def _coins_still_held(self, instrument_ids: Collection[str]) -> dict[str, Decimal]:
        """How many coins of each spot instrument the account still has, free and frozen. A coin
        the account owes counts as none."""
        if not instrument_ids:
            return {}
        coins = {instrument_id: _base_coin(instrument_id) for instrument_id in instrument_ids}
        free, frozen = self._coin_balances(coins.values())
        zero = Decimal("0")
        return {
            i: max(zero, free.get(coin, zero)) + max(zero, frozen.get(coin, zero))
            for i, coin in coins.items()
        }

    def _coin_balances(
        self, coins: Collection[str]
    ) -> tuple[dict[str, Decimal], dict[str, Decimal]]:
        """The free and the frozen amount of each of ``coins`` the account has, from one answer."""
        details = [d for d in self._balance_details() if d["ccy"] in coins]
        return _detail_amounts(details, "availBal"), _detail_amounts(details, "frozenBal")


@dataclass(frozen=True)
class _ClientIdListing:
    """``settle_place``'s listing for one sent order: OKX's lookup by our clOrdId."""

    adapter: OKXExchangeAdapter
    inst_id: str
    payload: Mapping[str, Any]

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """The order under our clOrdId, if OKX lists one. One read, ended by ``deadline``.

        A listed order whose instrument, side, size or price differs from what was sent is not
        explained by this submission: it may be live, so the order is held. OKX keeps no order it
        refused, so a listed order is never ``venue_failed``.
        """
        budget = deadline - time.monotonic()
        row = self.adapter._find_order_by_client_id(
            self.inst_id, order.order_id, "place-order outcome unknown", budget
        )
        if row is None:
            return ()
        if not _listed_row_matches(row, self.inst_id, self.payload):
            raise OrderStateUnknownError(
                f"OKX order under clOrdId {order.order_id} ({self.inst_id}) does not match the "
                f"request (venue row={row!r}, requested side={self.payload['side']!r} "
                f"sz={self.payload['sz']!r}); refusing to adopt it"
            )
        return (ListedPlacement(row["ordId"], venue_failed=False),)


def _listed_row_matches(row: object, inst_id: str, payload: Mapping[str, Any]) -> bool:
    """True when the listed row is the order sent: OKX encodes empty fields as ``""``, and any
    missing or unparseable field is no match."""
    if not isinstance(row, Mapping):
        return False
    venue_order_id = row.get("ordId")
    client_order_id = row.get("clOrdId")
    listed_inst_id = row.get("instId")
    side = row.get("side")
    size = row.get("sz")
    if not (
        isinstance(venue_order_id, str)
        and isinstance(client_order_id, str)
        and isinstance(listed_inst_id, str)
        and isinstance(side, str)
        and isinstance(size, str)
        and venue_order_id.strip()
    ):
        return False
    venue_px = row.get("px")
    try:
        same_price = "px" not in payload or (
            isinstance(venue_px, str) and Decimal(venue_px) == Decimal(payload["px"])
        )
        matches = Decimal(size) == Decimal(payload["sz"]) and same_price
    except InvalidOperation:
        matches = False
    return matches and (client_order_id, listed_inst_id, side) == (
        payload["clOrdId"],
        inst_id,
        payload["side"],
    )


def _okx_request(
    base_url: str,
    method: str,
    path: str,
    params: Optional[Dict[str, str]],
    json_body: Optional[Dict[str, Any]],
) -> OkxRequest:
    """OKX signs the requestPath INCLUDING the query string: it is encoded once and sent as that
    exact URL (no ``params=``), so the wire query is the signed query."""
    request_path = path + "?" + urlencode(params) if params else path
    body_str = json.dumps(json_body) if json_body else ""
    return OkxRequest(method, base_url + request_path, request_path, body_str)


def _place_answer(response: requests.Response) -> PlaceAnswer:
    """What OKX's place answer proves. OKX's verdict is its body code, so a no-verdict code (50004
    arrives with HTTP 400) or a duplicate clOrdId is never passed on as a definite 4xx."""
    status = response.status_code
    success = 200 <= status < 300
    cause = f"HTTP {status}: {response.text[:200]}"
    body = response.json()
    code, s_code, message, venue_order_id = "", "", "", None
    if isinstance(body, Mapping) and isinstance(body.get("code"), str):
        code = body["code"]
        message = body.get("msg") or ""
        data = body.get("data")
        row = (
            data[0]
            if isinstance(data, Sequence) and not isinstance(data, str) and len(data) == 1
            else None
        )
        if isinstance(row, Mapping) and isinstance(row.get("sCode"), str):
            s_code = row["sCode"]
            message = row.get("sMsg") or message
            venue_order_id = row.get("ordId")
    if (
        code == OKX_CODE_SUCCESS
        and s_code == OKX_CODE_SUCCESS
        and success
        and isinstance(venue_order_id, str)
        and venue_order_id.strip()
    ):
        return PlaceAnswer(venue_order_id, status, None, cause)
    no_verdict = (
        not code
        or not {code, s_code}.isdisjoint(OKX_PLACE_OUTCOME_UNKNOWN_CODES)
        or s_code == OKX_CODE_DUPLICATE_CLIENT_ORDER_ID
        or s_code == OKX_CODE_SUCCESS
        or (code in (OKX_CODE_SUCCESS, OKX_CODE_OPERATION_FAILED) and not s_code)
    )
    if no_verdict:
        return PlaceAnswer(None, None if definite_refusal_status(status) else status, None, cause)
    # Never the raw answer: it names the order, and a text that differs for each order would tell
    # the owner of one refusal again and again.
    refusal = f"OKX code {code} sCode {s_code}: {message}"
    if success:
        return PlaceAnswer(None, status, refusal, cause)
    return PlaceAnswer(None, status, None, refusal)


def _parse_positive_decimal(raw: object) -> Optional[Decimal]:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        logger.debug("okx_decimal_unparseable", extra={"error_type": type(exc).__name__})
        return None
    if not value.is_finite() or value <= 0:
        return None
    return value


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


def _parse_okx_ms_timestamp(raw: object) -> Optional[datetime]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        ms = int(str(raw).strip())
        if ms <= 0:
            return None
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        logger.debug("okx_timestamp_unparseable", extra={"error_type": type(exc).__name__})
        return None
