"""Alpaca Trading API order adapter for US equities, paper or live (``ExchangeAdapter``).

The place POST is sent once and settled by ``settle_place``: an answer that names no order is
resolved by the client-order-id lookup, never by a second POST. An exit at market goes out as a
plain sell while the account cannot short, and through the close-a-position call (``_close``) once
it can, or when that is unknown. Whole shares only, long only, TIF
``day``, zero fees per fill (Alpaca charges no commission; regulatory TAF/CAT fees post as end of
day account activities and are not booked here).

Engine instruments carry a bar-source head (``alpaca_equity:AAPL``, ``polygon_equity:AAPL``);
the broker sees only the bare ticker. Each instrument the adapter meets (an order, a lookup, the
startup reconcile) is bound to its ticker, and positions are reported only for bound tickers.

Reference: https://docs.alpaca.markets/reference/postorder (orders, positions, account) and
https://docs.alpaca.markets/reference/deleteopenposition-1 (close a position).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import requests

from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_ACTIVITIES_FILL_PATH,
    ALPACA_CLIENT_ORDER_ID_MAX_LENGTH,
    ALPACA_CLOCK_SKEW,
    ALPACA_CLOSE_LANDS_WITHIN,
    ALPACA_CONNECT_TIMEOUT_SECONDS,
    ALPACA_EXIT_BELOW_MARKET,
    ALPACA_EXIT_READ_SECONDS,
    ALPACA_OPEN_ORDERS_MAX_PAGES,
    ALPACA_OPEN_ORDERS_PAGE_LIMIT,
    ALPACA_OPEN_ORDERS_PAGE_OVERLAP,
    ALPACA_ORDER_BY_CLIENT_ID_PATH,
    ALPACA_ORDERS_PATH,
    ALPACA_PENNY_TICK,
    ALPACA_PENNY_TICK_FROM_PRICE,
    ALPACA_PLACE_TIMEOUT_SECONDS,
    ALPACA_POSITIONS_PATH,
    ALPACA_QUOTE_TIMEOUT_SECONDS,
    ALPACA_READ_ATTEMPTS,
    ALPACA_READ_BACKOFF_SECONDS,
    ALPACA_READ_TIMEOUT_SECONDS,
    ALPACA_SHARE_LOT,
    ALPACA_SUB_DOLLAR_TICK,
)
from rivus.adapters.alpaca.descriptor import ALPACA_EQUITY
from rivus.adapters.alpaca.trading.gateway_port import (
    AlpacaGatewayAuthorityLostError,
    AlpacaGatewayCancelOrderRequest,
    AlpacaGatewayClosePositionRequest,
    AlpacaGatewayMutationStatus,
    AlpacaGatewayReadKind,
    AlpacaGatewayReadRequest,
    AlpacaGatewaySubmitOrderRequest,
    AlpacaMutationGateway,
    ManagedEnvSigningDeniedError,
    adopted_alpaca_mutation_gateway,
    alpaca_direct_signing_blocked,
    require_unmanaged_alpaca_direct_signing,
)
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.local.abandonable_http_adapter import never_sent
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.ticker import venue_ticker
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER, parse_retry_after_seconds
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.account_comparison import AccountCompareContext
from rivus.core.trading.engine.orders.admission import AllAdmissionGates, OrderAdmissionGate
from rivus.core.trading.engine.structured_logger import scrub_telemetry_text
from rivus.core.trading.engine.venue.own_orders import is_own_client_order_id
from rivus.core.trading.engine.venue.reconciliation import (
    AccountStartupSnapshot,
    cancel_own_resting_orders,
    instruments_to_reconcile,
    reconcile_instruments_against_account,
    sync_confirmed_equity_splits,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.live.constant import UNCLEAR_CLIENT_STATUSES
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
    SettleClock,
    definite_refusal_status,
    settle_place,
)
from rivus.core.trading.live.state_records import InFlightOrder

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine

logger = logging.getLogger(__name__)

_HTTP_OK_FIRST = 200
_HTTP_OK_END = 300
_HTTP_NO_CONTENT = 204
_HTTP_NOT_ALLOWED = frozenset({401, 403})
_HTTP_NOT_FOUND = 404
_HTTP_SERVER_ERROR = 500

# Alpaca's documented order statuses. Only the four in ``_FINAL_AT`` are documented as ending the
# order; every other one, ``done_for_day``, ``calculated``, ``pending_review`` and ``suspended``
# included, stays open. ``replaced`` never happens because nothing here PATCHes, so it raises.
_STATUS: Mapping[str, OrderStatus] = {
    "new": OrderStatus.OPEN,
    "accepted": OrderStatus.OPEN,
    "pending_new": OrderStatus.PENDING,
    "accepted_for_bidding": OrderStatus.OPEN,
    "held": OrderStatus.OPEN,
    "pending_review": OrderStatus.OPEN,
    "suspended": OrderStatus.OPEN,
    "stopped": OrderStatus.OPEN,
    "pending_cancel": OrderStatus.OPEN,
    "pending_replace": OrderStatus.OPEN,
    "done_for_day": OrderStatus.OPEN,
    "calculated": OrderStatus.OPEN,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}
# Alpaca's documented order types; one we do not send reads as the stop it is.
_ORDER_TYPES: Mapping[str, SignalOrderType] = {
    "market": SignalOrderType.MARKET,
    "limit": SignalOrderType.LIMIT,
    "stop": SignalOrderType.STOP,
    "stop_limit": SignalOrderType.STOP,
    "trailing_stop": SignalOrderType.STOP,
}
# Each final status and the order field stamping the moment it became final: the time the
# aggregate fill is booked at. A final order without its own stamp raises.
_FINAL_AT: Mapping[OrderStatus, str] = {
    OrderStatus.FILLED: "filled_at",
    OrderStatus.CANCELLED: "canceled_at",
    OrderStatus.EXPIRED: "expired_at",
    OrderStatus.REJECTED: "failed_at",
}


class AlpacaApiError(Exception):
    """Alpaca answered a read with an error, or with a body this adapter cannot trust."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AlpacaShortingEnabledError(Exception):
    """The account may open a short, so a sell racing another order could oversell into one."""


class AlpacaAccountMismatchError(Exception):
    """The token trades another Alpaca account than the one declared at launch."""


@dataclass(frozen=True)
class AlpacaOwnerAccount:
    """The one Alpaca account an engine trades: its env, the owner's token for that env, the
    account number declared at launch, the engine's instruments and the owner's order gates."""

    env: AlpacaEnv
    access_token: str = field(repr=False)
    account_number: str
    instrument_ids: tuple[str, ...]
    admissions: tuple[OrderAdmissionGate, ...]

    def __post_init__(self) -> None:
        if not self.access_token and not alpaca_direct_signing_blocked():
            raise ValueError("an Alpaca OAuth access token is required")
        if not self.account_number:
            raise ValueError("the declared Alpaca account number is required")


@dataclass(frozen=True)
class AlpacaPendingOrder:
    """An order resting at Alpaca, in the shape ``cancel_own_resting_orders`` reads."""

    instrument_id: str
    exchange_order_id: str
    client_order_id: str
    side: str
    size: str
    price: str


def alpaca_status(text: str) -> OrderStatus:
    """Alpaca's status as ours; an undocumented one raises rather than being guessed."""
    status = _STATUS.get(text)
    if status is None:
        raise AlpacaApiError(f"undocumented Alpaca order status {text!r}")
    return status


def alpaca_limit_price(price: Decimal, side: str) -> Decimal:
    """``price`` on Alpaca's sub-penny grid, rounded so the order never trades worse."""
    return limit_price_on_tick(price, _tick(price), side)


def _tick(price: Decimal) -> Decimal:
    return ALPACA_PENNY_TICK if price >= ALPACA_PENNY_TICK_FROM_PRICE else ALPACA_SUB_DOLLAR_TICK


def _ticker(instrument_id: str) -> str:
    return venue_ticker(instrument_id).upper()


def _signed_position(row: Mapping[str, Any]) -> Decimal:
    quantity = abs(Decimal(row["qty"]))
    return -quantity if row["side"] == "short" else quantity


def _sellable(row: Mapping[str, Any] | None) -> Decimal:
    """Shares a sell may take: ``qty_available`` (the holding less what open orders already
    commit), negative for a short."""
    if row is None:
        return Decimal("0")
    return _signed_position(row) if row["side"] == "short" else Decimal(row["qty_available"])


def _text(value: Decimal) -> str:
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class _GatewayJsonResponse:
    """Minimal response wrapper exposing ``json()`` and ``status_code`` for gateway reads."""

    _payload: dict[str, object] | list[object] | None
    status_code: int = _HTTP_OK_FIRST
    text: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)

    def json(self) -> dict[str, object] | list[object] | None:
        if isinstance(self._payload, dict):
            return dict(self._payload)
        if isinstance(self._payload, list):
            return list(self._payload)
        return self._payload


def _resolve_gateway_read(path: str) -> tuple[AlpacaGatewayReadKind, dict[str, str]] | None:
    if path == ALPACA_ACCOUNT_PATH:
        return AlpacaGatewayReadKind.ACCOUNT, {}
    if path == ALPACA_POSITIONS_PATH:
        return AlpacaGatewayReadKind.POSITIONS, {}
    positions_prefix = f"{ALPACA_POSITIONS_PATH}/"
    if path.startswith(positions_prefix):
        return AlpacaGatewayReadKind.POSITION, {"symbol": path.removeprefix(positions_prefix)}
    if path == ALPACA_ORDERS_PATH:
        return AlpacaGatewayReadKind.ORDERS, {}
    orders_prefix = f"{ALPACA_ORDERS_PATH}/"
    if path.startswith(orders_prefix):
        return AlpacaGatewayReadKind.ORDER, {"order_id": path.removeprefix(orders_prefix)}
    if path == ALPACA_ORDER_BY_CLIENT_ID_PATH:
        return AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID, {}
    if path == ALPACA_ACTIVITIES_FILL_PATH:
        return AlpacaGatewayReadKind.ACTIVITIES_FILL, {}
    return None


class AlpacaExchangeAdapter:
    """Orders, positions and account reads on the one Alpaca account an engine owner declared,
    for that engine's instruments. Thread-safe."""

    execution_venue = ALPACA_EQUITY

    def __init__(
        self,
        *,
        account: AlpacaOwnerAccount,
        http_client: requests.Session | None = None,
        clock: SettleClock = time,
        data_base_url: str | None = None,
        mutation_gateway: AlpacaMutationGateway | None = None,
    ) -> None:
        adopted_gateway = (
            None if mutation_gateway is not None else adopted_alpaca_mutation_gateway()
        )
        self._mutation_gateway: AlpacaMutationGateway | None = (
            mutation_gateway if mutation_gateway is not None else adopted_gateway
        )
        built = False
        try:
            self._account_number = account.account_number
            self._instrument_ids = account.instrument_ids
            self._admission = AllAdmissionGates(account.admissions)
            self._paper = account.env is AlpacaEnv.PAPER
            self._base_url = account.env.trading_url
            self._data_base_url = None if not data_base_url else data_base_url.rstrip("/")
            if self._mutation_gateway is None and not alpaca_direct_signing_blocked():
                self._headers: dict[str, str] = {"Authorization": f"Bearer {account.access_token}"}
            else:
                self._headers = {}
            self._session = http_client or requests.Session()
            self._clock = clock
            self._lock = threading.Lock()
            self._venue_ids: dict[str, str] = {}
            # Our id of every order that may have reached Alpaca, answered or not.
            self._posted: set[str] = set()
            self._instruments: dict[str, str] = {}
            # As the newest account read said; unknown counts as on.
            self._may_short = True
            # Our id -> a sent close call whose order is not known yet. It carries no id of ours.
            self._closes: dict[str, _SentClose] = {}
            # Our ids of closes whose order was only matched by what it looks like. Another order
            # of the customer can look the same, so it is read but never cancelled.
            self._matched: set[str] = set()
            built = True
        finally:
            if not built and adopted_gateway is not None:
                adopted_gateway.close()

    def close(self) -> None:
        """Release the signing gateway socket (if any) and the HTTP session."""
        gateway = self._mutation_gateway
        try:
            if gateway is not None:
                gateway.close()
        finally:
            self._session.close()

    def submit_order(self, order: Order) -> OrderSubmission:
        """Send the order once. An exit that is refused goes out again as far as the other open
        orders of the account leave room: for the shares they do not hold (``_beside_holds``), or
        just above an open buy (``_above_open_buys``). An order of the customer is never cancelled,
        only named."""
        submission = self._send(order)
        if (
            not order.reduce_only
            or order.side != "sell"
            or submission.decline_reason
            not in (OrderDeclineReason.VENUE_REJECTED, OrderDeclineReason.UNITS_ON_HOLD)
        ):
            return submission
        ticker = self._bind(order.instrument_id)
        try:
            working = self._open_orders(ticker)
            position = self._position(ticker, ALPACA_CONNECT_TIMEOUT_SECONDS) if working else None
        except (
            AlpacaApiError,
            requests.exceptions.RequestException,
            KeyError,
            TypeError,
            InvalidOperation,
        ) as exc:
            logger.warning(
                "alpaca_exit_refused_and_unexplained",
                extra={"instrument_id": order.instrument_id, "error": type(exc).__name__},
            )
            return submission
        if position is None:
            return submission
        free = _whole_shares(max(_sellable(position), Decimal("0")))
        if free < _whole_shares(order.quantity) <= _signed_position(position):
            return self._beside_holds(order, submission, working, free)
        if submission.decline_reason is OrderDeclineReason.UNITS_ON_HOLD:
            return submission
        buys = [placed for placed in working if placed.side == "buy"]
        return self._above_open_buys(order, submission, buys, position["current_price"])

    def _not_ours(self, orders: Iterable[Order]) -> list[Order]:
        with self._lock:
            ours = self._posted | self._venue_ids.keys()
            placed = set(self._venue_ids.values())
        return [o for o in orders if o.client_order_id not in ours and o.order_id not in placed]

    def _beside_holds(
        self, order: Order, refused: OrderSubmission, working: Sequence[Order], free: Decimal
    ) -> OrderSubmission:
        """Open sells hold shares of the position. What is free of them goes out, and the largest
        one of the customer is named."""
        sells = self._not_ours(placed for placed in working if placed.side == "sell")
        blocks = max(sells, key=lambda placed: placed.quantity, default=None)
        if not free or refused.decline_reason is OrderDeclineReason.UNITS_ON_HOLD:
            return replace(
                refused, decline_reason=OrderDeclineReason.UNITS_ON_HOLD, blocked_by=blocks
            )
        return replace(self._send(replace(order, quantity=free)), blocked_by=blocks)

    def _above_open_buys(
        self, order: Order, refused: OrderSubmission, buys: list[Order], market: str | None
    ) -> OrderSubmission:
        """Alpaca refuses a sell that could trade with an open buy of the same account: every
        market order, and a limit that crosses a limit buy. Nothing passes a market or stop buy. A
        limit one tick above the limit buys is taken, and fills at once while the market is above
        them. It is never more than ``ALPACA_EXIT_BELOW_MARKET`` below the market, and is not sent
        without a price.
        https://docs.alpaca.markets/us/docs/user-protection"""
        if not buys:
            return refused
        buys.sort(key=lambda buy: (buy.limit_price is not None, -(buy.limit_price or 0)))
        blocks = buys[0]
        limit = order.limit_price
        theirs = next(
            (
                buy
                for buy in self._not_ours(buys)
                if limit is None or buy.limit_price is None or buy.limit_price >= limit
            ),
            None,
        )
        if blocks.limit_price is None or market is None:
            if theirs is None:
                return refused
            return replace(
                refused, decline_reason=OrderDeclineReason.OPPOSITE_ORDER_OPEN, blocked_by=theirs
            )
        price = max(
            blocks.limit_price + _tick(blocks.limit_price),
            Decimal(market) * (1 - ALPACA_EXIT_BELOW_MARKET),
        )
        if limit is not None:
            if limit > blocks.limit_price:
                return refused
            price = max(price, limit)
        sent = self._send(replace(order, order_type=SignalOrderType.LIMIT, limit_price=price))
        return replace(sent, blocked_by=theirs)

    def _open_orders(self, ticker: str) -> list[Order]:
        """Every open order of ``ticker``; only a limit order has a ``limit_price`` here."""
        rows = cast(
            list[dict[str, Any]],
            self._read(
                "GET",
                ALPACA_ORDERS_PATH,
                {"status": "open", "symbols": ticker, "limit": str(ALPACA_OPEN_ORDERS_PAGE_LIMIT)},
                ALPACA_CONNECT_TIMEOUT_SECONDS,
            ).json(),
        )
        return [self._open_order(ticker, row) for row in rows if row["symbol"].upper() == ticker]

    def _open_order(self, ticker: str, row: Mapping[str, Any]) -> Order:
        order_type = _ORDER_TYPES[row["type"]]
        return Order(
            order_id=row["id"],
            instrument_id=self._instrument(ticker),
            order_type=order_type,
            side=row["side"],
            # An order for an amount of dollars has no share count.
            quantity=Decimal(0 if row["qty"] is None else row["qty"]),
            limit_price=(
                Decimal(row["limit_price"]) if order_type is SignalOrderType.LIMIT else None
            ),
            client_order_id=row["client_order_id"],
        )

    def _send(self, order: Order) -> OrderSubmission:
        """POST the order once; ``settle_place`` decides any answer that names no order. While the
        account may short, an exit at market is a close call, and one with a limit is not sent
        beside an order of ours whose fate is unknown: the two could sell more than is held."""
        if order.reduce_only and order.side == "sell" and self._may_short:
            if order.order_type is SignalOrderType.MARKET:
                return self._close(order)
            if order.beside_unproven:
                return _declined(
                    order,
                    OrderDeclineReason.UNITS_ON_HOLD,
                    "another order of ours has no answer yet and the account may short, not sent",
                )
        try:
            payload = self._payload(order)
        except (
            AlpacaApiError,
            requests.exceptions.RequestException,
            KeyError,
            ValueError,
            InvalidOperation,
        ) as exc:
            return _declined(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"position read failed, order not sent ({type(exc).__name__})",
            )
        except _NotPlaceableError as exc:
            return _declined(order, exc.reason, str(exc))
        with self._lock:
            self._posted.add(order.order_id)
        best_bid, best_ask, quote_as_of = self._read_latest_quote(payload["symbol"])
        sent_at = datetime.now(timezone.utc)
        telemetry = _DeclineTelemetry(
            sent_at=sent_at,
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        if self._mutation_gateway is not None:
            return self._submit_via_gateway(order, payload, telemetry=telemetry)
        self._require_direct_signing_allowed("AlpacaExchangeAdapter._send")
        try:
            response = self._session.request(
                "POST",
                self._base_url + ALPACA_ORDERS_PATH,
                headers=self._headers,
                json=payload,
                timeout=(ALPACA_CONNECT_TIMEOUT_SECONDS, ALPACA_PLACE_TIMEOUT_SECONDS),
            )
        except requests.exceptions.RequestException as exc:
            if never_sent(exc):
                return _declined(
                    order,
                    OrderDeclineReason.VENUE_UNREACHABLE,
                    f"Alpaca unreachable, order not sent ({type(exc).__name__})",
                    telemetry=telemetry,
                )
            answer = PlaceAnswer(None, None, None, type(exc).__name__)
        else:
            answer = _place_answer(response, order)
        listing = _ClientIdListing(self, payload)
        submission = settle_place(order, answer, listing, sent_at=sent_at, clock=self._clock)
        submission = replace(
            submission,
            error_message=scrub_telemetry_text(submission.error_message),
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        if submission.success and submission.exchange_order_id is not None:
            with self._lock:
                self._venue_ids[order.order_id] = submission.exchange_order_id
        return submission

    def _submit_via_gateway(
        self,
        order: Order,
        payload: Mapping[str, str],
        *,
        telemetry: _DeclineTelemetry,
    ) -> OrderSubmission:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._submit_via_gateway", reason="gateway_missing"
            )
        request = AlpacaGatewaySubmitOrderRequest(
            operation_id=f"sub-{order.order_id}-{uuid.uuid4().hex[:12]}",
            client_order_id=payload["client_order_id"],
            symbol=payload["symbol"],
            qty=payload["qty"],
            side=payload["side"],
            order_type=payload["type"],
            time_in_force=payload["time_in_force"],
            limit_price=payload.get("limit_price"),
            paper=self._paper,
        )
        outcome = gateway.submit_mutation(request)
        detail = scrub_telemetry_text(outcome.detail) or ""
        if outcome.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(detail, quarantined=outcome.quarantined)
        if outcome.status is AlpacaGatewayMutationStatus.AMBIGUOUS:
            raise OrderStateUnknownError(
                f"Alpaca gateway submit outcome ambiguous for {order.order_id} ({detail})"
            )
        if outcome.status is AlpacaGatewayMutationStatus.DECLINED:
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
                f"Alpaca gateway accepted submit for {order.order_id} without venue_order_id"
            )
        with self._lock:
            self._venue_ids[order.order_id] = outcome.venue_order_id
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=outcome.venue_order_id,
            sent_at=telemetry.sent_at,
            best_bid=telemetry.best_bid,
            best_ask=telemetry.best_ask,
            quote_as_of=telemetry.quote_as_of,
        )

    def _close(self, order: Order) -> OrderSubmission:
        """Exit through Alpaca's close call, which acts on the position it finds and so cannot open
        a short. No position is read first. The answer is the order it made, under Alpaca's id."""
        try:
            ticker = self._bind(order.instrument_id)
        except ValueError as exc:
            return _declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, str(exc))
        quantity = _whole_shares(order.quantity)
        if quantity == 0:
            return _declined(
                order,
                OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO,
                f"{order.quantity} {ticker} is less than one whole share to close",
            )
        best_bid, best_ask, quote_as_of = self._read_latest_quote(ticker)
        sent = _SentClose(
            ticker, quantity, datetime.now(timezone.utc), position_before=order.position_before
        )
        telemetry = _DeclineTelemetry(
            sent_at=sent.sent_at,
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        with self._lock:
            self._closes[order.order_id] = sent
        if self._mutation_gateway is not None:
            return self._close_via_gateway(order, sent, telemetry=telemetry)
        self._require_direct_signing_allowed("AlpacaExchangeAdapter._close")
        try:
            response = self._session.request(
                "DELETE",
                f"{self._base_url}{ALPACA_POSITIONS_PATH}/{ticker}",
                headers=self._headers,
                params={"qty": _text(quantity)},
                timeout=(ALPACA_CONNECT_TIMEOUT_SECONDS, ALPACA_PLACE_TIMEOUT_SECONDS),
            )
        except requests.exceptions.RequestException as exc:
            if never_sent(exc):
                self._close_answered(order.order_id, None)
                return _declined(
                    order,
                    OrderDeclineReason.VENUE_UNREACHABLE,
                    f"Alpaca unreachable, close not sent ({type(exc).__name__})",
                    telemetry=telemetry,
                )
            answer = PlaceAnswer(None, None, None, type(exc).__name__)
        else:
            answer = _close_answer(response)
        submission = settle_place(
            order, answer, _CloseListing(self, sent), sent_at=sent.sent_at, clock=self._clock
        )
        submission = replace(
            submission,
            error_message=scrub_telemetry_text(submission.error_message),
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )
        if answer.venue_order_id is None and submission.success:
            with self._lock:
                self._matched.add(order.order_id)
        self._close_answered(order.order_id, submission.exchange_order_id)
        return submission

    def _close_via_gateway(
        self,
        order: Order,
        sent: _SentClose,
        *,
        telemetry: _DeclineTelemetry,
    ) -> OrderSubmission:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._close_via_gateway", reason="gateway_missing"
            )
        request = AlpacaGatewayClosePositionRequest(
            operation_id=f"cls-{order.order_id}-{uuid.uuid4().hex[:12]}",
            symbol=sent.ticker,
            qty=_text(sent.quantity),
            paper=self._paper,
        )
        outcome = gateway.close_position_mutation(request)
        detail = scrub_telemetry_text(outcome.detail) or ""
        if outcome.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(detail, quarantined=outcome.quarantined)
        if outcome.status is AlpacaGatewayMutationStatus.AMBIGUOUS:
            raise OrderStateUnknownError(
                f"Alpaca gateway close_position outcome ambiguous for {order.order_id} ({detail})"
            )
        if outcome.status is AlpacaGatewayMutationStatus.DECLINED:
            self._close_answered(order.order_id, None)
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
                f"Alpaca gateway accepted close_position for {order.order_id} "
                "without venue_order_id"
            )
        self._close_answered(order.order_id, outcome.venue_order_id)
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=outcome.venue_order_id,
            sent_at=telemetry.sent_at,
            best_bid=telemetry.best_bid,
            best_ask=telemetry.best_ask,
            quote_as_of=telemetry.quote_as_of,
        )

    def _read_latest_quote(
        self, ticker: str
    ) -> tuple[Decimal | None, Decimal | None, datetime | None]:
        """Optional tight-timeout fail-open BBO lookup when data egress is permitted."""
        if (
            self._data_base_url is None
            or self._mutation_gateway is not None
            or alpaca_direct_signing_blocked()
        ):
            return None, None, None
        self._require_direct_signing_allowed("AlpacaExchangeAdapter._read_latest_quote")
        url = f"{self._data_base_url}/v2/stocks/{ticker}/quotes/latest"
        try:
            response = self._session.request(
                "GET",
                url,
                headers=self._headers,
                timeout=(ALPACA_QUOTE_TIMEOUT_SECONDS, ALPACA_QUOTE_TIMEOUT_SECONDS),
            )
            if not _HTTP_OK_FIRST <= response.status_code < _HTTP_OK_END:
                logger.warning(
                    "alpaca_quote_lookup_failed_open",
                    extra={
                        "symbol": ticker,
                        "status_code": response.status_code,
                        "detail": scrub_telemetry_text(response.text),
                    },
                )
                return None, None, None
            payload = response.json()
        except (
            requests.exceptions.RequestException,
            ValueError,
            KeyError,
            TypeError,
            InvalidOperation,
        ) as exc:
            logger.warning(
                "alpaca_quote_lookup_failed_open",
                extra={
                    "symbol": ticker,
                    "error_type": type(exc).__name__,
                    "detail": scrub_telemetry_text(str(exc)),
                },
            )
            return None, None, None
        return _parse_alpaca_quote(payload)

    def _close_answered(self, client_order_id: str, venue_id: str | None) -> None:
        with self._lock:
            del self._closes[client_order_id]
            if venue_id is not None:
                self._venue_ids[client_order_id] = venue_id

    def _close_orders(self, sent: _SentClose, budget: float | None) -> list[dict[str, Any]]:
        """The orders ``sent`` can have made: market sells of its size, made while the call ran,
        that are no other order of ours. The newest page is enough, it reaches past the send."""
        rows = cast(
            list[dict[str, Any]],
            self._read(
                "GET",
                ALPACA_ORDERS_PATH,
                {
                    "status": "all",
                    "symbols": sent.ticker,
                    "direction": "desc",
                    "limit": str(ALPACA_OPEN_ORDERS_PAGE_LIMIT),
                },
                budget,
            ).json(),
        )
        with self._lock:
            known = set(self._venue_ids.values())
        first = sent.sent_at - ALPACA_CLOCK_SKEW
        last = sent.sent_at + ALPACA_CLOSE_LANDS_WITHIN
        return [
            row
            for row in rows
            if row["id"] not in known
            and row["symbol"].upper() == sent.ticker
            and row["side"] == "sell"
            and _ORDER_TYPES.get(row["type"]) is SignalOrderType.MARKET
            # An order for an amount of dollars has no share count.
            and row["qty"] is not None
            and Decimal(row["qty"]) == sent.quantity
            and first <= pd.Timestamp(row["created_at"]) <= last
        ]

    def _lost_close(self, sent: _SentClose) -> dict[str, Any] | None:
        """The order of a close whose answer was lost; ``None`` only when the list and an unchanged
        position against ``sent.position_before`` both say that it did nothing."""
        rows = self._close_orders(sent, None)
        if len(rows) > 1:
            raise AlpacaApiError(f"{len(rows)} orders match one close of {sent.ticker}")
        if rows:
            return rows[0]
        position = self._position(sent.ticker, None)
        if position is None:
            raise AlpacaApiError(f"{sent.ticker} is flat but no order of the close is listed")
        if sent.position_before is None:
            raise AlpacaApiError(
                f"{sent.ticker} has no pre-close position baseline to prove the close did nothing"
            )
        current = _signed_position(position)
        if current != sent.position_before:
            raise AlpacaApiError(
                f"{sent.ticker} moved from {sent.position_before} to {current} "
                "but no order of the close is listed"
            )
        return None

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        """Cold lookup by our client id; ``None`` only on Alpaca's own 404. A found order is
        tracked, so status, fills and cancel work on it. A close call is found by what it sent."""
        self._bind(instrument_id)
        with self._lock:
            sent = self._closes.get(client_order_id)
        if sent is None:
            row = self._order_by_client_id(client_order_id, budget=None)
            return None if row is None else self._recovered(instrument_id, client_order_id, row)
        if sent.may_have_client_id:
            row = self._order_by_client_id(client_order_id, budget=None)
            if row is not None:
                return self._recovered(instrument_id, client_order_id, row, matched=False)
        row = self._lost_close(sent)
        return (
            None
            if row is None
            else self._recovered(instrument_id, client_order_id, row, matched=True)
        )

    def _recovered(
        self,
        instrument_id: str,
        client_order_id: str,
        row: dict[str, Any],
        *,
        matched: bool = False,
    ) -> RecoveredVenueOrder:
        if row["symbol"].upper() != _ticker(instrument_id):
            raise AlpacaApiError(f"client id {client_order_id} names an order on {row['symbol']}")
        with self._lock:
            self._venue_ids[client_order_id] = row["id"]
            self._closes.pop(client_order_id, None)
            if matched:
                self._matched.add(client_order_id)
        limit_price = row["limit_price"]
        return RecoveredVenueOrder(
            exchange_order_id=row["id"],
            instrument_id=instrument_id,
            side=row["side"],
            quantity=Decimal(row["qty"]),
            limit_price=None if limit_price is None else Decimal(limit_price),
            status=_row_status(row),
            filled_quantity=Decimal(row["filled_qty"]),
        )

    def recover_sent_order(self, order: InFlightOrder) -> RecoveredVenueOrder | None:
        """The order a previous process sent. A close call carries no client id: it is read by
        Alpaca's own number when its answer was saved, else found by what it sent."""
        self._bind(order.instrument_id)
        if order.exchange_order_id is not None:
            row = self._order(order.exchange_order_id)
        else:
            row = self._order_by_client_id(order.client_order_id, budget=None)
        if row is not None:
            return self._recovered(order.instrument_id, order.client_order_id, row)
        if (
            order.sent_at is not None
            and order.reduce_only
            and order.side == "sell"
            and order.limit_price is None
        ):
            sent = _SentClose(
                _ticker(order.instrument_id),
                _whole_shares(order.quantity),
                order.sent_at,
                position_before=order.position_before,
                may_have_client_id=True,
            )
            with self._lock:
                self._closes[order.client_order_id] = sent
            row = self._lost_close(sent)
            if row is not None:
                return self._recovered(
                    order.instrument_id, order.client_order_id, row, matched=True
                )
        raise OrderStateUnknownError(f"Alpaca lists no order {order.client_order_id}")

    def cancel_order(self, order_id: str) -> bool:
        with self._lock:
            venue_id = self._venue_ids.get(order_id)
            matched = order_id in self._matched
        if venue_id is None:
            logger.warning("alpaca_cancel_untracked", extra={"order_id": order_id})
            return False
        if matched:
            logger.warning("alpaca_cancel_not_proven_ours", extra={"order_id": order_id})
            return False
        return self._cancel(venue_id)

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel an order a previous process left resting (Alpaca cancels by id alone)."""
        return self._cancel(exchange_order_id)

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        with self._lock:
            venue_id = self._venue_ids.get(order_id)
        if venue_id is None:
            return None
        row = self._order(venue_id)
        if row is None:
            return None
        average = row["filled_avg_price"]
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=venue_id,
            status=_row_status(row),
            filled_quantity=Decimal(row["filled_qty"]),
            average_fill_price=None if average is None else Decimal(average),
        )

    def get_fills(self, order_id: str) -> list[Fill]:
        """Per-fill executions from ``/v2/account/activities/FILL`` once final, falling back to
        the aggregate ``/v2/orders/{id}`` fill when activities are empty, lagging or unavailable.

        Alpaca REST does not report maker/taker liquidity, so every fill carries ``is_maker=None``.
        A failed order read or missing final stamp raises.
        """
        with self._lock:
            venue_id = self._venue_ids.get(order_id)
        if venue_id is None:
            raise OrderStateUnknownError(f"Alpaca order {order_id} is not tracked by this adapter")
        row = self._order(venue_id)
        if row is None:
            return []
        status = alpaca_status(row["status"])
        if status not in _FINAL_AT:
            return []
        filled = Decimal(row["filled_qty"])
        if filled == 0:
            return []
        final_at = row[_FINAL_AT[status]]
        if final_at is None:
            raise AlpacaApiError(f"{row['status']} order {venue_id} carries no {_FINAL_AT[status]}")
        instrument_id = self._instrument(row["symbol"].upper())
        activity_fills = self._fill_activities(
            order_id=order_id,
            venue_id=venue_id,
            instrument_id=instrument_id,
            expected_filled=filled,
        )
        if activity_fills is not None:
            return activity_fills
        final_ts = _utc_timestamp(final_at)
        if final_ts is None:
            raise AlpacaApiError(
                f"{row['status']} order {venue_id} carries invalid {_FINAL_AT[status]}"
            )
        return [
            Fill(
                fill_id=f"{venue_id}:{_text(filled)}",
                order_id=order_id,
                instrument_id=instrument_id,
                timestamp=final_ts,
                quantity=filled,
                price=Decimal(row["filled_avg_price"]),
                fees=Decimal("0"),
                is_maker=None,
            )
        ]

    def _fill_activities(
        self,
        *,
        order_id: str,
        venue_id: str,
        instrument_id: str,
        expected_filled: Decimal,
    ) -> list[Fill] | None:
        """Read per-execution fills from ``GET /v2/account/activities/FILL`` matched by order_id.

        Returns ``None`` on empty, partial/lagging or failed reads so the caller falls back cleanly
        to the aggregate order fill.
        """
        try:
            response = self._read(
                "GET",
                ALPACA_ACTIVITIES_FILL_PATH,
                {"direction": "desc", "page_size": "100"},
                ALPACA_CONNECT_TIMEOUT_SECONDS,
            )
            if response.status_code == _HTTP_NOT_FOUND:
                return None
            rows = response.json()
        except (
            AlpacaApiError,
            requests.exceptions.RequestException,
            KeyError,
            ValueError,
            TypeError,
        ) as exc:
            logger.debug(
                "alpaca_fill_activities_fallback",
                extra={
                    "order_id": order_id,
                    "error_type": type(exc).__name__,
                },
            )
            return None
        if not isinstance(rows, list):
            return None
        matched: list[Fill] = []
        seen_ids: set[str] = set()
        for item in rows:
            if not isinstance(item, Mapping) or item.get("order_id") != venue_id:
                continue
            try:
                fill_id = str(item["id"]).strip()
                qty = Decimal(str(item["qty"]))
                price = Decimal(str(item["price"]))
                tx_time = _utc_timestamp(item["transaction_time"])
                if (
                    not fill_id
                    or fill_id in seen_ids
                    or tx_time is None
                    or not qty.is_finite()
                    or not price.is_finite()
                    or qty <= 0
                    or price <= 0
                ):
                    return None
            except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
                logger.warning(
                    "alpaca_fill_activity_malformed",
                    extra={"order_id": order_id, "error_type": type(exc).__name__},
                )
                return None
            seen_ids.add(fill_id)
            matched.append(
                Fill(
                    fill_id=fill_id,
                    order_id=order_id,
                    instrument_id=instrument_id,
                    timestamp=tx_time,
                    quantity=qty,
                    price=price,
                    fees=Decimal("0"),
                    is_maker=None,
                )
            )
        if not matched or sum((f.quantity for f in matched), Decimal("0")) != expected_filled:
            return None
        return sorted(matched, key=lambda f: (f.timestamp, f.fill_id))

    def get_positions(self) -> dict[str, VenuePosition]:
        """Every held position on a bound ticker; a failed read raises, never reads as flat."""
        positions: dict[str, VenuePosition] = {}
        for row in self._rows(ALPACA_POSITIONS_PATH):
            with self._lock:
                instrument_id = self._instruments.get(row["symbol"].upper())
            quantity = _signed_position(row)
            if instrument_id is None or quantity == 0:
                continue
            entry_price = Decimal(row["avg_entry_price"])
            mark_price = Decimal(row["current_price"])
            if (
                not entry_price.is_finite()
                or entry_price <= 0
                or not mark_price.is_finite()
                or mark_price <= 0
            ):
                logger.warning(
                    "alpaca_position_without_valid_price",
                    extra={
                        "instrument_id": instrument_id,
                        "symbol": row["symbol"],
                        "avg_entry_price": row["avg_entry_price"],
                        "current_price": row["current_price"],
                    },
                )
                positions[instrument_id] = VenuePosition(
                    instrument_id=instrument_id,
                    quantity=quantity,
                    entry_price=None,
                    mark_price=None,
                )
                continue
            positions[instrument_id] = VenuePosition(
                instrument_id=instrument_id,
                quantity=quantity,
                entry_price=entry_price,
                mark_price=mark_price,
            )
        return positions

    def get_pending_orders(self, instrument_ids: Iterable[str]) -> list[AlpacaPendingOrder]:
        """Every open order on ``instrument_ids``, and this engine's own elsewhere, each under the
        first id its ticker was bound to."""
        tickers = {_ticker(instrument_id): instrument_id for instrument_id in instrument_ids}
        with self._lock:
            self._instruments = bound = tickers | self._instruments
        return [
            AlpacaPendingOrder(
                instrument_id=bound.get(ticker, f"alpaca_equity:{ticker}"),
                exchange_order_id=row["id"],
                client_order_id=row["client_order_id"],
                side=row["side"],
                size=row["qty"],
                price=row["limit_price"] or "",
            )
            for row in self._account_open_orders()
            if (ticker := row["symbol"].upper()) in tickers
            or is_own_client_order_id(row["client_order_id"])
        ]

    def _account_open_orders(self) -> list[dict[str, Any]]:
        """Every open order of the account, newest first, each once.

        Raises:
            AlpacaApiError: the list has no provable end: a full page brought no new order, or
                ``ALPACA_OPEN_ORDERS_MAX_PAGES`` pages were full.
        """
        params = {
            "status": "open",
            "direction": "desc",
            "limit": str(ALPACA_OPEN_ORDERS_PAGE_LIMIT),
        }
        found: dict[str, dict[str, Any]] = {}
        for _ in range(ALPACA_OPEN_ORDERS_MAX_PAGES):
            rows = self._rows(ALPACA_ORDERS_PATH, params=params)
            known = len(found)
            found |= {row["id"]: row for row in rows}
            if len(rows) < ALPACA_OPEN_ORDERS_PAGE_LIMIT:
                return list(found.values())
            if len(found) == known:
                break
            last = datetime.fromisoformat(rows[-1]["submitted_at"])
            params = {**params, "until": (last + ALPACA_OPEN_ORDERS_PAGE_OVERLAP).isoformat()}
        raise AlpacaApiError(
            "Your Alpaca account has too many open orders to check. Cancel some, then start again."
        )

    def read_account_snapshot(self) -> AccountSnapshot:
        """``equity``, and gross exposure as long plus absolute short market value. An account
        that may short raises (``AlpacaShortingEnabledError``): Alpaca itself must refuse a short,
        because the sell check reads the position before the POST and two racing sells could
        oversell into one. The equity gate then refuses every new-risk order until shorting is
        off; exits never read it."""
        account = self._account()
        _require_no_shorting(account)
        return AccountSnapshot(
            equity=Decimal(account["equity"]),
            gross_exposure=Decimal(account["long_market_value"])
            + abs(Decimal(account["short_market_value"])),
        )

    @property
    def order_admission(self) -> AllAdmissionGates:
        """The owner's gates for this account (the live authorization; none on paper)."""
        return self._admission

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """One share: the order is floored to whole shares."""
        return ALPACA_SHARE_LOT

    def order_step(self, instrument_id: str) -> Decimal:
        """Fixed one-share order step for Alpaca equity comparison."""
        return ALPACA_SHARE_LOT

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.DAY

    def reconcile_at_startup(self, engine: TradingEngine) -> None:
        """Refuse another account; then cancel the engine's own leftover orders (the customer's
        stay), so a fill racing the cancel is in the positions read; then seed held positions and
        bring unheld instruments to flat. An account that may short still boots, so its positions
        can be exited: the equity gate's account read refuses every new-risk order until shorting
        is off. Two ids of one ticker refuse only after the cancel, so no own order can fill for a
        bot that did not start."""
        instrument_ids = list(self._instrument_ids)
        self._require_declared_account()
        cancel_own_resting_orders(
            engine, self.get_pending_orders, self.cancel_venue_order, instrument_ids, "alpaca"
        )
        reconciled = instruments_to_reconcile(engine, instrument_ids)
        for instrument_id in reconciled:
            self._bind(instrument_id)
        positions = self.get_positions()
        explained = {order.instrument_id for order in engine.customer_orders}
        confirmed_splits = sync_confirmed_equity_splits(
            engine,
            positions,
            instrument_ids=reconciled,
            dust=self.unplaceable_below,
        )
        quantities = {i: p.quantity for i, p in positions.items()}
        reconcile_instruments_against_account(
            engine,
            instrument_ids,
            AccountStartupSnapshot(
                account_quantities=quantities,
                free_quantities=quantities,
                order_step=self.order_step,
                is_contract=lambda _i: False,
                is_equity=lambda _i: True,
                context=AccountCompareContext(
                    explained_orders=explained,
                    confirmed_splits=confirmed_splits,
                ),
            ),
        )

    def _require_declared_account(self) -> None:
        """The token must trade the account declared at launch."""
        account = self._account()
        if account["account_number"] != self._account_number:
            raise AlpacaAccountMismatchError(
                f"Alpaca account {self._account_number!r} was declared at launch but the token "
                f"trades {account['account_number']!r}"
            )

    def _account(self) -> dict[str, Any]:
        account = self._object(ALPACA_ACCOUNT_PATH)
        self._may_short = account["shorting_enabled"] is not False
        return account

    def _payload(self, order: Order) -> dict[str, str]:
        """The create-order body. Raises ``_NotPlaceableError`` for an order that must not go."""
        if len(order.order_id) > ALPACA_CLIENT_ORDER_ID_MAX_LENGTH:
            raise _NotPlaceableError(
                OrderDeclineReason.LOCAL_VALIDATION_FAILED,
                f"client order id is longer than {ALPACA_CLIENT_ORDER_ID_MAX_LENGTH}",
            )
        try:
            ticker = self._bind(order.instrument_id)
        except ValueError as exc:
            raise _NotPlaceableError(OrderDeclineReason.LOCAL_VALIDATION_FAILED, str(exc)) from exc
        quantity = self._admissible(order, ticker)
        payload = {
            "symbol": ticker,
            "qty": _text(quantity),
            "side": order.side,
            "time_in_force": "day",
            "client_order_id": order.order_id,
        }
        if order.order_type == SignalOrderType.MARKET:
            return {**payload, "type": "market"}
        if order.order_type == SignalOrderType.LIMIT and order.limit_price is not None:
            price = alpaca_limit_price(order.limit_price, order.side)
            return {**payload, "type": "limit", "limit_price": _text(price)}
        raise _NotPlaceableError(
            OrderDeclineReason.LOCAL_VALIDATION_FAILED,
            f"unsupported order {order.order_type} with limit price {order.limit_price}",
        )

    def _admissible(self, order: Order, ticker: str) -> Decimal:
        """Whole shares, never opening a short; a reduce-only sell is capped at the shares not
        already committed to open orders. Alpaca has no reduce-only flag, so the broker's own
        position is read first. An exit waits only briefly for it: unread, it goes out as asked
        while the account cannot short."""
        quantity = _whole_shares(order.quantity)
        if order.side == "sell" and order.reduce_only and not self._may_short:
            try:
                quantity = self._reducible(quantity, ticker, ALPACA_EXIT_READ_SECONDS)
            except (AlpacaApiError, requests.exceptions.RequestException) as exc:
                logger.warning(
                    "alpaca_exit_sent_without_position_read",
                    extra={"instrument_id": order.instrument_id, "error": type(exc).__name__},
                )
        elif order.side == "sell" and order.reduce_only:
            quantity = self._reducible(quantity, ticker, None)
        elif order.side == "sell":
            available = _sellable(self._position(ticker, None))
            if quantity > available:
                raise _NotPlaceableError(
                    OrderDeclineReason.LOCAL_VALIDATION_FAILED,
                    f"selling {quantity} {ticker} against {available} available would open a short",
                )
        elif order.reduce_only:
            raise _NotPlaceableError(
                OrderDeclineReason.LOCAL_VALIDATION_FAILED,
                f"a reduce-only buy of {ticker} cannot reduce a long-only position",
            )
        if quantity == 0:
            raise _NotPlaceableError(
                OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO,
                f"{order.quantity} {ticker} is less than one whole share to place",
            )
        return quantity

    def _reducible(self, quantity: Decimal, ticker: str, budget: float | None) -> Decimal:
        """``quantity`` capped at what a sell may take now."""
        row = self._position(ticker, budget)
        available = _whole_shares(max(_sellable(row), Decimal("0")))
        if row is not None and not available and quantity and _signed_position(row) >= quantity:
            raise _NotPlaceableError(
                OrderDeclineReason.UNITS_ON_HOLD, f"open orders hold every {ticker} share"
            )
        return min(quantity, available)

    def _position(self, ticker: str, budget: float | None) -> dict[str, Any] | None:
        return self._object_or_none(f"{ALPACA_POSITIONS_PATH}/{ticker}", budget=budget)

    def _order(self, venue_id: str) -> dict[str, Any] | None:
        return self._object_or_none(f"{ALPACA_ORDERS_PATH}/{venue_id}")

    def _order_by_client_id(
        self, client_order_id: str, *, budget: float | None
    ) -> dict[str, Any] | None:
        return self._object_or_none(
            ALPACA_ORDER_BY_CLIENT_ID_PATH, {"client_order_id": client_order_id}, budget
        )

    def _cancel(self, venue_id: str) -> bool:
        """DELETE the order; ``True`` only on Alpaca's 204 (cancel accepted)."""
        if self._mutation_gateway is not None:
            return self._cancel_via_gateway(venue_id)
        try:
            response = self._read("DELETE", f"{ALPACA_ORDERS_PATH}/{venue_id}", None, None)
        except (AlpacaApiError, requests.exceptions.RequestException) as exc:
            logger.warning(
                "alpaca_cancel_failed",
                extra={"venue_order_id": venue_id, "error": type(exc).__name__},
            )
            return False
        return response.status_code == _HTTP_NO_CONTENT

    def _cancel_via_gateway(self, venue_id: str) -> bool:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._cancel_via_gateway", reason="gateway_missing"
            )
        request = AlpacaGatewayCancelOrderRequest(
            operation_id=f"cxl-{venue_id}-{uuid.uuid4().hex[:12]}",
            venue_order_id=venue_id,
            paper=self._paper,
        )
        outcome = gateway.cancel_mutation(request)
        detail = scrub_telemetry_text(outcome.detail) or ""
        if outcome.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(detail, quarantined=outcome.quarantined)
        if outcome.status is AlpacaGatewayMutationStatus.AMBIGUOUS:
            raise OrderStateUnknownError(
                f"Alpaca gateway cancel outcome ambiguous for {venue_id} ({detail})"
            )
        if outcome.status is AlpacaGatewayMutationStatus.ACCEPTED:
            return True
        logger.warning(
            "alpaca_cancel_failed_gateway",
            extra={"venue_order_id": venue_id, "detail": detail},
        )
        return False

    def _bind(self, instrument_id: str) -> str:
        """Bind ``instrument_id`` to its ticker; two instruments on one ticker raise, because one
        broker holding would then seed both."""
        ticker = _ticker(instrument_id)
        with self._lock:
            bound = self._instruments.setdefault(ticker, instrument_id)
        if bound != instrument_id:
            raise ValueError(f"{bound!r} and {instrument_id!r} both trade Alpaca ticker {ticker}")
        return ticker

    def _instrument(self, ticker: str) -> str:
        with self._lock:
            return self._instruments[ticker]

    def _rows(self, path: str, params: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._found("GET", path, params).json())

    def _object(self, path: str) -> dict[str, Any]:
        return cast(dict[str, Any], self._found("GET", path, None).json())

    def _found(
        self, method: str, path: str, params: Mapping[str, str] | None
    ) -> requests.Response | _GatewayJsonResponse:
        response = self._read(method, path, params, None)
        if response.status_code == _HTTP_NOT_FOUND:
            raise AlpacaApiError(f"{method} {path}: not found", _HTTP_NOT_FOUND)
        return response

    def _object_or_none(
        self, path: str, params: Mapping[str, str] | None = None, budget: float | None = None
    ) -> dict[str, Any] | None:
        response = self._read("GET", path, params, budget)
        if response.status_code == _HTTP_NOT_FOUND:
            return None
        return cast(dict[str, Any], response.json())

    def _require_direct_signing_allowed(self, caller: str) -> None:
        if self._mutation_gateway is not None:
            raise ManagedEnvSigningDeniedError(caller, reason="gateway_mode_no_local_signing")
        require_unmanaged_alpaca_direct_signing(caller)

    def _read_via_gateway(
        self,
        method: str,
        path: str,
        params: Mapping[str, str] | None,
    ) -> _GatewayJsonResponse:
        gateway = self._mutation_gateway
        if gateway is None:
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._read_via_gateway", reason="gateway_missing"
            )
        if method != "GET":
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._read_via_gateway", reason="disallowed_read_method"
            )
        resolved = _resolve_gateway_read(path)
        if resolved is None:
            raise ManagedEnvSigningDeniedError(
                "AlpacaExchangeAdapter._read_via_gateway", reason="disallowed_read_path"
            )
        kind, path_params = resolved
        reply = gateway.read(
            AlpacaGatewayReadRequest(
                kind=kind,
                params={} if params is None else dict(params),
                path_params=path_params,
                paper=self._paper,
            )
        )
        status = reply.http_status
        if _HTTP_OK_FIRST <= status < _HTTP_OK_END or status == _HTTP_NOT_FOUND:
            return _GatewayJsonResponse(reply.payload, status_code=status)
        raise AlpacaApiError(f"GET {path}: HTTP {status}", status)

    def _read(
        self, method: str, path: str, params: Mapping[str, str] | None, budget: float | None
    ) -> requests.Response | _GatewayJsonResponse:
        """A read or cancel: a 2xx or 404 is returned; anything else but a 429, 5xx or timeout
        raises ``AlpacaApiError``, and those are retried up to ``ALPACA_READ_ATTEMPTS`` in all.
        A ``budget`` (seconds left before a settle deadline) allows one attempt and caps each wait
        (connect, per receive) at it."""
        if self._mutation_gateway is not None:
            return self._read_via_gateway(method, path, params)
        self._require_direct_signing_allowed("AlpacaExchangeAdapter._read")
        attempts = ALPACA_READ_ATTEMPTS if budget is None else 1
        cap = ALPACA_READ_TIMEOUT_SECONDS if budget is None else budget
        timeout = (min(ALPACA_CONNECT_TIMEOUT_SECONDS, cap), min(ALPACA_READ_TIMEOUT_SECONDS, cap))
        for attempt in range(1, attempts + 1):
            last = attempt == attempts
            try:
                response = self._session.request(
                    method,
                    self._base_url + path,
                    headers=self._headers,
                    params=params,
                    timeout=timeout,
                )
            except requests.exceptions.Timeout:
                if last:
                    raise
                self._clock.sleep(ALPACA_READ_BACKOFF_SECONDS * attempt)
                continue
            status = response.status_code
            if _HTTP_OK_FIRST <= status < _HTTP_OK_END or status == _HTTP_NOT_FOUND:
                return response
            retryable = status in UNCLEAR_CLIENT_STATUSES or status >= _HTTP_SERVER_ERROR
            if last or not retryable:
                raise AlpacaApiError(
                    f"{method} {path}: HTTP {status}: {scrub_telemetry_text(response.text) or ''}",
                    status,
                )
            hint = parse_retry_after_seconds(response.headers.get(RETRY_AFTER_HEADER))
            self._clock.sleep(hint if hint is not None else ALPACA_READ_BACKOFF_SECONDS * attempt)
        raise AlpacaApiError(f"{method} {path}: no attempt was made")


class _NotPlaceableError(Exception):
    """The order cannot be sent as asked; nothing was sent."""

    def __init__(self, reason: OrderDeclineReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class _ClientIdListing:
    """``settle_place``'s listing for one sent order: the lookup by our client id."""

    adapter: AlpacaExchangeAdapter
    payload: Mapping[str, str]

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """The order under our client id, if Alpaca lists one. One GET, ended by ``deadline``.

        A listed order whose symbol, side or size differs from what was sent is not explained by
        this submission: it may be live, so the order is held (``OrderStateUnknownError``). Any
        other read failure propagates, and ``ExecutionEngine.submit_order`` holds it.
        """
        remaining = deadline - self.adapter._clock.monotonic()
        if remaining <= 0:
            raise TimeoutError("the settle deadline passed before the lookup")
        row = self.adapter._order_by_client_id(order.order_id, budget=remaining)
        if row is None:
            return ()
        listed = (row["symbol"], row["side"], Decimal(row["qty"]))
        sent = (self.payload["symbol"], self.payload["side"], Decimal(self.payload["qty"]))
        if listed != sent:
            raise OrderStateUnknownError(
                f"Alpaca order under client id {order.order_id} is {listed}, sent {sent}"
            )
        return (
            ListedPlacement(
                row["id"], venue_failed=alpaca_status(row["status"]) is OrderStatus.REJECTED
            ),
        )


@dataclass(frozen=True)
class _SentClose:
    ticker: str
    quantity: Decimal
    sent_at: datetime
    position_before: Decimal | None = None
    may_have_client_id: bool = False


@dataclass(frozen=True)
class _CloseListing:
    """``settle_place``'s listing for one close call: the orders it can have made."""

    adapter: AlpacaExchangeAdapter
    sent: _SentClose

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        remaining = deadline - self.adapter._clock.monotonic()
        if remaining <= 0:
            raise TimeoutError("the settle deadline passed before the lookup")
        rows = self.adapter._close_orders(self.sent, remaining)
        return [ListedPlacement(row["id"], venue_failed=False) for row in rows]


def _require_no_shorting(account: Mapping[str, Any]) -> None:
    if account["shorting_enabled"] is not False:
        raise AlpacaShortingEnabledError(
            f"Alpaca account reports shorting_enabled={account['shorting_enabled']!r}; this "
            "long-only venue trades only an account with shorting disabled (no_shorting)"
        )


def _whole_shares(quantity: Decimal) -> Decimal:
    return quantity.to_integral_value(rounding=ROUND_FLOOR)


def _row_status(row: Mapping[str, Any]) -> OrderStatus:
    """An open status with fills is part-filled, whatever word the venue used."""
    status = alpaca_status(row["status"])
    if status is OrderStatus.OPEN and Decimal(row["filled_qty"]) > 0:
        return OrderStatus.PARTIALLY_FILLED
    return status


def _place_answer(response: requests.Response, order: Order) -> PlaceAnswer:
    """What the POST's answer proves. Only a 2xx body naming an order under our client id is an
    acceptance. A definite 4xx is a refusal the listing must confirm: Alpaca's answer to a
    duplicate client id is unproven (owner test T3) and would name a live order, so the order
    is declined only when the client-id lookup does not list it. A 401 or 403 is no answer to a
    duplicate, and the lookup may be refused like the order, so an exit takes it as proof and can be
    tried again. Any other error status is no verdict (held unless listed)."""
    status = response.status_code
    cause = _refusal_text(response)
    if order.reduce_only and status in _HTTP_NOT_ALLOWED:
        return PlaceAnswer(None, status, None, cause)
    if definite_refusal_status(status):
        return PlaceAnswer(None, None, _refusal_text(response), cause)
    if not _HTTP_OK_FIRST <= status < _HTTP_OK_END:
        return PlaceAnswer(None, status, None, cause)
    try:
        body = response.json()
    except ValueError:
        return PlaceAnswer(None, status, None, cause)
    if isinstance(body, Mapping):
        venue_id = body.get("id")
        echoed = body.get("client_order_id")
        if (
            isinstance(venue_id, str)
            and isinstance(echoed, str)
            and venue_id.strip()
            and echoed == order.order_id
        ):
            return PlaceAnswer(venue_id, status, None, cause)
    return PlaceAnswer(None, status, None, cause)


def _refusal_text(response: requests.Response) -> str:
    """Alpaca's own code, message and reject reason. The rest of the body can name an order,
    and a text that differs for each order would tell the owner of one refusal again and again."""
    raw = f"HTTP {response.status_code}: {response.text[:200]}"
    try:
        body = response.json()
    except ValueError:
        return raw
    if isinstance(body, Mapping) and isinstance(body.get("message"), str):
        text = f"HTTP {response.status_code}: code {body.get('code')}: {body['message']}"
        reason = body.get("reject_reason")
        return f"{text} ({reason})" if reason else text
    return raw


def _close_answer(response: requests.Response) -> PlaceAnswer:
    """What the close call's answer proves: a 2xx body is the order it made. A definite 4xx (no
    position, shares held by an open order) made none, and no id of ours can hide a duplicate."""
    status = response.status_code
    cause = _refusal_text(response)
    if not _HTTP_OK_FIRST <= status < _HTTP_OK_END:
        return PlaceAnswer(None, status, None, cause)
    try:
        body = response.json()
    except ValueError:
        return PlaceAnswer(None, status, None, cause)
    venue_id = body.get("id") if isinstance(body, Mapping) else None
    if isinstance(venue_id, str) and venue_id.strip():
        return PlaceAnswer(venue_id, status, None, cause)
    return PlaceAnswer(None, status, None, cause)


@dataclass(frozen=True)
class _DeclineTelemetry:
    sent_at: datetime | None = None
    best_bid: Decimal | None = None
    best_ask: Decimal | None = None
    quote_as_of: datetime | None = None


def _utc_timestamp(value: object) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            return None
        ts = parsed.to_pydatetime(warn=False)
    except (ValueError, TypeError, OverflowError) as exc:
        logger.debug("alpaca_timestamp_unparseable", extra={"error_type": type(exc).__name__})
        return None
    if not isinstance(ts, datetime) or pd.isna(ts):
        return None
    if ts.tzinfo is None or ts.utcoffset() is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _positive_decimal_or_none(value: object) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        logger.debug("alpaca_decimal_unparseable", extra={"error_type": type(exc).__name__})
        return None
    if not parsed.is_finite() or parsed <= 0:
        return None
    return parsed


def _parse_alpaca_quote(
    payload: object,
) -> tuple[Decimal | None, Decimal | None, datetime | None]:
    if not isinstance(payload, Mapping):
        return None, None, None
    quote = payload.get("quote")
    if not isinstance(quote, Mapping):
        return None, None, None
    best_bid = _positive_decimal_or_none(quote.get("bp"))
    best_ask = _positive_decimal_or_none(quote.get("ap"))
    if best_bid is None and best_ask is None:
        return None, None, None
    quote_as_of = _utc_timestamp(quote.get("t"))
    return best_bid, best_ask, quote_as_of


def _declined(
    order: Order,
    reason: OrderDeclineReason,
    message: str,
    *,
    telemetry: _DeclineTelemetry | None = None,
) -> OrderSubmission:
    snap = telemetry or _DeclineTelemetry()
    return OrderSubmission(
        order_id=order.order_id,
        success=False,
        error_message=scrub_telemetry_text(message),
        decline_reason=reason,
        sent_at=snap.sent_at,
        best_bid=snap.best_bid,
        best_ask=snap.best_ask,
        quote_as_of=snap.quote_as_of,
    )
