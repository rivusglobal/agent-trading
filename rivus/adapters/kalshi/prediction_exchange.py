"""Kalshi LIVE ``ExchangeAdapter`` over the ``kalshi_python_async`` SDK.

NOTHING CAN BE PLACED OR CANCELLED BY THIS DECISION: without a ``KalshiLiveOrderPermit``
``submit_order`` declines ``TRADING_NOT_AUTHORIZED`` and every cancel (``cancel_order``, the
startup ``cancel_venue_order``) returns ``False``, all with zero requests. Nothing mints a permit.
The module-private sentinel the permit needs is a TRIPWIRE, not a lock (it is readable as a module
attribute): the architecture scan flags every reference to it
(``tests/architecture/test_kalshi_live_order_permit_stays_unminted.py``), and the wall is that the
adapter is UNREACHABLE: ``RivusConfig.validate`` refuses ``exchange='kalshi'`` and ``V3Runner`` has
no Kalshi branch, so only tests construct it.

Everything below about the real SDK is UNVERIFIED -- no Kalshi account (demo or real) has been
touched, and these are exactly what the user's demo rung must check: the ``KalshiClient``
constructor signature, whether its methods are coroutines (``kalshi_python_async`` -- this adapter
calls them synchronously), the shape of the pydantic order and position models (``*_dollars`` /
``*_fp`` fields versus the integer-cent fields read here), the ``ApiException`` shape, and the
fee and holding semantics. The base URL is pinned to ``KALSHI_PRODUCTION_URL``; the key file must be
a 0600 file the secrets loader wrote (``KALSHI_KEY_FILE_PREFIX``).

It raises the typed ``KalshiApiError`` and connects with one authenticated read.
SDK exception text NEVER leaves the SDK boundary (``_sdk_failure``): it can embed the key id and
signed request headers, so only the HTTP status and the exception class name are kept, and the
``KalshiApiError`` is raised outside the ``except`` so no ``__context__`` carries the raw exception.

* Identity: instrument ids are ``kalshi:<ticker>`` and name the YES contract of a binary market.
  Long-only: a BUY opens or adds, a SELL closes within the venue-reported YES holding LESS the
  sells already open on the ticker (resting at the venue, or placed here and not yet seen terminal),
  so two sells of the whole position cannot both be accepted; an unreadable holding or open-order
  listing declines. Whether the create request model has a reduce-only or position-capped option
  that would make the venue enforce the same bound is UNVERIFIED (the SDK is not installed), so none
  is sent -- the demo rung must check it and whether Kalshi rejects or flips an oversell. A NO
  holding (negative ``position``) is never translated into a YES short: its encoding is
  unverified, so reading one raises ``KalshiApiError``.
* Money: Decimal dollars everywhere; integer cents appear only in the wire payloads and replies.
  Prices are whole cents in [0.01, 0.99], a finer limit moved to the safer cent; quantities whole
  contracts. A LIMIT is GTC or IOC; a MARKET order is sent as an IOC limit, so nothing rests: a
  reduce-only one (every stop) at the worst price its side allows, any other at the best opposite
  price (``crossing_limit_price``). The engine sends again what a thin book left. There is NO
  per-order contract or notional cap (by design):
  a buy is sent at whatever size the engine sized. The only size check besides whole contracts is
  ``KALSHI_MAX_QUANTITY`` (10**18), which keeps a quantity that cannot be a contract count
  (``1E+500000``) away from ``int()``. A sell is bounded by the held YES count less open sells.
* Idempotency: ``order.order_id`` is the venue ``client_order_id``. The create is sent once and
  its outcome decided by the shared ``settle_place``: a definitive 4xx declines
  (``VENUE_REJECTED``); any other failure is settled by listing reads by client id, which adopt a
  late landing; an order absent from every read, or an unreadable listing, raises
  ``OrderStateUnknownError`` (the live adapter HALTS and resolves it through
  ``get_order_by_client_id`` -- it is never declined and resubmitted under a new id). Kalshi
  records no failed order, so a listed order is always adopted. The in-memory id map is rebuilt
  after a restart by
  that same lookup, driven by the engine's persisted in-flight link.
* Fills: one aggregate ``Fill`` per terminal order with ``fill_count > 0``, priced at the venue's
  fill cost / count, with the venue-reported ``taker_fees + maker_fees`` as fees. A missing cost or
  fee field raises; no fee is ever computed from a constant. ``KALSHI_LIVE_ADAPTER_POLICY`` cancels
  an unfilled limit at the fill timeout so every order is terminal before its fills are read.
* Cancel: ``True`` only once a read shows the order terminal. A failed cancel followed by an
  unreadable order raises ``OrderStateUnknownError``.
* Unresolved sells: a sell whose create outcome is unknown raises ``OrderStateUnknownError`` and
  its venue id is unknown, so it cannot be counted against later sells. The engine halt does NOT
  cover this: ``LiveAdapter`` halts on that exception but the halt only blocks non-reduce-only
  entries, and ``LiveAdapter.reconcile`` frees a reduce-only sell after repeated aged not-found
  lookups (a single one holds: the order may still land late). So the adapter latches the ticker
  itself (``_unresolved_sells``,
  keyed by ticker AND client id): every later sell on it declines ``ORDER_BOOK_UNAVAILABLE`` (an
  adapter may not return the engine-layer ``ORDER_STATE_UNRESOLVED``: the engine raises on it)
  until ``get_order_by_client_id`` finds the order (it is then tracked and counted). Nothing asks
  again after the engine's single not-found lookup, and a create that never reached Kalshi stays
  latched: only a RESTART clears it (startup cancels resting orders and re-reads holdings);
  ``connect()`` on the same instance does not. Restarting a live engine is user-only. The client
  id is never re-sent: Kalshi's dedup of a repeated client id is unverified.
* Lagging positions after a late find: when the found sell has filled (or still rests), the
  positions view may still show the holding it had when the sell was sent. The ticker's sells
  decline until the view shows at most the ceiling ``max(0, held_when_sent - fill_count)``
  (``_held_ceiling``; never negative, so a flat view clears it). Rules:
  (1) ANY successful positions read of the ticker (``_held_yes``, ``get_positions``,
  ``reconcile_at_startup``) showing held <= ceiling clears it, whether or not a sell is attempted;
  (2) a buy submitted through ``submit_order`` while THIS ceiling stands raises it by the fills
  seen at ``get_fills`` / ``get_order_status`` polls (a cancel alone credits nothing until the
  next poll), so the buy cannot block sells; the buy is forgotten when the ceiling clears or is
  replaced, so it is never credited to another ceiling. An adopted buy, a buy placed before the
  find and an out-of-process fill are NOT credited: the view then stays above the ceiling and
  sells decline until a read shows held <= ceiling (fail-closed, the safe side);
  (3) while the found sell is not terminal the ceiling is kept (no read clears it) and every sell
  on the ticker declines (so only one found sell per ticker is ever non-terminal; a sell that
  rests forever blocks the ticker until it is cancelled), and once the sell is first seen terminal
  the ceiling is lowered by the fills seen since the find, so a remainder that fills while the
  view lags is bounded too.
* Open-order sides: an order counts against the sell bound unless it is a YES buy, so a resting
  buy of NO (which nets against a held YES) is counted. ``action`` must be buy/sell and ``side``
  yes/no; anything else is a malformed reply and the sell declines.
* Residual risk (documented, not handled): the holding is read from the positions view, which can
  lag a fill, and sells placed outside this process are seen only through the resting listing.
* Caller contract: the engine serialises calls; ``_submit_lock`` additionally makes each
  submission's bound check and create atomic, and ``_lock`` guards the in-memory maps.
There is no per-order contract or notional cap (owner ruling): a buy is sent at the size the engine
sized.
"""

from __future__ import annotations

import logging
import os
import re
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

from rivus.adapters.kalshi.live_order_permit import KalshiLiveOrderPermit
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.infra.failures.closed import capture_failure, fail_closed
from rivus.core.infra.failures.lens import FailureLens, no_emit
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.market_cross import crossing_limit_price
from rivus.core.trading.engine.execution.live_adapter import LiveAdapterPolicy
from rivus.core.trading.engine.venue.own_orders import is_own_client_order_id
from rivus.core.trading.engine.venue.reconciliation import (
    cancel_own_resting_orders,
    instruments_to_reconcile,
    positions_to_follow,
    reconcile_flat_instruments,
    reconcile_perp_positions,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.live.constant import (
    KALSHI_CENTS_PER_DOLLAR,
    KALSHI_INSTRUMENT_PREFIX,
    KALSHI_KEY_FILE_PREFIX,
    KALSHI_MAX_PAGES,
    KALSHI_MAX_QUANTITY,
    KALSHI_MIN_REQUEST_INTERVAL_SECONDS,
    KALSHI_PRODUCTION_URL,
    KALSHI_TICK,
)
from rivus.core.trading.live.execution_engine import (
    ExecutionError,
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

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine


from dataclasses import dataclass

from rivus.core.contracts.signal import SignalOrderType


class KalshiApiError(Exception):
    """Kalshi SDK/HTTP failure (auth rejected, network, missing SDK) on a read path.

    Reads must raise this instead of returning empty results, so bad credentials never
    look like "no positions". Order submission and cancel keep their REJECTED / False
    contract and do not raise.
    """

    @property
    def status_code(self) -> int | None:
        """HTTP status extracted from ``_sdk_failure`` message, if present."""
        return _failure_status(self)


@dataclass(frozen=True)
class KalshiPendingOrder:
    """Structurally identical to ``OKXPendingOrder`` / ``CoinbasePendingOrder``."""

    instrument_id: str
    exchange_order_id: str
    client_order_id: str
    side: str
    size: str
    price: str


@dataclass(frozen=True)
class KalshiTrackedOrder:
    venue_order_id: str
    instrument_id: str
    ticker: str
    action: str


@dataclass(frozen=True)
class KalshiUnresolvedSell:
    ticker: str
    held_when_sent: int


@dataclass(frozen=True)
class KalshiVenueOrder:
    """``fill_cost`` and ``fees`` are totals over ``fill_count`` contracts, in dollars."""

    order_id: str
    client_order_id: str
    ticker: str
    action: str
    side: str
    status: str
    fill_count: int
    remaining_count: int
    limit_price: Decimal
    fill_cost: Decimal
    fees: Decimal


logger = logging.getLogger(__name__)

_T = TypeVar("_T")

KALSHI_LIVE_ADAPTER_POLICY = LiveAdapterPolicy(
    # Fills are one aggregate per terminal order, so an unfilled limit is cancelled at the
    # timeout and nothing rests between bars.
    cancel_unfilled_limit_at_timeout=True,
    populate_requested_trade_fields=True,
)

# A reply that is not the expected shape: a missing key, a non-mapping, a non-integer cents
# field, a price outside (0, 1). ``InvalidOperation`` is an ``ArithmeticError``.
_MALFORMED_RESPONSE = (AttributeError, TypeError, ValueError, KeyError, ArithmeticError)
_ORDER_STATUS_RESTING = "resting"
_ORDER_STATUS_CANCELED = "canceled"
_ORDER_STATUS_EXECUTED = "executed"
_TERMINAL = frozenset({_ORDER_STATUS_CANCELED, _ORDER_STATUS_EXECUTED})
_KNOWN_STATUS = _TERMINAL | {_ORDER_STATUS_RESTING}
_SIDE_YES = "yes"
_SIDE_NO = "no"
_TIME_IN_FORCE = {"GTC": "good_till_canceled", "IOC": "immediate_or_cancel"}
_VALID_SIDES = ("buy", "sell")
_VALID_VENUE_SIDES = (_SIDE_YES, _SIDE_NO)
# The only error text this module produces for an SDK failure: ``"<call> failed: <status>
# <Class>"``.
_STATUS_PREFIX = re.compile(r"^\S+ failed: (\d{3})\b")
# The generated client's ``ApiException`` text, anchored at the very start: ``(400)\nReason: ...``.
# A bare number anywhere else in free text (``400ms``, ``499 client closed``) is never a status.
_API_EXCEPTION_TEXT = re.compile(r"\A\((\d{3})\)\nReason: ")
_API_EXCEPTION_CLASS = "ApiException"


class _Reply(Protocol):
    """What the adapter reads of a Kalshi reply: ``reply["key"]``, ``reply.get("key")`` and, for a
    rows list, iteration. The shape is UNVERIFIED against the real SDK (module docstring)."""

    def __getitem__(self, key: str, /) -> _Reply: ...

    def get(self, key: str, /) -> _Reply | None: ...

    def __iter__(self) -> Iterator[_Reply]: ...


class _StatusCarrier(Protocol):
    """The ``status`` the generated ``ApiException`` carries."""

    status: object


def _sdk_failure(what: str, exc: BaseException) -> str:
    """The only part of an SDK failure that may leave the SDK boundary: status and class name.

    SDK exceptions embed the request and response (key id, signature headers, body); none of
    their text is kept. The status is trusted ONLY from the SDK's own ``ApiException`` -- its
    ``status`` attribute when that is exactly an ``int``, else the anchored ``(NNN)`` + ``Reason:``
    text it formats -- never from digits in free text. Anything else is reported as unknown, which
    is never a definitive rejection, so an unresolved create halts instead of being declined and
    resubmitted.
    """
    name = stored_class_name(exc)
    status = (
        _api_exception_status(exc)
        if any(cls.__name__ == _API_EXCEPTION_CLASS for cls in type(exc).__mro__)
        else None
    )
    if status is None or not 100 <= status <= 599:
        return f"{what} failed: {name} (HTTP status unknown)"
    return f"{what} failed: {status} {name}"


def _api_exception_status(exc: BaseException) -> int | None:
    """The status an ``ApiException`` itself reports, or ``None`` (a hostile exception included)."""

    def read() -> int | None:
        try:
            attribute = cast("_StatusCarrier", exc).status
        except AttributeError:
            attribute = None
        if type(attribute) is int:
            return attribute
        match = _API_EXCEPTION_TEXT.match(str(exc))
        return int(match.group(1)) if match else None

    # A hostile ``status`` or ``__str__`` must not escape raw: any failure reads as no status.
    return fail_closed("kalshi_api_exception_status", read, otherwise=lambda _failure: None)


def _sdk_attempt(what: str, call: Callable[[], _T]) -> tuple[_T | None, str | None]:
    """``(call(), None)``, or ``(None, failure)`` when the SDK call raises.

    ``failure`` is the ``_sdk_failure`` text (status and class name only). The exception never
    leaves the boundary, so a ``KalshiApiError`` raised from the failure carries no
    ``__context__``.
    """
    return capture_failure(
        f"kalshi.{what}",
        lambda: (call(), None),
        lens=FailureLens(lambda _exc: "", lambda exc: _sdk_failure(what, exc), no_emit),
        otherwise=lambda record: (None, record.detail),
    )


def _parsed(method: str, parse: Callable[..., _T], *args: object) -> _T:
    """Run ``parse(*args)`` over a venue reply; a malformed reply becomes a ``KalshiApiError``.

    The error names the missing field or the error class only (a reply value is never echoed) and
    is raised AFTER the ``except``, so no ``__context__`` carries the raw exception.
    """
    try:
        return parse(*args)
    except _MALFORMED_RESPONSE as exc:
        field = exc.args[0] if isinstance(exc, KeyError) and exc.args else None
        detail = f"missing field {field!r}" if isinstance(field, str) else stored_class_name(exc)
    raise KalshiApiError(f"{method} returned a malformed response: {detail}") from None


def _failure_status(cause: KalshiApiError) -> int | None:
    """The HTTP status ``_sdk_failure`` put at the head of the error text, or ``None``."""
    match = _STATUS_PREFIX.match(str(cause))
    return None if match is None else int(match.group(1))


def _validate_key_file(key_file: str) -> None:
    """The key file must be one the secrets loader wrote: ``rivus_kalshi_*`` in the temp dir,
    0600."""
    path = Path(key_file)
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_mode & 0o077
        or info.st_uid != os.getuid()
        or path.parent.resolve() != Path(tempfile.gettempdir()).resolve()
        or not path.name.startswith(KALSHI_KEY_FILE_PREFIX)
    ):
        raise ValueError("key_file must be a 0600 temp file written by the secrets loader")


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected an integer, got {value!r}")
    return value


def _non_negative(value: object) -> int:
    """An order's fill or remaining count: a negative one would shrink the open-sell total."""
    count = _count(value)
    if count < 0:
        raise ValueError(f"expected a non-negative count, got {count}")
    return count


def _dollars(cents: object) -> Decimal:
    return Decimal(_count(cents)) / KALSHI_CENTS_PER_DOLLAR


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected text, got {value!r}")
    return value


def _ticker(instrument_id: str) -> str:
    if not instrument_id.startswith(KALSHI_INSTRUMENT_PREFIX):
        raise ValueError(f"{instrument_id!r} is not a Kalshi instrument")
    ticker = instrument_id[len(KALSHI_INSTRUMENT_PREFIX) :]
    if not ticker:
        raise ValueError(f"{instrument_id!r} carries no ticker")
    return ticker


def _venue_order(row: _Reply) -> KalshiVenueOrder:
    status = _text(row["status"])
    if status not in _KNOWN_STATUS:
        raise ValueError(f"unknown order status {status!r}")
    action = _text(row["action"])
    if action not in _VALID_SIDES:
        raise ValueError(f"unknown order action {action!r}")
    side = _text(row["side"])
    if side not in _VALID_VENUE_SIDES:
        raise ValueError(f"unknown order side {side!r}")
    return KalshiVenueOrder(
        order_id=_text(row["order_id"]),
        client_order_id=_text(row["client_order_id"]),
        ticker=_text(row["ticker"]),
        action=action,
        side=side,
        status=status,
        fill_count=_non_negative(row["fill_count"]),
        remaining_count=_non_negative(row["remaining_count"]),
        limit_price=_dollars(row["yes_price"]),
        fill_cost=_dollars(row["taker_fill_cost"]) + _dollars(row["maker_fill_cost"]),
        fees=_dollars(row["taker_fees"]) + _dollars(row["maker_fees"]),
    )


def _page(response: _Reply, rows_key: str) -> tuple[list[_Reply], _Reply | None]:
    return list(response[rows_key]), response.get("cursor")


def _created_order_id(response: _Reply) -> str:
    order_id = _text(response["order"]["order_id"])
    if not order_id.strip():
        raise ValueError("the created order carries a blank order id")
    return order_id


def _position_row(
    row: _Reply, wanted: frozenset[str] | None
) -> tuple[str, str, int, Decimal] | None:
    ticker = _text(row["ticker"])
    instrument_id = f"{KALSHI_INSTRUMENT_PREFIX}{ticker}"
    held = _count(row["position"])
    if held == 0 or (wanted is not None and instrument_id not in wanted):
        return None
    if held < 0:
        raise KalshiApiError("a position of NO contracts was reported; the encoding is unverified")
    return ticker, instrument_id, held, _dollars(row["market_exposure"]) / held


def _venue_position(instrument_id: str, held: int, entry: Decimal, mark: Decimal) -> VenuePosition:
    return VenuePosition(
        instrument_id=instrument_id, quantity=Decimal(held), entry_price=entry, mark_price=mark
    )


def _held_in_row(row: _Reply, ticker: str) -> int:
    if _text(row["ticker"]) != ticker:
        return 0
    position = _count(row["position"])
    if position < 0:
        raise KalshiApiError(f"{ticker} holds NO contracts; the encoding is unverified")
    return position


def _last_price(response: _Reply) -> Decimal:
    return _dollars(response["market"]["last_price"])


def _top_of_book(response: _Reply) -> tuple[Decimal, Decimal]:
    """(best YES bid, best YES ask) in dollars; 0 is an empty side."""
    return _dollars(response["market"]["yes_bid"]), _dollars(response["market"]["yes_ask"])


def _order_row(response: _Reply) -> KalshiVenueOrder:
    return _venue_order(response["order"])


def _venue_orders(rows: list[_Reply]) -> list[KalshiVenueOrder]:
    return [_venue_order(row) for row in rows]


def _own_or_on(rows: list[_Reply], tickers: Collection[str]) -> list[KalshiVenueOrder]:
    return [
        _venue_order(row)
        for row in rows
        if _text(row["ticker"]) in tickers or is_own_client_order_id(_text(row["client_order_id"]))
    ]


def _size_and_price_decline(
    quantity: Decimal, limit_price: Decimal
) -> tuple[OrderDeclineReason, str] | None:
    """The decline for a finite order that is not whole contracts priced within the venue's
    domain."""
    if quantity <= 0:
        return OrderDeclineReason.ZERO_QUANTITY, "non-positive"
    if quantity > KALSHI_MAX_QUANTITY:  # before int(): 1E+500000 is finite and whole
        return OrderDeclineReason.LOCAL_VALIDATION_FAILED, "quantity out of range"
    if quantity != quantity.to_integral_value():
        return OrderDeclineReason.LOCAL_VALIDATION_FAILED, "whole contracts only"
    if not KALSHI_TICK <= limit_price <= 1 - KALSHI_TICK:
        return OrderDeclineReason.PRICE_OUT_OF_DOMAIN, "price outside [0.01, 0.99]"
    return None


class KalshiLiveExchangeAdapter:
    """Submit, read and cancel Kalshi orders behind the shared live stack."""

    execution_venue = EXCHANGE_ADAPTER

    def __init__(
        self,
        *,
        api_key: str,
        key_file: str,
        permit: KalshiLiveOrderPermit | None,
    ) -> None:
        if not api_key or not key_file:
            raise ValueError("api_key and key_file are required")
        _validate_key_file(key_file)
        if permit is not None:
            if type(permit) is not KalshiLiveOrderPermit:
                raise ValueError("permit must be exactly a KalshiLiveOrderPermit or None")
            permit.verify()
        self._api_key = api_key
        self._key_file = key_file
        self._permit = permit
        self._client: object | None = None
        self._lock = threading.Lock()
        self._submit_lock = threading.Lock()
        self._last_request = 0.0
        self._orders: dict[str, KalshiTrackedOrder] = {}
        self._last_fill_count: dict[str, int] = {}
        # Sells placed or adopted by this instance and not yet seen terminal: venue order id ->
        # ticker.
        self._unsettled_sells: dict[str, str] = {}
        # Sells whose create outcome is unknown: (ticker, client order id) -> the sell. Blocks
        # further sells on the ticker until the order is found by client id; only a restart clears
        # a sell that never reached Kalshi.
        self._unresolved_sells: dict[tuple[str, str], KalshiUnresolvedSell] = {}
        # Ticker -> the most YES contracts the positions view may still show once a late-found
        # sell's fills are reflected in it; sells decline while the view shows more.
        self._held_ceiling: dict[str, int] = {}
        # A found sell that was not terminal: venue order id -> (ticker, fill count at the find).
        # Its ticker's ceiling cannot be cleared, and is lowered by later fills once it is terminal.
        self._ceiling_waits: dict[str, tuple[str, int]] = {}
        # Buys placed while a ceiling stood: client order id -> ticker; their fills raise the
        # ceiling.
        self._ceiling_buys: dict[str, str] = {}

    # ------------------------------------------------------------------ connection

    def connect(self) -> None:
        """Build the SDK client and verify the credentials with one authenticated read.

        Raises:
            KalshiApiError: the SDK is not installed or Kalshi rejected the read.
        """
        try:
            from kalshi_python_async import KalshiClient
        except ImportError as exc:
            raise KalshiApiError("kalshi_python_async is not installed") from exc
        client, failure = _sdk_attempt(
            "client construction",
            lambda: KalshiClient(
                api_key=self._api_key, key_file=self._key_file, base_url=KALSHI_PRODUCTION_URL
            ),
        )
        if failure is not None:
            raise KalshiApiError(failure) from None
        self._client = client
        try:
            self._call("get_positions")
        except KalshiApiError:
            self._client = None
            raise
        logger.info("kalshi_live_connected", extra={"base_url": KALSHI_PRODUCTION_URL})

    def _call(self, method: str, **kwargs: object) -> _Reply:
        """Rate-limited SDK call; any SDK/HTTP failure becomes ``KalshiApiError``.

        The error carries only the HTTP status and exception class (``_sdk_failure``) and is raised
        outside the ``except``, so neither its text nor its ``__context__`` holds SDK text.
        """
        if self._client is None:
            raise KalshiApiError(f"{method}: adapter is not connected")
        with self._lock:
            wait = KALSHI_MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
        reply, failure = _sdk_attempt(method, lambda: getattr(self._client, method)(**kwargs))
        if failure is not None:
            raise KalshiApiError(failure) from None
        return cast("_Reply", reply)

    def _pages(self, method: str, rows_key: str, **params: object) -> list[_Reply]:
        rows: list[_Reply] = []
        cursor: _Reply | None = None
        for _ in range(KALSHI_MAX_PAGES):
            kwargs = dict(params) if cursor is None else {**params, "cursor": cursor}
            response = self._call(method, **kwargs)
            page, cursor = _parsed(method, _page, response, rows_key)
            rows.extend(page)
            if not cursor:
                return rows
        raise KalshiApiError(f"{method} did not finish within {KALSHI_MAX_PAGES} pages")

    # ------------------------------------------------------------------ ExchangeAdapter

    def submit_order(self, order: Order) -> OrderSubmission:
        if self._permit is None:
            return self._declined(
                order, OrderDeclineReason.TRADING_NOT_AUTHORIZED, "no KalshiLiveOrderPermit"
            )
        try:
            ticker = _ticker(order.instrument_id)
        except ValueError as exc:
            return self._declined(order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, str(exc))
        if order.order_type is SignalOrderType.MARKET:
            priced = self._marketable_limit(order, ticker)
            if isinstance(priced, OrderSubmission):
                return priced
            order = priced
        if order.order_type is not SignalOrderType.LIMIT:
            return self._declined(
                order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, "MARKET/LIMIT only"
            )
        if order.limit_price is None:
            return self._declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, "no price")
        if not (order.quantity.is_finite() and order.limit_price.is_finite()):
            return self._declined(
                order,
                OrderDeclineReason.LOCAL_VALIDATION_FAILED,
                "quantity and price must be finite",
            )
        if order.time_in_force not in _TIME_IN_FORCE:
            return self._declined(order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, "GTC/IOC only")
        if order.side not in _VALID_SIDES:
            return self._declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, "bad side")
        size_decline = _size_and_price_decline(order.quantity, order.limit_price)
        if size_decline is not None:
            return self._declined(order, *size_decline)
        price_cents = int(limit_price_on_tick(order.limit_price, KALSHI_TICK, order.side).scaleb(2))
        count = int(order.quantity)
        if order.side == "buy":
            if order.reduce_only:
                return self._declined(
                    order,
                    OrderDeclineReason.REDUCE_ONLY_VIOLATION,
                    "long-only: a buy cannot reduce",
                )
        # One submission at a time: the bound check and the create are a single step, so two
        # threads cannot both pass the check before either order exists. In memory only.
        with self._submit_lock:
            return self._place(order, ticker, count, price_cents)

    def _marketable_limit(self, order: Order, ticker: str) -> Order | OrderSubmission:
        """A MARKET order as an IOC limit (see ``crossing_limit_price`` for the price), so nothing
        rests and a remainder is sent again while the position remains."""
        try:
            bid, ask = _parsed("get_market", _top_of_book, self._call("get_market", ticker=ticker))
        except KalshiApiError as exc:  # nothing was sent: a definite not-sent decline
            return self._declined(
                order, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE, f"price read failed: {exc}"
            )
        price = crossing_limit_price(
            order.side, bid, ask, KALSHI_TICK, reduce_only=order.reduce_only
        )
        if price is None:
            return self._declined(
                order, OrderDeclineReason.PRICE_UNAVAILABLE, "no opposite price to cross"
            )
        return replace(
            order, order_type=SignalOrderType.LIMIT, limit_price=price, time_in_force="IOC"
        )

    def _place(self, order: Order, ticker: str, count: int, price_cents: int) -> OrderSubmission:
        with self._lock:
            known = self._orders.get(order.order_id)
            unresolved = any(latched == ticker for latched, _ in self._unresolved_sells)
        if known is not None:
            return OrderSubmission(
                order_id=order.order_id, success=True, exchange_order_id=known.venue_order_id
            )
        sent: KalshiUnresolvedSell | None = None
        if order.side == "sell":
            if unresolved:
                return self._declined(
                    order,
                    OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                    f"an earlier sell on {ticker} has an unknown outcome; not sold until it "
                    "resolves",
                )
            # Bounded by the held YES count LESS the sells already open on the ticker: two resting
            # sells of the whole position must not both be accepted. Fails closed on any read.
            # Open sells are read BEFORE the holding: a fill landing between the two reads shrinks
            # the holding but not the stale open total, so a race can only decline, never oversell.
            try:
                already_open = self._open_sell_quantity(ticker)
                held = self._held_yes(ticker)
            except KalshiApiError as exc:  # nothing was sent: a definite not-sent decline
                return self._declined(
                    order, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE, f"position read failed: {exc}"
                )
            with self._lock:  # ``_held_yes`` already cleared the ceiling if the view is under it
                ceiling = self._held_ceiling.get(ticker)
                awaiting = self._awaiting_found_sell(ticker)
            if ceiling is not None and held > ceiling:
                return self._declined(
                    order,
                    OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                    f"positions show {held} held; a late-found sell leaves at most {ceiling}",
                )
            if count > held - already_open:
                return self._declined(
                    order,
                    OrderDeclineReason.EXCEEDS_HELD_TOKEN,
                    f"long-only: sell {count} exceeds held {held} less {already_open} already open",
                )
            if awaiting:  # at most one found sell per ticker is ever non-terminal
                return self._declined(
                    order,
                    OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                    f"a late-found sell on {ticker} is not terminal; not sold until it is",
                )
            sent = KalshiUnresolvedSell(ticker=ticker, held_when_sent=held)
        if self._client is None:  # nothing was sent
            return self._declined(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                "create_order: adapter is not connected",
            )
        sent_at = datetime.now(timezone.utc)
        try:
            response = self._call(
                "create_order",
                ticker=ticker,
                side=_SIDE_YES,
                action=order.side,
                count=count,
                type="limit",
                yes_price=price_cents,
                client_order_id=order.order_id,
                time_in_force=_TIME_IN_FORCE[order.time_in_force],
            )
            venue_order_id = _parsed("create_order", _created_order_id, response)
        except KalshiApiError as exc:
            answer = PlaceAnswer(None, _failure_status(exc), None, str(exc))
        else:
            answer = PlaceAnswer(venue_order_id, None, None, "create_order named the order")
        if (
            answer.venue_order_id is None
            and not definite_refusal_status(answer.http_status)
            and sent is not None
        ):
            with self._lock:
                self._unresolved_sells[(ticker, order.order_id)] = sent
        submission = settle_place(
            order, answer, _ClientIdListing(self), sent_at=sent_at, clock=time
        )
        if answer.venue_order_id is not None:
            self._track(order, answer.venue_order_id, ticker)
        return submission

    def cancel_order(self, order_id: str) -> bool:
        """Cancel, then read: ``True`` only once the order is terminal.

        An unreadable order after a failed cancel raises ``OrderStateUnknownError``.
        """
        if self._permit is None:
            logger.warning("kalshi_cancel_refused_no_permit", extra={"order_id": order_id})
            return False
        tracked = self._tracked(order_id)
        if tracked is None:
            logger.warning("kalshi_cancel_untracked_order", extra={"order_id": order_id})
            return False
        try:
            return self._cancel_confirmed(tracked.venue_order_id)
        except KalshiApiError as exc:
            raise OrderStateUnknownError(
                f"Kalshi cancel of {tracked.venue_order_id} outcome unknown: {exc}"
            ) from exc

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel an order this instance never placed (startup); ``KalshiApiError`` propagates.

        A stale order may be the user's own, so it is never cancelled without a permit.
        """
        if self._permit is None:
            logger.warning(
                "kalshi_cancel_refused_no_permit", extra={"exchange_order_id": exchange_order_id}
            )
            return False
        return self._cancel_confirmed(exchange_order_id)

    def cancel_own_order(
        self,
        instrument_id: str,
        client_order_id: str,
        exchange_order_id: str,
        *,
        engine_id: str | None = None,
    ) -> bool:
        """Cancel one proven bot order (carrying ``own_order_tag()``) strictly by id."""
        if self._permit is None:
            logger.warning(
                "kalshi_cancel_refused_no_permit",
                extra={"instrument_id": instrument_id, "exchange_order_id": exchange_order_id},
            )
            return False
        if not is_own_client_order_id(client_order_id, engine_id=engine_id):
            logger.warning(
                "kalshi_cancel_own_refused_untagged",
                extra={"instrument_id": instrument_id, "exchange_order_id": exchange_order_id},
            )
            return False
        found = self.get_order_by_client_id(instrument_id, client_order_id)
        if found is None:
            return False
        if found.status in {
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        }:
            return True
        target_id = found.exchange_order_id
        if not target_id:
            return False
        return self._cancel_confirmed(target_id)

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        tracked = self._tracked(order_id)
        if tracked is None:
            return None
        venue = self._read_tracked(order_id, tracked)
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=tracked.venue_order_id,
            status=self._status(venue),
            filled_quantity=Decimal(venue.fill_count),
            average_fill_price=self._average_price(venue),
        )

    def get_positions(self) -> dict[str, VenuePosition]:
        """Every YES holding with a cost basis; any NO holding raises ``KalshiApiError``."""
        return self._positions(None)

    def _positions(self, wanted: frozenset[str] | None) -> dict[str, VenuePosition]:
        """YES holdings for ``wanted`` instrument ids (every holding when ``None``)."""
        positions: dict[str, VenuePosition] = {}
        for row in self._pages("get_positions", "market_positions"):
            parsed = _parsed("get_positions", _position_row, row, wanted)
            if parsed is None:
                continue
            ticker, instrument_id, held, entry = parsed
            mark = self._mark_price(ticker)
            positions[instrument_id] = _parsed(
                "get_positions", _venue_position, instrument_id, held, entry, mark
            )
        with self._lock:
            watched = list(self._held_ceiling)
        for ticker in watched:
            instrument_id = f"{KALSHI_INSTRUMENT_PREFIX}{ticker}"
            if wanted is None or instrument_id in wanted:
                view = positions.get(instrument_id)
                self._note_held(ticker, 0 if view is None else int(view.quantity))
        return positions

    def get_fills(self, order_id: str) -> list[Fill]:
        """One aggregate fill once the order is terminal with ``fill_count > 0``, else ``[]``."""
        tracked = self._tracked(order_id)
        if tracked is None:
            raise OrderStateUnknownError(
                f"Kalshi order {order_id} is not tracked by this adapter instance"
            )
        venue = self._read_tracked(order_id, tracked)
        if venue.status not in _TERMINAL or venue.fill_count == 0:
            return []
        quantity = Decimal(venue.fill_count)
        return [
            Fill(
                fill_id=f"{venue.order_id}:{venue.fill_count}",
                order_id=order_id,
                instrument_id=tracked.instrument_id,
                timestamp=datetime.now(timezone.utc),
                quantity=quantity,
                price=venue.fill_cost / quantity,
                fees=venue.fees,
            )
        ]

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """UNVERIFIED against a real account: assumes every non-zero position is listed."""
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        """Positions and fills are both whole contracts: compare strictly."""
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """The order's own time-in-force is sent (``LiveAdapter`` stamps it from here); only GTC and
        IOC are expressible."""
        return ProposalTimeInForce.GTC

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """One contract is the smallest order; a fractional size is declined, never floored."""
        return Decimal("1")

    # ------------------------------------------------------------------ ClientOrderIdLookup

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        """Cold lookup by our client id over the ticker's full order listing (all states).

        ``None`` means the venue answered and lists no such order. A listing that cannot be
        read or paged to its end raises ``KalshiApiError``.
        """
        ticker = _ticker(instrument_id)
        listed = _parsed(
            "get_orders", _venue_orders, self._pages("get_orders", "orders", ticker=ticker)
        )
        matches = [venue for venue in listed if venue.client_order_id == client_order_id]
        if not matches:
            return None
        if len(matches) > 1:
            raise KalshiApiError(f"{len(matches)} Kalshi orders carry client id {client_order_id}")
        venue = matches[0]
        self._track_venue(client_order_id, venue, instrument_id)
        with self._lock:
            latched = self._unresolved_sells.pop((ticker, client_order_id), None)
            terminal = venue.status in _TERMINAL
            if latched is not None and (venue.fill_count > 0 or not terminal):
                self._held_ceiling[ticker] = max(0, latched.held_when_sent - venue.fill_count)
                self._drop_ceiling_buys(ticker)  # a buy is credited only to the ceiling it saw
                if not terminal:
                    self._ceiling_waits[venue.order_id] = (ticker, venue.fill_count)
        return RecoveredVenueOrder(
            exchange_order_id=venue.order_id,
            instrument_id=instrument_id,
            side=venue.action,
            quantity=Decimal(venue.fill_count + venue.remaining_count),
            limit_price=venue.limit_price,
            status=self._status(venue),
            filled_quantity=Decimal(venue.fill_count),
        )

    # ------------------------------------------------------------------ startup

    def get_pending_orders(self, instrument_ids: Iterable[str]) -> list[KalshiPendingOrder]:
        """Every resting order on ``instrument_ids``, and this engine's own elsewhere; a failed
        listing raises ``KalshiApiError``."""
        tickers = {_ticker(instrument_id) for instrument_id in instrument_ids}
        rows = self._pages("get_orders", "orders", status="resting")
        return [
            KalshiPendingOrder(
                instrument_id=f"{KALSHI_INSTRUMENT_PREFIX}{venue.ticker}",
                exchange_order_id=venue.order_id,
                client_order_id=venue.client_order_id,
                side=venue.action,
                size=str(venue.remaining_count),
                price=str(venue.limit_price),
            )
            for venue in _parsed("get_orders", _own_or_on, rows, tickers)
            if venue.status == _ORDER_STATUS_RESTING
        ]

    def reconcile_at_startup(self, engine: TradingEngine, instrument_ids: list[str]) -> None:
        """Cancel the engine's own leftover orders, then seed its positions from the venue."""
        cancel_own_resting_orders(
            engine, self.get_pending_orders, self.cancel_venue_order, instrument_ids, "kalshi"
        )
        reconciled = instruments_to_reconcile(engine, instrument_ids)
        held = self._positions(frozenset(reconciled))
        positions = positions_to_follow(engine, held, instrument_ids)
        reconcile_perp_positions(engine, positions, dust=self.unplaceable_below)
        reconcile_flat_instruments(
            engine, reconciled, positions.keys(), dust=self.unplaceable_below
        )

    # ------------------------------------------------------------------ internals

    def _tracked(self, order_id: str) -> KalshiTrackedOrder | None:
        with self._lock:
            return self._orders.get(order_id)

    def _track(self, order: Order, venue_order_id: str, ticker: str) -> None:
        with self._lock:
            self._orders[order.order_id] = KalshiTrackedOrder(
                venue_order_id=venue_order_id,
                instrument_id=order.instrument_id,
                ticker=ticker,
                action=order.side,
            )
            if order.side == "sell":
                self._unsettled_sells[venue_order_id] = ticker
            elif ticker in self._held_ceiling:
                self._ceiling_buys[order.order_id] = ticker

    def _track_venue(self, order_id: str, venue: KalshiVenueOrder, instrument_id: str) -> None:
        with self._lock:
            self._orders[order_id] = KalshiTrackedOrder(
                venue_order_id=venue.order_id,
                instrument_id=instrument_id,
                ticker=venue.ticker,
                action=venue.action,
            )
            if venue.action == "sell" and venue.status not in _TERMINAL:
                self._unsettled_sells[venue.order_id] = venue.ticker
        if venue.status in _TERMINAL:
            self._settle_terminal(venue)

    def _drop_ceiling_buys(self, ticker: str) -> None:
        """Forget the buys credited to ``ticker``'s ceiling (caller holds ``_lock``)."""
        self._ceiling_buys = {
            buy: bought_on for buy, bought_on in self._ceiling_buys.items() if bought_on != ticker
        }

    def _settle_terminal(self, venue: KalshiVenueOrder) -> None:
        """A terminal order is no longer open; a found sell's later fills lower its ceiling."""
        with self._lock:
            self._unsettled_sells.pop(venue.order_id, None)
            wait = self._ceiling_waits.pop(venue.order_id, None)
            if wait is not None and wait[0] in self._held_ceiling:
                ticker, filled_at_find = wait
                self._held_ceiling[ticker] = max(
                    0, self._held_ceiling[ticker] - (venue.fill_count - filled_at_find)
                )

    def _awaiting_found_sell(self, ticker: str) -> bool:
        """``True`` while a late-found sell on ``ticker`` is not terminal (caller holds
        ``_lock``)."""
        return any(waiting == ticker for waiting, _ in self._ceiling_waits.values())

    def _note_held(self, ticker: str, held: int) -> None:
        """A successful positions read: a view at or under the
        ceiling has caught up, so clear it.
        """
        with self._lock:
            ceiling = self._held_ceiling.get(ticker)
            if ceiling is not None and held <= ceiling and not self._awaiting_found_sell(ticker):
                del self._held_ceiling[ticker]
                self._drop_ceiling_buys(ticker)

    def _open_sell_quantity(self, ticker: str) -> int:
        """Contracts still open in sells on ``ticker``: resting at the venue or not yet seen
        terminal.

        The resting listing is read in full; a sell this instance placed that the listing does not
        show (just created, or already filled) is read by id. Any failed read raises
        ``KalshiApiError``, so the caller declines rather than guesses.
        """
        listed = _parsed(
            "get_orders",
            _venue_orders,
            self._pages("get_orders", "orders", ticker=ticker, status="resting"),
        )
        open_quantity = {
            venue.order_id: venue.remaining_count
            for venue in listed
            if venue.status == _ORDER_STATUS_RESTING
            and not (venue.action == "buy" and venue.side == _SIDE_YES)
        }
        with self._lock:
            unlisted = [
                venue_order_id
                for venue_order_id, sell_ticker in self._unsettled_sells.items()
                if sell_ticker == ticker and venue_order_id not in open_quantity
            ]
        for venue_order_id in unlisted:
            venue = self._get_venue_order(venue_order_id)
            if venue.status not in _TERMINAL:
                open_quantity[venue_order_id] = venue.remaining_count
        return sum(open_quantity.values())

    def _held_yes(self, ticker: str) -> int:
        """YES contracts the venue reports held; a NO holding raises ``KalshiApiError``."""
        held = 0
        for row in self._pages("get_positions", "market_positions", ticker=ticker):
            held += _parsed("get_positions", _held_in_row, row, ticker)
        self._note_held(ticker, held)
        return held

    def _mark_price(self, ticker: str) -> Decimal:
        response = self._call("get_market", ticker=ticker)
        return _parsed("get_market", _last_price, response)

    def _get_venue_order(self, venue_order_id: str) -> KalshiVenueOrder:
        response = self._call("get_order", order_id=venue_order_id)
        venue = _parsed("get_order", _order_row, response)
        if venue.status in _TERMINAL:
            self._settle_terminal(venue)
        return venue

    def _read_tracked(self, order_id: str, tracked: KalshiTrackedOrder) -> KalshiVenueOrder:
        try:
            venue = self._get_venue_order(tracked.venue_order_id)
        except KalshiApiError as exc:  # unreadable is never "no change"
            raise OrderStateUnknownError(
                f"Kalshi order {tracked.venue_order_id} unreadable: {exc}"
            ) from exc
        if (
            venue.order_id != tracked.venue_order_id
            or venue.ticker != tracked.ticker
            or venue.side != _SIDE_YES
            or venue.action != tracked.action
        ):
            raise OrderStateUnknownError(
                f"Kalshi read of {tracked.venue_order_id} answered a different order"
            )
        with self._lock:
            previous = self._last_fill_count.get(order_id)
            if previous is not None and venue.fill_count < previous:
                raise OrderStateUnknownError(
                    f"Kalshi order {tracked.venue_order_id} fill_count fell from {previous} "
                    f"to {venue.fill_count}"
                )
            self._last_fill_count[order_id] = venue.fill_count
            bought_on = self._ceiling_buys.get(order_id)
            if bought_on is not None:
                self._held_ceiling[bought_on] += venue.fill_count - (previous or 0)
                if venue.status in _TERMINAL:  # its last fill is credited
                    del self._ceiling_buys[order_id]
        return venue

    def _cancel_confirmed(self, venue_order_id: str) -> bool:
        cancel_failure: str | None = None
        try:
            self._call("cancel_order", order_id=venue_order_id)
        except KalshiApiError as exc:
            cancel_failure = str(exc)
        if cancel_failure is not None:
            logger.error(
                "kalshi_cancel_failed",
                extra={"venue_order_id": venue_order_id, "detail": cancel_failure},
            )
        return self._get_venue_order(venue_order_id).status in _TERMINAL

    @staticmethod
    def _status(venue: KalshiVenueOrder) -> OrderStatus:
        if venue.status == _ORDER_STATUS_EXECUTED:
            return OrderStatus.FILLED
        if venue.status == _ORDER_STATUS_CANCELED:
            return OrderStatus.CANCELLED
        return OrderStatus.PARTIALLY_FILLED if venue.fill_count > 0 else OrderStatus.OPEN

    @staticmethod
    def _average_price(venue: KalshiVenueOrder) -> Decimal | None:
        if venue.fill_count == 0:
            return None
        return venue.fill_cost / venue.fill_count

    @staticmethod
    def _declined(order: Order, reason: OrderDeclineReason, detail: str) -> OrderSubmission:
        logger.warning(
            "kalshi_order_declined",
            extra={
                "order_id": order.order_id,
                "instrument_id": order.instrument_id,
                "decline_reason": reason.value,
                "detail": detail,
            },
        )
        return OrderSubmission(
            order_id=order.order_id, success=False, decline_reason=reason, error_message=detail
        )


@dataclass(frozen=True)
class _ClientIdListing:
    """``settle_place``'s listing for one sent order: the lookup by our client id."""

    adapter: KalshiLiveExchangeAdapter

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """The order Kalshi lists under our client id; ``get_order_by_client_id`` tracks it.

        Kalshi records no failed order (an unknown status is a malformed reply), so
        ``venue_failed`` is never set. An unreadable listing, two orders under the client id, or
        a read that ends after ``deadline`` is an ``ExecutionError`` that ``settle_place`` holds.
        """
        try:
            found = self.adapter.get_order_by_client_id(order.instrument_id, order.order_id)
        except KalshiApiError as exc:
            raise ExecutionError(f"Kalshi lookup of {order.order_id} failed: {exc}") from exc
        if time.monotonic() > deadline:
            raise ExecutionError(f"Kalshi lookup of {order.order_id} ended after the deadline")
        if found is None:
            return ()
        return (ListedPlacement(found.exchange_order_id, venue_failed=False),)
