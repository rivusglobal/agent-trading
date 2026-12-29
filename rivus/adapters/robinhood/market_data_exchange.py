"""Robinhood US-equity ``ExchangeAdapter``: the transport behind ``LiveAdapter``.

``ExecutionEngine`` / ``LiveAdapter`` own fill polling, the HALT latch, kill switch and
startup recovery.

Robinhood accepts NO client order id, so:

- After a restart ``recover_sent_order`` finds an order by Robinhood's own number, saved with the
  record once the place answered, else by fingerprint since the send. A fingerprint match may be
  the owner's order, so it is never cancelled. An opening order that is not listed stays held:
  Robinhood does not say that its list is complete, so "not listed" proves nothing.
- The place answer is NEVER retried (no dedupe key). The shared ``settle_place`` decides it;
  this module only reads the answer into a ``PlaceAnswer`` and lists ``get_equity_orders`` by
  ``order_fingerprint`` (``_FingerprintListing``).

DEFINITE refusals return ``success=False``: local validation, failed pre-send position read
(``HOLDINGS_UNRECONCILED``), or ``VENUE_REJECTED`` (see ``settle_place``). Anything unclear raises
``OrderStateUnknownError``: held, HALTed, never resent. ``BrokerAuthError`` at the position read is
retried (four attempts; the read is the
only retried step and precedes the send), then raises ``ExecutionError``: nothing was sent, and
a dead credential must end the run rather than silently refuse every order. From the send
onwards it is not caught here, and nothing is retried.

Fills: no per-fill endpoint, so ``get_fills`` returns ONE aggregate ``Fill``, only once
terminal, with ``fill_id="<order id>:<filled qty>"``. Stability is load-bearing
(``_merge_venue_fills`` dedupes by it). A failed listing read RAISES; a listing not yet
showing the order returns ``[]``.

No shorting: enforced in ``_admissible_quantity`` against the broker's position read fresh
before every submit. ``reconcile_at_startup`` SEEDS holdings and never cancels a resting broker
order it has no number for (cancelling could destroy the owner's GTC order); such a BUY still open
on a traded symbol refuses the start instead.
Async bridging reuses ``RobinhoodMCPAdapter._run_async``.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_FLOOR, Decimal
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Coroutine,
    Iterable,
    List,
    Optional,
    Sequence,
    TypeVar,
)

import httpx

from rivus.adapters.local.brokers.models import BrokerAccount, PortfolioData
from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.brokers.trading_authorization_gate import (
    TradingAuthorizationGate,
    require_trading_authorization,
)
from rivus.adapters.robinhood.descriptor import (
    ROBINHOOD_EQUITY,
    ROBINHOOD_EQUITY_EXCHANGE,
    ROBINHOOD_LIMIT_TIME_IN_FORCE,
)
from rivus.adapters.robinhood.trading.constant import (
    VENUE_CONFIRM_CLOCK_SKEW_SECONDS,
    VENUE_TEXT_MAX_CHARS,
)
from rivus.adapters.robinhood.trading.listed_order import RobinhoodListedOrder
from rivus.adapters.robinhood.trading.mcp_adapter import (
    RobinhoodAnswerShapeError,
    RobinhoodMCPAdapter,
    RobinhoodOrderRefusedError,
    answer_object,
)
from rivus.adapters.robinhood.trading.order_status import (
    TERMINAL_STATUSES,
    RobinhoodOrderRecord,
    RobinhoodOrderStatus,
    listed_order_fingerprint,
    normalize_order_response,
    order_fingerprint,
    order_status,
)
from rivus.adapters.robinhood.trading.types import RobinhoodOrderRequest
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.ticker import venue_ticker
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.exception_label import exception_label
from rivus.core.market_data.fetch.retry import RetryHooks, VenueRetryPolicy, retry_transient
from rivus.core.trading.brokers.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerDataError,
    BrokerError,
    BrokerRateLimitError,
)
from rivus.core.trading.engine.account_comparison import AccountCompareContext
from rivus.core.trading.engine.venue.reconciliation import (
    AccountStartupSnapshot,
    instruments_to_reconcile,
    is_first_start_bot,
    reconcile_instruments_against_account,
    sync_confirmed_equity_splits,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.live.constant import PLACE_SETTLE_DEADLINE_SECONDS
from rivus.core.trading.live.execution_engine import (
    ExecutionError,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.place_settlement import ListedPlacement, PlaceAnswer, settle_place
from rivus.core.trading.live.state_records import InFlightOrder

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

ORDER_TYPE_MARKET = "market"
ORDER_TYPE_LIMIT = "limit"

SIDE_BUY = "buy"
SIDE_SELL = "sell"

# One transport failure = "the venue may or may not have taken it": reconcile,
# never retry. ``BrokerAuthError`` is deliberately absent: it is not a transport failure.
_VENUE_ERRORS = (BrokerConnectionError, BrokerRateLimitError)

# The pre-send position read did not answer, or answered a body of the wrong shape.
_POSITION_READ_FAILURES = (
    BrokerError,
    httpx.HTTPError,
    AttributeError,
    TypeError,
    ValueError,
    LookupError,
    ArithmeticError,
)

# A refused credential can be one failed token refresh, so the pre-send position read gets four
# attempts before the run ends. It reads only: the order post is never inside this retry.
_POSITION_READ_AUTH_BACKOFF_SECONDS = (0.1, 0.2, 0.4)
_POSITION_READ_AUTH_RETRY = VenueRetryPolicy(
    max_attempts=len(_POSITION_READ_AUTH_BACKOFF_SECONDS) + 1,
    rate_limit_backoff_seconds=_POSITION_READ_AUTH_BACKOFF_SECONDS,
    transient_backoff_seconds=_POSITION_READ_AUTH_BACKOFF_SECONDS,
    retry_after_cap_seconds=_POSITION_READ_AUTH_BACKOFF_SECONDS[-1],
)

# trade_id prefix of the tracker adjustment that books the difference between a
# recovered equity position and the broker's reported holding at live startup.
_STARTUP_RECONCILE_TRADE_PREFIX = "startup-equity-reconcile:"

# Every Robinhood order state maps to one shared ``OrderStatus``; ``UNKNOWN`` is
# handled separately (PENDING + warning, never a terminal state), so an
# unrecognised vendor answer can never be read as "finished" or "rejected".
_ORDER_STATUS_BY_ROBINHOOD = {
    RobinhoodOrderStatus.SUBMITTED: OrderStatus.OPEN,
    RobinhoodOrderStatus.WORKING: OrderStatus.OPEN,
    RobinhoodOrderStatus.PARTIALLY_FILLED: OrderStatus.PARTIALLY_FILLED,
    RobinhoodOrderStatus.FILLED: OrderStatus.FILLED,
    RobinhoodOrderStatus.CANCELLED: OrderStatus.CANCELLED,
    RobinhoodOrderStatus.REJECTED: OrderStatus.REJECTED,
}
assert set(_ORDER_STATUS_BY_ROBINHOOD) | {RobinhoodOrderStatus.UNKNOWN} == set(
    RobinhoodOrderStatus
), "every RobinhoodOrderStatus needs one mapped OrderStatus (or the UNKNOWN branch)"


class RobinhoodOpenBuyOrderError(RuntimeError):
    """A BUY rests on this engine's symbols at startup, or the open-order listing could not be
    read: its fill would add exposure no position read counted, so the engine does not start."""


@dataclass(frozen=True)
class _TrackedOrder:
    """One order this adapter instance submitted, keyed by the engine order id.

    ``order_id`` here is ``LiveAdapter``'s deterministic client order id — an
    in-process handle only; it is never sent to Robinhood. The vendor id is
    what every broker read/cancel uses.
    """

    vendor_order_id: str
    instrument_id: str


@dataclass(frozen=True)
class _PlacementRequest:
    """The broker-facing description of one equity order placement."""

    symbol: str
    side: str
    shares: int
    order_type: str
    limit_price: Optional[Decimal]
    fingerprint: str
    sent_at: datetime


def _credential_refused(_attempts: int, _last: BaseException) -> ExecutionError:
    """The run-ending error; ``retry_transient`` chains it from the last refusal."""
    return ExecutionError("Robinhood refused the credential: reconnect Robinhood")


def instrument_symbol(instrument_id: str) -> str:
    """The ticker inside an engine instrument id."""
    return venue_ticker(instrument_id).upper()


def _symbol_map(instrument_ids: Iterable[str]) -> dict[str, str]:
    """Map bare ticker -> instrument_id, raising on a symbol collision.

    Two instrument_ids sharing one bare symbol (e.g. ``alpaca_equity:AAPL``
    and ``polygon_equity:AAPL`` in the same engine) would make a single real
    broker holding match, and seed, BOTH — a double-count of one position, and
    the broker's own order listing could not be attributed either. Fail loud at
    construction rather than let that collision reach reconciliation silently.
    """
    mapping: dict[str, str] = {}
    for instrument_id in instrument_ids:
        symbol = instrument_symbol(instrument_id)
        if symbol in mapping:
            raise ValueError(
                "RobinhoodExchangeAdapter instrument_ids has a symbol collision: "
                f"{mapping[symbol]!r} and {instrument_id!r} both resolve to the bare "
                f"symbol {symbol!r}, which reconcile_at_startup cannot disambiguate "
                "against Robinhood's own holdings report"
            )
        mapping[symbol] = instrument_id
    return mapping


def _resolve_declared_account(accounts: Sequence[BrokerAccount], declared_account_id: str) -> str:
    """Find ``declared_account_id`` uniquely among ``accounts``, failing closed otherwise.

    Any blank account id returned by the broker is rejected (``ValueError``) rather than skipped,
    so a malformed broker response can never mask ambiguity. Missing and duplicated ids both raise
    ``RuntimeError``; this helper never falls back to ``accounts[0]``.
    """
    declared = declared_account_id.strip()
    if not declared:
        raise ValueError("RobinhoodExchangeAdapter.from_env requires a non-empty account_id")
    cleaned: list[str] = []
    for account in accounts:
        account_id = account.account_id.strip()
        if not account_id:
            raise ValueError("Robinhood broker returned an account with an empty account_id")
        cleaned.append(account_id)
    matches = [account_id for account_id in cleaned if account_id == declared]
    if not matches:
        raise RuntimeError(
            f"Robinhood account {declared!r} was declared at launch but the broker did not "
            f"report it among {len(cleaned)} connected account(s); refusing to trade a different "
            "account"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Robinhood account {declared!r} appeared {len(matches)} times in the broker's "
            "account list; refusing ambiguous account binding"
        )
    return matches[0]


def _row_vendor_id(row: dict[str, Any]) -> Optional[str]:
    """The vendor order id a listing row names, if any (never a guess)."""
    for key in ("id", "order_id"):
        value = row.get(key)
        if value is None:
            continue
        text = str(value).strip()
        return text or None
    return None


class RobinhoodExchangeAdapter:
    """Submit engine orders to Robinhood through the shared live stack."""

    execution_venue = ROBINHOOD_EQUITY

    def __init__(
        self,
        *,
        broker: RobinhoodMCPAdapter,
        account_id: str,
        user_id: str,
        instrument_ids: list[str],
        authorization_store: TradingAuthorizationStore,
    ) -> None:
        if not account_id.strip():
            raise ValueError("RobinhoodExchangeAdapter requires a non-empty account_id")
        if not user_id.strip():
            raise ValueError("RobinhoodExchangeAdapter requires a non-empty user_id")
        self._broker = broker
        self._account_id = account_id.strip()
        self._user_id = user_id.strip()
        # The engine's instrument universe: a bare ticker the broker reports is
        # ambiguous between bar sources (``alpaca_equity:AAPL`` vs
        # ``polygon_equity:AAPL``) and cannot be reconstructed from the symbol
        # alone, so the caller names which instrument ids this engine trades.
        self._instrument_ids = list(instrument_ids)
        self._symbol_to_instrument = _symbol_map(self._instrument_ids)
        # The owner's standing authorization and caps, read immediately before
        # every submission by the gate below. Injected, never
        # defaulted: an adapter with no store would be an adapter with no limits.
        self._gate = TradingAuthorizationGate(
            user_id=self._user_id,
            venue=ROBINHOOD_EQUITY_EXCHANGE,
            store=authorization_store,
        )
        # client order id (LiveAdapter's handle) -> the vendor order it became.
        # Process-lifetime, like ``LiveAdapter._accepted_submissions``: entries
        # are NOT removed on cancel, because ``LiveAdapter._cancel_and_reconcile``
        # always reads the order's fills again right after cancelling and would
        # otherwise get "not tracked" instead of the fill that landed in the
        # cancel window (the same reason Polymarket's adapter keeps its map).
        self._orders: dict[str, _TrackedOrder] = {}
        # Client order id -> its record from before the restart.
        self._recovered: dict[str, InFlightOrder] = {}
        # Client order ids found only by what was sent: the order can be the owner's.
        self._matched: set[str] = set()
        # Client order ids of orders that only the holdings prove filled.
        self._shown_by_holdings: set[str] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_env(
        cls,
        *,
        user_id: str,
        instrument_ids: list[str],
        declared_account_id: str,
        token_for_user: Callable[[str], str],
        authorization_store: TradingAuthorizationStore,
    ) -> "RobinhoodExchangeAdapter":
        """Build the adapter for the account the user declared at launch.

        Locates ``declared_account_id`` by exact id across all connected accounts (including when
        the broker lists two or more accounts). Fails closed when the declared account is absent,
        ambiguous (duplicated), or the broker reports an empty account id; never falls back to
        ``accounts[0]``.
        """
        owner = user_id.strip()
        if not owner:
            raise ValueError("RobinhoodExchangeAdapter.from_env requires a non-empty user_id")
        declared = declared_account_id.strip()
        if not declared:
            raise ValueError("RobinhoodExchangeAdapter.from_env requires a non-empty account_id")
        # BEFORE any credential read: a live engine on this venue cannot boot
        # without the owner's standing authorization. Takeover and restart build
        # the adapter here (not through launch_engine_job), so this is the boot
        # backstop for both paths.
        require_trading_authorization(owner, ROBINHOOD_EQUITY_EXCHANGE, authorization_store)

        def _token_provider() -> str:
            return token_for_user(owner)

        broker = RobinhoodMCPAdapter(token=_token_provider(), token_provider=_token_provider)
        account_id = _resolve_declared_account(broker.get_accounts(), declared)
        return cls(
            broker=broker,
            account_id=account_id,
            user_id=owner,
            instrument_ids=instrument_ids,
            authorization_store=authorization_store,
        )

    @classmethod
    def from_env_grandfathered(
        cls,
        *,
        user_id: str,
        instrument_ids: list[str],
        token_for_user: Callable[[str], str],
        authorization_store: TradingAuthorizationStore,
    ) -> "RobinhoodExchangeAdapter":
        """Build the adapter from the owning user's stored Robinhood credentials.

        The account is read from the broker rather than from a config field or
        an env var: Robinhood's order tools are all account-scoped and an
        engine trading the wrong account is unrecoverable. Exactly one account
        must be connected — zero and many are both ambiguous, and neither has a
        safe answer to guess.

        ``user_id`` must be the SAME owner id already used to load this
        engine's credentials at container startup — a mismatch would refresh
        and place orders against one user's Robinhood account using an adapter
        whose token comes from a different user's record.
        Only for a stored row that predates venue declarations (no ``venue_declaration_policy``
        stamp); only ``create_runtime_components`` calls it.
        """
        user_id = user_id.strip()
        if not user_id:
            raise ValueError("RobinhoodExchangeAdapter.from_env requires a non-empty user_id")
        # BEFORE any credential read: a live engine on this venue cannot boot
        # without the owner's standing authorization. Takeover and restart build
        # the adapter here (not through launch_engine_job), so this is the boot
        # backstop for both paths.
        require_trading_authorization(user_id, ROBINHOOD_EQUITY_EXCHANGE, authorization_store)

        def _token_provider() -> str:
            return token_for_user(user_id)

        broker = RobinhoodMCPAdapter(token=_token_provider(), token_provider=_token_provider)
        accounts = broker.get_accounts()
        if len(accounts) != 1:
            raise RuntimeError(
                "Robinhood live execution requires exactly one connected account; "
                f"the broker reported {len(accounts)}"
            )
        return cls(
            broker=broker,
            account_id=accounts[0].account_id,
            user_id=user_id,
            instrument_ids=instrument_ids,
            authorization_store=authorization_store,
        )

    @property
    def order_admission(self) -> TradingAuthorizationGate:
        """The owner-authorization gate this venue wires into ``LiveAdapter``."""
        return self._gate

    def submit_order(self, order: Order) -> OrderSubmission:
        """Send one venue order, classifying its outcome as definite or ambiguous.

        See the module docstring: nothing is retried, a definite refusal
        returns a typed decline, and only an outcome that cannot be determined
        raises ``OrderStateUnknownError``.
        """
        try:
            symbol = instrument_symbol(order.instrument_id)
        except ValueError as exc:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message=str(exc),
                decline_reason=OrderDeclineReason.LOCAL_VALIDATION_FAILED,
            )
        position_failure: str | None = None
        try:
            # ``held`` sizes the order, so nothing can be posted before this returns.
            held = retry_transient(
                partial(self._broker_position, symbol),
                policy=_POSITION_READ_AUTH_RETRY,
                transient_errors=(BrokerAuthError,),
                on_exhausted=_credential_refused,
                hooks=RetryHooks(sleep=time.sleep),
            )
        except _POSITION_READ_FAILURES as exc:
            position_failure = exception_label(exc)
        if position_failure is not None:
            # The broker position is the authority for the no-short and
            # reduce-only rules, and it could not be read. That is not "flat":
            # nothing is sent, and the next bar re-reads (held-order posture).
            logger.error(
                "robinhood_order_position_read_failed",
                extra={
                    "instrument_id": order.instrument_id,
                    "error": position_failure,
                },
            )
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.HOLDINGS_UNRECONCILED,
            )

        admission_failure: str | None = None
        try:
            effective = self._admissible_quantity(
                symbol=symbol,
                signed_quantity=self._signed_quantity(order),
                held=held,
                reduce_only=order.reduce_only,
            )
        except ValueError as exc:
            admission_failure = str(exc)
        if admission_failure is not None:
            # A caller that asked to reduce and instead increased exposure has
            # no way to notice, so neither rule is ever silently a no-op.
            logger.error(
                "robinhood_order_refused_by_admission",
                extra={
                    "instrument_id": order.instrument_id,
                    "order_id": order.order_id,
                    "side": order.side,
                    "quantity": str(order.quantity),
                    "reduce_only": order.reduce_only,
                    "detail": admission_failure,
                },
            )
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.LOCAL_VALIDATION_FAILED,
            )

        if effective == 0:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.ZERO_QUANTITY,
            )

        shares = self._whole_shares(order.instrument_id, order.order_id, effective)
        if shares == 0:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO,
            )

        side = SIDE_BUY if effective > 0 else SIDE_SELL
        venue_type = self._venue_order_type(order)
        if venue_type is None:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.LOCAL_VALIDATION_FAILED,
            )
        order_type, limit_price = venue_type

        fingerprint = order_fingerprint(
            symbol=symbol,
            side=side,
            quantity=shares,
            order_type=order_type,
            limit_price=limit_price,
        )
        placement = _PlacementRequest(
            symbol=symbol,
            side=side,
            shares=shares,
            order_type=order_type,
            limit_price=limit_price,
            fingerprint=fingerprint,
            sent_at=datetime.now(timezone.utc),
        )
        self._recovered[order.order_id] = InFlightOrder(
            order.order_id,
            order.instrument_id,
            side,
            Decimal(shares),
            order.reduce_only,
            sent_at=placement.sent_at,
            limit_price=order.limit_price,
        )

        # The MCP hides Robinhood's own HTTP status (an MCP 4xx/5xx arrives as
        # ``BrokerConnectionError``), so no answer carries one: nothing is declined on a status.
        try:
            raw = self._run(
                self._broker.place_equity_order(
                    RobinhoodOrderRequest(
                        symbol=symbol,
                        side=side,
                        quantity=shares,
                        order_type=order_type,
                        limit_price=limit_price,
                        account_id=self._account_id,
                    )
                )
            )
        except RobinhoodOrderRefusedError as exc:
            answer = PlaceAnswer(None, None, str(exc), str(exc))
        except _VENUE_ERRORS as exc:
            answer = PlaceAnswer(None, None, None, exception_label(exc))
        else:
            answer = self._place_answer(raw, order.order_id)
        submission = settle_place(
            order,
            answer,
            _FingerprintListing(self, placement),
            sent_at=placement.sent_at,
            clock=time,
        )
        if submission.exchange_order_id is not None:
            self._track(order.order_id, submission.exchange_order_id, order.instrument_id)
            logger.info(
                "robinhood_order_submitted",
                extra={
                    "instrument_id": order.instrument_id,
                    "order_id": order.order_id,
                    "vendor_order_id": submission.exchange_order_id,
                    "symbol": symbol,
                    "side": side,
                    "quantity": shares,
                    "order_type": order_type,
                    "limit_price": str(limit_price) if limit_price is not None else None,
                },
            )
        return submission

    def _place_answer(self, raw: JsonValue, order_label: str) -> PlaceAnswer:
        """What a place answer the MCP adapter did not refuse proves. Only a body naming an order
        that is not read as rejected is an acceptance; a rejection the MCP adapter did not
        classify is no refusal, so ``settle_place`` holds it unless the listing shows the order."""
        record = self._record(raw if isinstance(raw, dict) else {}, order_label=order_label)
        if record.status is RobinhoodOrderStatus.REJECTED:
            reason = (record.failure_message or "rejected")[:VENUE_TEXT_MAX_CHARS]
            return PlaceAnswer(None, None, None, f"placement answer read as rejected: {reason}")
        return PlaceAnswer(
            record.vendor_order_id,
            None,
            None,
            f"placement answer: id={record.vendor_order_id!r}, raw_status={record.raw_status!r}",
        )

    @staticmethod
    def _venue_order_type(order: Order) -> tuple[str, Decimal | None] | None:
        """The venue order type and limit price for ``order``, or ``None`` when inexpressible."""
        if order.order_type is SignalOrderType.MARKET:
            return ORDER_TYPE_MARKET, None
        if order.order_type is SignalOrderType.LIMIT:
            if order.limit_price is None:
                logger.error(
                    "robinhood_limit_order_without_price",
                    extra={"instrument_id": order.instrument_id, "order_id": order.order_id},
                )
                return None
            # US equities quote in cents from $1 up and in $0.0001 below (SEC Rule 612).
            tick = Decimal("0.01") if order.limit_price >= 1 else Decimal("0.0001")
            return ORDER_TYPE_LIMIT, limit_price_on_tick(order.limit_price, tick, order.side)
        # ``LiveAdapter`` reduces a triggered stop to MARKET before it gets
        # here; any other type cannot be expressed on this venue.
        logger.error(
            "robinhood_unsupported_order_type",
            extra={
                "instrument_id": order.instrument_id,
                "order_id": order.order_id,
                "order_type": str(order.order_type),
            },
        )
        return None

    def cancel_order(self, order_id: str) -> bool:
        """Cancel one tracked order and confirm the venue actually cancelled it.

        Robinhood's cancel is ASYNCHRONOUS: ``{"accepted": true}`` means the
        request was taken, not that the order is gone. So an acknowledgement is
        followed by a read of the order's real state, and only a terminal state
        answers ``True``. ``False`` means the order may still be live at the
        broker, and ``LiveAdapter`` keeps it registered (never treats it as
        cancelled).

        The client-id mapping is deliberately NOT dropped on success: the
        adapter's own ``get_fills`` is called again immediately after a cancel.
        """
        tracked = self._orders.get(order_id)
        if tracked is None:
            logger.warning("robinhood_cancel_untracked_order", extra={"order_id": order_id})
            return False
        if order_id in self._matched:
            logger.warning("robinhood_cancel_not_proven_ours", extra={"order_id": order_id})
            return False

        cancel_failure: str | None = None
        try:
            self._run(self._broker.cancel_equity_order(tracked.vendor_order_id))
        except _VENUE_ERRORS as exc:
            cancel_failure = exception_label(exc)
        if cancel_failure is not None:
            logger.error(
                "robinhood_cancel_rejected",
                extra={
                    "order_id": order_id,
                    "vendor_order_id": tracked.vendor_order_id,
                    "error": cancel_failure,
                },
            )

        record = self._read_order(tracked.vendor_order_id)
        if record is None:
            logger.error(
                "robinhood_cancel_unconfirmed_no_read",
                extra={"order_id": order_id, "vendor_order_id": tracked.vendor_order_id},
            )
            return False
        if record.status is RobinhoodOrderStatus.CANCELLED:
            logger.info(
                "robinhood_order_cancelled",
                extra={"order_id": order_id, "vendor_order_id": tracked.vendor_order_id},
            )
            return True
        if record.status in TERMINAL_STATUSES:
            # Filled or rejected before the cancel landed — a real race. The
            # order is gone either way, so cancellation succeeded in the only
            # sense the caller cares about: nothing is resting.
            logger.warning(
                "robinhood_order_terminal_before_cancel",
                extra={
                    "order_id": order_id,
                    "vendor_order_id": tracked.vendor_order_id,
                    "status": str(record.status),
                    "filled_quantity": str(record.filled_quantity),
                },
            )
            return True

        logger.error(
            "robinhood_cancel_unconfirmed",
            extra={
                "order_id": order_id,
                "vendor_order_id": tracked.vendor_order_id,
                "status": str(record.status),
                "raw_status": record.raw_status,
            },
        )
        return False

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel one Robinhood order strictly by its saved ``exchange_order_id`` and read back."""
        del instrument_id
        target_id = exchange_order_id.strip()
        if not target_id:
            raise ValueError("cancel_venue_order requires a non-empty exchange_order_id")
        self._run(self._broker.cancel_equity_order(target_id))
        rows = self._run(self._broker.get_equity_orders(self._account_id))
        if not isinstance(rows, list):
            return False
        row = self._find_row(rows, target_id)
        if row is None:
            return False
        record = self._record(row, order_label=target_id)
        return record.status in TERMINAL_STATUSES

    def recover_sent_order(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        """The order a previous process sent. An exit that is not listed needs no more attention:
        it is derived again from the position. An opening order that is not listed counts as filled
        when the account holds exactly what it would have bought, and is held otherwise."""
        self._recovered[order.client_order_id] = order
        found = self._find_recovered(order)
        if found is not None:
            return found
        if order.reduce_only:
            return None
        if order.position_before is not None:
            signed = order.quantity if order.side == SIDE_BUY else -order.quantity
            symbol = venue_ticker(order.instrument_id).upper()
            if self._broker_position(symbol) == order.position_before + signed:
                self._shown_by_holdings.add(order.client_order_id)
                return self._recovered_order(
                    order, order.client_order_id, OrderStatus.FILLED, order.quantity
                )
        raise OrderStateUnknownError(f"Robinhood lists no order for {order.client_order_id}")

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]:
        """The order sent under this id, by this process or an earlier one. ``None`` only for an
        exit that is not listed: for an entry a missing row is no proof that Robinhood did not take
        it."""
        order = self._recovered.get(client_order_id)
        found = None if order is None else self._find_recovered(order)
        if found is None and (order is None or not order.reduce_only):
            raise OrderStateUnknownError(f"Robinhood lists no order for {client_order_id}")
        return found

    def _find_recovered(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        client_order_id = order.client_order_id
        if order.exchange_order_id is not None:
            self._track(client_order_id, order.exchange_order_id, order.instrument_id)
        elif client_order_id not in self._orders:
            vendor_order_id = self._listed_since_send(order)
            if vendor_order_id is None:
                return None
            self._track(client_order_id, vendor_order_id, order.instrument_id)
        status = self.get_order_status(client_order_id)
        if status is None:
            raise OrderStateUnknownError(f"Robinhood does not list order {client_order_id} now")
        return self._recovered_order(
            order,
            self._orders[client_order_id].vendor_order_id,
            status.status,
            status.filled_quantity,
        )

    @staticmethod
    def _recovered_order(
        order: InFlightOrder, vendor_order_id: str, status: OrderStatus, filled: Decimal
    ) -> RecoveredVenueOrder:
        return RecoveredVenueOrder(
            exchange_order_id=vendor_order_id,
            instrument_id=order.instrument_id,
            side=order.side,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=status,
            filled_quantity=filled,
        )

    def _listed_since_send(self, record: InFlightOrder) -> Optional[str]:
        """The one listed order alike in every field and made since the send."""
        if record.sent_at is None:
            raise OrderStateUnknownError(f"the record of {record.client_order_id} has no send time")
        order = Order(
            order_id=record.client_order_id,
            instrument_id=record.instrument_id,
            order_type=(
                SignalOrderType.MARKET if record.limit_price is None else SignalOrderType.LIMIT
            ),
            side=record.side,
            quantity=record.quantity,
            limit_price=record.limit_price,
            reduce_only=record.reduce_only,
        )
        venue_type = self._venue_order_type(order)
        if venue_type is None:
            return None
        order_type, limit_price = venue_type
        symbol = venue_ticker(record.instrument_id).upper()
        shares = int(record.quantity)
        placement = _PlacementRequest(
            symbol=symbol,
            side=record.side,
            shares=shares,
            order_type=order_type,
            limit_price=limit_price,
            fingerprint=order_fingerprint(
                symbol=symbol,
                side=record.side,
                quantity=shares,
                order_type=order_type,
                limit_price=limit_price,
            ),
            sent_at=record.sent_at,
        )
        listed = _FingerprintListing(self, placement).find_placed(
            order,
            sent_at=record.sent_at,
            deadline=time.monotonic() + PLACE_SETTLE_DEADLINE_SECONDS,
        )
        if len(listed) > 1:
            raise OrderStateUnknownError(
                f"{len(listed)} Robinhood orders match {record.client_order_id}"
            )
        return listed[0].venue_order_id if listed else None

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        """The order's current state, or ``None`` for an untracked/absent order.

        An untracked id is ``None`` (nothing of ours was sent under it); a
        listing read that fails RAISES (unknown is never "not found"), and an
        unrecognised vendor state maps to ``PENDING`` with a warning — never to
        a terminal state that would let the stack book an outcome.
        """
        tracked = self._orders.get(order_id)
        if tracked is None:
            return None
        rows = self._list_orders()
        if rows is None:
            raise OrderStateUnknownError(
                f"Robinhood order listing unreadable for {order_id}; state unknown"
            )
        row = self._find_row(rows, tracked.vendor_order_id)
        if row is None:
            return None
        record = self._record(row, order_label=tracked.vendor_order_id)
        if record.status is RobinhoodOrderStatus.UNKNOWN:
            logger.warning(
                "robinhood_order_status_unknown",
                extra={
                    "order_id": order_id,
                    "vendor_order_id": tracked.vendor_order_id,
                    "raw_status": record.raw_status,
                },
            )
            status = OrderStatus.PENDING
        else:
            status = _ORDER_STATUS_BY_ROBINHOOD[record.status]
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=tracked.vendor_order_id,
            status=status,
            filled_quantity=record.filled_quantity,
            average_fill_price=record.average_fill_price,
        )

    def get_positions(self) -> dict[str, VenuePosition]:
        """The broker's holdings for this engine's configured instruments.

        A failed portfolio read RAISES: "I could not ask" is not "flat", and
        the order path's reduce-only/no-short checks must not be sized from an
        unknown book. Entry/mark prices are emitted both-or-neither: a holding
        with a missing or non-positive cost or current price still reports its
        QUANTITY (the checks need it) with no prices, never an invented one.
        """
        portfolio = self._portfolio()
        holdings_by_symbol = {holding.symbol.upper(): holding for holding in portfolio.holdings}
        positions: dict[str, VenuePosition] = {}
        for symbol, instrument_id in self._symbol_to_instrument.items():
            holding = holdings_by_symbol.get(symbol)
            if holding is None or holding.quantity == 0:
                continue
            entry_price = holding.average_cost
            mark_price = holding.current_price
            if (
                entry_price is None
                or mark_price is None
                or not entry_price.is_finite()
                or not mark_price.is_finite()
                or entry_price <= 0
                or mark_price <= 0
            ):
                logger.warning(
                    "robinhood_position_without_price",
                    extra={"instrument_id": instrument_id, "symbol": symbol},
                )
                positions[instrument_id] = VenuePosition(
                    instrument_id=instrument_id,
                    quantity=holding.quantity,
                    entry_price=None,
                    mark_price=None,
                )
                continue
            positions[instrument_id] = VenuePosition(
                instrument_id=instrument_id,
                quantity=holding.quantity,
                entry_price=entry_price,
                mark_price=mark_price,
            )
        return positions

    def get_fills(self, order_id: str) -> list[Fill]:
        """One aggregate ``Fill`` for a TERMINAL tracked order, else ``[]``.

        * untracked id -> raise (never ``[]``: "not tracked here" is not "no fills");
        * unreadable listing -> raise (a persistent failure becomes a HALT, the
          correct loud answer, rather than a fabricated flat);
        * readable listing without the order yet -> ``[]`` (listing lag; the
          fill timeout is the backstop);
        * non-terminal order -> ``[]`` so the aggregate is booked once, with a
          stable ``fill_id`` (see the module docstring).
        ``Fill.quantity`` is unsigned; the order carries the side.
        """
        if order_id in self._shown_by_holdings:
            return []
        tracked = self._orders.get(order_id)
        if tracked is None:
            # Not "no fills": this instance never submitted the order (a fresh
            # process after a restart has an empty registry), so it has no
            # standing to say it did not fill. Typed as an unknown state so the
            # stack can never read it as a settled outcome.
            raise OrderStateUnknownError(
                f"Robinhood order {order_id} is not tracked by this adapter instance"
            )
        rows = self._list_orders()
        if rows is None:
            raise OrderStateUnknownError(
                f"Robinhood order listing unreadable for {order_id}; fill state unknown"
            )
        row = self._find_row(rows, tracked.vendor_order_id)
        if row is None:
            return []
        record = self._record(row, order_label=tracked.vendor_order_id)
        if record.status not in TERMINAL_STATUSES:
            return []
        if record.filled_quantity == 0:
            return []
        if record.average_fill_price is None:
            # Same posture as the deleted direct adapter: a fill with no price
            # is unbookable, and guessing one corrupts the ledger.
            raise RuntimeError(
                "Robinhood reported a fill with no average price "
                f"(vendor_order_id={tracked.vendor_order_id}, "
                f"filled_quantity={record.filled_quantity})"
            )
        filled = record.filled_quantity
        return [
            Fill(
                fill_id=f"{tracked.vendor_order_id}:{filled}",
                order_id=order_id,
                instrument_id=tracked.instrument_id,
                timestamp=datetime.now(timezone.utc),
                quantity=filled,
                # Robinhood equities are commission-free; an absent fee field
                # means nothing was charged — zero, not a guessed default.
                fees=record.fees if record.fees is not None else Decimal("0"),
                price=record.average_fill_price,
            )
        ]

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """The broker's holdings report lists every non-zero position."""
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        """No evidenced precision gap between the holdings read and fills."""
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """The venue's own default (see ``ROBINHOOD_LIMIT_TIME_IN_FORCE``): declared, not proven."""
        return ROBINHOOD_LIMIT_TIME_IN_FORCE

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """Submission floors nothing away: fractional requests are declined, not
        rounded, so a filled order never carries an unplaceable remainder."""
        return Decimal("0")

    def order_step(self, instrument_id: str) -> Decimal:
        """Fixed one-share order step for Robinhood equity comparison."""
        return Decimal("1")

    def reconcile_at_startup(self, engine: "TradingEngine") -> None:
        """Refuse first start over holdings or open orders; otherwise compare per instrument."""
        first_start = is_first_start_bot(engine)
        self._refuse_open_buys_on_traded_symbols(include_sells=first_start)
        portfolio = self._portfolio()
        holdings_by_symbol = {holding.symbol.upper(): holding for holding in portfolio.holdings}
        traded = list(self._symbol_to_instrument.values())
        reconciled = _symbol_map(instruments_to_reconcile(engine, traded))
        account_quantities: dict[str, Decimal] = {}
        broker_positions: dict[str, VenuePosition] = {}
        for symbol, instrument_id in reconciled.items():
            holding = holdings_by_symbol.get(symbol)
            if holding is not None and holding.quantity != 0:
                account_quantities[instrument_id] = holding.quantity
                entry_price = holding.average_cost
                mark_price = holding.current_price
                if (
                    entry_price is not None
                    and mark_price is not None
                    and entry_price.is_finite()
                    and mark_price.is_finite()
                    and entry_price > 0
                    and mark_price > 0
                ):
                    broker_positions[instrument_id] = VenuePosition(
                        instrument_id=instrument_id,
                        quantity=holding.quantity,
                        entry_price=entry_price,
                        mark_price=mark_price,
                    )
        confirmed_splits = sync_confirmed_equity_splits(
            engine,
            broker_positions,
            instrument_ids=list(reconciled.values()),
            dust=self.unplaceable_below,
        )
        reconcile_instruments_against_account(
            engine,
            traded,
            AccountStartupSnapshot(
                account_quantities=account_quantities,
                free_quantities=account_quantities,
                order_step=self.order_step,
                is_contract=lambda _i: False,
                is_equity=lambda _i: True,
                context=AccountCompareContext(confirmed_splits=confirmed_splits),
            ),
        )

    @staticmethod
    def _signed_quantity(order: Order) -> Decimal:
        return order.quantity if order.side == SIDE_BUY else -order.quantity

    @staticmethod
    def _admissible_quantity(
        *,
        symbol: str,
        signed_quantity: Decimal,
        held: Decimal,
        reduce_only: bool,
    ) -> Decimal:
        """The size this order is allowed to be, or a raise saying why it is not.

         Robinhood has no reduce-only flag and this venue does not short,
        so both rules are enforced here against the broker's own
         reported position. Both failures raise rather than silently becoming a
         no-op or a smaller order in the wrong direction: a caller that asked to
         reduce and instead increased its exposure has no way to notice.
        """
        if signed_quantity == 0:
            return Decimal("0")

        # reduce_only is resolved FIRST, because its clamp is what keeps an
        # oversized exit from looking like a short. An order to sell 9 against a
        # position of 2 is a short if taken literally and an ordinary full exit
        # once clamped, and the caller asked for the exit.
        if reduce_only:
            if held == 0:
                raise ValueError(
                    f"reduce_only order for {symbol} against a flat broker position; "
                    "placing it would increase exposure"
                )
            if (signed_quantity > 0) == (held > 0):
                raise ValueError(
                    f"reduce_only order for {symbol} of {signed_quantity} against a broker "
                    f"position of {held} would increase the position, not reduce it"
                )
            clamped = -held if abs(signed_quantity) > abs(held) else signed_quantity
            if clamped != signed_quantity:
                logger.warning(
                    "robinhood_reduce_only_clamped",
                    extra={
                        "symbol": symbol,
                        "requested_quantity": str(signed_quantity),
                        "broker_position": str(held),
                        "clamped_quantity": str(clamped),
                    },
                )
            return clamped

        if held + signed_quantity < 0:
            raise ValueError(
                f"Robinhood live execution does not short: {symbol} order for "
                f"{signed_quantity} against a broker position of {held} would open a "
                "short"
            )
        return signed_quantity

    @staticmethod
    def _whole_shares(instrument_id: str, engine_order_id: str, signed_quantity: Decimal) -> int:
        """Whole shares to submit, rounded down toward zero (matching Alpaca).

        ``place_equity_order`` takes an integer share count; a fractional size
        above 1 floors to whole shares, and anything below 1 rounds to 0 so the
        caller declines cleanly with ``QUANTITY_ROUNDS_TO_ZERO``.
        """
        magnitude = abs(signed_quantity)
        shares = int(magnitude.to_integral_value(rounding=ROUND_FLOOR))
        if shares == 0:
            logger.warning(
                "robinhood_quantity_rounds_to_zero",
                extra={
                    "instrument_id": instrument_id,
                    "order_id": engine_order_id,
                    "quantity": str(signed_quantity),
                },
            )
        return shares

    def _portfolio(self) -> PortfolioData:
        """Read the bound account's portfolio and refuse a response naming another account."""
        portfolio = self._broker.get_portfolio(self._account_id)
        if portfolio.account.account_id.strip() != self._account_id:
            raise BrokerDataError(
                f"Robinhood get_portfolio returned account {portfolio.account.account_id!r}, "
                f"expected bound account {self._account_id!r}",
                provider="robinhood_mcp",
            )
        return portfolio

    def _broker_position(self, symbol: str) -> Decimal:
        """Shares of ``symbol`` the broker reports this account holding.

        The broker is the authority here rather than the engine's tracker: the
        reduce-only and no-short rules exist to protect against a real position
        the engine may not know about (a restart, a manual trade).
        """
        portfolio = self._portfolio()
        for holding in portfolio.holdings:
            if holding.symbol.upper() == symbol:
                return holding.quantity
        return Decimal("0")

    def _list_orders(self) -> Optional[List[JsonValue]]:
        """Recent broker orders, or ``None`` when the read itself failed.

        ``None`` means *no information* — never *no orders*. Every caller reads
        it that way; conflating the two would settle an unanswered submission as
        never placed.
        """
        list_failure: str | None = None
        try:
            rows = self._run(self._broker.get_equity_orders(self._account_id))
        except _VENUE_ERRORS as exc:
            list_failure = exception_label(exc)
        if list_failure is not None:
            logger.error("robinhood_order_list_failed", extra={"error": list_failure})
            return None
        if not isinstance(rows, list):
            logger.error(
                "robinhood_order_list_malformed", extra={"payload_type": type(rows).__name__}
            )
            return None
        return rows

    @staticmethod
    def _find_row(rows: List[JsonValue], vendor_order_id: str) -> Optional[dict[str, Any]]:
        for entry in rows:
            row = answer_object(entry, "order")
            if _row_vendor_id(row) == vendor_order_id:
                return row
        return None

    @staticmethod
    def _record(row: dict[str, Any], *, order_label: str) -> RobinhoodOrderRecord:
        """Read one order record, raising rather than guessing on bad data.

        ``order_label`` names the order in the log/diagnostic only (engine or
        vendor order id), never in a way that echoes the payload.
        """
        try:
            return normalize_order_response(row)
        except ValueError as exc:
            unreadable = exc
        logger.error(
            "robinhood_order_record_unreadable",
            extra={"order_id": order_label, "error": exception_label(unreadable)},
        )
        raise OrderStateUnknownError(
            f"Robinhood order record unreadable for {order_label}"
        ) from unreadable

    def _refuse_open_buys_on_traded_symbols(self, *, include_sells: bool = False) -> None:
        rows = self._list_orders()
        if rows is None:
            raise RobinhoodOpenBuyOrderError(
                "the Robinhood open-order listing could not be read; refusing to start without "
                "knowing whether an order rests on this engine's symbols"
            )
        with self._lock:
            ours = {
                tracked.vendor_order_id
                for client_order_id, tracked in self._orders.items()
                if client_order_id not in self._matched
            }
        open_orders: list[str] = []
        for entry in rows:
            row = answer_object(entry, "order")
            side = str(row.get("side") or "").strip().lower()
            symbol = str(row.get("symbol") or "").strip().upper()
            if side == SIDE_SELL and not include_sells:
                continue
            if side == SIDE_BUY and not symbol:
                raise RobinhoodOpenBuyOrderError(
                    f"a Robinhood BUY order {row.get('id')!r} names no readable symbol; refusing "
                    "to start without knowing whether it rests on this engine's symbols"
                )
            if (
                symbol not in self._symbol_to_instrument
                or order_status(row) in TERMINAL_STATUSES
                or _row_vendor_id(row) in ours
            ):
                continue
            open_orders.append(f"{row.get('id') or row.get('order_id')} ({symbol})")
        open_orders.sort()
        if open_orders:
            kind = "orders" if include_sells else "BUY orders"
            raise RobinhoodOpenBuyOrderError(
                f"Robinhood {kind} {open_orders} are open on this engine's symbols; cancel them "
                "in Robinhood, then restart"
            )

    def _read_order(self, vendor_order_id: str) -> Optional[RobinhoodOrderRecord]:
        """Read one order's current state, or ``None`` when it cannot be read."""
        rows = self._list_orders()
        if rows is None:
            return None
        row = self._find_row(rows, vendor_order_id)
        if row is None:
            return None
        return self._record(row, order_label=vendor_order_id)

    def _track(self, order_id: str, vendor_order_id: str, instrument_id: str) -> None:
        with self._lock:
            self._orders[order_id] = _TrackedOrder(
                vendor_order_id=vendor_order_id,
                instrument_id=instrument_id,
            )

    @staticmethod
    def _run(coro: Coroutine[Any, Any, _T]) -> _T:
        """Bridge one broker coroutine into this synchronous protocol.

        ``RobinhoodMCPAdapter._run_async`` already handles both cases — a
        running loop in this thread (dedicated thread) and no loop
        (``asyncio.run``). Reusing it keeps one bridging mechanism rather than
        a second that can drift from it.
        """
        return RobinhoodMCPAdapter._run_async(coro)


@dataclass(frozen=True)
class _FingerprintListing:
    """``settle_place``'s listing for one sent order. Robinhood takes no client order id, so an
    order is attributed by fingerprint: created since the send (less clock skew) and not already
    tracked by this adapter. Such a match may be another order, so it is never ``venue_failed``
    and never proves a refusal; terminal rows are included, since a filled order is ours too. The
    adapter never cancels an order found this way."""

    adapter: RobinhoodExchangeAdapter
    placement: _PlacementRequest

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """Raises ``OrderStateUnknownError`` when the listing is unreadable, a matching row cannot
        be parsed or states no creation time, or the read ends after ``deadline``."""
        unreadable = (
            f"Robinhood order listing unreadable while settling {order.order_id} "
            f"({self.placement.symbol} {self.placement.side} {self.placement.shares})"
        )
        try:
            rows = self.adapter._list_orders()
        except RobinhoodAnswerShapeError as exc:
            raise OrderStateUnknownError(unreadable) from exc
        if rows is None:
            raise OrderStateUnknownError(unreadable)
        if time.monotonic() >= deadline:
            raise OrderStateUnknownError(f"{unreadable}: the read ended after the settle deadline")
        with self.adapter._lock:
            tracked = {entry.vendor_order_id for entry in self.adapter._orders.values()}
        earliest = sent_at - timedelta(seconds=VENUE_CONFIRM_CLOCK_SKEW_SECONDS)
        placed: list[ListedPlacement] = []
        try:
            for entry in rows:
                row = answer_object(entry, "order")
                if listed_order_fingerprint(row) != self.placement.fingerprint:
                    continue
                listed = RobinhoodListedOrder.from_row(row)
                if listed.order_id in tracked:
                    continue
                if listed.created_at is None:
                    raise OrderStateUnknownError(
                        f"a listed order matching {order.order_id} states no creation time, so "
                        "it cannot be told from an earlier one"
                    )
                if listed.created_at < earliest:
                    continue
                # The id every later status, fill and cancel read finds the row by.
                vendor_order_id = _row_vendor_id(row)
                if vendor_order_id is None:
                    raise OrderStateUnknownError(
                        f"a listed order matching {order.order_id} names no id its status and "
                        "fill reads can find"
                    )
                placed.append(ListedPlacement(vendor_order_id, venue_failed=False))
                self.adapter._matched.add(order.order_id)
        except (ValueError, RobinhoodAnswerShapeError, BrokerDataError) as exc:
            # A row that cannot be parsed may BE our order: unknown, not absent.
            raise OrderStateUnknownError(
                f"Robinhood order listing carries an unreadable record while settling "
                f"{order.order_id}"
            ) from exc
        return placed
