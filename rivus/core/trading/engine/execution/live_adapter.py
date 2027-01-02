"""Live Adapter"""

import hashlib
import logging
import math
import threading
import time
import uuid
from concurrent.futures import Future, wait
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Callable, Iterator, List, Mapping, Optional, Sequence, TypeVar

from rivus.core.contracts.portfolio import Position, Trade
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce, TimestampSemantic
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.infra.failures.capture import (
    capture_failure,
    failure_of,
    log_failure_value,
    no_emit,
)
from rivus.core.infra.failures.closed import attempt
from rivus.core.infra.failures.errors import CapturedCauseError
from rivus.core.infra.failures.types import Attempted, FailureRecord
from rivus.core.infra.process.handoff import ThreadHandoff
from rivus.core.infra.process.spawn_hook import require_thread_spawner
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.exception_label import (
    exception_label,
    exception_origin,
    exception_type_and_origin,
    exception_type_name,
)
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.trading.engine.account_comparison import (
    PERIODIC_COMPARE_INTERVAL_SECONDS,
    AccountCompareContext,
    InstrumentAccountState,
    InstrumentComparison,
    OrderFillSnapshot,
    read_orders_positions_sandwich,
    split_shared_spot_coin_quantities,
)
from rivus.core.trading.engine.constant import (
    ADAPTER_RECONCILE_BACKOFF_INITIAL_SECONDS,
    ADAPTER_RECONCILE_BACKOFF_MAX_EXPONENT,
    ADAPTER_RECONCILE_BACKOFF_MAX_SECONDS,
    ADAPTER_RECONCILE_CONFIRM_SPACING_SECONDS,
    ADAPTER_RECONCILE_CONFIRMATIONS,
    ADAPTER_RECONCILE_MAX_ORDERS_PER_PASS,
    ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS,
    ADAPTER_RECONCILE_PASS_BUDGET_SECONDS,
    DEFAULT_FILL_TIMEOUT_SECONDS,
    LOSS_LIMIT_ORDER_ID_PREFIX,
    PROTECTIVE_STOP_ORDER_ID_PREFIX,
    RECOVERED_ORDER_FILLED_REASON,
    RECOVERED_ORDER_UNRESOLVED_REASON,
    UNKNOWN_ORDER_HELD_LOG_EVERY,
)
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    OrderTelemetryContext,
    format_below_venue_minimum_message,
    supports_broker_position_reads_for,
)
from rivus.core.trading.engine.execution.halt import AdapterHalt
from rivus.core.trading.engine.orders.admission import (
    OrderAdmissionGate,
    OrderAdmissionRequest,
    opens_risk,
)
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest, LimitRequest
from rivus.core.trading.engine.orders.open_exits import (
    FAST_EXIT_TRIES,
    SLOW_EXIT_RETRY_SECONDS,
)
from rivus.core.trading.engine.orders.order_state import OrderState, advance
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest, SettledOrder
from rivus.core.trading.engine.orders.unreconciled import UnreconciledInstrument, UnreconciledOrder
from rivus.core.trading.engine.orders.unresolved import (
    UnresolvedOrder,
    UnresolvedOrderCause,
    UnresolvedOrderForensics,
)
from rivus.core.trading.engine.reconcile_types import ReconcileFinding, ReconcileVerdict
from rivus.core.trading.engine.structured_logger import (
    OrderFillTelemetryEvent,
    OrderTelemetryEvent,
    OrderTelemetryStatus,
    liquidity_from_is_maker,
    log_order_fill_telemetry,
    log_order_telemetry,
    scrub_telemetry_text,
)
from rivus.core.trading.engine.types import WorkingRecoveredOrders
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.engine.venue.instrument import is_equity_instrument
from rivus.core.trading.engine.venue.own_orders import own_order_tag
from rivus.core.trading.engine.venue.types import VenueOrderRef
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.constant import (
    DECLINE_LOG_MAX_INSTRUMENTS,
    LIVE_ADAPTER_POLL_INTERVAL_SECONDS,
)
from rivus.core.trading.live.decline_log_throttle import DeclineLogThrottle
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    ExecutionError,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.io import StateStore
from rivus.core.trading.live.state_records import InFlightOrder

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine


@dataclass(frozen=True)
class _OrderTelemetrySnapshot:
    engine_order_id: str
    order: Order
    status: OrderTelemetryStatus
    telemetry_order_id: Optional[str] = None
    exchange_order_id: Optional[str] = None
    decline_reason: Optional[str] = None
    sent_at: Optional[datetime] = None
    confirmed_at: Optional[datetime] = None
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    quote_as_of: Optional[datetime] = None


def _resolve_send_bbo(
    result: OrderSubmission,
    pre_send_quote: BookQuote,
) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
    if result.best_bid is not None or result.best_ask is not None:
        return result.best_bid, result.best_ask, result.quote_as_of
    if pre_send_quote.state is not BookQuoteState.NO_QUOTE:
        return pre_send_quote.best_bid, pre_send_quote.best_ask, pre_send_quote.as_of
    return None, None, None


def _format_decline_reason(result: OrderSubmission) -> Optional[str]:
    reason_parts: list[str] = []
    if result.decline_reason is not None:
        reason_parts.append(result.decline_reason.value)
    scrubbed_err = scrub_telemetry_text(result.error_message)
    if scrubbed_err:
        reason_parts.append(scrubbed_err)
    return ": ".join(reason_parts) if reason_parts else None


logger = logging.getLogger(__name__)

T = TypeVar("T")
_Entry = TypeVar("_Entry", MarketFillRequest, LimitFillRequest)


class UnresolvedOrderStateError(ExecutionError):
    """Raised when an order's venue state cannot be reconciled: a cancel
    failed/was unconfirmed AND status/fills could not confirm cancellation.
    The order may still be live at the exchange.

    ``str(exc)`` is an in-process diagnostic: it never embeds a venue
    exception's text, only its type and frame (``exception_label``). Only
    :meth:`halt_reason` (closed shape) may leave the process on the run record,
    an engine row or an owner email; ``context`` and ``forensics`` go on the
    CRITICAL halt log as structured keys only.
    """

    def __init__(self, message: str, unresolved: UnresolvedOrder) -> None:
        super().__init__(message)
        self.unresolved = unresolved
        self.cause = unresolved.cause
        self.venue_order_id = unresolved.venue_order_id
        self.instrument_id = unresolved.instrument_id
        self.context = unresolved.context
        self.forensics = unresolved.forensics

    def __reduce__(self) -> tuple[type["UnresolvedOrderStateError"], tuple[str, UnresolvedOrder]]:
        """Round-trip through pickle/copy: ``args`` holds only the message."""
        return (UnresolvedOrderStateError, (str(self.args[0]), self.unresolved))

    def halt_reason(self) -> str:
        """Cause phrase, then the chained exception's type and frame, then the ids.

        Most important first: ``AdapterHalt`` caps the reason, so a long venue
        order id or instrument id is what gets cut, never the cause.
        """
        chained = self.__cause__
        if chained is None:
            label = ""
        elif isinstance(chained, CapturedCauseError):
            label = f" ({chained})"
        else:
            label = f" ({exception_label(chained)})"
        return f"{self.cause}{label}; order {self.venue_order_id} on {self.instrument_id}"

    def log_extra(self) -> dict[str, Optional[str]]:
        """Structured keys for the CRITICAL halt log (never persisted)."""
        return {
            "cause": self.cause.name,
            "context": self.context,
            "venue_order_id": self.venue_order_id,
            "instrument_id": self.instrument_id,
            **self.forensics.log_extra(),
        }


@dataclass(frozen=True)
class LiveAdapterPacing:
    """How a :class:`LiveAdapter` waits. ``sleeper`` and ``clock`` (monotonic seconds) are behind
    every poll interval, fill-timeout deadline, post-cancel re-poll delay and reconcile age:
    production builders pass ``wall_sleep`` / ``monotonic_seconds``, a test a recorder and a fake
    clock so nothing waits. ``poll_interval_seconds`` is the fill/status poll cadence; the
    default is every venue's 100 ms, a venue whose polls are agent-facing MCP round trips passes
    a slower one."""

    sleeper: Callable[[float], None]
    clock: Callable[[], float]
    fill_timeout_seconds: float = DEFAULT_FILL_TIMEOUT_SECONDS
    poll_interval_seconds: float = LIVE_ADAPTER_POLL_INTERVAL_SECONDS


class BookCheck(Enum):
    """Whether the engine's book already holds what a recovered order filled before the restart.

    A venue whose startup seeds the book from its own position (OKX) already holds those fills; one
    that keeps the engine's ledger (Coinbase spot) does not, so booking them or not is decided by
    comparing the venue position with the book, once, in ``settle_held_orders``.
    """

    NOT_NEEDED = "not_needed"
    PENDING = "pending"
    IN_BOOK = "in_book"


class _BookVerdict(Enum):
    IN_BOOK = "in_book"
    UNBOOKED = "unbooked"
    CONFLICT = "conflict"
    UNREAD = "unread"


def _is_kept_stop_exit(
    order: "_RestingVenueOrder", side: str, keep_stop_price: Optional[Decimal]
) -> bool:
    """Whether ``order`` is an already-resting triggered stop-limit at ``keep_stop_price`` on
    ``side`` that a raise must leave in place on the exchange."""
    return (
        keep_stop_price is not None
        and order.is_stop_exit
        and order.side == side
        and order.limit_price == keep_stop_price
    )


@dataclass(frozen=True)
class _RestingVenueOrder:
    """A venue order this adapter submitted and has not yet resolved.

    Keyed in the registry by the ENGINE order id (``PendingOrder.order_id``) —
    the exact id ``TradingEngine`` cancels with — so "engine order id absent
    from the registry" is a structural statement about reachability rather than
    a lookup that can miss.

    ``venue_order_id`` is the client order id this adapter minted (the
    venue's client order id field); the venue adapter resolves it to the exchange's own id.
    ``state`` is ``UNKNOWN`` for a submission that ended in
    ``OrderStateUnknownError``: the order may be live, but the venue never
    acknowledged it. :meth:`LiveAdapter.reconcile` (and the stop drain,
    :meth:`LiveAdapter.cancel_all_resting`) asks the venue for that client order id
    and adopts what it finds. A venue with no
    client-id lookup cannot answer, so the entry stays HELD, and
    the HALT latched, until a restart or an operator release:
    it is NOT cancellable from
    here. It is never re-sent blind.
    ``limit_price`` is ``None`` for market and stop submissions, so :meth:`matches_limit_request`
    can never reuse one as a resting limit.
    """

    venue_order_id: str
    instrument_id: str
    side: str
    quantity: Decimal
    limit_price: Optional[Decimal]
    reduce_only: bool
    state: OrderState
    # Found by client id after an unacknowledged send: like an unknown one it is only settled,
    # never polled or replaced by a retry.
    adopted: bool = False
    # Venue-reported position quantity for the instrument read just before this
    # order was sent; ``None`` when that read failed. Lets a fill-timeout with an
    # unreadable order status be resolved from the position delta.
    position_baseline: Optional[Decimal] = None
    # Units the venue held beyond the book just before this limit was sent (the customer's own).
    outside_book: Optional[Decimal] = None
    # Sent before this process started: the venue position seeded at startup may already
    # contain its fills, so ``settle_held_orders`` never books them.
    recovered: bool = False
    # The venue reported it terminal: it can execute nothing more, so it reserves no quantity
    # once the book is known to hold its fills (``book_check`` not PENDING). It stays held (HALT)
    # while its fills are unbooked.
    terminal: bool = False
    # Recovered having filled something before the restart: until ``settle_held_orders`` decides
    # whether the book holds those fills it is neither booked nor sent again under its id, and
    # afterwards it is sent again only once retired (the engine's pending order still shows the
    # full quantity until then).
    book_check: BookCheck = BookCheck.NOT_NEEDED
    # Recovered with the venue saying it filled something (a quantity above zero, or a FILLED
    # status): an ended order the venue says filled nothing has no fill to look for.
    venue_filled: bool = False
    # Recovered beside a later order of the same engine order: the id its fills are booked under.
    sent_for: Optional[str] = None
    # What it filled before the restart, once the book is known to hold it (``IN_BOOK``).
    filled_before: Decimal = Decimal("0")
    # Whether this resting limit order was placed as a triggered stop-limit exit.
    is_stop_exit: bool = False

    @property
    def is_unknown(self) -> bool:
        return self.state is OrderState.UNKNOWN

    def matches_limit_request(self, request: LimitRequest) -> bool:
        """True when this resting order is exactly the limit order now wanted.

        The whole request is compared, not just price: a resting order for the
        wrong instrument, side, or size is as wrong as one at the wrong price,
        and one comparison beats four special cases. ``Decimal.__eq__`` is
        value-based, so requested-vs-requested equality is exact.
        """
        return (
            self.instrument_id == request.instrument_id
            and self.side == request.side
            and self.quantity == request.quantity
            and self.limit_price == request.limit_price
            and self.reduce_only == request.reduce_only
        )


@dataclass(frozen=True)
class _EndedOrder:
    """The venue's proof that an order is over: a terminal status, and fills that add up to it."""

    status: OrderStatusUpdate
    fills: List[Fill]


@dataclass(frozen=True)
class _EndRequest:
    """One running question to the venue to end an order; ``started`` is wall-clock seconds, and
    ``tries`` counts the questions about this order so far."""

    started: float
    outcome: Future[Optional[_EndedOrder]]
    tries: int

    @property
    def due_again(self) -> bool:
        """Whether it is time to ask once more. An order nobody can end is asked about more slowly,
        because the venue limits the requests."""
        return (
            self.tries < FAST_EXIT_TRIES
            or time.monotonic() - self.started >= SLOW_EXIT_RETRY_SECONDS
        )


@dataclass(frozen=True)
class LiveAdapterPolicy:
    """Booking and resting semantics a venue may override on the shared live stack.

    Every field defaults to the shared stack's behaviour (``SHARED_LIVE_ADAPTER_POLICY``).

    ``cancel_unfilled_limit_at_timeout``
        ``False``: an unfilled limit rests across bars and is re-used or cancel-replaced. ``True``:
        it is cancelled and reconciled at the fill timeout, so nothing rests between bars.

    ``populate_requested_trade_fields``
        Fills the requested-trade fields from the order and its fills.

    ``market_entry_as_limit_at_mark``
        ``True``: a MARKET order that opens risk against the venue position is sent as a LIMIT at
        the bar mark, the price the admission gates valued it at (the venue rounds it never
        worse), so its fill cannot exceed what they admitted; the remainder is cancelled at the
        fill timeout like any market order. An exit stays a MARKET order. For a venue whose owner
        caps are valued at the mark and whose MARKET order may fill at any price.
    ``holdings_lag_fills``
        ``True``: the venue shows a fill in its holdings only some time later. A recovered order's
        fills are not checked against holdings that still are what they were before it was sent.

    ``rest_unfilled_market_at_timeout``
        ``True``: an unfilled MARKET order that hits ``fill_timeout_seconds`` (for example, an
        equity order queued after market close for the next session open) rests at the venue
        instead of being cancelled after the timeout, and later polls reuse the resting venue
        order rather than placing a duplicate. ``False``: cancel and reconcile on timeout.

    ``submit_orders_on_decision_step``
        ``True``: ``TradingEngine`` submits newly queued MARKET and LIMIT orders to the live venue
        at the end of the decision step so closed-market orders rest before the next session open
        rather than waiting one full bar. ``False``: orders wait until the next bar step.
    """

    persist_inflight_orders: bool = True
    cancel_unfilled_limit_at_timeout: bool = False
    populate_requested_trade_fields: bool = False
    market_entry_as_limit_at_mark: bool = False
    holdings_lag_fills: bool = False
    rest_unfilled_market_at_timeout: bool = False
    submit_orders_on_decision_step: bool = False


SHARED_LIVE_ADAPTER_POLICY = LiveAdapterPolicy()


class LiveAdapter:
    """Wraps a real venue ExchangeAdapter via ExecutionEngine.
    Ignores bar OHLC — submits to exchange and waits for fill.

    At most ONE venue order per engine order id
    -------------------------------------------
    ``_resting_venue_orders`` maps each engine order id to the single venue
    order currently outstanding for it. The invariant:

        An entry is removed ONLY when a fill was observed or a cancellation was
        confirmed by the venue.

    Therefore "engine order id not in the registry" means "no order of ours is
    resting at the venue for that id". Everything else here is a corollary:
    replacing a resting order at a new price must cancel-confirm the old one
    first, an unconfirmed cancel must leave the entry intact and raise, and
    :meth:`cancel_order` may answer ``True`` for an unmapped id.

    Held orders
    -----------
    An order is HELD when its fate is unestablished: the submit was never acknowledged, or a
    fill, status or cancel read about it failed or disagreed (the instrument is HALTED on it).
    A held order is never re-sent. An unacknowledged one is looked up by client id only outside
    the state lock (:meth:`reconcile`). :meth:`settle_held_orders` (once per engine step, before
    protective exits) takes it off the venue and books it once the venue reports it terminal
    with fills that sum to its own filled total. Until then its quantity is reserved: a
    reduce-only order on the same side may send only the position not reserved.

    Exits go before waiting limits
    ------------------------------
    Before an order that reduces a position is sent, every limit of ours on that instrument is
    cancelled (:meth:`_clear_waiting_limits`). What the limits filled comes off the exit. A limit
    whose end is not proven in time is held, but never holds the exit back.

    This matters because engine pending orders are retried every bar: a limit
    order re-priced off each new bar (see ``ExecutionPolicyRouter`` policies)
    would otherwise mint a fresh venue order per bar and overwrite the mapping,
    leaving an unbounded stack of GTC orders nothing can reference or cancel.

    Scope — one process lifetime
    ----------------------------
    ``_resting_venue_orders`` is in-process state. A restart rebuilds it from the saved record of
    each sent order (:meth:`recover_inflight_orders`): what the venue has is adopted, what it
    cannot answer is held, and an adopted order that no restored pending order asks for is
    cancelled. An order without a record is out of its reach: the venue's own startup cancels
    those that carry the engine's tag, or refuses to start over them.
    """

    _POLL_INTERVAL_SECONDS = LIVE_ADAPTER_POLL_INTERVAL_SECONDS
    # Venue client-order-id limit (at most 32 alphanumerics).
    _CLIENT_ORDER_ID_MAX_CHARS = 32
    _PROTECTIVE_EXIT_ID_PREFIX = "protective-exit-"
    #: Ids the engine derives again from the position each time, so reused across exits.
    _REDERIVED_ID_PREFIXES = (_PROTECTIVE_EXIT_ID_PREFIX, LOSS_LIMIT_ORDER_ID_PREFIX)
    fills_after_bar = True
    # Bounded exponential backoff for the post-cancel terminal-status re-poll.
    # Delays run 1, 2, 4, 8, 16, 30, 30 ... until their sum reaches the budget,
    # after which the order is resolved from fills/position or the bot HALTS.
    _STATUS_REPOLL_INITIAL_DELAY_SECONDS = 1.0
    _STATUS_REPOLL_BACKOFF_FACTOR = 2.0
    _STATUS_REPOLL_MAX_DELAY_SECONDS = 30.0
    _STATUS_REPOLL_TOTAL_BUDGET_SECONDS = 90.0
    # Orders are ended under the engine state lock, so the wait for the venue is short, by the wall
    # clock and for all of them together. An accepted cancel may still be applying: it is re-read.
    _END_ORDERS_WAIT_SECONDS = 3.0
    _END_ORDERS_READ_DELAYS_SECONDS = (0.5, 0.5, 0.5, 0.5)
    _CANCELS_PER_TRY = 2
    # An exit is sent within five seconds of its trigger, by the wall clock: this long for ending
    # the limits and for every read before the send, together. A later answer counts as unread.
    _EXIT_READS_WITHIN_SECONDS = 4.5
    # A recovered order in one of these venue states can execute nothing more and may have filled.
    _ENDED_WITH_POSSIBLE_FILLS = frozenset(
        {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED}
    )
    _FILLED_BEFORE_RESTART = _ENDED_WITH_POSSIBLE_FILLS | {OrderStatus.PARTIALLY_FILLED}

    def __init__(
        self,
        execution_engine: ExecutionEngine,
        state_manager: Optional[StateStore] = None,
        policy: LiveAdapterPolicy = SHARED_LIVE_ADAPTER_POLICY,
        *,
        order_admission: OrderAdmissionGate,
        pacing: LiveAdapterPacing,
    ):
        """``order_admission``: the last-moment gate every send passes
        (see ``rivus.core.trading.engine.orders.admission``): a confirm venue its
        authorization gate, the others the per-order account-equity gate
        (``AccountEquityCeilingGate``).
        """
        self._execution_engine = execution_engine
        self._fill_timeout_seconds = pacing.fill_timeout_seconds
        self._order_admission = order_admission
        self._poll_interval_seconds = pacing.poll_interval_seconds
        self._policy = policy
        self._resting_venue_orders: dict[str, _RestingVenueOrder] = {}
        self._client_order_id_nonce = uuid.uuid4().hex
        # engine order id -> consecutive holds, to rate-limit the hold ERROR.
        self._unknown_hold_counts: dict[str, int] = {}
        # Consecutive venue-minimum read failures per instrument (``_placeable``).
        self._minimum_read_failures = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        # Consecutive below-venue-minimum warnings per instrument (``_placeable``).
        self._below_minimum_warnings = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        # instrument id -> why its venue position may be unaccounted for. The
        # HALT is derived from it (``halt``); a missing key is reconciled.
        self._unreconciled: dict[str, UnreconciledInstrument] = {}
        # Monotonic seconds for fill deadlines, the reconcile pass's ages and backoff.
        self._clock: Callable[[], float] = pacing.clock
        self._sleep: Callable[[float], None] = pacing.sleeper
        # One reconcile pass at a time: a second caller (a future "reconcile
        # now") returns at once instead of reading the same orders twice.
        self._reconcile_single_flight = threading.Lock()
        # engine order id -> venue orders the venue has accepted for it.
        # ponytail: one int per engine order id for the process lifetime; prune
        # on terminal order state if engine lifetimes ever make that matter.
        self._accepted_submissions: dict[str, int] = {}
        # Durable record of each order sent (WORKSTREAM F5), so a restart can recover and
        # adopt one this process never saw an ack for. See ``recover_inflight_orders``.
        self._state_manager = state_manager
        if state_manager is not None:
            execution_engine.report_order_numbers(state_manager.name_inflight_order)
        # Client order ids of retired orders. Their records go once their trades are saved.
        self._records_to_clear: set[str] = set()
        self._drained = False
        # What the restored trade log holds: (instrument, first fill id of a trade) -> size.
        self._saved_trades: dict[tuple[str, str], Decimal] = {}
        # Engine order ids the restored queue still asks for.
        self._restored_order_ids: frozenset[str] = frozenset()
        # Client order id of a recovered order -> the venue position just before it was sent.
        self._position_before: dict[str, Optional[Decimal]] = {}
        # The book after a restart, moved by each recovered order that filled.
        self._restored_book: dict[str, Decimal] = {}
        self._exits_only: Optional[AdapterHalt] = None
        # The engine's book position, bound by the first ``settle_held_orders``. While it is
        # unbound nothing on a held order's side is sendable.
        self._position_of: Optional[Callable[[str], Decimal]] = None
        # Reduce-only market quantity each engine order id sent this engine step: a parent order
        # sent as slices under one id is not on the book until it completes.
        self._sent_this_step: dict[str, Decimal] = {}
        self._filled_this_step: dict[str, Decimal] = {}
        # Venue order id -> the one running or last answered request to end it.
        self._end_requests: dict[str, _EndRequest] = {}
        # While the engine books what ``check_unclear_exits`` asked for, no order is asked again.
        self._only_answers = False
        # Exits the venue proved it never got, until the engine hears of it.
        self._never_placed: List[SettledOrder] = []
        # Until when the exit being sent may wait for a read; ``None`` for any other order.
        self._reads_until: Optional[float] = None
        # The one running or last answered read of an exit.
        self._exit_read: Optional[Future[Optional[Decimal]]] = None
        # Optional engine telemetry hooks (bound by TradingEngine when present).
        self._telemetry_mode: str = "live"
        self._telemetry_order_context: Optional[
            Callable[[str], Optional[OrderTelemetryContext]]
        ] = None
        self._telemetry_book_quote: Optional[Callable[[str], BookQuote]] = None
        self._order_id_by_venue_id: dict[str, str] = {}
        self._telemetry_attempts: dict[str, int] = {}
        self._emitted_fill_telemetry: dict[tuple[str, str], None] = {}
        # Limits an exit ended after they had filled something, until the engine books them.
        self._cleared: dict[str, SettledOrder] = {}
        # Signed quantity handed out as trades since the engine last booked, per instrument.
        self._unbooked: dict[str, Decimal] = {}
        # Instrument -> the step in which an exit was tried and did not fill completely.
        self._exit_unfinished_at: dict[str, datetime] = {}
        # Instrument -> the customer's order that the last send ran into.
        self._blocked_by: dict[str, Order] = {}
        # Engine order ids of recovered orders whose fills are in neither the book nor the venue
        # position: while one stands, nothing reduce-only is sent for its instrument.
        self._conflicted_orders: set[str] = set()
        self._had_saved_orders: bool = False
        self._comparisons: dict[str, InstrumentComparison] = {}
        self._compare_instruments: tuple[str, ...] = ()
        self._last_compare_at: Optional[float] = None
        self._compare_engine: Optional["TradingEngine"] = None

    def _client_order_id(self, engine_order_id: str) -> str:
        """Client order id for the next venue order placed for an engine order.

        It is derived from the engine order id, so every retry of one submission
        (including a retry of the whole try_fill call on a later bar, after a
        submission that failed or was ambiguous) sends the same id, and the venue
        can be asked about it. It changes only after the venue accepts an order,
        so a replacement (a repriced limit, or the next protective exit under a
        reused ``protective-exit-*`` id) never reuses a finished order's id. The
        id is a pure function of (engine order id, seq) — no per-process nonce — so
        a restarted process re-derives the id of an in-flight order and cannot
        double-send it. ``PendingOrder.order_id`` is persisted with the pending
        queue, so it is the intent id that survives a restart. It starts with the
        engine's own tag, so a start can tell the engine's orders from the customer's.
        """
        seq = self._accepted_submissions.get(engine_order_id, 0)
        # ``protective-exit-*`` ids are reused for successive exits and carry no
        # intent id, so a restart resetting ``seq`` would replay a finished exit's
        # id; only those keep the per-process nonce.
        nonce = (
            self._client_order_id_nonce
            if engine_order_id.startswith(self._REDERIVED_ID_PREFIXES)
            else ""
        )
        digest = hashlib.sha256(f"{nonce}{engine_order_id}:{seq}".encode()).hexdigest()
        return f"{own_order_tag()}{digest}"[: self._CLIENT_ORDER_ID_MAX_CHARS]

    def _earliest_unreconciled(self) -> Optional[UnreconciledInstrument]:
        # A snapshot first: the clock thread can mutate the dict while a reader
        # outside the engine lock (the run-record publish) iterates it.
        records = list(self._unreconciled.values())
        return min(records, key=lambda record: record.since) if records else None

    @property
    def halt(self) -> Optional[AdapterHalt]:
        """The HALT (reason and since when), or ``None`` when the adapter is live."""
        earliest = self._earliest_unreconciled()
        if earliest is None:
            return self._exits_only
        return AdapterHalt(reason=earliest.reason, since=earliest.since)

    def allow_exits_only(self, reason: str) -> None:
        """Send no order that opens or adds to a position for the rest of this run."""
        self._exits_only = AdapterHalt(reason=reason, since=datetime.now(timezone.utc))

    @property
    def halt_reason(self) -> Optional[str]:
        """Why new entries are blocked, or ``None`` when the adapter is live."""
        halt = self.halt
        return None if halt is None else halt.reason

    def _new_unreconciled_order(self, venue_order_id: str) -> UnreconciledOrder:
        now = self._clock()
        return UnreconciledOrder(
            venue_order_id=venue_order_id,
            marked_at=now,
            confirmations=0,
            misses=0,
            next_read_at=now,
        )

    def _halt(
        self,
        reason: str,
        venue_order_id: str,
        instrument_id: str,
        diagnostics: dict[str, Optional[str]],
    ) -> None:
        """Mark ``instrument_id`` UNRECONCILED on this still-mapped order: new
        entries are blocked, existing orders are still managed.

        Loud by design (CRITICAL log); never guesses an order's outcome.
        ``reason`` is the closed-shape text that is persisted and emailed (the
        instrument's first one is kept); ``diagnostics`` (context, quantities)
        go on the CRITICAL line only. Re-halting an order it already waits on
        keeps that order's evidence.
        """
        record = self._unreconciled.get(instrument_id) or UnreconciledInstrument(
            reason=reason,
            since=datetime.now(timezone.utc),
            diagnostics=tuple(diagnostics.items()),
            orders=(),
        )
        if record.order(venue_order_id) is None:
            record = record.with_order(self._new_unreconciled_order(venue_order_id))
        self._unreconciled[instrument_id] = record
        logger.critical(
            "live_adapter_halted_unresolved_order",
            extra={"reason": reason, "halt_venue_order_id": venue_order_id, **diagnostics},
        )

    def _open_unresolved_instrument(self, venue_order_id: str) -> Optional[str]:
        """The instrument this still-mapped order holds UNRECONCILED, if any."""
        for instrument_id, record in self._unreconciled.items():
            if record.order(venue_order_id) is not None:
                return instrument_id
        return None

    def _store_unreconciled(
        self,
        instrument_id: str,
        record: UnreconciledInstrument,
        venue_order_id: str,
        basis_status: str,
        basis_venue_filled_quantity: Optional[Decimal],
    ) -> None:
        """Keep ``record``, or drop it, and so lift its part of the HALT, once
        nothing about the instrument is unaccounted for.

        The clear names its basis for audit: the order it cleared on, the
        status that order's own read reported (``ORDER_PATH_BASIS`` when its
        own poll/cancel resolved it, ``ABSENT_BASIS`` for a repeatedly absent
        ambiguous post) and the venue's filled total. A venue adapter that read
        that status in a derived way logs it against the same order id.
        """
        if not record.reconciled:
            self._unreconciled[instrument_id] = record
            return
        del self._unreconciled[instrument_id]
        logger.info(
            "live_adapter_halt_cleared",
            extra={
                "instrument_id": instrument_id,
                "cleared_reason": record.reason,
                "halted_since": record.since.isoformat(),
                "venue_order_id": venue_order_id,
                "basis_status": basis_status,
                "basis_venue_filled_quantity": (
                    None
                    if basis_venue_filled_quantity is None
                    else str(basis_venue_filled_quantity)
                ),
            },
        )

    def _resolved(self, venue_order_id: str) -> None:
        """This still-mapped order's fills are reconciled; lift the block it held.

        Only for a caller that has independently confirmed this venue order
        id's COMPLETE fill outcome against the venue -- either a cancel
        reconciled against the venue (``_cancel_and_reconcile``), a clean poll
        whose fills are confirmed complete by ``_is_complete`` (the
        ``_poll_resting_order`` / ``_submit_market_and_resolve`` complete-fill
        branches), or a terminal status its fills agree with
        (``_end``). A confirmed cancel ALONE is NOT such a caller:
        it says the order stopped, not what it filled first.

        Membership, not emptiness: an id that is not one of its instrument's
        open orders reconciled nothing and lifts nothing, and the instrument
        clears only once none of its orders is unaccounted for. A latch that outlives its
        own reason blocks every entry for the rest of the run, which is what
        "engine ran for hours, trade_count=0" looks like from outside. Exits and
        cancels are never blocked either way.
        """
        instrument_id = self._open_unresolved_instrument(venue_order_id)
        if instrument_id is None:
            return
        self._store_unreconciled(
            instrument_id,
            self._unreconciled[instrument_id].without_order(venue_order_id),
            venue_order_id,
            self._ORDER_PATH_BASIS,
            None,
        )

    def reconcile(self, state_lock: AbstractContextManager[object]) -> Optional[AdapterHalt]:
        """Release ambiguous submissions the venue does not have; return the HALT that remains.

        Called once per sealed bar with the engine state lock (also the user's "reconcile now").
        An order the venue does have is adopted, and ``settle_held_orders`` takes it from there.

        No venue read holds ``state_lock`` (protective exits need it): plan under the lock, read
        outside it within ``ADAPTER_RECONCILE_PASS_BUDGET_SECONDS`` /
        ``ADAPTER_RECONCILE_MAX_ORDERS_PER_PASS``, apply under it only if the order is unchanged.
        Nothing unreconciled means no venue call.

        - Held ambiguous order: looked up by client id; "absent" agrees, found is adopted.
          Without a client-id lookup it stays held (a GTC order may still fill).

        An agreeing read counts only after ``ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS``;
        ``ADAPTER_RECONCILE_CONFIRMATIONS`` consecutive reads spaced
        ``ADAPTER_RECONCILE_CONFIRM_SPACING_SECONDS`` clear it; no evidence resets and backs off
        (15 s doubling to 300 s). The position feed is never read (it can agree while an order
        filled). No venue failure escapes.
        """
        if not self._reconcile_single_flight.acquire(blocking=False):
            with state_lock:
                return self.halt
        try:
            with state_lock:
                due = self._due_reconcile_reads()
            if due:
                findings = self._read_due(due)
                with state_lock:
                    for finding in findings:
                        self._apply_finding(finding)
            if self._compare_engine is not None:
                self._maybe_compare_periodic_unlocked(self._compare_engine, state_lock)
            with state_lock:
                return self.halt
        finally:
            self._reconcile_single_flight.release()

    def _due_reconcile_reads(self) -> list[tuple[str, UnreconciledOrder]]:
        """(instrument, order snapshot) pairs to read this pass, longest due first, so an order
        whose read is slow or keeps failing cannot keep another's from being made."""
        now = self._clock()
        held = {
            resting.venue_order_id
            for resting in self._resting_venue_orders.values()
            if resting.is_unknown
        }
        due = [
            (instrument_id, order)
            for instrument_id, record in self._unreconciled.items()
            for order in record.orders
            if order.venue_order_id in held and order.next_read_at <= now
        ]
        due.sort(key=lambda item: item[1].next_read_at)
        return due[:ADAPTER_RECONCILE_MAX_ORDERS_PER_PASS]

    def _read_due(self, due: list[tuple[str, UnreconciledOrder]]) -> list[ReconcileFinding]:
        """The venue reads, outside the lock; stops starting reads past the budget."""
        deadline = self._clock() + ADAPTER_RECONCILE_PASS_BUDGET_SECONDS
        findings: list[ReconcileFinding] = []
        for instrument_id, order in due:
            if self._clock() >= deadline:
                break
            findings.append(self._read_held(instrument_id, order))
        return findings

    def _no_evidence(
        self,
        instrument_id: str,
        order: UnreconciledOrder,
        read_at: float,
        event: str,
        **detail: Optional[str],
    ) -> ReconcileFinding:
        # Rate-limited by the snapshot's own miss count, so the read phase needs
        # no shared state.
        if self._hold_due_for_log(order.misses + 1):
            logger.warning(
                event,
                extra={
                    "instrument_id": instrument_id,
                    "venue_order_id": order.venue_order_id,
                    "consecutive_misses": order.misses + 1,
                    **detail,
                },
            )
        return ReconcileFinding(
            instrument_id, order, read_at, ReconcileVerdict.NO_EVIDENCE, None, None, None
        )

    def _read_held(self, instrument_id: str, order: UnreconciledOrder) -> ReconcileFinding:
        read_at = self._clock()
        looked: list[Optional[RecoveredVenueOrder]] = []
        failure = failure_of(
            "live_adapter.reconcile_read_held",
            lambda: looked.append(
                self._execution_engine.get_order_by_client_id(instrument_id, order.venue_order_id)
            ),
            project=exception_label,
        )
        if failure is not None:
            return self._no_evidence(
                instrument_id,
                order,
                read_at,
                "live_adapter_reconcile_read_failed",
                error=failure.detail,
            )
        found = looked[0]
        if found is not None:
            return ReconcileFinding(
                instrument_id, order, read_at, ReconcileVerdict.FOUND, None, None, found
            )
        return ReconcileFinding(
            instrument_id,
            order,
            read_at,
            ReconcileVerdict.AGREES,
            Decimal("0"),
            self._ABSENT_BASIS,
            None,
        )

    def _apply_finding(self, finding: ReconcileFinding) -> None:
        """Apply one read under the lock, if the order is still exactly as planned."""
        record = self._unreconciled.get(finding.instrument_id)
        current = None if record is None else record.order(finding.order.venue_order_id)
        if record is None or current != finding.order:
            # Resolved, moved, or already advanced by another pass
            # (its confirmations / next read changed) while this read ran: stale.
            return
        engine_order_id = self._held_engine_order_id(current.venue_order_id)
        if engine_order_id is None:
            return  # no longer unknown (adopted or forgotten meanwhile): stale
        if finding.found is not None:
            self._adopt(
                engine_order_id,
                self._resting_venue_orders[engine_order_id],
                finding.found.status,
            )
            return
        now = self._clock()
        if finding.verdict is ReconcileVerdict.NO_EVIDENCE:
            misses = current.misses + 1
            delay = min(
                ADAPTER_RECONCILE_BACKOFF_INITIAL_SECONDS
                * 2 ** min(misses - 1, ADAPTER_RECONCILE_BACKOFF_MAX_EXPONENT),
                ADAPTER_RECONCILE_BACKOFF_MAX_SECONDS,
            )
            self._unreconciled[finding.instrument_id] = record.with_order(
                replace(current, confirmations=0, misses=misses, next_read_at=now + delay)
            )
            return
        counted = finding.read_at - current.marked_at >= ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS
        confirmations = current.confirmations + 1 if counted else 0
        if confirmations < ADAPTER_RECONCILE_CONFIRMATIONS:
            self._unreconciled[finding.instrument_id] = record.with_order(
                replace(
                    current,
                    confirmations=confirmations,
                    misses=0,
                    next_read_at=now + ADAPTER_RECONCILE_CONFIRM_SPACING_SECONDS,
                )
            )
            return
        if finding.basis_status is None:
            raise TypeError("an AGREES reconcile finding must carry its basis status")
        self._store_unreconciled(
            finding.instrument_id,
            record.without_order(current.venue_order_id),
            current.venue_order_id,
            finding.basis_status,
            finding.venue_filled_quantity,
        )
        # A held ambiguous submission the venue has repeatedly not found:
        # nothing was placed ("confirmed not found").
        if self._resting_venue_orders[engine_order_id].reduce_only:
            self._never_placed.append(SettledOrder(engine_order_id, finding.instrument_id, None))
        self._forget_venue_order(engine_order_id)

    def _held_engine_order_id(self, venue_order_id: str) -> Optional[str]:
        for engine_order_id, resting in self._resting_venue_orders.items():
            if resting.is_unknown and resting.venue_order_id == venue_order_id:
                return engine_order_id
        return None

    def _repoll_delays(self) -> Iterator[float]:
        elapsed = 0.0
        delay = self._STATUS_REPOLL_INITIAL_DELAY_SECONDS
        while elapsed < self._STATUS_REPOLL_TOTAL_BUDGET_SECONDS:
            yield delay
            elapsed += delay
            delay = min(
                delay * self._STATUS_REPOLL_BACKOFF_FACTOR, self._STATUS_REPOLL_MAX_DELAY_SECONDS
            )

    def _venue_position_quantity(self, instrument_id: str) -> Decimal:
        position = self._execution_engine.get_positions().get(instrument_id)
        return Decimal("0") if position is None else position.quantity

    def _venue_position(self, instrument_id: str) -> Optional[Decimal]:
        return self._answered(
            "live_adapter.recovered_position",
            partial(self._venue_position_quantity, instrument_id),
        )

    def _baseline_for(self, venue_order_id: str) -> Optional[Decimal]:
        for resting in self._resting_venue_orders.values():
            if resting.venue_order_id == venue_order_id:
                return resting.position_baseline
        return None

    def _record_accepted_submission(self, engine_order_id: str) -> None:
        self._accepted_submissions[engine_order_id] = (
            self._accepted_submissions.get(engine_order_id, 0) + 1
        )

    def _skip_used_ids(self, engine_order_id: str) -> None:
        """The next venue order gets an id that no earlier process can have used. How many ids that
        one used is not known."""
        used = self._accepted_submissions.get(engine_order_id, 0)
        self._accepted_submissions[engine_order_id] = used + int(self._client_order_id_nonce, 16)

    def _restored(self, instrument_id: str) -> Decimal:
        return self._restored_book.get(instrument_id, Decimal("0"))

    def _as_evidence(self, record: InFlightOrder) -> InFlightOrder:
        """``record``, without its position before the send when the fill of another order moved the
        account since: what the account holds now then proves nothing about this order."""
        before = record.position_before
        if before is None:
            return record
        moved = abs(before - self._restored(record.instrument_id))
        if moved <= self._execution_engine.position_quantum(record.instrument_id):
            return record
        return replace(record, position_before=None)

    def recover_inflight_orders(self) -> None:
        """Adopt every order remembered as in-flight before a process restart.

        MUST run at startup BEFORE the strategy can submit: the registry starts empty and the client
        order id changes with the process nonce, but the persisted (engine id -> client id) record
        survives.

        - Found in any state: adopted into ``_resting_venue_orders`` under the engine id (so a retry
          reuses it). The record stays until the order is retired (see
          :meth:`_forget_venue_order`): every later restart must find this order again. Ended by
          the venue (filled, cancelled, expired): never sent again, and HALTed until
          ``settle_held_orders`` has checked whether the book holds its fills. Part-filled and
          still live: the same. Anything else: resting, so a retry reuses it.
        - Unknown (not found, no lookup, lookup raised): record kept and order HELD
          (unknown state, adapter HALTED), so nothing is re-sent for that id, or for that
          instrument on a reduce-only record. One "not found" is not evidence (an order list lags);
          ``reconcile`` frees it after the in-run rule: aged, repeated, spaced absent reads.
        - The venue proves that it never got the order (``None``): record cleared.
        """
        if self._state_manager is None or not self._policy.persist_inflight_orders:
            return
        records = self._state_manager.recover_inflight_orders()
        if records:
            self._had_saved_orders = True
        # Orders with a number of their own first: their fills can explain what the account holds.
        for engine_order_id, record in sorted(
            records.items(), key=lambda entry: entry[1].exchange_order_id is None
        ):
            self._position_before[record.client_order_id] = record.position_before
            lookup = attempt(
                "live_adapter.recover_inflight_order",
                partial(self._execution_engine.recover_sent_order, self._as_evidence(record)),
            )
            self._accepted_submissions[engine_order_id] = record.attempt + (lookup.failure is None)
            if lookup.failure is not None:
                # The venue may still hold a live order for this record and this process
                # cannot tell: a failed read says nothing, and one "not listed" answer is what a
                # lagging order list gives for a live order. Register it HELD so a protective exit
                # does not post on top of it; the persisted record stays, and the running
                # reconcile rule (aged, repeated, spaced absence) is what frees it.
                held = _RestingVenueOrder(
                    venue_order_id=record.client_order_id,
                    instrument_id=record.instrument_id,
                    side=record.side,
                    quantity=record.quantity,
                    limit_price=record.limit_price,
                    reduce_only=record.reduce_only,
                    state=OrderState.UNKNOWN,
                    outside_book=record.outside_book,
                    recovered=True,
                    is_stop_exit=record.is_stop_exit,
                    sent_for=record.engine_order_id,
                )
                self._resting_venue_orders[engine_order_id] = held
                self._halt(
                    f"{RECOVERED_ORDER_UNRESOLVED_REASON}; order {held.venue_order_id} "
                    f"on {record.instrument_id}",
                    held.venue_order_id,
                    record.instrument_id,
                    {"context": "startup-recovery", "instrument_id": record.instrument_id},
                )
                logger.error(
                    "live_recover_inflight_order_held",
                    extra={
                        "engine_order_id": engine_order_id,
                        "instrument_id": record.instrument_id,
                        "client_order_id": record.client_order_id,
                        "error_type": lookup.failure.error_type,
                        "error_origin": lookup.failure.frame,
                    },
                )
                continue
            found = lookup.value
            if found is None:
                self._state_manager.clear_inflight_order(record.client_order_id)
                continue
            unsaved = self._unsaved_filled(record.client_order_id, found)
            filled = unsaved if found.side == "buy" else -unsaved
            self._restored_book[found.instrument_id] = self._restored(found.instrument_id) + filled
            adopted = _RestingVenueOrder(
                venue_order_id=record.client_order_id,
                instrument_id=found.instrument_id,
                side=found.side,
                quantity=found.quantity,
                limit_price=found.limit_price,
                reduce_only=record.reduce_only,
                state=OrderState.RESTING,
                outside_book=record.outside_book,
                recovered=True,
                terminal=found.status in self._ENDED_WITH_POSSIBLE_FILLS,
                venue_filled=found.filled_quantity > 0 or found.status is OrderStatus.FILLED,
                book_check=(
                    BookCheck.PENDING
                    if found.status in self._FILLED_BEFORE_RESTART
                    else BookCheck.NOT_NEEDED
                ),
                is_stop_exit=record.is_stop_exit,
                sent_for=record.engine_order_id,
            )
            self._resting_venue_orders[engine_order_id] = adopted
            if adopted.book_check is BookCheck.PENDING:
                # It filled before the restart and whether the book holds those fills is not
                # known until ``settle_held_orders`` compares the book with the venue position
                # (a part-filled one is also still live there): HALTed until it has.
                self._halt(
                    f"{RECOVERED_ORDER_FILLED_REASON}; order {adopted.venue_order_id} "
                    f"on {adopted.instrument_id}",
                    adopted.venue_order_id,
                    adopted.instrument_id,
                    {"context": "startup-recovery", "instrument_id": adopted.instrument_id},
                )
            logger.warning(
                "live_recover_inflight_order_adopted",
                extra={
                    "engine_order_id": engine_order_id,
                    "client_order_id": record.client_order_id,
                    "exchange_order_id": found.exchange_order_id,
                    "status": found.status.value,
                },
            )

    @property
    def is_simulated(self) -> bool:
        return False

    def execution_venue_id(self) -> Optional[LiveExecutionVenue]:
        return self.execution_venue

    def supports_broker_position_reads(self) -> bool:
        return supports_broker_position_reads_for(self.execution_engine.exchange_adapter)

    def read_broker_positions(self) -> Optional[Mapping[str, VenuePosition]]:
        if not self.supports_broker_position_reads():
            return None
        return self._answered(
            "live_adapter.read_broker_positions",
            self.execution_engine.get_positions,
        )

    def routes_on_decision_step(self) -> bool:
        return self._policy.submit_orders_on_decision_step

    def reconcile_at_startup(self, engine: "TradingEngine") -> None:
        """This adapter's own contribution to startup reconciliation:
        adopt any order this process's durable state remembers as in-flight
        from before a restart.

        The venue-specific half (seeding the tracker from the exchange's reported positions/spot
        balances) is NOT here: this adapter is shared by every venue ``ExchangeAdapter`` and the
        mock. ``RealtimeRuntimeComponents.live()`` composes it into the ``startup_reconciler`` hook,
        which always runs order recovery (this method) before the venue's own position
        reconciliation.
        """
        self._restored_order_ids = frozenset(
            order.order_id for order in engine.pending_orders
        ) | frozenset(
            f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{instrument_id}"
            for instrument_id in engine.restored_exit_instruments
        )
        self._saved_trades = {
            (trade.instrument_id, trade.trade_id): abs(trade.quantity) for trade in engine.trades
        }
        self._restored_book = {
            trade.instrument_id: engine._tracker.get_position_quantity(trade.instrument_id)
            for trade in engine.trades
        }
        self.recover_inflight_orders()
        self._cancel_unasked()
        if engine.trades or self._had_saved_orders:
            engine.had_prior_record = True
        if self._state_manager is not None:
            engine.known_customer_orders = self._state_manager.recover_customer_orders()
        engine.adopted_order_ids = frozenset(
            resting.venue_order_id for resting in self._resting_venue_orders.values()
        )
        # A working order books its later fills as they come and its locked quantity can hide from
        # a balance read. An ended order the venue says filled is settled against the venue
        # position from its fills (``_book_verdict``): flattening its book first would close it at
        # the book's last price with no fee, and a fill the venue shows nothing of must HALT,
        # never be guessed. An ended order the venue says filled nothing has no fill to settle:
        # its book is flattened like any other.
        registered = list(self._resting_venue_orders.values())
        engine.recovered_working = WorkingRecoveredOrders(
            instruments=frozenset(
                resting.instrument_id
                for resting in registered
                if not resting.terminal or resting.venue_filled
            ),
            left_to_fills=frozenset(
                resting.instrument_id
                for resting in registered
                if (
                    resting.venue_filled
                    if resting.terminal
                    else resting.side == "sell" or resting.book_check is BookCheck.PENDING
                )
            ),
        )

    def _cancel_unasked(self) -> None:
        """Cancel each recovered order that still works at the venue and that no order of the
        restored queue asks for. One that provably ended without a fill is forgotten. Any other
        stays held until the venue proves its end and ``settle_held_orders`` has booked what it
        filled."""
        unasked = [
            engine_order_id
            for engine_order_id, resting in self._resting_venue_orders.items()
            if engine_order_id not in self._restored_order_ids
            and not resting.is_unknown
            and not resting.terminal
        ]
        ended_orders = self._ended_orders(unasked)
        for engine_order_id in unasked:
            resting = self._resting_venue_orders[engine_order_id]
            ended = ended_orders.get(engine_order_id)
            if ended is not None and not ended.fills:
                self._release(engine_order_id, resting)
                continue
            if ended is not None:
                # Checked against the position together with every other ended order.
                resting = replace(
                    resting, terminal=True, venue_filled=True, book_check=BookCheck.PENDING
                )
                self._resting_venue_orders[engine_order_id] = resting
            if not self._is_held(resting):
                self._halt(
                    "an order from before the restart is still being cancelled",
                    resting.venue_order_id,
                    resting.instrument_id,
                    {"context": "startup-recovery", "instrument_id": resting.instrument_id},
                )

    def _remember_venue_order(self, engine_order_id: str, resting: _RestingVenueOrder) -> None:
        """Record a newly submitted venue order against its engine order id.

        Overwriting an occupied slot is the exact bug this class exists to
        prevent — the displaced venue order would still be resting and would no
        longer be reachable — so it raises instead of silently replacing. The
        one exception is an unknown-state entry for the SAME client order id:
        that is the very order being re-sent, not a displaced one.
        """
        occupied = self._resting_venue_orders.get(engine_order_id)
        if occupied is not None and not (
            occupied.is_unknown and occupied.venue_order_id == resting.venue_order_id
        ):
            raise UnresolvedOrderStateError(
                f"Refusing to overwrite the venue order mapping for engine order "
                f"{engine_order_id}: {occupied.venue_order_id} is still resting and "
                f"would become unreferenceable.",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.MAPPING_OCCUPIED,
                    venue_order_id=occupied.venue_order_id,
                    instrument_id=occupied.instrument_id,
                    context="register",
                    forensics=UnresolvedOrderForensics(),
                ),
            )
        self._resting_venue_orders[engine_order_id] = resting
        if resting.venue_order_id not in self._order_id_by_venue_id:
            self._record_telemetry_order_mapping(
                resting.venue_order_id, resting.sent_for or engine_order_id
            )

    def bind_telemetry_context(
        self,
        *,
        order_context: Callable[[str], Optional[OrderTelemetryContext]],
        book_quote: Callable[[str], BookQuote],
        mode: str,
    ) -> None:
        """Bind engine-side signal/quote metadata readers for structured order telemetry."""
        self._telemetry_order_context = order_context
        self._telemetry_book_quote = book_quote
        self._telemetry_mode = mode

    def _record_telemetry_order_mapping(self, venue_order_id: str, telemetry_order_id: str) -> None:
        self._order_id_by_venue_id[venue_order_id] = telemetry_order_id
        while len(self._order_id_by_venue_id) > 4096:
            self._order_id_by_venue_id.pop(next(iter(self._order_id_by_venue_id)))

    def _next_telemetry_order_id(self, engine_order_id: str) -> str:
        attempt = self._telemetry_attempts.get(engine_order_id, 0) + 1
        self._telemetry_attempts[engine_order_id] = attempt
        while len(self._telemetry_attempts) > 4096:
            self._telemetry_attempts.pop(next(iter(self._telemetry_attempts)))
        if attempt == 1:
            return engine_order_id
        return f"{engine_order_id}:attempt:{attempt}"

    def _read_telemetry_book_quote(self, instrument_id: str) -> BookQuote:
        if self._telemetry_book_quote is None:
            return BookQuote.no_quote()
        try:
            quote = self._telemetry_book_quote(instrument_id)
        except Exception as exc:
            logger.exception(
                "live_adapter_telemetry_book_quote_failed",
                exc_info=False,
                extra={
                    "instrument_id": instrument_id,
                    "error": scrub_telemetry_text(exception_label(exc)),
                },
            )
            return BookQuote.no_quote()
        if not isinstance(quote, BookQuote):
            return BookQuote.no_quote()
        return quote

    def _engine_order_id_for(self, venue_order_id: str) -> str:
        mapped = self._order_id_by_venue_id.get(venue_order_id)
        if mapped is not None:
            return mapped
        for engine_order_id, resting in self._resting_venue_orders.items():
            if resting.venue_order_id == venue_order_id:
                return resting.sent_for or engine_order_id
        return venue_order_id

    def _telemetry_venue(self) -> str:
        try:
            return str(self._execution_engine.execution_venue)
        except AttributeError:
            logger.debug("live_adapter_telemetry_venue_missing")
            return "unknown"

    def _emit_order_telemetry(self, snapshot: _OrderTelemetrySnapshot) -> None:
        effective_order_id = snapshot.telemetry_order_id or snapshot.engine_order_id
        try:
            ctx = (
                None
                if self._telemetry_order_context is None
                else self._telemetry_order_context(snapshot.engine_order_id)
            )
        except Exception as exc:
            logger.exception(
                "live_adapter_telemetry_context_failed",
                exc_info=False,
                extra={
                    "order_id": effective_order_id,
                    "error": scrub_telemetry_text(exception_label(exc)),
                },
            )
            ctx = None
        order = snapshot.order
        try:
            log_order_telemetry(
                OrderTelemetryEvent(
                    order_id=effective_order_id,
                    client_order_id=order.client_order_id or order.order_id,
                    exchange_order_id=snapshot.exchange_order_id,
                    mode=self._telemetry_mode,
                    venue=self._telemetry_venue(),
                    instrument_id=order.instrument_id,
                    side=order.side,
                    order_type=order.order_type.value,
                    quantity=abs(order.quantity),
                    limit_price=order.limit_price,
                    stop_price=None if ctx is None else ctx.stop_price,
                    reduce_only=order.reduce_only,
                    status=snapshot.status,
                    decline_reason=snapshot.decline_reason,
                    signal_id=None if ctx is None else ctx.signal_id,
                    signal_bar_ts=None if ctx is None else ctx.signal_bar_ts,
                    signal_bar_price=None if ctx is None else ctx.signal_bar_price,
                    sent_at=snapshot.sent_at,
                    confirmed_at=snapshot.confirmed_at,
                    send_best_bid=snapshot.best_bid,
                    send_best_ask=snapshot.best_ask,
                    send_quote_as_of=snapshot.quote_as_of,
                )
            )
        except Exception as exc:
            logger.exception(
                "live_adapter_order_telemetry_failed",
                exc_info=False,
                extra={
                    "order_id": effective_order_id,
                    "error": scrub_telemetry_text(exception_label(exc)),
                },
            )

    def _emit_fill_telemetry(self, engine_order_id: str, side: str, raw_fill: Fill) -> None:
        try:
            key = (engine_order_id, raw_fill.fill_id)
            if key in self._emitted_fill_telemetry:
                return
            self._emitted_fill_telemetry[key] = None
            while len(self._emitted_fill_telemetry) > 16384:
                self._emitted_fill_telemetry.pop(next(iter(self._emitted_fill_telemetry)))
            log_order_fill_telemetry(
                OrderFillTelemetryEvent(
                    order_id=engine_order_id,
                    fill_id=raw_fill.fill_id,
                    instrument_id=raw_fill.instrument_id,
                    side=side,
                    filled_at=raw_fill.timestamp,
                    price=raw_fill.price,
                    size=abs(raw_fill.quantity),
                    fee=raw_fill.fees,
                    base_fee=raw_fill.base_fee,
                    liquidity=liquidity_from_is_maker(raw_fill.is_maker),
                )
            )
        except Exception as exc:
            logger.exception(
                "live_adapter_fill_telemetry_failed",
                exc_info=False,
                extra={
                    "order_id": engine_order_id,
                    "fill_id": raw_fill.fill_id,
                    "error": scrub_telemetry_text(exception_label(exc)),
                },
            )

    def _forget_venue_order(self, engine_order_id: str) -> None:
        """Retire the engine order id: the one place an order's in-flight record is given up. It
        goes at the next ``settle_held_orders``, when the order's trades are saved.

        The record is written before every send and survives every restart: recovery adopts the
        order it names and leaves it. It is removed when the order is retired, which is when its
        registry entry goes: it is booked and released, cancelled (the engine cancels an id when
        its pending order expires, is superseded or is withdrawn; refused while a recovered
        order's fills are not yet known to be in the book), found absent by the in-run rule, or
        the venue declined the send (nothing was placed); a ``protective-exit-*`` id the venue
        already ended is retired once the book is known to hold its fills. Whether an order was
        already sent is therefore always the record's presence, never a conclusion drawn from its
        absence.
        """
        resting = self._resting_venue_orders.get(engine_order_id)
        if (
            resting is not None
            and self._open_unresolved_instrument(resting.venue_order_id) is not None
        ):
            return
        self._resting_venue_orders.pop(engine_order_id, None)
        self._conflicted_orders.discard(engine_order_id)
        self._unknown_hold_counts.pop(engine_order_id, None)
        if resting is not None:
            self._end_requests.pop(resting.venue_order_id, None)
            self._records_to_clear.add(resting.venue_order_id)

    def _clear_retired_records(self) -> None:
        if self._state_manager is not None and self._policy.persist_inflight_orders:
            for client_order_id in sorted(self._records_to_clear):
                self._state_manager.clear_inflight_order(client_order_id)
        self._records_to_clear.clear()

    def confirm_fills_saved(self) -> None:
        """Clear deferred in-flight records now that trades and pending queue updates are saved."""
        self._clear_retired_records()

    @property
    def execution_engine(self) -> ExecutionEngine:
        """The engine this adapter sends through."""
        return self._execution_engine

    @property
    def execution_venue(self) -> LiveExecutionVenue:
        """The execution path of the exchange adapter this one submits through."""
        return self._execution_engine.execution_venue

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """The time-in-force the venue puts on a limit order for the instrument."""
        return self._execution_engine.limit_time_in_force(instrument_id)

    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
        """Return the venue's active ``VenueFeeSchedule`` for ``instrument_id``, if any."""
        return self._execution_engine.fee_schedule_for(instrument_id)

    def _note_minimum_read_failed(
        self, instrument_id: str, failure: FailureRecord[tuple[str, str]]
    ) -> None:
        """Throttled like the decline that follows it: an outage fails
        this read every bar. Type and frame only, never str(exc)/exc_info: a venue read
        error can carry the request URL."""
        failures = self._minimum_read_failures.record(
            instrument_id, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE
        )
        if failures.due:
            error_type, error_origin = failure.detail
            logger.error(
                "live_order_minimum_read_failed",
                extra={
                    "instrument_id": instrument_id,
                    "error_type": error_type,
                    "error_origin": error_origin,
                    "consecutive_failures": failures.count,
                },
            )

    @staticmethod
    def _note_status_read_failed(venue_order_id: str, failure: FailureRecord[str]) -> None:
        logger.warning(
            "live_order_status_read_failed",
            extra={"venue_order_id": venue_order_id, "error": failure.detail},
        )

    @staticmethod
    def _note_baseline_read_failed(
        instrument_id: str, failure: FailureRecord[tuple[str, str]]
    ) -> None:
        error_type, error_origin = failure.detail
        logger.warning(
            "live_position_baseline_read_failed",
            extra={
                "instrument_id": instrument_id,
                "error_type": error_type,
                "error_origin": error_origin,
            },
        )

    def _read_baseline(self, instrument_id: str) -> Optional[Decimal]:
        return capture_failure(
            "live_adapter.position_baseline_read",
            partial(self._venue_position_quantity, instrument_id),
            project=exception_type_and_origin,
            otherwise=partial(self._note_baseline_read_failed, instrument_id),
        )

    def size_unit(self, instrument_id: str) -> Optional[Decimal]:
        """The venue's ``unplaceable_below`` for the instrument, or ``None`` (logged) when its
        read failed."""
        return capture_failure(
            "live_adapter.placeable_minimum_read",
            lambda: self._execution_engine.unplaceable_below(instrument_id),
            project=exception_type_and_origin,
            otherwise=partial(self._note_minimum_read_failed, instrument_id),
        )

    def _placeable(self, order: Order, *, mark_price: Optional[Decimal] = None) -> bool:
        """False, with a throttled warning and recorded refusal, when the venue accepts no order
        this small.

        An order below the venue minimum is refused on every attempt, so it is
        declined here without a venue call
        (``OrderDeclineReason.BELOW_VENUE_MINIMUM``, the same reason the adapter
        returns when this pre-check could not read the minimum); the engine, which sizes
        against the same minimum, owns what happens to the residual.
        """
        minimum = self._in_time(partial(self.size_unit, order.instrument_id))
        if minimum is None:
            return True  # submit_order re-checks the minimum authoritatively
        self._minimum_read_failures.clear(order.instrument_id)
        if order.quantity >= minimum:
            self._below_minimum_warnings.clear(order.instrument_id)
            return True
        price = order.limit_price if order.limit_price is not None else mark_price
        message = format_below_venue_minimum_message(
            quantity=order.quantity,
            minimum=minimum,
            price=price,
        )
        self._execution_engine.record_admission_refusal(
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            reason=OrderDeclineReason.BELOW_VENUE_MINIMUM,
            reduce_only=order.reduce_only,
            message=message,
        )
        decline = self._below_minimum_warnings.record(
            order.instrument_id, OrderDeclineReason.BELOW_VENUE_MINIMUM
        )
        if decline.due:
            logger.warning(
                "live_order_below_venue_minimum_not_submitted",
                extra={
                    "instrument_id": order.instrument_id,
                    "side": order.side,
                    "quantity": str(order.quantity),
                    "venue_minimum": str(minimum),
                    "price": None if price is None else str(price),
                    "reduce_only": order.reduce_only,
                    "consecutive_declines": decline.count,
                },
            )
        return False

    def _mark_price(self, bar: Bar) -> Optional[Decimal]:
        """The bar's close, as an admission gate's price reference.

        A non-finite close is passed through unchanged
        (``Decimal(str(float("nan")))`` is ``Decimal("NaN")``) and the gate
        rejects it as ``PRICE_UNAVAILABLE`` — it is never clamped, defaulted or
        recovered from another source here.
        """
        return Decimal(str(bar.close))

    def _record_send(
        self, engine_order_id: str, order: Order, placed: _RestingVenueOrder
    ) -> Optional[StateStore]:
        """Save what is about to be sent; the store it is in, or ``None`` when records are off."""
        records = self._state_manager
        if records is None or not self._policy.persist_inflight_orders:
            return None
        self._records_to_clear.discard(order.order_id)
        records.record_inflight_order(
            engine_order_id,
            InFlightOrder(
                client_order_id=order.order_id,
                instrument_id=order.instrument_id,
                side=order.side,
                quantity=order.quantity,
                reduce_only=order.reduce_only,
                sent_at=datetime.now(timezone.utc),
                limit_price=order.limit_price,
                attempt=self._accepted_submissions.get(engine_order_id, 0),
                position_before=placed.position_baseline,
                outside_book=placed.outside_book,
                is_stop_exit=placed.is_stop_exit,
            ),
        )
        return records

    def update_account_comparison(self, comparison: InstrumentComparison) -> None:
        """Keep the latest per-instrument account comparison for admission gating."""
        self._comparisons[comparison.instrument_id] = comparison

    @property
    def compare_instruments(self) -> tuple[str, ...]:
        """Instruments tracked for periodic account comparisons."""
        return self._compare_instruments

    def set_compare_instruments(self, instrument_ids: Sequence[str]) -> None:
        """Record the instruments tracked by periodic account comparisons."""
        self._compare_instruments = tuple(dict.fromkeys(instrument_ids))

    def bind_comparison_engine(
        self, engine: "TradingEngine", instrument_ids: Sequence[str]
    ) -> None:
        """Register the engine and instruments watched by periodic 1-minute comparisons."""
        self._compare_engine = engine
        self.set_compare_instruments(instrument_ids)
        self._last_compare_at = self._clock()

    def _read_orders_for_comparison(
        self, order_refs: Sequence[tuple[str, _RestingVenueOrder]]
    ) -> list[OrderFillSnapshot]:
        snapshots: list[OrderFillSnapshot] = []
        for engine_order_id, resting in order_refs:
            if resting.is_unknown:
                snapshots.append(
                    OrderFillSnapshot(
                        order_id=engine_order_id,
                        instrument_id=resting.instrument_id,
                        filled_quantity=Decimal("0"),
                        is_terminal=False,
                        is_unknown=True,
                    )
                )
                continue
            status = self._answered(
                "live_adapter.compare_order_status",
                partial(self._execution_engine.get_order_status, resting.venue_order_id),
            )
            if status is None:
                snapshots.append(
                    OrderFillSnapshot(
                        order_id=engine_order_id,
                        instrument_id=resting.instrument_id,
                        filled_quantity=Decimal("0"),
                        is_terminal=False,
                        is_unknown=True,
                    )
                )
                continue
            snapshots.append(
                OrderFillSnapshot(
                    order_id=engine_order_id,
                    instrument_id=resting.instrument_id,
                    filled_quantity=status.filled_quantity,
                    is_terminal=status.status in self._TERMINAL_ORDER_STATUSES,
                    is_unknown=False,
                )
            )
        return snapshots

    def _read_compare_sandwich(
        self, order_refs: Sequence[tuple[str, _RestingVenueOrder]]
    ) -> Attempted[
        tuple[bool, bool, tuple[OrderFillSnapshot, ...], Optional[dict[str, VenuePosition]]]
    ]:
        """Execute one orders -> positions -> orders sandwich read via ``attempt``."""
        return attempt(
            "live_adapter.compare_account",
            lambda: read_orders_positions_sandwich(
                read_orders=partial(self._read_orders_for_comparison, list(order_refs)),
                read_positions=self._execution_engine.get_positions,
            ),
        )

    def compare_account(
        self,
        engine: "TradingEngine",
        instrument_ids: Sequence[str],
        *,
        now: Optional[datetime] = None,
        force_confirm: bool = False,
        context: Optional[AccountCompareContext] = None,
    ) -> dict[str, InstrumentComparison]:
        """Run the orders -> positions -> orders sandwich read, book own fills, and compare."""
        at = datetime.now(timezone.utc) if now is None else now
        self._last_compare_at = self._clock()
        read_attempt = self._read_compare_sandwich(list(self._resting_venue_orders.items()))
        base_ctx = AccountCompareContext() if context is None else context
        ctx = (
            replace(base_ctx, force_confirm=True)
            if force_confirm and not base_ctx.force_confirm
            else base_ctx
        )
        return self._apply_compare_read(engine, instrument_ids, read_attempt, at, ctx)

    def _apply_compare_read(
        self,
        engine: "TradingEngine",
        instrument_ids: Sequence[str],
        read_attempt: Attempted[
            tuple[bool, bool, tuple[OrderFillSnapshot, ...], Optional[dict[str, VenuePosition]]]
        ],
        at: datetime,
        context: AccountCompareContext,
    ) -> dict[str, InstrumentComparison]:
        venue_name = str(self._execution_engine.execution_venue)
        outcome = read_attempt.value
        if read_attempt.failure is not None or outcome is None:
            return {
                iid: engine.record_account_comparison_failure(iid, at, venue_label=venue_name)
                for iid in instrument_ids
            }
        stable, has_unknown, _, positions = outcome
        if has_unknown or not stable or positions is None:
            return {
                iid: engine.record_account_comparison_unknown(iid, at) for iid in instrument_ids
            }
        self._settle_comparison_fills(engine)
        return self._evaluate_comparison_positions(engine, instrument_ids, positions, at, context)

    def _settle_comparison_fills(self, engine: "TradingEngine") -> None:
        """Book any newly settled own-order fills into ``engine`` before comparing positions."""
        if not self._resting_venue_orders:
            return
        trades = engine._exchange.settle_held()
        if not trades:
            return
        with engine._withdrawing_outdated_orders(trades):
            for trade in trades:
                engine._record_trade(trade)

    def _evaluate_comparison_positions(
        self,
        engine: "TradingEngine",
        instrument_ids: Sequence[str],
        positions: Mapping[str, VenuePosition],
        at: datetime,
        context: AccountCompareContext,
    ) -> dict[str, InstrumentComparison]:
        descriptors = require_venue_descriptors()
        contracts = descriptors.contract_unit_prefixes()
        venue_name = str(self._execution_engine.execution_venue)
        results: dict[str, InstrumentComparison] = {}
        raw_accounts: dict[str, Decimal] = {}
        raw_frees: dict[str, Decimal] = {}
        records: dict[str, Decimal] = {}
        readable_ids: list[str] = []
        for iid in instrument_ids:
            reported = positions[iid].quantity if iid in positions else Decimal("0")
            total = self._total_position(iid, reported)
            if total is None:
                results[iid] = engine.record_account_comparison_failure(
                    iid, at, venue_label=venue_name
                )
                continue
            readable_ids.append(iid)
            raw_accounts[iid] = total
            raw_frees[iid] = reported
            records[iid] = engine._tracker.get_position_quantity(iid)
        eff_accounts, eff_frees = split_shared_spot_coin_quantities(
            readable_ids, records, raw_accounts, raw_frees
        )
        for iid in readable_ids:
            record_qty = records[iid]
            total = eff_accounts[iid]
            step = (
                Decimal("0")
                if record_qty == 0 and total == 0
                else self._answered(
                    "live_adapter.order_step",
                    partial(self._execution_engine.order_step, iid),
                )
                or Decimal("0")
            )
            prefix = iid.partition(":")[0]
            results[iid] = engine.record_account_comparison_sample(
                InstrumentAccountState(
                    instrument_id=iid,
                    record_quantity=record_qty,
                    account_quantity=total,
                    free_quantity=eff_frees[iid],
                    order_step=step,
                    is_contract=prefix in contracts,
                    is_equity=is_equity_instrument(iid),
                    settled_unclaimed=(
                        iid in context.settled_unclaimed
                        or engine.is_settled_unclaimed(iid, total, step)
                    ),
                    explained_by_order=iid in context.explained_orders,
                    confirmed_split_ratio=context.confirmed_splits.get(iid),
                ),
                at,
                force_confirm=context.force_confirm,
            )
        return results

    def compare_after_fill(self, engine: object) -> None:
        """Compare record against account immediately after a live fill settles."""
        if (
            not self._compare_instruments
            or self._compare_engine is None
            or self._compare_engine is not engine
        ):
            return
        self.compare_account(self._compare_engine, self._compare_instruments)

    def _compare_due(self, engine: "TradingEngine") -> bool:
        if not self._compare_instruments:
            return False
        now_mono = self._clock()
        elapsed = (
            float("inf") if self._last_compare_at is None else now_mono - self._last_compare_at
        )
        fast = any(
            engine._account_comparisons.needs_fast_recheck(iid) for iid in self._compare_instruments
        )
        interval = 5.0 if fast else PERIODIC_COMPARE_INTERVAL_SECONDS
        return elapsed >= interval

    def _maybe_compare_periodic_unlocked(
        self, engine: "TradingEngine", state_lock: AbstractContextManager[object]
    ) -> bool:
        with state_lock:
            if not self._compare_due(engine):
                return False
            instruments = self._compare_instruments
            order_refs = list(self._resting_venue_orders.items())
            self._last_compare_at = self._clock()
        at = datetime.now(timezone.utc)
        read_attempt = self._read_compare_sandwich(order_refs)
        with state_lock:
            self._apply_compare_read(engine, instruments, read_attempt, at, AccountCompareContext())
        return True

    def compare_account_now_unlocked(
        self, engine: "TradingEngine", state_lock: AbstractContextManager[object]
    ) -> bool:
        """Compare record against account immediately without waiting for the 1-minute cadence."""
        with state_lock:
            instruments = self._compare_instruments or tuple(engine.account_comparisons)
            if not instruments:
                return False
            order_refs = list(self._resting_venue_orders.items())
            self._last_compare_at = self._clock()
        at = datetime.now(timezone.utc)
        read_attempt = self._read_compare_sandwich(order_refs)
        with state_lock:
            self._apply_compare_read(
                engine, instruments, read_attempt, at, AccountCompareContext(force_confirm=True)
            )
        return True

    def maybe_compare_periodic(self, engine: "TradingEngine") -> None:
        """Compare at 1-minute cadence, or 5-second cadence while a recheck/unclear state pends."""
        if self._compare_due(engine):
            self.compare_account(engine, self._compare_instruments)

    def comparison_blocks_opening(self, instrument_id: str, signed_quantity: Decimal) -> bool:
        """Whether an active account comparison blocks opening or adding on ``instrument_id``."""
        comparison = self._comparisons.get(instrument_id)
        if comparison is None or not comparison.blocks_opening():
            return False
        record_qty = (
            self._position_of(instrument_id)
            if self._position_of is not None
            else comparison.record_quantity
        )
        return opens_risk(record_qty, signed_quantity)

    def _pre_submit_block(self, order: Order, signed_quantity: Decimal) -> Optional[FillResult]:
        if order.reduce_only:
            return None
        comparison = self._comparisons.get(order.instrument_id)
        if comparison is not None and self.comparison_blocks_opening(
            order.instrument_id, signed_quantity
        ):
            logger.error(
                "live_entry_blocked_account_comparison",
                extra={
                    "instrument_id": order.instrument_id,
                    "status": comparison.status.value,
                    "record_quantity": str(comparison.record_quantity),
                    "account_quantity": str(comparison.account_quantity),
                },
            )
            return FillResult(filled=False, declined=OrderDeclineReason.HOLDINGS_UNRECONCILED)
        halt = self.halt
        if halt is None:
            return None
        earliest = self._earliest_unreconciled()
        logger.error(
            "live_entry_blocked_adapter_halted",
            extra={
                "instrument_id": order.instrument_id,
                "reason": halt.reason,
                "halted_since": halt.since.isoformat(),
                "halt_diagnostics": {} if earliest is None else dict(earliest.diagnostics),
            },
        )
        return FillResult(filled=False)

    def _submit_tracked(
        self,
        engine_order_id: str,
        order: Order,
        placed: _RestingVenueOrder,
        *,
        mark_price: Optional[Decimal] = None,
    ) -> Optional[FillResult]:
        """Submit ``order``; register it as ``placed`` if the venue may hold it.

        Returns ``None`` once accepted. A definitive refusal returns the
        unfilled result (carrying the venue's typed decline reason, if any)
        and leaves the registry untouched. ``OrderStateUnknownError`` means
        the order may be live without the venue ever acknowledging it: it is
        registered as unknown-state (engine stop and ``cancel_order`` resolve
        it by client order id where the venue supports that lookup; otherwise
        it stays held, see ``_RestingVenueOrder``), the adapter HALTS, and an unfilled
        ``ORDER_STATE_UNRESOLVED`` result is returned. It is not
        raised: on the event thread that ended the run and took every
        protective stop in the process with it.

        WORKSTREAM F5: the order's record is
        persisted BEFORE the submit call, so a crash between "sent" and
        "acknowledged" is still covered — the alternative, persisting after
        ``submit_order`` returns, would lose exactly the ambiguous-outcome
        case this exists for. It is cleared on a definitive refusal (nothing
        is resting) and, for every other outcome, once this engine order
        id's venue order is later forgotten (filled or cancel-confirmed) and
        its trades are saved — never here, since it may still be live.
        """
        signed_quantity = order.quantity if order.side == "buy" else -order.quantity
        blocked = self._pre_submit_block(order, signed_quantity)
        if blocked is not None:
            return blocked
        # No baseline => halt if the outcome is ambiguous. Type and raising frame
        # only, never str(exc)/exc_info: a venue positions error embeds the request
        # URL, which carries the funder address (a prediction venue's positions read).
        baseline = self._in_time(partial(self._read_baseline, order.instrument_id))
        placed = self._attach_outside_book(
            order, replace(placed, position_baseline=baseline), baseline
        )
        order, placed, blocked = self._maybe_promote_market_entry(
            order, placed, baseline, mark_price
        )
        if blocked is not None:
            return blocked
        pre_send_quote = self._read_telemetry_book_quote(order.instrument_id)
        # Admission, immediately before the send: after the baseline read the gate
        # consumes, and before anything is persisted or submitted. A decline sends
        # nothing and records nothing, so the next bar re-derives the same intent.
        admission = self._order_admission.admit(
            OrderAdmissionRequest(
                instrument_id=order.instrument_id,
                signed_quantity=signed_quantity,
                limit_price=order.limit_price,
                mark_price=mark_price,
                reduce_only=order.reduce_only,
                venue_position=baseline,
            )
        )
        if admission is not None:
            if admission is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE:
                self._execution_engine.record_admission_refusal(
                    order_id=order.order_id,
                    instrument_id=order.instrument_id,
                    reason=admission,
                    reduce_only=order.reduce_only,
                )
            telemetry_order_id = self._next_telemetry_order_id(engine_order_id)
            self._emit_order_telemetry(
                _OrderTelemetrySnapshot(
                    engine_order_id=engine_order_id,
                    telemetry_order_id=telemetry_order_id,
                    order=order,
                    status=OrderTelemetryStatus.DECLINED,
                    decline_reason=admission.value,
                    best_bid=pre_send_quote.best_bid,
                    best_ask=pre_send_quote.best_ask,
                    quote_as_of=pre_send_quote.as_of,
                )
            )
            return FillResult(filled=False, declined=admission)
        if self._drained:
            return FillResult(filled=False)
        telemetry_order_id = self._next_telemetry_order_id(engine_order_id)
        self._record_telemetry_order_mapping(order.order_id, telemetry_order_id)
        records = self._record_send(engine_order_id, order, placed)
        self._blocked_by.pop(order.instrument_id, None)
        if order.reduce_only:
            order = replace(
                order,
                beside_unproven=self._held_by_us(engine_order_id, order) > 0,
                position_before=baseline,
            )
        pre_send_ts = datetime.now(timezone.utc)
        try:
            result = self._execution_engine.submit_order(order)
        except OrderStateUnknownError as exc:
            unknown_result = self._handle_unknown_submit(engine_order_id, order, placed, exc)
            self._emit_order_telemetry(
                _OrderTelemetrySnapshot(
                    engine_order_id=engine_order_id,
                    telemetry_order_id=telemetry_order_id,
                    order=order,
                    status=OrderTelemetryStatus.UNKNOWN,
                    decline_reason=scrub_telemetry_text(exception_label(exc)),
                    sent_at=pre_send_ts,
                    best_bid=pre_send_quote.best_bid,
                    best_ask=pre_send_quote.best_ask,
                    quote_as_of=pre_send_quote.as_of,
                )
            )
            return unknown_result
        send_bid, send_ask, send_as_of = _resolve_send_bbo(result, pre_send_quote)
        if result.blocked_by is not None:
            self._blocked_by[order.instrument_id] = result.blocked_by
        if not result.success:
            if records is not None:
                records.clear_inflight_order(order.order_id)
            self._emit_order_telemetry(
                _OrderTelemetrySnapshot(
                    engine_order_id=engine_order_id,
                    telemetry_order_id=telemetry_order_id,
                    order=order,
                    status=OrderTelemetryStatus.DECLINED,
                    decline_reason=_format_decline_reason(result),
                    sent_at=result.sent_at,
                    confirmed_at=result.confirmed_at,
                    best_bid=send_bid,
                    best_ask=send_ask,
                    quote_as_of=send_as_of,
                )
            )
            return FillResult(filled=False, declined=result.decline_reason)
        # A saved number counts as proof after a restart, so one read from a list is not saved.
        if (
            records is not None
            and result.exchange_order_id is not None
            and not result.number_from_listing
        ):
            records.name_inflight_order(order.order_id, result.exchange_order_id)
        self._record_accepted_submission(engine_order_id)
        remembered = self._remember_sent(engine_order_id, placed)
        self._emit_order_telemetry(
            _OrderTelemetrySnapshot(
                engine_order_id=engine_order_id,
                telemetry_order_id=telemetry_order_id,
                order=order,
                status=OrderTelemetryStatus.ACCEPTED,
                exchange_order_id=result.exchange_order_id,
                sent_at=result.sent_at or pre_send_ts,
                confirmed_at=result.confirmed_at or result.timestamp,
                best_bid=send_bid,
                best_ask=send_ask,
                quote_as_of=send_as_of,
            )
        )
        return remembered

    def _attach_outside_book(
        self, order: Order, placed: _RestingVenueOrder, baseline: Optional[Decimal]
    ) -> _RestingVenueOrder:
        """Record any venue quantity held outside the book for a limit order."""
        if order.order_type is not SignalOrderType.LIMIT or self._position_of is None:
            return placed
        total = self._total_position(order.instrument_id, baseline)
        if total is None:
            return placed
        outside = total - self._book_quantity(order.instrument_id, self._position_of)
        return replace(placed, outside_book=outside)

    def _maybe_promote_market_entry(
        self,
        order: Order,
        placed: _RestingVenueOrder,
        baseline: Optional[Decimal],
        mark_price: Optional[Decimal],
    ) -> tuple[Order, _RestingVenueOrder, Optional[FillResult]]:
        """Promote a risk-opening market order to a limit at mark when policy requires it."""
        signed_quantity = order.quantity if order.side == "buy" else -order.quantity
        if not (
            self._policy.market_entry_as_limit_at_mark
            and not order.reduce_only
            and order.order_type is SignalOrderType.MARKET
            and baseline is not None
            and opens_risk(baseline, signed_quantity)
        ):
            return order, placed, None
        if mark_price is None or not mark_price.is_finite() or mark_price <= 0:
            declined = FillResult(filled=False, declined=OrderDeclineReason.PRICE_UNAVAILABLE)
            return order, placed, declined
        return (
            replace(order, order_type=SignalOrderType.LIMIT, limit_price=mark_price),
            replace(placed, limit_price=mark_price),
            None,
        )

    def _handle_unknown_submit(
        self,
        engine_order_id: str,
        order: Order,
        placed: _RestingVenueOrder,
        exc: OrderStateUnknownError,
    ) -> FillResult:
        unknown = replace(placed, state=advance(placed.state, OrderState.UNKNOWN))
        drained = self._remember_sent(engine_order_id, unknown)
        if drained is not None:
            return drained
        # Types and raising frame only: the venue adapter's message, and its
        # cause's, can embed an arbitrary exception's repr or a response body.
        cause = "" if exc.__cause__ is None else f" from {exception_type_name(exc.__cause__)}"
        self._halt(
            f"submission outcome ambiguous ({exception_type_name(exc)}{cause} "
            f"at {exception_origin(exc)}); order {unknown.venue_order_id} "
            f"on {order.instrument_id}",
            unknown.venue_order_id,
            order.instrument_id,
            {"context": "submit", "instrument_id": order.instrument_id},
        )
        return self._hold_unknown(engine_order_id, unknown, "submission outcome ambiguous")

    def _remember_sent(
        self, engine_order_id: str, placed: _RestingVenueOrder
    ) -> Optional[FillResult]:
        """Register an order the venue may hold. The kill switch takes no lock: one that came
        while this limit was on its way did not see it, so it is taken off here."""
        self._remember_venue_order(engine_order_id, placed)
        if not self._drained or placed.limit_price is None:
            return None
        if self._drain_confirmed(engine_order_id):
            return FillResult(filled=False)
        return None if placed.is_unknown else FillResult(filled=False)

    def _held_by_us(self, engine_order_id: str, order: Order) -> Decimal:
        """Units on the side of ``order`` that our other orders of unknown fate may hold."""
        return sum(
            (
                other.quantity
                for other_id, other in self._resting_venue_orders.items()
                if other_id != engine_order_id
                and other.instrument_id == order.instrument_id
                and other.side == order.side
                and self._is_held(other)
            ),
            Decimal("0"),
        )

    def _count_hold(self, key: str) -> int:
        count = self._unknown_hold_counts.get(key, 0) + 1
        self._unknown_hold_counts[key] = count
        return count

    @staticmethod
    def _hold_due_for_log(count: int) -> bool:
        return count % UNKNOWN_ORDER_HELD_LOG_EVERY == 1 or UNKNOWN_ORDER_HELD_LOG_EVERY == 1

    def _hold_unknown(
        self, engine_order_id: str, unknown: _RestingVenueOrder, detail: str
    ) -> FillResult:
        """Report an order of unknown venue state as held: nothing is sent for
        it until the venue resolves it. ERROR on the first hold and
        every ``UNKNOWN_ORDER_HELD_LOG_EVERY``-th consecutive one."""
        count = self._count_hold(engine_order_id)
        if self._hold_due_for_log(count):
            logger.error(
                "live_order_state_unknown_held",
                extra={
                    "engine_order_id": engine_order_id,
                    "instrument_id": unknown.instrument_id,
                    "side": unknown.side,
                    "quantity": str(unknown.quantity),
                    "reduce_only": unknown.reduce_only,
                    "detail": detail,
                    "consecutive_holds": count,
                },
            )
        return FillResult(filled=False, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)

    def _hold_if_unacknowledged(self, engine_order_id: str) -> Optional[FillResult]:
        """The held answer while the order registered under this engine id is one the venue never
        acknowledged, else ``None``. Nothing is sent for it: :meth:`reconcile` adopts what the
        venue lists under its client id (or drops it after ``ADAPTER_RECONCILE_CONFIRMATIONS``
        aged, spaced absent reads) and :meth:`settle_held_orders` ends it. No venue read: the
        caller holds the state lock.
        """
        resting = self._resting_venue_orders.get(engine_order_id)
        if resting is None or not (resting.is_unknown or resting.adopted):
            return None
        return self._hold_unknown(engine_order_id, resting, "unacknowledged; not re-sent")

    def _adopt(
        self, engine_order_id: str, unknown: _RestingVenueOrder, status: OrderStatus
    ) -> None:
        self._resting_venue_orders[engine_order_id] = replace(
            unknown, state=advance(unknown.state, OrderState.RESTING), adopted=True
        )
        # The venue did accept an order under this client id, so any replacement
        # must mint the next one.
        self._record_accepted_submission(engine_order_id)
        logger.warning(
            "live_order_state_unknown_adopted",
            extra={
                "engine_order_id": engine_order_id,
                "instrument_id": unknown.instrument_id,
                "status": status.value,
            },
        )

    def _is_held(self, resting: _RestingVenueOrder) -> bool:
        """The venue has not established this order's fate."""
        return (
            resting.is_unknown
            or self._open_unresolved_instrument(resting.venue_order_id) is not None
        )

    @staticmethod
    def _answered(name: str, read: Callable[[], T]) -> Optional[T]:
        """``read``'s answer, or ``None`` when the venue gave none. The ``fail_closed`` record
        carries the site and error type only: a venue error can embed a request URL."""
        return log_failure_value(name, read, no_emit)

    def _read_venue(self, name: str, read: Callable[[], T]) -> Attempted[T]:
        """Run a venue status or fill read under ``attempt`` so failures stay typed."""
        return attempt(name, read)

    def _read_fills(self, name: str, venue_order_id: str) -> Attempted[List[Fill]]:
        return self._read_venue(name, partial(self._execution_engine.get_fills, venue_order_id))

    def _venue_cancel(self, venue_order_id: str) -> Attempted[bool]:
        return attempt(
            "live_adapter.venue_cancel",
            partial(self._execution_engine.cancel_order, venue_order_id),
        )

    def _send_cancel(self, venue_order_id: str) -> Attempted[bool]:
        """Cancel, or "not cancelled" while an earlier cancel of the same order still runs."""
        request = self._end_requests.get(venue_order_id)
        if request is not None and not request.outcome.done():
            return Attempted(value=False, failure=None)
        return self._venue_cancel(venue_order_id)

    @staticmethod
    def _in_thread(name: str, call: Callable[[], T]) -> Optional[Future[T]]:
        """``call`` running in its own thread; ``None`` when no thread could be started."""
        spawn_thread = require_thread_spawner()
        outcome: Future[T] = Future()
        started = attempt(
            "live_adapter.thread_start",
            partial(spawn_thread, ThreadHandoff(outcome, call), name),
        )
        return outcome if started.failure is None else None

    def _start_exit_clock(self, *, exiting: bool) -> None:
        within = self._EXIT_READS_WITHIN_SECONDS
        self._reads_until = time.monotonic() + within if exiting else None

    def _in_time(self, read: Callable[[], Optional[Decimal]]) -> Optional[Decimal]:
        """``read``'s answer. For an exit it is ``None`` once ``_reads_until`` has passed; the read
        goes on in its thread. While it does the exchange does not answer, so no other exit waits
        for one either."""
        if self._reads_until is None:
            return read()
        running = self._exit_read
        left = self._reads_until - time.monotonic()
        if left <= 0 or (running is not None and not running.done()):
            return None
        outcome = self._in_thread("live-exit-read", read)
        if outcome is None:
            return None
        self._exit_read = outcome
        wait([outcome], timeout=left)
        return outcome.result() if outcome.done() else None

    def _ended_orders(
        self, engine_order_ids: List[str], *, only_due: bool = False
    ) -> dict[str, _EndedOrder]:
        """End these orders at the venue, all at once; the ones proven over.

        Each order has one request at a time, which gets ``_END_ORDERS_WAIT_SECONDS`` once. A
        slower one goes on in its thread and is read by a later call; no second one starts before.
        ``only_due``: a new one starts only when it is time for it (``due_again``).
        """
        requests = self._ask_to_end(
            engine_order_ids, self._END_ORDERS_READ_DELAYS_SECONDS, only_due=only_due
        )
        self._await_ends(requests)
        ended: dict[str, _EndedOrder] = {}
        for engine_order_id, request in requests.items():
            proof = request.outcome.result() if request.outcome.done() else None
            if proof is not None:
                ended[engine_order_id] = proof
        return ended

    def _ask_to_end(
        self, engine_order_ids: List[str], read_again: Sequence[float], *, only_due: bool = False
    ) -> dict[str, _EndRequest]:
        requests: dict[str, _EndRequest] = {}
        for engine_order_id in engine_order_ids:
            resting = self._resting_venue_orders[engine_order_id]
            request = self._end_requests.get(resting.venue_order_id)
            if request is None or (
                request.outcome.done()
                and request.outcome.result() is None
                and not self._only_answers
                and (request.due_again or not only_due)
            ):
                outcome = self._in_thread("live-end-order", partial(self._end, resting, read_again))
                if outcome is None:
                    continue
                tries = 1 if request is None else request.tries + 1
                request = _EndRequest(time.monotonic(), outcome, tries)
                self._end_requests[resting.venue_order_id] = request
            requests[engine_order_id] = request
        return requests

    def _await_ends(self, requests: dict[str, _EndRequest]) -> None:
        if requests:
            newest = max(request.started for request in requests.values())
            left = newest + self._END_ORDERS_WAIT_SECONDS - time.monotonic()
            wait([request.outcome for request in requests.values()], timeout=max(0.0, left))

    def _venue_id(self, engine_order_id: str) -> str:
        return self._resting_venue_orders[engine_order_id].venue_order_id

    def _held_to_end(self) -> List[str]:
        """The held orders the venue can be asked about by its own id."""
        return [
            engine_order_id
            for engine_order_id, held in self._resting_venue_orders.items()
            if self._is_held(held)
            and not held.is_unknown
            and not (held.terminal and held.book_check is BookCheck.PENDING)
        ]

    def check_unclear_exits(
        self, state_lock: AbstractContextManager[object], book: Callable[[], object]
    ) -> None:
        """Ask the venue about every held order and let the engine ``book`` what it said. Safe from
        any thread that does not hold ``state_lock``: the lock is never held over a venue call.
        Each order is asked about once a call, and less often once ``FAST_EXIT_TRIES`` calls did not
        end it, because the venue limits the requests."""
        self.reconcile(state_lock)
        with state_lock:
            due = [
                engine_order_id
                for engine_order_id in self._held_to_end()
                if (asked := self._end_requests.get(self._venue_id(engine_order_id))) is None
                or asked.due_again
            ]
            requests = self._ask_to_end(due, read_again=())
        self._await_ends(requests)
        with state_lock:
            self._only_answers = True
            try:
                book()
            finally:
                self._only_answers = False

    def _end(
        self, resting: _RestingVenueOrder, read_again: Sequence[float]
    ) -> Optional[_EndedOrder]:
        """Runs in its own thread and changes nothing here. Cancels a working order and reads it,
        again after each of these waits, until it is terminal; ``None`` without proof. A refused
        cancel is repeated once. An order the venue never acknowledged is looked up by our
        client id first."""
        venue_order_id = resting.venue_order_id
        if resting.is_unknown and (
            self._answered(
                "live_adapter.end_lookup",
                partial(
                    self._execution_engine.get_order_by_client_id,
                    resting.instrument_id,
                    venue_order_id,
                ),
            )
            is None
        ):
            return None
        read_status = partial(
            self._answered,
            "live_adapter.held_status",
            partial(self._execution_engine.get_order_status, venue_order_id),
        )
        accepted = False
        refusals = 0
        for delay in (0.0, *read_again):
            if delay:
                self._sleep(delay)
            status = read_status()
            if status is None or status.status not in self._TERMINAL_ORDER_STATUSES:
                if accepted:
                    continue
                accepted = bool(self._venue_cancel(venue_order_id).value)
                refusals += not accepted
                status = read_status()
                if status is None or status.status not in self._TERMINAL_ORDER_STATUSES:
                    if refusals == self._CANCELS_PER_TRY:
                        return None
                    continue
            fills = self._answered(
                "live_adapter.held_fills",
                partial(self._execution_engine.get_fills, venue_order_id),
            )
            if (
                fills is not None
                and status.filled_quantity.is_finite()
                and all(fill.quantity.is_finite() for fill in fills)
                and self._filled_size(fills) == status.filled_quantity
            ):
                return _EndedOrder(status, fills)
        return None

    def _book_quantity(self, instrument_id: str, position_of: Callable[[str], Decimal]) -> Decimal:
        """The engine's position, with the trades it was handed and has not booked yet."""
        return position_of(instrument_id) + self._unbooked.get(instrument_id, Decimal("0"))

    def _total_position(
        self, instrument_id: str, reported: Optional[Decimal] = None
    ) -> Optional[Decimal]:
        """Everything the account holds, units on hold for open orders included; ``None`` when it
        cannot be read. ``reported`` is a ``get_positions`` quantity the caller has just read."""

        def read() -> Decimal:
            total = self._execution_engine.total_position(instrument_id)
            if total is not None:
                return total
            return self._venue_position_quantity(instrument_id) if reported is None else reported

        return self._in_time(partial(self._answered, "live_adapter.total_position", read))

    def _clear_waiting_limits(
        self,
        engine_order_id: str,
        instrument_id: str,
        side: str,
        quantity: Decimal,
        *,
        keep_stop_price: Optional[Decimal] = None,
    ) -> tuple[Decimal, bool]:
        """End our limits on this instrument, both sides, before an exit of ``quantity``; what the
        exit may still send, and whether every limit is accounted for.

        When raising a resting stop-limit (``keep_stop_price`` set), any already-resting
        stop-limit on the same side and limit price stays untouched on the exchange, and its
        quantity is deducted from what remains sendable so the position is never sold twice.
        Fills of an ended limit come off the exit and go to the engine with the next
        ``settle_held_orders``. A limit without proof is held; the account's total says whether it
        sold already. A total that cannot be read never stops the exit, which then leaves out the
        size of the ended limits whose fills the book may not hold.
        """
        kept_exit = sum(
            (
                other.quantity
                for other_id, other in self._resting_venue_orders.items()
                if other_id != engine_order_id
                and other.instrument_id == instrument_id
                and not other.terminal
                and _is_kept_stop_exit(other, side, keep_stop_price)
            ),
            Decimal("0"),
        )
        waiting = [
            other_id
            for other_id, other in self._resting_venue_orders.items()
            if other_id != engine_order_id
            and other.instrument_id == instrument_id
            and other.limit_price is not None
            and other.book_check is not BookCheck.IN_BOOK
            and other_id not in self._cleared
            and not _is_kept_stop_exit(other, side, keep_stop_price)
        ]
        cleared = any(order.instrument_id == instrument_id for order in self._cleared.values())
        if not waiting and not cleared:
            if not kept_exit:
                return quantity, True
            sign = 1 if side == "sell" else -1
            position_of = self._position_of or (
                lambda _instrument_id: sign * (quantity + kept_exit)
            )
            book = self._book_quantity(instrument_id, position_of)
            return max(Decimal("0"), min(quantity, sign * book - kept_exit)), True
        # Later slices of one exit do not ask again.
        asks = engine_order_id not in self._sent_this_step
        ended = self._ended_orders(waiting) if asks else {}
        unproven: List[_RestingVenueOrder] = []
        for other_id in waiting:
            other = self._resting_venue_orders[other_id]
            if other_id in ended and other.book_check is BookCheck.NOT_NEEDED:
                self._clear(other_id, other, ended[other_id])
                continue
            if not self._is_held(other):
                self._hold_unresolved_cancel(other_id, other)
            unproven.append(other)
        sign = 1 if side == "sell" else -1
        # Before the first step no book is bound: an exit is sized to the whole position.
        position_of = self._position_of or (lambda _instrument_id: sign * (quantity + kept_exit))
        book = self._book_quantity(instrument_id, position_of)
        exits = sum((other.quantity for other in unproven if other.side == side), Decimal("0"))
        total = self._total_position(instrument_id) if exits else None
        sold = Decimal("0")
        if total is not None:
            outside = next(
                (o.outside_book for o in unproven if o.outside_book is not None), Decimal("0")
            )
            missing = sign * (book + outside - total)
            if missing > self._execution_engine.position_quantum(instrument_id):
                sold = min(missing, exits)
        elif exits:
            ended_unchecked = (o.quantity for o in unproven if o.side == side and o.terminal)
            sold = sum(ended_unchecked, Decimal("0"))
        sendable = max(Decimal("0"), min(quantity, sign * book - sold - kept_exit))
        logger.warning(
            "live_exit_cleared_waiting_limits",
            extra={
                "engine_order_id": engine_order_id,
                "instrument_id": instrument_id,
                "requested": str(quantity),
                "sendable": str(sendable),
                "unproven_limits": len(unproven),
                "account_total": None if total is None else str(total),
            },
        )
        return sendable, not unproven

    def _clear(self, engine_order_id: str, resting: _RestingVenueOrder, ended: _EndedOrder) -> None:
        """An exit ended this limit. With fills it stays registered, and its in-flight record on
        disk, until ``settle_held_orders`` hands them to the engine."""
        if resting.is_unknown:
            self._adopt(engine_order_id, resting, ended.status.status)
        settled = self._settled(engine_order_id, ended)
        if settled.trade is None:
            self._release(engine_order_id, resting)
            return
        self._cleared[engine_order_id] = settled

    def _exit_result(
        self, request: MarketFillRequest | StopFillRequest, timestamp: datetime, result: FillResult
    ) -> FillResult:
        """Notes whether the exit is finished: until it is, no limit goes out in its step. Says of
        one that traded nothing whether its order is still unclear."""
        if result.filled and not result.partial:
            self._exit_unfinished_at.pop(request.instrument_id, None)
            return result
        self._exit_unfinished_at[request.instrument_id] = timestamp
        result = replace(result, blocked_by=self._blocked_by.get(request.instrument_id))
        if result.trade is not None or result.declined is not None:
            return result
        sent = self._resting_venue_orders.get(request.order_id)
        if sent is None or not self._is_held(sent):
            return result
        return replace(result, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)

    def _submit_as_asked(
        self,
        engine_order_id: str,
        order: Order,
        placed: _RestingVenueOrder,
        mark_price: Optional[Decimal],
    ) -> tuple[Optional[FillResult], _RestingVenueOrder]:
        return self._submit_tracked(engine_order_id, order, placed, mark_price=mark_price), placed

    def _submit_exit(
        self,
        engine_order_id: str,
        order: Order,
        placed: _RestingVenueOrder,
        mark_price: Optional[Decimal],
    ) -> tuple[Optional[FillResult], _RestingVenueOrder]:
        """:meth:`_submit_tracked`, and the order as it was placed. When the venue refuses because
        another open order holds part of the units, what is free of them goes out instead. A venue
        that reports only the whole holding shows no hold, so what our own unproven orders may hold
        comes off."""
        refused = self._submit_tracked(engine_order_id, order, placed, mark_price=mark_price)
        if refused is None or refused.declined is not OrderDeclineReason.VENUE_REJECTED:
            return refused, placed
        total = self._total_position(order.instrument_id)
        free = self._in_time(partial(self._venue_position, order.instrument_id))
        if total is None or free is None:
            return refused, placed
        ours = self._held_by_us(engine_order_id, order)
        unheld = min(abs(free), max(Decimal("0"), abs(total) - ours))
        if not unheld < order.quantity <= abs(total):
            return refused, placed
        on_hold = replace(refused, declined=OrderDeclineReason.UNITS_ON_HOLD)
        if not unheld or not self._placeable(
            replace(order, quantity=unheld), mark_price=mark_price
        ):
            return on_hold, placed
        self._record_accepted_submission(engine_order_id)
        retry_id = self._client_order_id(engine_order_id)
        wire_id = retry_id if order.client_order_id == order.order_id else order.client_order_id
        order = replace(order, order_id=retry_id, quantity=unheld, client_order_id=wire_id)
        placed = replace(placed, venue_order_id=retry_id, quantity=order.quantity)
        refused = self._submit_tracked(engine_order_id, order, placed, mark_price=mark_price)
        if refused is not None and refused.declined is OrderDeclineReason.VENUE_REJECTED:
            return on_hold, placed
        return refused, placed

    def _release(self, engine_order_id: str, resting: _RestingVenueOrder) -> None:
        self._resolved(resting.venue_order_id)
        self._forget_venue_order(engine_order_id)
        if resting.recovered:
            self._skip_used_ids(engine_order_id)

    def _book_verdict(
        self,
        instrument_id: str,
        entries: List[tuple[str, _RestingVenueOrder, List[Fill]]],
    ) -> _BookVerdict:
        """Whether the engine's book holds the fills of these recovered orders (all one instrument).

        ``entries`` carry only fills the restored trade log does not name. Where the balance is one
        coin for all its pairs and can hold the customer's own (``shared_coin_prefixes``), that
        decides alone: they are not booked, unless the coins bought are gone again. Elsewhere the
        venue position decides: equal to the book means the book was seeded from it and holds them;
        equal to the book plus the fills means the book is the engine's own ledger and does not;
        anything else is a conflict. Fills are never booked on a guess.
        """
        assert self._position_of is not None
        book = self._position_of(instrument_id)
        net = sum(
            (
                (1 if resting.side == "buy" else -1)
                * (self._filled_size(fills) - self._withheld_size(fills))
                for _, resting, fills in entries
            ),
            Decimal("0"),
        )
        filled_at = [fill.timestamp for *_, fills in entries for fill in fills]
        shared_coins = require_venue_descriptors().shared_coin_prefixes()
        if instrument_id.partition(":")[0] in shared_coins and filled_at:
            age = (datetime.now(timezone.utc) - max(filled_at)).total_seconds()
            # A younger fill may not be in the balance yet.
            settled = age >= ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS
            if not (settled and book == 0 < net):
                return _BookVerdict.UNBOOKED
            held = self._total_position(instrument_id)
            if held is None:
                return _BookVerdict.UNREAD
            return _BookVerdict.UNBOOKED if held else _BookVerdict.IN_BOOK
        venue = self._venue_position(instrument_id)
        if venue is None:
            return _BookVerdict.UNREAD
        if (
            self._policy.holdings_lag_fills
            and net
            and any(
                self._position_before.get(resting.venue_order_id) == venue
                for _, resting, _ in entries
            )
        ):
            return _BookVerdict.UNREAD
        if book == venue:
            return _BookVerdict.IN_BOOK
        if book + net == venue:
            return _BookVerdict.UNBOOKED
        return _BookVerdict.CONFLICT

    def _unsaved_filled(self, client_order_id: str, found: RecoveredVenueOrder) -> Decimal:
        """How much of ``found.filled_quantity`` is not already in ``self._saved_trades``."""
        if found.filled_quantity <= 0 or not any(
            instrument_id == found.instrument_id for instrument_id, _ in self._saved_trades
        ):
            return found.filled_quantity
        prefix = f"{found.exchange_order_id}:"
        holdings_id = f"holdings:{client_order_id}"
        saved_by_id = sum(
            (
                qty
                for (inst, trade_id), qty in self._saved_trades.items()
                if inst == found.instrument_id
                and (trade_id.startswith(prefix) or trade_id == holdings_id)
            ),
            Decimal("0"),
        )
        if saved_by_id >= found.filled_quantity:
            return Decimal("0")
        fills = self._answered(
            "live_adapter.recovered_fills",
            partial(self._execution_engine.get_fills, client_order_id),
        )
        if fills:
            missing = self._not_saved_for(found.instrument_id, fills)
            missing_net = self._filled_size(missing) - self._withheld_size(missing)
            unlisted = max(Decimal("0"), found.filled_quantity - self._filled_size(fills))
            return missing_net + unlisted
        return max(Decimal("0"), found.filled_quantity - saved_by_id)

    def _not_saved_for(self, instrument_id: str, fills: List[Fill]) -> List[Fill]:
        """``fills`` without those a trade of the restored log holds. Such a trade is named after
        its first fill and holds the next ones up to its size."""
        missing: List[Fill] = []
        covered = Decimal("0")
        for fill in sorted(fills, key=lambda each: (each.timestamp, each.fill_id)):
            covered = self._saved_trades.get((instrument_id, fill.fill_id), covered)
            if covered <= 0:
                missing.append(fill)
            else:
                covered -= fill.quantity - fill.base_fee
        return missing

    def _not_saved(self, resting: _RestingVenueOrder, fills: List[Fill]) -> List[Fill]:
        return self._not_saved_for(resting.instrument_id, fills)

    def _booked(
        self, resting: _RestingVenueOrder, fills: Sequence[Fill], missing: Sequence[Fill]
    ) -> Optional[Decimal]:
        """The signed quantity of ``fills`` that the book holds, ``None`` for nothing."""
        held = self._net_filled(fills) - self._net_filled(missing)
        return (held if resting.side == "buy" else -held) or None

    def _hold_in_book(
        self,
        engine_order_id: str,
        resting: _RestingVenueOrder,
        fills: Sequence[Fill] = (),
        missing: Sequence[Fill] = (),
    ) -> SettledOrder:
        """The book already holds this ended order's fills. A ``protective-exit-*`` id is retired
        (the next bar derives the exit again from the position, and no pending order names the
        id), and so is an id that no order of the restored queue has; any other id is kept,
        declined, until the engine retires its pending order or an exit goes on with it
        (``_continue_ended_exit``)."""
        filled = resting.quantity if resting.venue_filled and not fills else self._net_filled(fills)
        unsaved = (
            resting.quantity if resting.venue_filled and not fills else self._net_filled(missing)
        )
        booked = filled if resting.side == "buy" else -filled
        newly_booked = (unsaved if resting.side == "buy" else -unsaved) or None
        if (
            engine_order_id.startswith(self._REDERIVED_ID_PREFIXES)
            or engine_order_id not in self._restored_order_ids
        ):
            self._release(engine_order_id, resting)
            return SettledOrder(
                engine_order_id,
                resting.instrument_id,
                None,
                booked=booked,
                newly_booked=newly_booked,
            )
        self._resting_venue_orders[engine_order_id] = replace(
            resting,
            terminal=True,
            book_check=BookCheck.IN_BOOK,
            filled_before=filled,
        )
        self._resolved(resting.venue_order_id)
        return SettledOrder(
            engine_order_id,
            resting.instrument_id,
            None,
            booked=booked,
            newly_booked=newly_booked,
        )

    def _continue_ended_exit(
        self, request: MarketFillRequest | StopFillRequest
    ) -> Optional[FillResult]:
        """The venue ended this exit's order before the restart and the book holds its fills: the
        exit goes on under a new venue id. When more is held than that order left open, it was for a
        part of the position: only what it left open is still due (``exit_left``), or nothing.
        """
        ended = self._resting_venue_orders.get(request.order_id)
        if ended is None or ended.book_check is not BookCheck.IN_BOOK:
            return None
        assert self._position_of is not None
        held = abs(self._book_quantity(request.instrument_id, self._position_of))
        left = ended.quantity - ended.filled_before
        if ended.filled_before and left <= 0 < held:
            return FillResult(filled=False, declined=OrderDeclineReason.ZERO_QUANTITY)
        self._release(request.order_id, ended)
        if ended.filled_before and held > left:
            return FillResult(
                filled=False,
                declined=OrderDeclineReason.STOP_NOT_FILLED,
                exit_left=left if request.quantity > 0 else -left,
            )
        return None

    def _settle_recovered_ended(self) -> List[SettledOrder]:
        """Decide, once, whether the book holds what each order the venue had ended before the
        restart filled: held in the book, it is kept (declining its id) until retired; not in the
        book, its fills are booked now, once. An order the venue says filled but shows no fill of is
        held only when the book already equals the venue; any other book is a conflict (HALT),
        never flattened at a price the engine does not know."""
        by_instrument: dict[str, List[tuple[str, _RestingVenueOrder, List[Fill]]]] = {}
        every_fill: dict[str, List[Fill]] = {}
        saved: List[tuple[str, _RestingVenueOrder]] = []
        settled: List[SettledOrder] = []
        for engine_order_id, resting in self._resting_venue_orders.items():
            if resting.book_check is not BookCheck.PENDING or not resting.terminal:
                continue
            fills = self._answered(
                "live_adapter.recovered_fills",
                partial(self._execution_engine.get_fills, resting.venue_order_id),
            )
            if fills is None:
                continue
            every_fill[engine_order_id] = fills
            missing = self._not_saved(resting, fills)
            if fills and not missing:
                saved.append((engine_order_id, resting))
                continue
            by_instrument.setdefault(resting.instrument_id, []).append(
                (engine_order_id, resting, missing)
            )
        for engine_order_id, resting in saved:
            settled.append(
                self._hold_in_book(engine_order_id, resting, every_fill[engine_order_id])
            )
        for instrument_id, entries in by_instrument.items():
            verdict = self._book_verdict(instrument_id, entries)
            for engine_order_id, resting, fills in entries:
                if verdict is _BookVerdict.CONFLICT and (fills or resting.venue_filled):
                    latched = (
                        engine_order_id in self._conflicted_orders
                        and self._open_unresolved_instrument(resting.venue_order_id) is not None
                    )
                    self._conflicted_orders.add(engine_order_id)
                    if not latched:
                        self._halt(
                            f"{RECOVERED_ORDER_FILLED_REASON}, in neither the book nor the venue "
                            f"position; order {resting.venue_order_id} on {instrument_id}",
                            resting.venue_order_id,
                            instrument_id,
                            {"context": "startup-recovery", "instrument_id": instrument_id},
                        )
                    self._resting_venue_orders[engine_order_id] = replace(resting, terminal=True)
                    continue
                self._conflicted_orders.discard(engine_order_id)
                if (not fills and not resting.venue_filled) or verdict is _BookVerdict.IN_BOOK:
                    held = self._hold_in_book(
                        engine_order_id, resting, every_fill[engine_order_id], fills
                    )
                    settled.append(held)
                elif verdict is _BookVerdict.UNBOOKED and fills:
                    booked = self._booked(resting, every_fill[engine_order_id], fills)
                    recovered = self._book_recovered(engine_order_id, resting, fills)
                    settled.append(replace(recovered, booked=booked))
        return settled

    def _book_recovered(
        self, engine_order_id: str, resting: _RestingVenueOrder, fills: List[Fill]
    ) -> SettledOrder:
        order = VenueOrderRef(
            resting.venue_order_id, resting.instrument_id, resting.side, resting.quantity
        )
        complete = self._filled_size(fills) >= resting.quantity
        trade = self._fill_result(fills, order, complete).trade
        self._release(engine_order_id, resting)
        return SettledOrder(resting.sent_for or engine_order_id, resting.instrument_id, trade)

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> List[SettledOrder]:
        """Re-read every held order; return those the venue now reports terminal, with the fills
        the ledger has not booked, and the limits an exit ended after they had filled. Call at the
        start of every engine step and after exits, each time with every earlier trade booked.

        ``position_of`` is the engine's book position, which bounds what may still be sent on a
        held order's side.
        """
        self._clear_retired_records()
        self._position_of = position_of
        self._sent_this_step.clear()
        self._filled_this_step.clear()
        settled: List[SettledOrder] = [*self._never_placed]
        self._never_placed.clear()
        # A recovered order is compared with the account, which the timer must not wait for.
        if not self._only_answers:
            settled += self._settle_recovered_ended()
        for engine_order_id, cleared in self._cleared.items():
            self._release(engine_order_id, self._resting_venue_orders[engine_order_id])
            settled.append(cleared)
        self._cleared.clear()
        held_orders = [
            (engine_order_id, held)
            for engine_order_id, held in self._resting_venue_orders.items()
            if self._is_held(held)
        ]
        ended_orders = self._ended_orders(self._held_to_end(), only_due=True)
        for engine_order_id, resting in held_orders:
            ended = ended_orders.get(engine_order_id)
            if ended is None:
                self._note_still_held(engine_order_id, resting)
                continue
            booked: Optional[Decimal] = None
            if ended.fills and resting.recovered:
                if self._only_answers:
                    continue
                missing = self._not_saved(resting, ended.fills)
                verdict = (
                    self._book_verdict(resting.instrument_id, [(engine_order_id, resting, missing)])
                    if missing
                    else _BookVerdict.IN_BOOK
                )
                if verdict is _BookVerdict.IN_BOOK:
                    settled.append(
                        self._hold_in_book(engine_order_id, resting, ended.fills, missing)
                    )
                    continue
                if verdict is not _BookVerdict.UNBOOKED:
                    self._resting_venue_orders[engine_order_id] = replace(
                        resting, terminal=True, book_check=BookCheck.PENDING
                    )
                    self._note_still_held(engine_order_id, resting)
                    continue
                booked = self._booked(resting, ended.fills, missing)
                ended = replace(ended, fills=missing)
            settled.append(replace(self._settled(engine_order_id, ended), booked=booked))
            self._release(engine_order_id, resting)
        # The engine books what it is handed here before it sends anything else.
        self._unbooked.clear()
        return settled

    def _settled(self, engine_order_id: str, ended: _EndedOrder) -> SettledOrder:
        """The ended order as the engine books it."""
        resting, status = self._resting_venue_orders[engine_order_id], ended.status
        trade = None
        if ended.fills:
            order = VenueOrderRef(
                resting.venue_order_id, resting.instrument_id, resting.side, resting.quantity
            )
            complete = (
                status.status is OrderStatus.FILLED or status.filled_quantity >= resting.quantity
            )
            trade = self._fill_result(ended.fills, order, complete).trade
        else:
            self._rejection_decline(
                venue_order_id=resting.venue_order_id,
                engine_order_id=engine_order_id,
                instrument_id=resting.instrument_id,
                reduce_only=resting.reduce_only,
                status=status,
            )
        logger.warning(
            "live_held_order_settled",
            extra={
                "engine_order_id": engine_order_id,
                "instrument_id": resting.instrument_id,
                "status": status.status.value,
                "filled_quantity": str(status.filled_quantity),
            },
        )
        booked_under = engine_order_id if trade is None else resting.sent_for or engine_order_id
        return SettledOrder(booked_under, resting.instrument_id, trade)

    @staticmethod
    def _confirm_broker_split_ratio(
        position: Position,
        broker_pos: VenuePosition,
        bar_close: Decimal,
        explicit_ratio: Optional[Decimal],
    ) -> Optional[Decimal]:
        if broker_pos.quantity == 0 or (broker_pos.quantity > 0) != (position.quantity > 0):
            return None
        qty_ratio = broker_pos.quantity / position.quantity
        if Decimal("0.91") < qty_ratio < Decimal("1.1"):
            return None
        if explicit_ratio is None or abs(qty_ratio - explicit_ratio) > explicit_ratio * Decimal(
            "0.05"
        ):
            return None
        price_moved_opposite = (qty_ratio > 1 and bar_close < position.current_price) or (
            qty_ratio < 1 and bar_close > position.current_price
        )
        if not price_moved_opposite:
            return None
        if (
            broker_pos.entry_price is not None
            and broker_pos.entry_price > 0
            and position.entry_price > 0
        ):
            book_cost = abs(position.quantity) * position.entry_price
            broker_cost = abs(broker_pos.quantity) * broker_pos.entry_price
            tolerance = max(book_cost * Decimal("0.05"), broker_pos.entry_price)
            return explicit_ratio if abs(broker_cost - book_cost) <= tolerance else None
        book_notional = abs(position.quantity) * position.current_price
        broker_notional = abs(broker_pos.quantity) * bar_close
        notional_ratio = broker_notional / book_notional
        return explicit_ratio if Decimal("0.85") <= notional_ratio <= Decimal("1.18") else None

    def resolve_split_ratio(
        self,
        instrument_id: str,
        position: Optional[Position],
        bar: Bar,
    ) -> Optional[Decimal]:
        """Confirm a stock split against the broker's position before evaluating ``bar``."""
        if position is None or position.is_flat or position.current_price <= 0:
            return None
        bar_close = Decimal(str(bar.close))
        if not bar_close.is_finite() or bar_close <= 0:
            return None
        bar_factor = float(bar.split_factor)
        explicit_ratio = (
            Decimal(str(bar_factor))
            if (
                math.isfinite(bar_factor)
                and bar_factor > 0.0
                and not math.isclose(bar_factor, 1.0, rel_tol=1e-6)
            )
            else None
        )
        if not self.supports_broker_position_reads():
            return explicit_ratio
        price_ratio = bar_close / position.current_price
        if explicit_ratio is None and Decimal("0.85") <= price_ratio <= Decimal("1.15"):
            return None
        positions = self._answered(
            "live_adapter.resolve_split_positions",
            self.execution_engine.get_positions,
        )
        if positions is None:
            return None
        broker_pos = positions.get(instrument_id)
        if broker_pos is None:
            return None
        return self._confirm_broker_split_ratio(position, broker_pos, bar_close, explicit_ratio)

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None:
        """Scale tracked resting venue orders for ``instrument_id`` across a stock split."""
        if not ratio.is_finite() or ratio <= 0 or ratio == Decimal("1"):
            return
        for engine_order_id, resting in list(self._resting_venue_orders.items()):
            if resting.instrument_id != instrument_id:
                continue
            self._resting_venue_orders[engine_order_id] = replace(
                resting,
                quantity=resting.quantity * ratio,
                limit_price=(
                    resting.limit_price / ratio if resting.limit_price is not None else None
                ),
                position_baseline=(
                    resting.position_baseline * ratio
                    if resting.position_baseline is not None
                    else None
                ),
            )

    def _note_still_held(self, engine_order_id: str, resting: _RestingVenueOrder) -> None:
        count = self._count_hold(engine_order_id)
        if self._hold_due_for_log(count):
            logger.error(
                "live_order_still_held",
                extra={
                    "engine_order_id": engine_order_id,
                    "instrument_id": resting.instrument_id,
                    "side": resting.side,
                    "quantity": str(resting.quantity),
                    "recovered": resting.recovered,
                    "consecutive_holds": count,
                },
            )

    def _sendable(
        self,
        request: MarketFillRequest | LimitFillRequest,
        *,
        exiting: bool,
        keep_stop_price: Optional[Decimal] = None,
    ) -> Decimal:
        """A reduce-only order's ``quantity`` (unsigned) less what held orders may still execute, or
        may have executed without the book knowing yet (a recovered order whose fills are not yet
        checked against the book): it and those held orders on its side together never exceed
        the book position. While a recovered order of the instrument is in conflict with the book,
        a reduce-only order is capped at what the venue holds on its side (its fills are already in
        that position, so the conflicted order reserves nothing) and is not sent when that position
        cannot be read. An ``exiting`` order leaves nothing to a limit: ``_clear_waiting_limits``
        accounts for those (except a resting stop-limit it preserves)."""
        engine_order_id = request.order_id
        instrument_id = request.instrument_id
        quantity = abs(request.quantity)
        side = "buy" if request.quantity > 0 else "sell"
        reserved = sum(
            (
                other.quantity
                for other_id, other in self._resting_venue_orders.items()
                if other_id != engine_order_id
                and other_id not in self._conflicted_orders
                and other.instrument_id == instrument_id
                and other.side == side
                and (not other.terminal or other.book_check is BookCheck.PENDING)
                and self._is_held(other)
                and not (
                    exiting
                    and other.limit_price is not None
                    and not _is_kept_stop_exit(other, side, keep_stop_price)
                )
            ),
            Decimal("0"),
        )
        if any(
            self._resting_venue_orders[conflicted].instrument_id == instrument_id
            for conflicted in self._conflicted_orders
            if conflicted in self._resting_venue_orders
        ):
            venue = self._in_time(partial(self._venue_position, instrument_id))
            if venue is None:
                return Decimal("0")
            held = venue if side == "sell" else -venue
            return max(
                Decimal("0"),
                min(
                    quantity,
                    held - reserved - self._sent_this_step.get(engine_order_id, Decimal("0")),
                ),
            )
        if not reserved:
            return quantity
        free = Decimal("0")
        if self._position_of is not None:
            position = self._book_quantity(instrument_id, self._position_of)
            pending_own = max(
                Decimal("0"),
                self._sent_this_step.get(engine_order_id, Decimal("0"))
                - self._filled_this_step.get(engine_order_id, Decimal("0")),
            )
            free = (position if side == "sell" else -position) - reserved - pending_own
        sendable = max(Decimal("0"), min(quantity, free))
        logger.warning(
            "live_order_quantity_reserved_by_held_order",
            extra={
                "engine_order_id": engine_order_id,
                "instrument_id": instrument_id,
                "requested": str(quantity),
                "reserved": str(reserved),
                "sendable": str(sendable),
            },
        )
        return sendable

    def _record_filled_this_step(
        self, engine_order_id: str, result: FillResult, reduce_only: bool
    ) -> FillResult:
        if reduce_only and result.trade is not None:
            self._filled_this_step[engine_order_id] = self._filled_this_step.get(
                engine_order_id, Decimal("0")
            ) + abs(result.trade.quantity)
        return result

    def _counted_as_sent(
        self, engine_order_id: str, result: FillResult, reduce_only: bool
    ) -> FillResult:
        """A held order of this engine id that the venue answered for this step is quantity the id
        has already sent: the slices of one TWAP parent that follow it count it too."""
        if reduce_only and result.trade is not None:
            self._sent_this_step[engine_order_id] = self._sent_this_step.get(
                engine_order_id, Decimal("0")
            ) + abs(result.trade.quantity)
        return self._record_filled_this_step(engine_order_id, result, reduce_only)

    @staticmethod
    def _short_of(result: FillResult, requested: Decimal, sent: Decimal) -> FillResult:
        """A fill of a clipped order is a partial fill of the request."""
        if sent == requested or result.trade is None:
            return result
        return replace(
            result, partial=True, remaining_quantity=requested - abs(result.trade.quantity)
        )

    def _ended_before_restart(self, engine_order_id: str) -> bool:
        """The venue had already ended the order (filled, cancelled or expired, part-filled or not)
        when this process recovered it. Whatever it filled is in the position the engine was
        seeded with (recovery runs before the seed), so booking those fills again would book them
        twice, and it cannot execute any more: it is neither sent again nor polled, and
        cancelling it is a no-op. The seed is the one booking of its fills."""
        resting = self._resting_venue_orders.get(engine_order_id)
        return (
            resting is not None
            and resting.recovered
            and resting.terminal
            and not self._is_held(resting)
        )

    def _filled_before_restart(self, engine_order_id: str) -> bool:
        """Recovered with fills from before the restart: not sent again under this id, whether the
        venue still holds it live or ended it."""
        resting = self._resting_venue_orders.get(engine_order_id)
        return resting is not None and resting.book_check is not BookCheck.NOT_NEEDED

    def _known_resting_order(self, engine_order_id: str) -> Optional[_RestingVenueOrder]:
        """The acknowledged venue order resting for an engine order, if any.

        Unknown-state entries are not returned: hold them with
        :meth:`_hold_if_unacknowledged` first.
        """
        resting = self._resting_venue_orders.get(engine_order_id)
        if resting is None or resting.is_unknown:
            return None
        return resting

    def has_acknowledged_order(self, engine_order_id: str) -> bool:
        """Read-only: a venue-acknowledged order is resting for this engine order."""
        return self._known_resting_order(engine_order_id) is not None

    def has_resting_limit(self, engine_order_id: str, request: LimitRequest) -> bool:
        """Read-only: the acknowledged venue order for this engine order is exactly this limit
        request (so ``try_fill_limit_order`` would poll it, not cancel-replace it)."""
        resting = self._known_resting_order(engine_order_id)
        return resting is not None and resting.matches_limit_request(request)

    def resting_instrument_id(self, engine_order_id: str) -> str:
        """Read-only: the instrument the acknowledged venue order for this engine order rests
        on. Call only while :meth:`has_acknowledged_order` holds."""
        resting = self._known_resting_order(engine_order_id)
        if resting is None:
            raise KeyError(engine_order_id)
        return resting.instrument_id

    def has_tracked_order(self, engine_order_id: str) -> bool:
        """Read-only: any venue order is tracked for this engine order, acknowledged or of
        unknown state (an ambiguous submission still held)."""
        return engine_order_id in self._resting_venue_orders

    def cancel_order(self, order_id: str) -> bool:
        resting = self._resting_venue_orders.get(order_id)
        if resting is None:
            # True is licensed by the class invariant, not by optimism: an entry
            # is only ever removed on an observed fill or a confirmed cancel, so
            # an unmapped id means nothing of ours is resting at the venue and
            # there is genuinely nothing to cancel. That licence is scoped to
            # this adapter instance — after an engine restart the registry starts
            # empty and an order resting from the previous process is unmapped
            # without being absent from the venue (see the class docstring).
            # Returning False here would
            # instead be fatal — TradingEngine turns it into a RuntimeError that
            # kills the engine — on the routine cases of an order that already
            # filled, or one superseded before it was ever submitted. Logged so
            # an orphan hypothesis stays falsifiable from the engine's own logs.
            logger.info(
                "live_cancel_unmapped_engine_order",
                extra={"order_id": order_id},
            )
            return True

        if order_id in self._cleared or (
            resting.terminal and resting.book_check is BookCheck.PENDING
        ):
            raise OrderCancelHeldError(order_id, resting.instrument_id, resting.quantity)
        if self._ended_before_restart(order_id):
            self._forget_venue_order(order_id)
            return True
        ended = None
        if not resting.is_unknown:
            ended = self._ended_orders([order_id]).get(order_id)
        if ended is None or ended.fills:
            # Not proven dead and unfilled: HALT on it and hold. ``settle_held_orders`` books
            # whatever it filled.
            if not self._is_held(resting):
                self._hold_unresolved_cancel(order_id, resting)
            raise OrderCancelHeldError(order_id, resting.instrument_id, resting.quantity)
        self._release(order_id, resting)
        return True

    def _hold_unresolved_cancel(self, engine_order_id: str, resting: _RestingVenueOrder) -> None:
        """HALT on an order the venue has not reported cancelled with nothing filled."""
        error = UnresolvedOrderStateError(
            f"Order {resting.venue_order_id} ({resting.instrument_id}) not proven cancelled "
            f"unfilled",
            UnresolvedOrder(
                cause=UnresolvedOrderCause.CANCEL_UNCONFIRMED,
                venue_order_id=resting.venue_order_id,
                instrument_id=resting.instrument_id,
                context="cancel",
                forensics=UnresolvedOrderForensics(order_quantity=resting.quantity),
            ),
        )
        self._halt(
            error.halt_reason(), resting.venue_order_id, resting.instrument_id, error.log_extra()
        )
        count = self._count_hold(engine_order_id)
        if self._hold_due_for_log(count):
            logger.error(
                "live_cancel_order_state_unknown_held",
                extra={
                    "engine_order_id": engine_order_id,
                    "venue_order_id": resting.venue_order_id,
                    "instrument_id": resting.instrument_id,
                    "quantity": str(resting.quantity),
                    "consecutive_holds": count,
                },
            )

    def cancel_all_resting(self) -> List[str]:
        """Cancel every venue order still resting; return engine ids NOT confirmed cancelled (may
        still be live).

        Iterates a snapshot of keys (cancels mutate the registry). Safe only because mutations
        happen under the engine state lock while running; ``UnifiedRealtimeEngine.stop`` calls this
        without it, assuming nothing else is trading.

        The broad ``except`` is the point of a kill switch: an unexpected venue response must not
        abandon the rest of the book. Nothing is swallowed: the id is reported unconfirmed.
        """
        self._drained = True
        unconfirmed: List[str] = []
        for order_id in list(self._resting_venue_orders):
            if not self._drain_confirmed(order_id):
                unconfirmed.append(order_id)
        self._clear_retired_records()
        return unconfirmed

    def _drain_confirmed(self, order_id: str) -> bool:
        cancel_held: OrderCancelHeldError | None = None
        try:
            cancelled = attempt(
                "live_adapter.cancel_all_resting_order",
                partial(self._drain_order, order_id),
                propagate=(OrderCancelHeldError,),
            )
        except OrderCancelHeldError as held:
            cancel_held = held
        if cancel_held is not None:
            # held.__cause__ chains to the raw venue error, which can embed a
            # request URL with the funder address: only its own fields are logged.
            logger.error(
                "live_cancel_all_resting_order_held",
                extra={
                    "order_id": cancel_held.order_id,
                    "instrument_id": cancel_held.instrument_id,
                    "quantity": str(cancel_held.quantity),
                },
            )
            return False
        # Any other failure leaves the order unconfirmed and the loop going.
        # Type and frame only, never the traceback text: a venue error can
        # embed a request URL carrying the funder address.
        failure = cancelled.failure
        if failure is not None:
            logger.error(
                "live_cancel_all_resting_order_failed",
                extra={"order_id": order_id, "error": failure.error_type},
            )
        return failure is None and bool(cancelled.value)

    def _drain_order(self, engine_order_id: str) -> bool:
        """``cancel_order`` for the stop drain, which holds no state lock and runs no further
        reconcile pass: an unacknowledged order is looked up here."""
        resting = self._resting_venue_orders.get(engine_order_id)
        if resting is not None and resting.is_unknown:
            found = self._answered(
                "live_adapter.drain_lookup",
                partial(
                    self._execution_engine.get_order_by_client_id,
                    resting.instrument_id,
                    resting.venue_order_id,
                ),
            )
            if found is not None:
                self._adopt(engine_order_id, resting, found.status)
        return self.cancel_order(engine_order_id)

    # REJECTED is terminal too: a venue can refuse an order AFTER accepting it
    # (a later venue refusal). Treating it as
    # "not terminal" made the reconcile path fall through to a bare unfilled
    # result and silently dropped the rejection the deleted direct adapters
    # reported (``_rejection_decline`` restores it, stack-wide).
    _TERMINAL_ORDER_STATUSES = frozenset(
        {OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.EXPIRED}
    )
    _UNFILLED_TERMINAL_STATUSES = frozenset({OrderStatus.EXPIRED, OrderStatus.CANCELLED})
    # ``live_adapter_halt_cleared`` basis for an order resolved by its own
    # poll/cancel path, and for an ambiguous post the venue repeatedly did not find.
    _ORDER_PATH_BASIS = "order_path"
    _ABSENT_BASIS = "absent"

    @staticmethod
    def _filled_size(fills: Sequence[Fill]) -> Decimal:
        return sum((fill.quantity for fill in fills), Decimal("0"))

    @staticmethod
    def _withheld_size(fills: Sequence[Fill]) -> Decimal:
        """Base units the venue kept as its fee: filled, but never in the position."""
        return sum((fill.base_fee for fill in fills), Decimal("0"))

    def _net_filled(self, fills: Sequence[Fill]) -> Decimal:
        return self._filled_size(fills) - self._withheld_size(fills)

    def _rejection_decline(
        self,
        *,
        venue_order_id: str,
        engine_order_id: Optional[str],
        instrument_id: str,
        reduce_only: bool,
        status: Optional[OrderStatusUpdate] = None,
    ) -> Optional[FillResult]:
        """A venue REJECTED after acceptance, as the typed no-fill it is.

        Called ONLY where no fills were observed, so a filled/partially filled
        order takes its normal path with no extra venue read (``status`` lets a
        caller that already read the status hand it over). Returns ``None`` when
        this is not a zero-fill rejection. A rejected order that DID fill part of
        its quantity is deliberately NOT declined here: the fill is booked as a
        partial and the engine re-derives the shortfall — one outcome per order,
        never two contradictory ones.
        """
        if status is None:
            # A failed read leaves ``None``: the caller's own path continues.
            status = self._answered(
                "live_adapter.rejection_status_read",
                partial(self._execution_engine.get_order_status, venue_order_id),
            )
        if status is None or status.status is not OrderStatus.REJECTED:
            return None
        if status.filled_quantity != 0:
            return None
        self._execution_engine.record_venue_rejection(
            order_id=engine_order_id,
            instrument_id=instrument_id,
            reason="venue rejected the order after it was accepted",
            reduce_only=reduce_only,
        )
        logger.error(
            "live_order_rejected_after_acceptance",
            extra={
                "venue_order_id": venue_order_id,
                "instrument_id": instrument_id,
                "reduce_only": reduce_only,
            },
        )
        return FillResult(filled=False, declined=OrderDeclineReason.VENUE_REJECTED)

    def _unfilled_terminal_result(
        self,
        *,
        venue_order_id: str,
        engine_order_id: str,
        instrument_id: str,
        quantity: Decimal,
        reduce_only: bool,
    ) -> Optional[FillResult]:
        """Resolve a zero-fill poll whose venue order has already reached a terminal state.

        Called ONLY where ``fills`` is empty on a resting-order poll path. Reads order status
        once:
        * ``REJECTED`` with ``filled_quantity == 0``: records venue rejection, clears the
          resting entry, and returns ``VENUE_REJECTED``.
        * ``EXPIRED`` or ``CANCELLED`` with ``filled_quantity == 0``: logs the terminal
          unfilled outcome, clears the resting entry, and returns an unfilled ``FillResult``
          so the adapter never polls a dead venue order forever.
        * Any non-terminal status, failed read, or terminal status with ``filled_quantity != 0``
          returns ``None`` and leaves the resting entry intact so a subsequent poll catches
          lagging fills.
        """
        status = self._answered(
            "live_adapter.rejection_status_read",
            partial(self._execution_engine.get_order_status, venue_order_id),
        )
        if status is None or not status.filled_quantity.is_finite() or status.filled_quantity != 0:
            return None
        if status.status is OrderStatus.REJECTED:
            rejected = self._rejection_decline(
                venue_order_id=venue_order_id,
                engine_order_id=engine_order_id,
                instrument_id=instrument_id,
                reduce_only=reduce_only,
                status=status,
            )
            if rejected is not None:
                self._resolved(venue_order_id)
                self._forget_venue_order(engine_order_id)
            return rejected
        if status.status not in self._UNFILLED_TERMINAL_STATUSES:
            return None
        logger.warning(
            "live_order_ended_unfilled",
            extra={
                "venue_order_id": venue_order_id,
                "engine_order_id": engine_order_id,
                "instrument_id": instrument_id,
                "status": status.status.value,
                "reduce_only": reduce_only,
            },
        )
        self._resolved(venue_order_id)
        self._forget_venue_order(engine_order_id)
        return FillResult(
            filled=False,
            remaining_quantity=quantity,
            fill_proportion=Decimal("0"),
        )

    def _is_complete(
        self,
        venue_order_id: str,
        instrument_id: str,
        fills: List[Fill],
        quantity: Decimal,
    ) -> bool:
        """Whether ``fills`` are the order's whole fill set.

        * Exactly ``quantity``: complete, no venue read.
        * More than ``quantity``: complete only if the venue's own filled total
          agrees; otherwise raise. Distinct trade ids can still over-count, and
          booking more than the venue filled corrupts the position.
        * Short by less than the smallest placeable size: complete only if the
          venue reports the order FILLED with exactly these fills. Submission
          floors size to whole lots, so that remainder was never sent and cannot
          be re-sent; booking it as partial would cancel a finished order and
          retry an unplaceable remainder every bar.
        * Otherwise: not complete.
        """
        size = self._filled_size(fills)
        if size == quantity:
            return True
        if size > quantity:
            status_read = self._read_venue(
                "live_adapter.fills_exceed_status_read",
                partial(self._execution_engine.get_order_status, venue_order_id),
            )
            status_failure = status_read.failure
            if status_failure is not None:
                status_cause = status_failure.as_cause()
                raise UnresolvedOrderStateError(
                    f"Order {venue_order_id} ({instrument_id}): fills ({size}) exceed the "
                    f"order quantity ({quantity}) and the order status read failed "
                    f"({status_cause})",
                    UnresolvedOrder(
                        cause=UnresolvedOrderCause.FILLS_EXCEED_STATUS_READ_FAILED,
                        venue_order_id=venue_order_id,
                        instrument_id=instrument_id,
                        context="fill-check",
                        forensics=UnresolvedOrderForensics(
                            order_quantity=quantity, filled_quantity=size
                        ),
                    ),
                ) from status_cause
            status = status_read.value
            if status is None or status.filled_quantity != size:
                raise UnresolvedOrderStateError(
                    f"Order {venue_order_id} ({instrument_id}): fills ({size}) exceed the "
                    f"order quantity ({quantity}) and disagree with order status {status!r}",
                    UnresolvedOrder(
                        cause=UnresolvedOrderCause.FILLS_EXCEED_STATUS_DISAGREE,
                        venue_order_id=venue_order_id,
                        instrument_id=instrument_id,
                        context="fill-check",
                        forensics=UnresolvedOrderForensics(
                            order_quantity=quantity,
                            filled_quantity=size,
                            venue_filled_quantity=(
                                None if status is None else status.filled_quantity
                            ),
                        ),
                    ),
                )
            return True
        if not fills:
            return False
        minimum = self._answered(
            "live_adapter.complete_minimum_read",
            partial(self._execution_engine.unplaceable_below, instrument_id),
        )
        if minimum is None or quantity - size >= minimum:
            return False
        # A failed read is a warned ``None``, re-read by the caller.
        status = capture_failure(
            "live_adapter.complete_status_read",
            lambda: self._execution_engine.get_order_status(venue_order_id),
            project=exception_label,
            otherwise=partial(self._note_status_read_failed, venue_order_id),
        )
        return (
            status is not None
            and status.status == OrderStatus.FILLED
            and status.filled_quantity == size
        )

    def _poll_fills(
        self, venue_order_id: str, instrument_id: str, quantity: Decimal, *, once: bool = False
    ) -> tuple[List[Fill], bool]:
        """Poll every 100ms until the order is complete or the timeout elapses. ``once``: until
        the venue has answered one read.

        Returns every fill seen so far — possibly a partial set, possibly none —
        and whether it is complete (see :meth:`_is_complete`). A venue error is
        retried on the next poll, never read as "no fills". If the final poll
        before the deadline still failed, the order's fill state is unknown, so
        this raises rather than let the caller cancel the order or report it
        unfilled.
        """
        deadline = self._clock() + self._fill_timeout_seconds
        while True:
            polled = self._read_fills("live_adapter.fill_poll", venue_order_id)
            poll_failure = polled.failure
            fills: List[Fill] = [] if polled.value is None else polled.value
            if poll_failure is not None:
                # Retried on the next poll, never read as "no fills".
                logger.warning(
                    "live_fill_poll_failed",
                    extra={"venue_order_id": venue_order_id, "error": poll_failure.error_type},
                )
            elif self._is_complete(venue_order_id, instrument_id, fills, quantity):
                return fills, True
            if self._clock() >= deadline or (once and poll_failure is None):
                if poll_failure is not None:
                    raise UnresolvedOrderStateError(
                        f"Order {venue_order_id} fill state unknown at fill-timeout: "
                        f"get_fills failed ({poll_failure.error_type})",
                        UnresolvedOrder(
                            cause=UnresolvedOrderCause.FILL_POLL_FAILED,
                            venue_order_id=venue_order_id,
                            instrument_id=instrument_id,
                            context="fill-timeout",
                            forensics=UnresolvedOrderForensics(order_quantity=quantity),
                        ),
                    ) from poll_failure.as_cause()
                return fills, False
            self._sleep(self._poll_interval_seconds)

    def _poll_fills_or_halt(
        self, venue_order_id: str, instrument_id: str, quantity: Decimal, *, once: bool = False
    ) -> Optional[tuple[List[Fill], bool]]:
        """:meth:`_poll_fills`, with an unknown fill state latched as HALT.

        ``None`` means "this order's fill state is unknown"; the caller must
        return ``filled=False`` for this call and leave the order REGISTERED,
        so no replacement stacks on it and a later bar's retry reconciles it.

        An unresolvable order must not kill the process: Batch would restart the engine straight
        into the same unknown order. Reached only when every fill poll up to the deadline failed at
        the venue — a venue adapter never answers a failed read as "no fills", so every venue can
        reach it.
        """
        try:
            return self._poll_fills(venue_order_id, instrument_id, quantity, once=once)
        except UnresolvedOrderStateError as exc:
            self._halt(exc.halt_reason(), venue_order_id, instrument_id, exc.log_extra())
            return None

    def _fill_result(
        self,
        fills: List[Fill],
        order: VenueOrderRef,
        complete: bool,
    ) -> FillResult:
        """Book ALL of an order's venue fills as one `Trade`.

        Live execution models NO synthetic slippage: the venue's actual fill prices are used as-is
        and `Trade.slippage_bps` is left unset (`None`). `SimulatedAdapter` instead applies a
        synthetic adverse `slippage_bps` on market and pure-stop fills (see its class docstring).
        ``populate_requested_trade_fields`` books instead the requested price (the limit, else the
        actual fill price), the fill proportion and a zero ``slippage_bps``, because its price IS
        the venue's real fill. Venues may report size unsigned, so the sign comes from the order
        side. Size is summed, price is size-weighted and fees are summed; an incomplete fill set is
        a partial fill whose shortfall is carried in ``remaining_quantity``.
        """
        instrument_id, side, quantity = order.instrument_id, order.side, order.quantity
        ordered = sorted(fills, key=lambda fill: (fill.timestamp, fill.fill_id))
        size = self._filled_size(ordered)
        received = size - self._withheld_size(ordered)
        notional = sum((fill.quantity * fill.price for fill in ordered), Decimal("0"))
        trade = Trade(
            trade_id=ordered[0].fill_id,
            instrument_id=instrument_id,
            timestamp=ordered[-1].timestamp,
            quantity=received if side == "buy" else -received,
            price=notional / size,
            fees=sum((fill.fees for fill in ordered), Decimal("0")),
            timestamp_semantic=TimestampSemantic.EXCHANGE_TIME,
        )
        self._unbooked[instrument_id] = (
            self._unbooked.get(instrument_id, Decimal("0")) + trade.quantity
        )
        proportion: Optional[Decimal] = None
        if self._policy.populate_requested_trade_fields:
            limit_price = self._limit_price_for(order.venue_order_id)
            proportion = size / quantity
            trade = replace(
                trade,
                requested_price=trade.price if limit_price is None else limit_price,
                fill_proportion=proportion,
                slippage_bps=Decimal("0"),
            )
        raw_fills = tuple(ordered)
        telemetry_order_id = self._engine_order_id_for(order.venue_order_id)
        for raw_fill in raw_fills:
            self._emit_fill_telemetry(telemetry_order_id, side, raw_fill)
        if complete:
            return FillResult(filled=True, trade=trade, raw_fills=raw_fills)
        return FillResult(
            filled=True,
            trade=trade,
            partial=True,
            remaining_quantity=quantity - size,
            fill_proportion=proportion if proportion is not None else Decimal("1"),
            raw_fills=raw_fills,
        )

    def _limit_price_for(self, venue_order_id: str) -> Optional[Decimal]:
        """The requested limit price of a still-registered venue order, if any.

        Looked up (rather than threaded through every reconcile branch) because
        the same fill result is built from four paths — a clean poll, a
        cancel-before-replace, a fill-timeout reconcile and a position-delta
        reconcile — and only some of them hold the resting order directly.
        A market order has ``limit_price is None``; an already-forgotten market
        order is not found and correctly falls back to its actual fill price.
        """
        for resting in self._resting_venue_orders.values():
            if resting.venue_order_id == venue_order_id:
                return resting.limit_price
        return None

    def _handle_resting_before_market(
        self,
        request: MarketFillRequest,
        resting: _RestingVenueOrder,
        sendable: Decimal,
    ) -> Optional[FillResult]:
        side = "buy" if request.quantity > 0 else "sell"
        requested = abs(request.quantity)
        if (
            self._policy.rest_unfilled_market_at_timeout
            and resting.limit_price is None
            and resting.instrument_id == request.instrument_id
            and resting.side == side
            and resting.quantity == sendable
            and resting.reduce_only == request.reduce_only
        ):
            return self._short_of(
                self._resolve_market_submission(request.order_id, resting), requested, sendable
            )
        superseded = self._cancel_resting_before_replace(
            request.order_id, resting, request.instrument_id
        )
        if superseded is not None:
            return self._counted_as_sent(request.order_id, superseded, request.reduce_only)
        return None

    def _submit_market_and_resolve(
        self,
        request: MarketFillRequest,
        *,
        mark_price: Optional[Decimal],
        client_order_id: Optional[str] = None,
    ) -> FillResult:
        """Submit a MARKET venue order, poll for a fill, reconcile on timeout.

        ``reduce_only`` is True for exits that may only shrink a position: a
        triggered stop (every engine STOP is reduce-only) and a protective exit.
        It is sent to the venue, so the exchange refuses to open or flip a
        position even if engine-side position state is stale.

        Shared body for every fill path that ultimately submits a real MARKET
        order to the venue: `try_fill_market_order` (after its
        cancel-before-replace check), `try_fill_stop_order` (a triggered stop
        submits as MARKET), and `try_fill_market_order_on_close` (the
        protective-exit arm-exit path). `order_id` is the engine-assigned id
        used to key `_resting_venue_orders`; distinct synthetic prefixes at the
        call site (e.g. `protective-exit-arm:` vs `protective-exit-stop:`)
        keep the arm and stop protective-exit paths from ever colliding in
        this registry for the same instrument.
        """
        if self._exits_only is not None and not request.reduce_only:
            request = self._only_closing(request)
        instrument_id, order_id, quantity = (
            request.instrument_id,
            request.order_id,
            request.quantity,
        )
        reduce_only = request.reduce_only
        self._start_exit_clock(exiting=reduce_only)
        # Every market-shaped path (market, stop, protective exit) must first retire
        # or resolve an order still registered under this engine id — a halted or
        # resting one — or a retry would send a second venue order and then trip the
        # registry's overwrite guard.
        held = self._hold_if_unacknowledged(order_id)
        if held is not None:
            return held
        if self._filled_before_restart(order_id):
            return FillResult(filled=False, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)
        side = "buy" if quantity > 0 else "sell"
        requested = abs(quantity)
        sendable = requested
        if reduce_only:
            sendable = self._sendable(request, exiting=True)
            if not sendable:
                return FillResult(filled=False, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)
        resting = self._known_resting_order(order_id)
        if resting is not None:
            resolved = self._handle_resting_before_market(request, resting, sendable)
            if resolved is not None:
                return resolved

        if reduce_only:
            room, proven = self._clear_waiting_limits(order_id, instrument_id, side, requested)
            sendable = min(sendable, room)
            if not sendable:
                return FillResult(
                    filled=False,
                    declined=None if proven else OrderDeclineReason.ORDER_STATE_UNRESOLVED,
                )
        order = Order(
            order_id=self._client_order_id(order_id),
            instrument_id=instrument_id,
            order_type=SignalOrderType.MARKET,
            side=side,
            quantity=sendable,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
        )

        placed = _RestingVenueOrder(
            venue_order_id=order.order_id,
            instrument_id=instrument_id,
            side=side,
            quantity=sendable,
            limit_price=None,
            reduce_only=reduce_only,
            state=OrderState.RESTING,
        )
        if not self._placeable(order, mark_price=mark_price):
            return FillResult(filled=False, declined=OrderDeclineReason.BELOW_VENUE_MINIMUM)
        submit = self._submit_exit if reduce_only else self._submit_as_asked
        refused, placed = submit(order_id, order, placed, mark_price)
        if refused is not None:
            return refused
        if reduce_only:
            self._sent_this_step[order_id] = (
                self._sent_this_step.get(order_id, Decimal("0")) + placed.quantity
            )
        return self._record_filled_this_step(
            order_id,
            self._short_of(
                self._resolve_market_submission(order_id, placed), requested, placed.quantity
            ),
            reduce_only,
        )

    def _only_closing(self, request: _Entry) -> _Entry:
        """The part of an order against the position that closes it: a bot that may only exit does
        not turn, and must not keep the side its strategy left either."""
        held = (
            Decimal("0") if self._position_of is None else self._position_of(request.instrument_id)
        )
        if held * request.quantity >= 0:
            return request
        closing = min(abs(request.quantity), abs(held))
        return replace(
            request, quantity=closing if request.quantity > 0 else -closing, reduce_only=True
        )

    def _resolve_market_submission(
        self, engine_order_id: str, placed: _RestingVenueOrder
    ) -> FillResult:
        """Poll an acknowledged MARKET venue order for its fill; reconcile on timeout."""
        venue_order_id = placed.venue_order_id
        polled = self._poll_fills_or_halt(venue_order_id, placed.instrument_id, placed.quantity)
        if polled is None:
            # Fill state unknown: the order stays registered (see the method).
            return FillResult(filled=False)
        fills, complete = polled
        order = VenueOrderRef(venue_order_id, placed.instrument_id, placed.side, placed.quantity)
        if complete:
            # A clean poll reconciles this order's own fills; lift a HALT it
            # latched (guarded by _resolved's membership check, so it cannot
            # touch a different order's latch) before dropping the mapping.
            self._resolved(venue_order_id)
            self._forget_venue_order(engine_order_id)
            return self._fill_result(fills, order, complete=True)

        if not fills and self._policy.rest_unfilled_market_at_timeout:
            terminal = self._unfilled_terminal_result(
                venue_order_id=venue_order_id,
                engine_order_id=engine_order_id,
                instrument_id=placed.instrument_id,
                quantity=placed.quantity,
                reduce_only=placed.reduce_only,
            )
            if terminal is not None:
                return terminal
            return FillResult(filled=False, remaining_quantity=placed.quantity)

        # Unfilled or only partially filled: the remainder may still be live.
        resolved = self._resolve_fill_timeout(
            order,
            reduce_only=placed.reduce_only,
            engine_order_id=engine_order_id,
        )
        self._forget_venue_order(engine_order_id)
        return resolved

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Submit market order to exchange, poll for fill, reconcile on timeout.

        ``order_id`` is the engine-assigned ``PendingOrder.order_id``. It is a
        DISTINCT concept from the venue-side ``Order.order_id`` this method
        mints below (an exchange order id) — the two are intentionally kept
        separate; the engine-level id is accepted but not used for submission.

        ``reduce_only`` is required, never defaulted: a strategy close sent
        without it can open the opposite position when the engine's position
        view is stale. The venue adapter decides whether the instrument
        supports it (e.g. derivatives only; spot has no position to flip).
        """
        over = self._continue_ended_exit(request) if request.reduce_only else None
        if over is not None:
            return over
        result = self._submit_market_and_resolve(request, mark_price=self._mark_price(bar))
        if not request.reduce_only:
            return result
        result = replace(self._exit_result(request, timestamp, result), market_exit=True)
        if result.trade is not None or result.declined is not None:
            return result
        return replace(result, declined=OrderDeclineReason.STOP_NOT_FILLED)

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Submit a same-bar-close market exit to the venue, poll, reconcile.

        `LiveAdapter` ignores bar OHLC entirely (see class docstring) — there
        is no local "close price" here, only "submit a market order now".
        This dedicated entry point exists so `ProtectiveExitEvaluator`'s
        `exit_on_arm` branch has an `ExecutionAdapter` method distinct from
        `try_fill_market_order` (whose docstring and cancel-before-replace
        logic commit to next-bar-open queued semantics that do not apply to a
        same-bar protective exit) — same underlying submission as
        `try_fill_stop_order`.
        """
        request = MarketFillRequest(instrument_id, order_id, quantity, reduce_only=True)
        result = self._submit_market_and_resolve(request, mark_price=self._mark_price(bar))
        return self._exit_result(request, timestamp, result)

    def _cancel_resting_before_replace(
        self,
        engine_order_id: str,
        resting: _RestingVenueOrder,
        instrument_id: str,
    ) -> Optional[FillResult]:
        """Retire a resting venue order so a replacement may be submitted.

        Returns the fill if one is observed while cancelling; the caller then MUST NOT place the
        replacement. ``None`` only when the venue confirmed the cancel and the slot is free.

        Raises ``UnresolvedOrderStateError`` (entry kept, still cancellable) when neither confirmed
        nor filled: never replace on an unconfirmed cancel, or orders stack without bound.

        The resting order's instrument is checked against the caller's: a mismatch would book a fill
        to the wrong instrument.
        """
        if resting.instrument_id != instrument_id:
            raise UnresolvedOrderStateError(
                f"Engine order {engine_order_id} is resting for instrument "
                f"{resting.instrument_id} but is being replaced for {instrument_id}; "
                f"refusing to reconcile a fill against the wrong instrument.",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.WRONG_INSTRUMENT,
                    venue_order_id=resting.venue_order_id,
                    instrument_id=instrument_id,
                    context="cancel-before-replace",
                    forensics=UnresolvedOrderForensics(),
                ),
            )
        fill = self._cancel_and_reconcile(
            VenueOrderRef(resting.venue_order_id, instrument_id, resting.side, resting.quantity),
            context="cancel-before-replace",
            reduce_only=resting.reduce_only,
            engine_order_id=engine_order_id,
        )
        if self._open_unresolved_instrument(resting.venue_order_id) is not None:
            # HALTED with the old order possibly live: never place a replacement.
            return FillResult(filled=False)
        self._forget_venue_order(engine_order_id)
        return fill

    def _cancel_and_reconcile(
        self,
        order: VenueOrderRef,
        context: str,
        *,
        reduce_only: bool,
        engine_order_id: Optional[str],
    ) -> Optional[FillResult]:
        """Reconcile, and on an unresolvable venue state HALT instead of raising.

        An ambiguous order must not kill the process (Batch would restart it into
        the same unknown order). It latches HALTED — no new entries, exits and
        cancels still work — and reports "not filled" for this call only.
        """
        try:
            resolved = self._reconcile_or_raise(
                order,
                context,
                reduce_only=reduce_only,
                engine_order_id=engine_order_id,
            )
            # Resolved (possibly on a retry after an earlier halt): no longer unknown.
            self._resolved(order.venue_order_id)
            return resolved
        except UnresolvedOrderStateError as exc:
            self._halt(
                exc.halt_reason(), order.venue_order_id, order.instrument_id, exc.log_extra()
            )
            return None

    def _reconcile_or_raise(
        self,
        order: VenueOrderRef,
        context: str,
        *,
        reduce_only: bool,
        engine_order_id: Optional[str],
    ) -> Optional[FillResult]:
        """Cancel a live venue order and resolve what actually happened to it.

        The single reconciliation path for every "this order must stop being
        live" case — a market/stop fill-timeout, a partially filled limit, and a
        limit cancel-before-replace all land here, so the venue-state rules
        cannot drift between them.

        Returns the fill result (all fills, aggregated; partial when short of
        ``quantity``) if any fill is observed, ``None`` if cancellation is
        confirmed with nothing filled, and raises ``UnresolvedOrderStateError``
        otherwise. It never reports "no fill" — or a partial fill, whose
        remainder could still be live — without confirming cancellation, and
        never folds an unknown venue state into a definitive answer.
        """
        venue_order_id, instrument_id = order.venue_order_id, order.instrument_id
        quantity = order.quantity
        cancelled = self._send_cancel(venue_order_id)
        cancel_failure = cancelled.failure
        cancel_confirmed = cancel_failure is None and bool(cancelled.value)

        # A failure of this check is unresolvable rather than "no fills": a fill
        # that landed in the cancel window (e.g. a partial fill before a
        # CANCELLED status) would otherwise be misclassified as a non-fill.
        def read_fills() -> List[Fill]:
            read = self._read_fills("live_adapter.post_cancel_fills_read", venue_order_id)
            read_failure = read.failure
            if read_failure is not None:
                raise UnresolvedOrderStateError(
                    f"Order {venue_order_id} ({instrument_id}) unresolvable during {context}: "
                    f"post-cancel get_fills failed ({read_failure.error_type} at "
                    f"{read_failure.frame}), cancel_confirmed={cancel_confirmed}, cancel_error="
                    f"{None if cancel_failure is None else cancel_failure.error_type}",
                    UnresolvedOrder(
                        cause=UnresolvedOrderCause.POST_CANCEL_FILLS_READ_FAILED,
                        venue_order_id=venue_order_id,
                        instrument_id=instrument_id,
                        context=context,
                        forensics=UnresolvedOrderForensics(
                            order_quantity=quantity, cancel_confirmed=cancel_confirmed
                        ),
                    ),
                ) from read_failure.as_cause()
            return [] if read.value is None else read.value

        post_cancel_fills = read_fills()
        if self._is_complete(venue_order_id, instrument_id, post_cancel_fills, quantity):
            return self._fill_result(post_cancel_fills, order, complete=True)

        # Short of quantity. A cancel ack only means the venue accepted the
        # request, not that the order stopped: the remainder can
        # still fill. Book nothing until the venue reports a terminal state.
        still_works = False

        def read_terminal_status() -> Optional[OrderStatusUpdate]:
            nonlocal still_works
            status = self._answered(
                "live_adapter.terminal_status_read",
                partial(self._execution_engine.get_order_status, venue_order_id),
            )
            if status is None:
                return None
            if status.status in self._TERMINAL_ORDER_STATUSES:
                return status
            still_works = not status.rest_gone
            return None

        status = read_terminal_status()
        if not post_cancel_fills:
            rejected = self._rejection_decline(
                venue_order_id=venue_order_id,
                engine_order_id=engine_order_id,
                instrument_id=instrument_id,
                reduce_only=reduce_only,
                status=status,
            )
            if rejected is not None:
                return rejected
        # A retry of an already-halted order re-checks once, without the backoff.
        retry = self._open_unresolved_instrument(venue_order_id) is not None
        delays = () if retry else self._repoll_delays()
        for delay in delays:
            if status is not None:
                break
            # The venue may still be applying the acked cancel.
            self._sleep(delay)
            status = read_terminal_status()
        if status is not None and not post_cancel_fills:
            # The first read saw a non-terminal state and this retry saw a
            # REJECTED: the same zero-fill-rejection rule must apply here, or
            # the decline is lost on exactly this window.
            rejected = self._rejection_decline(
                venue_order_id=venue_order_id,
                engine_order_id=engine_order_id,
                instrument_id=instrument_id,
                reduce_only=reduce_only,
                status=status,
            )
            if rejected is not None:
                return rejected
        if status is None:
            # Order status never went terminal. The venue's last word that the order still works
            # outweighs its cancel ack; without any status, decide from fills + position.
            return self._resolve_from_fills(
                order, context, cancel_confirmed and not still_works, read_fills
            )
        return self._book_terminal(order, context, status, read_fills)

    def _book_terminal(
        self,
        order: VenueOrderRef,
        context: str,
        status: OrderStatusUpdate,
        read_fills: Callable[[], List[Fill]],
    ) -> Optional[FillResult]:
        """The cancelled order reached terminal ``status``: book its fills once they agree
        with the venue's own filled total, else raise (=> HALT)."""
        venue_order_id, instrument_id = order.venue_order_id, order.instrument_id
        quantity = order.quantity
        # The order is final only now; re-read so a fill that landed after the
        # first read is booked, and check it against the venue's own total.
        post_cancel_fills = read_fills()
        if self._filled_size(post_cancel_fills) != status.filled_quantity:
            # The fills endpoint can lag the order's own total; read it once more.
            self._sleep(self._poll_interval_seconds)
            post_cancel_fills = read_fills()
        booked_size = self._filled_size(post_cancel_fills)
        if booked_size != status.filled_quantity:
            raise UnresolvedOrderStateError(
                f"Order {venue_order_id} ({instrument_id}) unresolvable during {context}: "
                f"fills ({booked_size}) and order status ({status.filled_quantity}) disagree, "
                f"status={status!r}",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.FILLS_STATUS_DISAGREE,
                    venue_order_id=venue_order_id,
                    instrument_id=instrument_id,
                    context=context,
                    forensics=UnresolvedOrderForensics(
                        order_quantity=quantity,
                        filled_quantity=booked_size,
                        venue_filled_quantity=status.filled_quantity,
                    ),
                ),
            )

        if not post_cancel_fills:
            return None
        complete = self._is_complete(venue_order_id, instrument_id, post_cancel_fills, quantity)
        return self._fill_result(post_cancel_fills, order, complete)

    def _resolve_from_fills(
        self,
        order: VenueOrderRef,
        context: str,
        cancel_confirmed: bool,
        read_fills: Callable[[], List[Fill]],
    ) -> Optional[FillResult]:
        """Filled vs not-filled from fills and the position delta, not order status.

        Requires a confirmed cancel (else the order may still be live). Fills (or their
        absence) are accepted only if the venue position moved by exactly the
        fill total since the pre-submit baseline. Anything else raises (=> HALT).
        """
        venue_order_id, instrument_id = order.venue_order_id, order.instrument_id
        side, quantity = order.side, order.quantity
        prefix = f"Order {venue_order_id} ({instrument_id}) unresolvable during {context}"
        if not cancel_confirmed:
            raise UnresolvedOrderStateError(
                f"{prefix}: cancel unconfirmed and no terminal order status",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.CANCEL_UNCONFIRMED,
                    venue_order_id=venue_order_id,
                    instrument_id=instrument_id,
                    context=context,
                    forensics=UnresolvedOrderForensics(
                        order_quantity=quantity, cancel_confirmed=False
                    ),
                ),
            )
        fills = read_fills()
        baseline = self._baseline_for(venue_order_id)
        if baseline is None:
            raise UnresolvedOrderStateError(
                f"{prefix}: no position baseline to cross-check",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.NO_POSITION_BASELINE,
                    venue_order_id=venue_order_id,
                    instrument_id=instrument_id,
                    context=context,
                    forensics=UnresolvedOrderForensics(
                        order_quantity=quantity,
                        filled_quantity=self._filled_size(fills),
                        cancel_confirmed=True,
                    ),
                ),
            )
        positions: List[Decimal] = []
        position_failure = attempt(
            "live_adapter.position_read",
            lambda: positions.append(self._venue_position_quantity(instrument_id)),
        ).failure
        if position_failure is not None:
            position_cause = position_failure.as_cause()
            raise UnresolvedOrderStateError(
                f"{prefix}: position read failed ({position_cause})",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.POSITION_READ_FAILED,
                    venue_order_id=venue_order_id,
                    instrument_id=instrument_id,
                    context=context,
                    forensics=UnresolvedOrderForensics(
                        order_quantity=quantity,
                        filled_quantity=self._filled_size(fills),
                        position_baseline=baseline,
                        cancel_confirmed=True,
                    ),
                ),
            ) from position_cause
        (current,) = positions
        filled = self._filled_size(fills)
        received = filled - self._withheld_size(fills)
        expected = baseline + (received if side == "buy" else -received)
        # A venue whose positions read is coarser than its fills declares
        # a quantum (e.g. 4 dp positions vs 6 dp fills); the read then differs from expected by
        # strictly less than one quantum. Every other venue declares zero: exact.
        quantum = self._execution_engine.position_quantum(instrument_id)
        positions_agree = current == expected or abs(current - expected) < quantum
        if current != expected and self._flat_read_hides_residual(
            instrument_id, baseline, expected, current
        ):
            # The fills are booked as a partial fill (remaining
            # carries the shortfall); the engine re-derives from the real position.
            logger.error(
                "live_adapter_sub_threshold_residual_resolved",
                extra={
                    "venue_order_id": venue_order_id,
                    "instrument_id": instrument_id,
                    "fills_total": str(filled),
                    "order_quantity": str(quantity),
                    "position_baseline": str(baseline),
                    "position_expected": str(expected),
                    "position_current": str(current),
                },
            )
        elif not positions_agree:
            raise UnresolvedOrderStateError(
                f"{prefix}: fills total {filled} but venue position moved "
                f"{baseline} -> {current} (expected {expected})",
                UnresolvedOrder(
                    cause=UnresolvedOrderCause.POSITION_MOVED,
                    venue_order_id=venue_order_id,
                    instrument_id=instrument_id,
                    context=context,
                    forensics=UnresolvedOrderForensics(
                        order_quantity=quantity,
                        filled_quantity=filled,
                        position_baseline=baseline,
                        position_current=current,
                        position_expected=expected,
                        cancel_confirmed=True,
                    ),
                ),
            )
        if not fills:
            return None
        complete = self._is_complete(venue_order_id, instrument_id, fills, quantity)
        return self._fill_result(fills, order, complete)

    def _flat_read_hides_residual(
        self, instrument_id: str, baseline: Decimal, expected: Decimal, current: Decimal
    ) -> bool:
        """Whether a flat position read is only the venue's size filter hiding the
        residual the fills leave behind (a prediction venue's ``sizeThreshold``).

        The residual must be strictly under the read's threshold and on the
        baseline's own side: a fill that would carry the position across zero
        (long NO -100, 100.5 bought of 101) is a real contradiction, not dust.
        """
        if current != 0 or expected == 0:
            return False
        if abs(expected) >= self._execution_engine.position_visibility_threshold(instrument_id):
            return False
        return baseline == 0 or (expected > 0) == (baseline > 0)

    def _resolve_fill_timeout(
        self,
        order: VenueOrderRef,
        *,
        reduce_only: bool,
        engine_order_id: Optional[str],
    ) -> FillResult:
        """
        Reconcile a venue order that hit the fill-timeout after a successful
        submit without filling completely — the market path, a triggered stop
        (also submitted as a market order), and a partially filled limit. The
        order may still be live/working at the exchange, so this never returns
        filled=False without confirming cancellation, and never silently drops
        an order whose venue state is unknown.
        """
        fill = self._cancel_and_reconcile(
            order,
            context="fill-timeout",
            reduce_only=reduce_only,
            engine_order_id=engine_order_id,
        )
        if fill is not None:
            return fill
        return FillResult(filled=False)

    def try_fill_limit_order(
        self,
        request: LimitFillRequest,
        bar: Bar,
        timestamp: datetime,
        wire_client_order_id: Optional[str] = None,
    ) -> FillResult:
        """Submit or re-use a resting limit order at the exchange, poll for fill.

        ``reduce_only`` as in :meth:`try_fill_market_order`; it is part of the
        request, so a resting order whose flag no longer matches is replaced.
        ``wire_client_order_id`` fixes the client order id the venue is told the
        order carries (confirm mode: the proposal id); this adapter's own
        bookkeeping id is unchanged. ``None`` leaves the choice to the venue.

        A limit order is GTC at the venue and the engine retries an unfilled
        pending order on every bar, so this method holds at most ONE venue order
        per ``order_id`` (the engine-assigned ``PendingOrder.order_id``, distinct
        from the venue ``Order.order_id`` minted below):

        * nothing resting        -> submit, then poll
        * resting, same request  -> do NOT re-place; poll the existing order
        * resting, request moved -> cancel-confirm the old order, then submit

        An unfilled order keeps its registry entry so the next bar reaches this
        same order rather than stacking another one behind it.

        Nothing is sent in a step whose exit on the instrument is unfinished.
        """
        if (
            request.order_id in self._cleared
            or self._exit_unfinished_at.get(request.instrument_id) == timestamp
        ):
            return FillResult(filled=False)
        # An approved order (it has a wire id) is sent as approved or not at all.
        if (
            self._exits_only is not None
            and not request.reduce_only
            and wire_client_order_id is None
        ):
            request = self._only_closing(request)
        return self._fill_limit(request, bar, wire_client_order_id, exiting=False)

    def _fill_limit(
        self,
        request: LimitFillRequest,
        bar: Bar,
        wire_client_order_id: Optional[str],
        *,
        exiting: bool,
    ) -> FillResult:
        """``exiting``: a triggered stop-limit, which goes before every other limit."""
        self._start_exit_clock(exiting=exiting)
        instrument_id = request.instrument_id
        order_id = request.order_id
        if request.post_only:
            logger.error(
                "live_post_only_limit_unsupported",
                extra={"instrument_id": instrument_id, "order_id": order_id},
            )
            return FillResult(
                filled=False,
                fill_proportion=Decimal("0"),
                declined=OrderDeclineReason.ORDER_KIND_UNSUPPORTED,
            )
        quantity = request.quantity
        limit_price = request.limit_price
        reduce_only = request.reduce_only
        side = "buy" if quantity > 0 else "sell"
        held = self._hold_if_unacknowledged(order_id)
        if held is not None:
            return held
        if self._filled_before_restart(order_id):
            return FillResult(filled=False, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)
        requested = abs(quantity)
        keep_stop_price = limit_price if exiting else None
        signed_quantity = (
            self._sendable(
                request,
                exiting=exiting,
                keep_stop_price=keep_stop_price,
            )
            if reduce_only
            else requested
        )
        # An approved (confirm mode) order is sent as approved or not at all.
        if not signed_quantity or (
            wire_client_order_id is not None and signed_quantity != requested
        ):
            return FillResult(filled=False, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED)
        resting = self._known_resting_order(order_id)

        if resting is not None:
            if resting.matches_limit_request(
                LimitRequest(
                    instrument_id=instrument_id,
                    side=side,
                    quantity=signed_quantity,
                    limit_price=limit_price,
                    reduce_only=reduce_only,
                )
            ):
                return self._short_of(
                    self._poll_resting_order(
                        order_id, resting, signed_quantity, exiting=exiting, once=True
                    ),
                    requested,
                    signed_quantity,
                )
            superseded = self._cancel_resting_before_replace(order_id, resting, instrument_id)
            if superseded is not None:
                return superseded
        if exiting:
            room, proven = self._clear_waiting_limits(
                order_id,
                instrument_id,
                side,
                requested,
                keep_stop_price=keep_stop_price,
            )
            signed_quantity = min(signed_quantity, room)
            if not signed_quantity:
                return FillResult(
                    filled=False,
                    declined=None if proven else OrderDeclineReason.ORDER_STATE_UNRESOLVED,
                )

        try:
            time_in_force = self.limit_time_in_force(instrument_id)
        except ValueError as exc:
            # The venue cannot classify the instrument, so it has no time-in-force to send.
            logger.exception(
                "live_limit_time_in_force_unclassifiable",
                extra={"instrument_id": instrument_id, "reason": str(exc)},
            )
            return FillResult(filled=False, declined=OrderDeclineReason.ORDER_KIND_UNSUPPORTED)

        order = Order(
            order_id=self._client_order_id(order_id),
            instrument_id=instrument_id,
            order_type=SignalOrderType.LIMIT,
            side=side,
            quantity=signed_quantity,
            limit_price=limit_price,
            time_in_force=time_in_force.value,
            reduce_only=reduce_only,
            client_order_id=wire_client_order_id,
        )
        placed = _RestingVenueOrder(
            venue_order_id=order.order_id,
            instrument_id=instrument_id,
            side=side,
            quantity=signed_quantity,
            limit_price=limit_price,
            reduce_only=reduce_only,
            state=OrderState.RESTING,
            is_stop_exit=exiting,
        )
        if not self._placeable(order, mark_price=self._mark_price(bar)):
            return FillResult(filled=False, declined=OrderDeclineReason.BELOW_VENUE_MINIMUM)
        submit = self._submit_exit if exiting else self._submit_as_asked
        refused, placed = submit(order_id, order, placed, self._mark_price(bar))
        if refused is not None:
            return refused
        return self._short_of(
            self._poll_resting_order(order_id, placed, placed.quantity, exiting=exiting),
            requested,
            placed.quantity,
        )

    def _poll_resting_order(
        self,
        engine_order_id: str,
        resting: _RestingVenueOrder,
        quantity: Decimal,
        *,
        exiting: bool,
        once: bool = False,
    ) -> FillResult:
        """Poll a resting limit order; drop its mapping only once it has filled
        or the remainder of a partial fill is cancel-confirmed. ``once``: it has rested since an
        earlier bar, so one answered read is enough. ``exiting``: a triggered stop-limit."""
        instrument_id = resting.instrument_id
        polled = self._poll_fills_or_halt(
            resting.venue_order_id, instrument_id, quantity, once=once
        )
        if polled is None:
            # Fill state unknown: keep the mapping so the next bar reaches this
            # same order rather than stacking another one behind it.
            return FillResult(filled=False, remaining_quantity=quantity)
        fills, complete = polled
        if not fills:
            if not self._policy.cancel_unfilled_limit_at_timeout:
                if exiting:
                    rejected = self._ended_unfilled(engine_order_id, resting, exiting=exiting)
                    if rejected is not None:
                        self._resolved(resting.venue_order_id)
                        self._forget_venue_order(engine_order_id)
                        return rejected
                else:
                    terminal = self._unfilled_terminal_result(
                        venue_order_id=resting.venue_order_id,
                        engine_order_id=engine_order_id,
                        instrument_id=instrument_id,
                        quantity=quantity,
                        reduce_only=resting.reduce_only,
                    )
                    if terminal is not None:
                        return terminal
                # GTC: an unfilled request keeps its registry entry so the next
                # bar re-uses (or cancel-replaces) this same venue order.
                return FillResult(filled=False, remaining_quantity=quantity)
            rejected = self._ended_unfilled(engine_order_id, resting, exiting=exiting)
            if rejected is not None:
                # Terminal and provably unfilled: nothing is resting, so the
                # mapping goes now and the typed decline reaches the engine.
                self._resolved(resting.venue_order_id)
                self._forget_venue_order(engine_order_id)
                return rejected
            # Venue parity: a limit still unfilled when its fill
            # timeout elapses is cancelled and reconciled, never left resting
            # across bars — the pre-migration semantics. Cancellation is
            # confirmed (or the adapter HALTs) exactly as on every other
            # timeout path; an unconfirmed cancel raises out of
            # ``_resolve_fill_timeout``'s reconcile and latches the HALT, it
            # never returns "nothing filled" for an order that may be live.
            resolved = self._resolve_fill_timeout(
                VenueOrderRef(resting.venue_order_id, instrument_id, resting.side, quantity),
                reduce_only=resting.reduce_only,
                engine_order_id=engine_order_id,
            )
            self._forget_venue_order(engine_order_id)
            if resolved.filled or resolved.declined is not None:
                return resolved
            return FillResult(
                filled=False,
                remaining_quantity=quantity,
                fill_proportion=Decimal("0"),
            )

        if not complete:
            # Retire a partially filled limit rather than leave the remainder
            # resting: its fills are booked now, and the next bar's poll of the
            # same order would book them again. The engine re-derives the shortfall.
            resolved = self._resolve_fill_timeout(
                VenueOrderRef(resting.venue_order_id, instrument_id, resting.side, quantity),
                reduce_only=resting.reduce_only,
                engine_order_id=engine_order_id,
            )
        else:
            # A clean poll reconciles this order's own fills; lift a HALT it
            # latched (guarded by _resolved's membership check, so it cannot
            # touch a different order's latch) before dropping the mapping.
            self._resolved(resting.venue_order_id)
            resolved = self._fill_result(
                fills,
                VenueOrderRef(resting.venue_order_id, instrument_id, resting.side, quantity),
                complete=True,
            )
        self._forget_venue_order(engine_order_id)
        return resolved

    def _ended_unfilled(
        self, engine_order_id: str, resting: _RestingVenueOrder, *, exiting: bool
    ) -> Optional[FillResult]:
        """The decline when the venue rejected this resting order, or when somebody else cancelled a
        waiting stop-limit or it expired: that exit is tried again."""
        status = self._answered(
            "live_adapter.rejection_status_read",
            partial(self._execution_engine.get_order_status, resting.venue_order_id),
        )
        if status is None:
            return None
        if (
            exiting
            and status.status in (OrderStatus.CANCELLED, OrderStatus.EXPIRED)
            and status.filled_quantity == 0
        ):
            logger.warning(
                "live_waiting_stop_limit_ended_outside",
                extra={
                    "engine_order_id": engine_order_id,
                    "instrument_id": resting.instrument_id,
                    "status": status.status.value,
                },
            )
            return FillResult(filled=False, declined=OrderDeclineReason.STOP_NOT_FILLED)
        return self._rejection_decline(
            venue_order_id=resting.venue_order_id,
            engine_order_id=engine_order_id,
            instrument_id=resting.instrument_id,
            reduce_only=resting.reduce_only,
            status=status,
        )

    def try_fill_stop_order(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Submit a stop the caller found triggered, poll for fill, reconcile on timeout.

        ``order_id`` is the engine-assigned id, distinct from the venue
        ``Order.order_id`` minted on submission.

        A stop-limit is sent as a reduce-only LIMIT at its cap and waits like any other
        limit (``FillResult.stop_triggered``), so the position stays open until the
        market is back at the cap or the order ends.

        A plain stop is submitted as a MARKET order, so it does not rest
        passively the way a GTC limit does — but it is still a live venue order
        on timeout, so the same reconciliation the market path uses applies and no
        unreferenceable venue order is left behind here either.

        For a strategy's plain stop the venue is told an id derived from the stop, so one
        that refuses a repeated id cannot book it twice after a crash. A protective exit
        reuses its engine id for every exit, so each of its orders gets a new id. So does the
        next try of a refused stop (``triggered_at``).
        """
        if request.order_id in self._cleared:
            return FillResult(filled=False, stop_triggered=True)
        over = self._continue_ended_exit(request)
        if over is not None:
            return over
        if request.limit_price is not None:
            result = self._fill_limit(
                LimitFillRequest(
                    instrument_id=request.instrument_id,
                    order_id=request.order_id,
                    quantity=request.quantity,
                    limit_price=request.limit_price,
                    reduce_only=True,
                ),
                bar,
                None,
                exiting=True,
            )
            result = self._exit_result(request, timestamp, result)
            if result.filled or result.declined is not None:
                return result
            return replace(result, stop_triggered=True)
        is_protective_exit = request.order_id.startswith(self._PROTECTIVE_EXIT_ID_PREFIX)
        if request.triggered_at is not None and request.order_id not in self._accepted_submissions:
            self._skip_used_ids(request.order_id)
        result = self._submit_market_and_resolve(
            MarketFillRequest(
                request.instrument_id, request.order_id, request.quantity, reduce_only=True
            ),
            mark_price=self._mark_price(bar),
            client_order_id=(
                None
                if is_protective_exit or request.triggered_at is not None
                else self._client_order_id(request.order_id)
            ),
        )
        return self._exit_result(request, timestamp, result)
