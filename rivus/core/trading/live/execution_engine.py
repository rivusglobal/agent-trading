"""One-shot order execution over an exchange adapter for live trading.

An adapter submit has exactly three outcomes: accepted, a typed decline (the order was
provably not placed), or ``OrderStateUnknownError`` (it may be live). The engine sends each
order once: an unknown outcome is never re-sent, and an adapter failure it cannot classify
is an unknown outcome.
"""

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Protocol, cast, runtime_checkable

from rivus.core.contracts.types import (
    ENGINE_LAYER_ONLY,
    VENUE_REFUSAL_REASONS,
    OrderDeclineReason,
    ProposalTimeInForce,
)
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.infra.failures.closed import attempt as attempt_call
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.market_data.exception_label import exception_label
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.constant import (
    CLOSE_DECLINE_LOG_MAX_INSTRUMENTS,
    DECLINE_LOG_MAX_INSTRUMENTS,
)
from rivus.core.trading.live.decline_log_throttle import DeclineLogThrottle
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog
from rivus.core.trading.live.state_records import InFlightOrder

logger = logging.getLogger(__name__)

# Fixed, deterministic message (no URLs, secrets, or misleading keywords) so
# OrderRejectionLog deduplicates repeated alerts per instrument.
ACCOUNT_EQUITY_UNAVAILABLE_REFUSAL_MESSAGE = (
    "account_equity_unavailable: account equity could not be read before submit"
)


@runtime_checkable
class _FeeScheduleSourceAdapter(Protocol):
    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]: ...


class ExecutionError(Exception):
    """Base exception for execution errors"""

    pass


class OrderStateUnknownError(ExecutionError):
    """A submission's venue outcome could not be determined — the order may be
    live at the exchange. Never retried: re-submitting could place a second
    live order. Raised by an adapter, or by ``ExecutionEngine.submit_order`` for any
    adapter failure it cannot classify: only a failure provably before the venue could
    have received the order is a typed decline."""


@dataclass(frozen=True)
class OrderSubmission:
    """Result of an order submission attempt"""

    order_id: str
    success: bool
    exchange_order_id: Optional[str] = None
    error_message: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # Typed cause of a definitive pre-book decline; None for any other failure.
    decline_reason: Optional[OrderDeclineReason] = None
    # The customer's own open order that keeps this exit from going out as it was asked for.
    blocked_by: Optional[Order] = None
    # The number was read from a list, where a customer's order can look the same.
    number_from_listing: bool = False
    # UTC instant immediately before the venue request was dispatched.
    sent_at: Optional[datetime] = None
    # UTC instant the venue response confirmed or declined the submission.
    confirmed_at: Optional[datetime] = None
    # Best bid/ask and quote timestamp observed at send time when available.
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    quote_as_of: Optional[datetime] = None

    def __post_init__(self) -> None:
        for ts_name in ("sent_at", "confirmed_at", "quote_as_of"):
            ts_value = getattr(self, ts_name)
            if ts_value is not None and (ts_value.tzinfo is None or ts_value.utcoffset() is None):
                raise ValueError(f"OrderSubmission.{ts_name} must be timezone-aware")
        for price_name in ("best_bid", "best_ask"):
            price_value = getattr(self, price_name)
            if price_value is not None and (price_value.is_nan() or not price_value.is_finite()):
                raise ValueError(f"OrderSubmission.{price_name} must be finite")


@dataclass(frozen=True)
class OrderStatusUpdate:
    """Order status from exchange"""

    order_id: str
    exchange_order_id: Optional[str]
    status: OrderStatus
    filled_quantity: Decimal
    average_fill_price: Optional[Decimal]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # The venue says that nothing of the order works any more, also when its fills are short of it.
    rest_gone: bool = False


@dataclass(frozen=True)
class RecoveredVenueOrder:
    """A venue order found by a COLD client-id lookup at startup.

    Deliberately distinct from ``OrderStatusUpdate``: that one needs a
    submission THIS process already tracked (a venue's ``get_order_status`` may read
    its own order-id map, empty on a fresh process after a restart).
    ``get_order_by_client_id`` instead asks the venue directly, so a client
    order id minted by a PREVIOUS process can be resolved with nothing
    tracked locally — the only way a restarted process can recover an
    in-flight order whose place-order response it never saw.
    """

    exchange_order_id: str
    instrument_id: str
    side: str
    quantity: Decimal
    limit_price: Optional[Decimal]
    status: OrderStatus
    filled_quantity: Decimal
    """What the venue's own order record says the order has filled, in the units of ``quantity``."""


@runtime_checkable
class ClientOrderIdLookup(Protocol):
    """OPTIONAL venue capability: cold lookup of an order by OUR client id, used by
    ``recover_inflight_orders`` across restarts.

    Only a venue that SENT that id implements it. Others must OMIT it, never ``return None``:
    ``None`` means "confirmed absent" and clears the record of a possibly live order, while a
    missing method makes ``ExecutionEngine.get_order_by_client_id`` raise
    ``NotImplementedError``, which recovery treats as hold. Separate from ``ExchangeAdapter`` so
    nobody calls it outside the engine; ``runtime_checkable`` instead of a ``getattr`` probe.
    """

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]: ...


@runtime_checkable
class SentOrderRecovery(Protocol):
    """OPTIONAL venue capability: find an order of a previous process from its saved record, for a
    venue where our client id alone does not find every order."""

    def recover_sent_order(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        """The order at the venue. ``None`` when the record needs no more attention. Raises while
        its fate is unknown: the order is then held."""
        ...


@runtime_checkable
class OrderNumberBeforeSend(Protocol):
    """OPTIONAL venue capability: the adapter knows the venue's order number before the send."""

    def report_order_numbers(self, report: Callable[[str, str], None]) -> None:
        """Call ``report(client_order_id, exchange_order_id)`` before each send."""
        ...


@runtime_checkable
class TotalPositionReader(Protocol):
    """OPTIONAL venue capability: for a venue whose ``get_positions`` leaves out units that open
    orders hold. ``None`` for an instrument whose ``get_positions`` quantity is already the total.
    """

    def total_position(self, instrument_id: str) -> Optional[Decimal]: ...


@dataclass(frozen=True)
class VenuePosition:
    """One venue-reported position, already in base units.

    This is the single place the None-pairing and positivity invariant is
    enforced — every adapter constructing a cost-basis position must have
    already validated its raw price strings before reaching here; this
    constructor is the backstop that makes a malformed VenuePosition
    unrepresentable rather than a bug each consumer has to re-check for.
    Spot balances carry ``entry_price`` / ``mark_price`` None (the venue reports no cost basis for a
    raw balance); derivative positions populate both from the venue.
    """

    instrument_id: str
    quantity: Decimal
    entry_price: Optional[Decimal]
    mark_price: Optional[Decimal]

    def __post_init__(self) -> None:
        if (self.entry_price is None) != (self.mark_price is None):
            raise ValueError(
                f"VenuePosition {self.instrument_id!r} has entry_price="
                f"{self.entry_price!r} and mark_price={self.mark_price!r} — "
                "a position either has both prices (cost basis known) or "
                "neither (a spot/cash balance), never one without the other"
            )
        if self.entry_price is not None and self.entry_price <= 0:
            raise ValueError(
                f"VenuePosition {self.instrument_id!r} has a non-positive "
                f"entry_price={self.entry_price!r} — no usable cost basis"
            )
        if self.mark_price is not None and self.mark_price <= 0:
            raise ValueError(
                f"VenuePosition {self.instrument_id!r} has a non-positive "
                f"mark_price={self.mark_price!r} — no usable mark price"
            )


class ExchangeAdapter(Protocol):
    """Protocol for exchange adapters.

    Optional capability — ``ClientOrderIdLookup``. Venues with a server-side
    client order id implement it; venues without one must **omit** it, never return ``None`` (see
    ``ClientOrderIdLookup`` for why "not found" may not be synthesized).
    """

    # The execution path this adapter implements; confirm mode reads it from here, so a gate
    # cannot be labelled with a venue the adapter it wraps is not.
    execution_venue: LiveExecutionVenue

    def submit_order(self, order: Order) -> OrderSubmission:
        """Submit an order to the exchange, once.

        Classifies every outcome: ``success=True`` (accepted, naming its ``exchange_order_id``);
        ``success=False`` with a
        typed ``decline_reason`` (a definitive refusal, nothing placed); or an
        ``OrderStateUnknownError`` raise (a timeout, a dropped connection, a 5xx or an
        unreadable response: the order may be live). The adapter never retries a place
        POST. A failure returned with no ``decline_reason``, or any other raise, is
        treated by ``ExecutionEngine`` as unknown.
        """
        ...

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order on the exchange.

        Args:
            order_id: ID of order to cancel
        Returns ``True`` only when the order was cancelled.
        """
        ...

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        """Current status of an order, or None if not found."""
        ...

    def get_positions(self) -> Dict[str, VenuePosition]:
        """Get current positions from exchange.

        Keyed by ``instrument_id``.
        """
        ...

    def get_fills(self, order_id: str) -> List[Fill]:
        """Get fills for a specific order.

        Args:
            order_id: ID of order to get fills for
        """
        ...

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """Smallest holding ``get_positions`` can report for the instrument.

        A residual below it reads as flat, so a flat read cannot refute it.
        A venue whose positions read filters by size returns that size; one that reports every
        holding returns zero.
        """
        ...

    def position_quantum(self, instrument_id: str) -> Decimal:
        """
        Precision gap between ``get_positions`` and the fills-derived position.

        A venue whose positions read is coarser than its fills (e.g. reads
        4 dp, fills carry 6) returns that gap: a venue/fills difference strictly
        below it is read precision, not a position move. A venue with no
        evidenced gap returns zero (strict comparison).
        """
        ...

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """
        Base-unit size below which no order for the instrument can be placed.

        A venue adapter that floors order sizes to whole lots returns the lot
        (or minimum) size, so a fully filled order that is short of the
        requested quantity by less than this was complete as submitted.
        """
        ...

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """
        Time-in-force this venue puts on the wire for a limit order on the instrument.

        The single source of truth: the order builder, ``LiveAdapter`` (which stamps it on
        the order it submits) and the confirm gate's proposal (hashed and approved) all read
        this, so what the owner approves is what the venue receives.
        """
        ...


@runtime_checkable
class OrderStepReader(Protocol):
    """Optional capability returning one order step of an instrument for quantity comparison."""

    def order_step(self, instrument_id: str) -> Decimal: ...


class ExecutionEngine:
    """Sends each order to the exchange adapter once and tracks its fills."""

    def __init__(
        self,
        exchange_adapter: ExchangeAdapter,
        order_rejections: Optional[OrderRejectionLog] = None,
    ):
        """
        Args:
            exchange_adapter: Exchange adapter implementing ExchangeAdapter protocol
            order_rejections: Shared sink the realtime engine publishes into its
                run-record so the owner can be emailed about a refused order.
                Absent for a standalone engine with no realtime runtime around
                it (unit tests, the execution-only entry points); it then owns a
                private sink so ``submit_order`` has one unconditional code path.
        """
        self._adapter = exchange_adapter
        self._order_rejections = order_rejections or OrderRejectionLog()
        self._decline_log = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        # Declined reduce-only (closing / protective) orders, throttled on their own
        # so a declined entry cannot use up the close's ERROR; a close's first
        # decline always logs, even past the instrument cap.
        self._close_decline_log = DeclineLogThrottle(
            first_decline_always_logs=True, max_instruments=CLOSE_DECLINE_LOG_MAX_INSTRUMENTS
        )
        self._order_fills: Dict[str, List[Fill]] = {}  # order_id -> fills
        self._fills_lock = threading.Lock()

    def submit_order(self, order: Order) -> OrderSubmission:
        """
        Send ``order`` to the exchange adapter exactly once.

        Returns:
            The accepted ``OrderSubmission``, or a typed decline (``decline_reason`` set:
            nothing was sent). A decline is RETURNED, never raised; its classification
            lives in ``contracts/order_decline.py`` alone.

        Raises:
            OrderStateUnknownError: The order may be live at the venue: the adapter raised
                it, raised anything else, returned a failure with no typed decline
                reason, or returned a success naming no venue order id. Never retried: a
                second send could place a second live order.
            ExecutionError: The adapter raised it to end the run, having sent nothing (a
                refused credential); recorded for the owner under the error it was raised
                from. Also: an adapter returned an ``ENGINE_LAYER_ONLY`` reason or a
                ``decline_reason`` that is not an ``OrderDeclineReason``
        """
        require_deployed_env_for("ExecutionEngine.submit_order")
        try:
            submitted = attempt_call(
                "execution_engine.submit_order",
                lambda: self._adapter.submit_order(order),
                propagate=(ExecutionError,),
            )
        except OrderStateUnknownError as exc:
            self._record_submission_failure(order, exception_label(exc))
            raise
        except ExecutionError as exc:
            # The owner's record names what ended the run, not the wrapper around it.
            self._record_submission_failure(order, exception_label(exc.__cause__ or exc))
            raise
        if submitted.failure is not None:
            raise self._unknown_outcome(
                order, f"{submitted.failure.error_type} at {submitted.failure.frame}"
            )
        result = submitted.unwrap()
        reason = result.decline_reason
        if result.success:
            if not result.exchange_order_id:
                raise self._unknown_outcome(order, "accepted without a venue order id")
            self._order_fills[order.order_id] = []
            self._decline_log.clear(order.instrument_id)
            self._close_decline_log.clear(order.instrument_id)
            logger.info(
                f"Order {order.order_id} submitted successfully "
                f"(exchange_id: {result.exchange_order_id})"
            )
            return result
        # exchange adapter boundary; a decline_reason outside the enum is an adapter
        # bug, never classified as a decline.
        if reason is not None and not isinstance(reason, OrderDeclineReason):
            raise ExecutionError(
                f"exchange adapter returned decline_reason {reason!r} for order "
                f"{order.order_id}, not an OrderDeclineReason: a programming error"
            )
        if reason is None:
            raise self._unknown_outcome(order, str(result.error_message))
        if reason in ENGINE_LAYER_ONLY:
            raise ExecutionError(
                f"exchange adapter returned engine-layer decline {reason.value} "
                f"for order {order.order_id}: a programming error"
            )
        return self._declined(order, result, reason)

    def _unknown_outcome(self, order: Order, reason: str) -> OrderStateUnknownError:
        """Record the failure for the owner's page and build the unknown-outcome error to raise."""
        self._record_submission_failure(order, reason)
        return OrderStateUnknownError(
            f"order {order.order_id} on {order.instrument_id}: submit outcome unknown ({reason}); "
            "the order may be live at the venue"
        )

    def _declined(
        self, order: Order, result: OrderSubmission, reason: OrderDeclineReason
    ) -> OrderSubmission:
        """Return a typed decline to the caller (``LiveAdapter`` makes it a no-fill).

        Only a ``VENUE_REFUSAL_REASONS`` reason (the venue itself refused the post) is
        recorded in ``_order_rejections`` for the owner's ORDER_REJECTED page; a
        pre-send decline reached no venue. At most ONE ERROR per call, throttled by
        ``DeclineLogThrottle``: ``position_close_declined_persistent`` for a
        reduce-only order (a close, protective exits included: the position is
        unmanaged while it is declined), counted apart from other orders so a
        declined entry cannot use up the close's line; otherwise
        ``order_declined_no_retry``. Both names are kept for log searches.
        ``protective_exit_not_submitted`` keeps its own cadence.
        """
        decline_message = result.error_message
        if reason in VENUE_REFUSAL_REASONS:
            self._order_rejections.record(
                instrument_id=order.instrument_id,
                reason=str(result.error_message),
            )
        elif reason is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE:
            decline_message = ACCOUNT_EQUITY_UNAVAILABLE_REFUSAL_MESSAGE
            self._order_rejections.record(
                instrument_id=order.instrument_id,
                reason=decline_message,
            )
        self._log_decline(
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            reason=reason,
            decline_message=decline_message,
            reduce_only=order.reduce_only,
        )
        return result

    def _log_decline(
        self,
        *,
        order_id: Optional[str],
        instrument_id: str,
        reason: OrderDeclineReason,
        decline_message: Optional[str],
        reduce_only: bool,
    ) -> None:
        """At most ONE ERROR per call, throttled by ``DeclineLogThrottle``.

        ``position_close_declined_persistent`` for a reduce-only order (a close,
        protective exits included: the position is unmanaged while it is
        declined), counted apart from other orders so a declined entry cannot
        use up the close's line; otherwise ``order_declined_no_retry``. Both
        names are historical and kept for log searches.
        """
        declined = self._decline_log.record(instrument_id, reason)
        close = self._close_decline_log.record(instrument_id, reason) if reduce_only else None
        if close is not None and close.due:
            logger.error(
                "position_close_declined_persistent",
                extra={
                    "order_id": order_id,
                    "instrument_id": instrument_id,
                    "decline_reason": reason.value,
                    "decline_message": decline_message,
                    "consecutive_declines": close.count,
                    "detail": "position unmanaged while its close is declined",
                },
            )
        elif declined.due:
            logger.error(
                "order_declined_no_retry",
                extra={
                    "order_id": order_id,
                    "instrument_id": instrument_id,
                    "decline_reason": reason.value,
                    "decline_message": decline_message,
                    "consecutive_declines": declined.count,
                },
            )

    def record_venue_rejection(
        self,
        *,
        order_id: Optional[str],
        instrument_id: str,
        reason: str,
        reduce_only: bool,
    ) -> None:
        """Record a venue rejection observed AFTER the submission was accepted.

        ``_declined`` covers a rejection the adapter returns from the submit
        CALL. A venue can also reject an order it already acknowledged
        (a later venue refusal); only
        ``LiveAdapter``'s poll/reconcile reads can observe that. This writes the
        same ``_order_rejections`` sink ``RealtimeRuntimeComponents.live()``
        publishes as ``components.order_rejections`` (the owner's rejection
        page) and uses the same throttled decline logs, so a rejected
        protective exit still emits ``position_close_declined_persistent``.
        """
        self._order_rejections.record(instrument_id=instrument_id, reason=reason)
        self._log_decline(
            order_id=order_id,
            instrument_id=instrument_id,
            reason=OrderDeclineReason.VENUE_REJECTED,
            decline_message=reason,
            reduce_only=reduce_only,
        )

    def record_admission_refusal(
        self,
        *,
        order_id: Optional[str],
        instrument_id: str,
        reason: OrderDeclineReason,
        reduce_only: bool,
        message: Optional[str] = None,
    ) -> None:
        """Record a pre-send admission refusal through the same sink and decline log as exits."""
        resolved_message = (
            message
            if message is not None
            else (
                ACCOUNT_EQUITY_UNAVAILABLE_REFUSAL_MESSAGE
                if reason is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
                else reason.value
            )
        )
        self._order_rejections.record(instrument_id=instrument_id, reason=resolved_message)
        self._log_decline(
            order_id=order_id,
            instrument_id=instrument_id,
            reason=reason,
            decline_message=resolved_message,
            reduce_only=reduce_only,
        )

    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
        """Return the adapter's active ``VenueFeeSchedule`` for ``instrument_id``, if any."""
        if issubclass(type(self._adapter), _FeeScheduleSourceAdapter):
            return cast(_FeeScheduleSourceAdapter, self._adapter).fee_schedule_for(instrument_id)
        return None

    def _record_submission_failure(self, order: Order, reason: str) -> None:
        # Recorded once per failed submission (unknown outcome: the adapter halts; or the
        # run ends): this is the last point at which the reason is still in hand.
        self._order_rejections.record(
            instrument_id=order.instrument_id,
            reason=reason,
        )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order.

        Args:
            order_id: ID of order to cancel
        """
        return self._adapter.cancel_order(order_id)

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        """Current status of an order, or None if not found."""
        return self._adapter.get_order_status(order_id)

    def get_positions(self) -> Dict[str, VenuePosition]:
        """Current venue positions, read fresh from the adapter on every call."""
        return self._adapter.get_positions()

    def total_position(self, instrument_id: str) -> Optional[Decimal]:
        """Units held, those on hold for open orders included; ``None`` when ``get_positions``
        already reports that (see ``TotalPositionReader``)."""
        if not isinstance(self._adapter, TotalPositionReader):
            return None
        return self._adapter.total_position(instrument_id)

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """Smallest holding ``get_positions`` can report (see ExchangeAdapter)."""
        return self._adapter.position_visibility_threshold(instrument_id)

    def position_quantum(self, instrument_id: str) -> Decimal:
        """Precision gap between positions read and fills (see ExchangeAdapter)."""
        return self._adapter.position_quantum(instrument_id)

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """Base-unit size below which the venue accepts no order (see ExchangeAdapter)."""
        return self._adapter.unplaceable_below(instrument_id)

    def order_step(self, instrument_id: str) -> Decimal:
        """One order step of ``instrument_id`` used to ignore sub-step rounding differences."""
        if issubclass(type(self._adapter), OrderStepReader):
            return cast(OrderStepReader, self._adapter).order_step(instrument_id)
        return self._adapter.unplaceable_below(instrument_id)

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """Time-in-force the venue puts on a limit order (see ExchangeAdapter)."""
        return self._adapter.limit_time_in_force(instrument_id)

    @property
    def exchange_adapter(self) -> ExchangeAdapter:
        """The wrapped exchange adapter, for a capability to check what it is built over."""
        return self._adapter

    @property
    def execution_venue(self) -> LiveExecutionVenue:
        """The execution path of the wrapped exchange adapter."""
        return self._adapter.execution_venue

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]:
        """Look up an order by client id, cold — used only at startup recovery,
        before this process has submitted or tracked anything
        under that id. See ``RecoveredVenueOrder`` and ``ClientOrderIdLookup``.

        The capability is explicit: ``ClientOrderIdLookup`` membership, not a
        ``getattr`` probe. "Not found" (``None``) is only ever returned by an
        adapter that CAN answer it — the venue holds no order under this id.

        Raises:
            NotImplementedError: the underlying adapter has no such lookup
                (a venue with no server-side client order id). Never silently reads as
                "not found" — that would let recovery clear a persisted record
                for an order that may still be live.
        """
        if not isinstance(self._adapter, ClientOrderIdLookup):
            raise NotImplementedError(
                f"{type(self._adapter).__name__} does not support "
                "get_order_by_client_id (client-id order lookup)"
            )
        return self._adapter.get_order_by_client_id(instrument_id, client_order_id)

    def recover_sent_order(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        """The venue's order for a record of a previous process (see ``SentOrderRecovery``). A
        venue without that capability is asked by client id, where one "not found" is no proof."""
        if issubclass(type(self._adapter), SentOrderRecovery):
            return cast(SentOrderRecovery, self._adapter).recover_sent_order(order)
        found = self.get_order_by_client_id(order.instrument_id, order.client_order_id)
        if found is None:
            raise OrderStateUnknownError(f"order {order.client_order_id} is not listed")
        return found

    def report_order_numbers(self, report: Callable[[str, str], None]) -> None:
        if issubclass(type(self._adapter), OrderNumberBeforeSend):
            cast(OrderNumberBeforeSend, self._adapter).report_order_numbers(report)

    def _merge_venue_fills(self, order_id: str) -> List[Fill]:
        """Pull the venue's fills for one order into the cache; return the new ones.

        Venues report an order's fills cumulatively, so every poll re-returns
        fills already seen. Deduping by ``fill_id`` keeps each one booked
        exactly once. Venue errors propagate: they are not "no fills". Two threads may ask for
        one order at once, so what is known is read only after the venue answered.
        """
        reported = self._adapter.get_fills(order_id)
        new_fills = []
        with self._fills_lock:
            known = self._order_fills.setdefault(order_id, [])
            seen_fill_ids = {f.fill_id for f in known}
            for fill in reported:
                if fill.fill_id in seen_fill_ids:
                    continue
                seen_fill_ids.add(fill.fill_id)
                known.append(fill)
                new_fills.append(fill)

        for fill in new_fills:
            logger.info(f"Fill processed: {fill.quantity} @ {fill.price} for order {order_id}")

        return new_fills

    def get_fills(self, order_id: str) -> List[Fill]:
        """Get every fill for a specific order, polling the venue for new ones.

        Reading only the local cache would never observe a live order's fills.

        Each fill is returned exactly once.
        """
        self._merge_venue_fills(order_id)
        return self._order_fills[order_id].copy()
