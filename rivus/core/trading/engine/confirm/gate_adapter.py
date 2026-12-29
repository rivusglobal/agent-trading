"""ConfirmGateAdapter: the engine proposes a limit order, the user approves it, only then it is
sent.

The confirm gate. Wraps a :class:`LiveAdapter` by explicit delegation (no subclass, no attribute
forwarding). A limit order becomes one PENDING proposal per engine order id and is re-read every
bar; only an APPROVED proposal reaches ``inner``, and the parent-side submitter (not this adapter,
not
the port) moves it APPROVED -> SUBMITTED, as the one compare-and-set on the hash of the order it is
about to send, before the one send. The order carries ``client_order_id`` = the proposal id and the
approved price. Equities only: MARKET, market-on-close,
STOP and crypto are declined (the launch validator refuses configurations that produce them), and
a whole-share venue declines a fractional quantity. The adapter never approves,
rejects or submits a proposal; the port it holds cannot.
"""

import logging
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_DOWN, Decimal, InvalidOperation
from typing import TYPE_CHECKING, Mapping, Optional, Protocol, runtime_checkable

from rivus.core.contracts.portfolio import Position
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.contracts.venue.types import VenueAssetClass
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.fields.book_quote import BookQuote
from rivus.core.trading.confirmations.constant import (
    MAX_DECIMAL_PLACES,
    MAX_LIMIT_PRICE,
    MAX_QUANTITY,
)
from rivus.core.trading.confirmations.errors import (
    OrderHashMismatchError,
    ProposalConflictError,
    ProposalNotFoundError,
    ProposalTransitionError,
)
from rivus.core.trading.confirmations.order_hash import OrderTerms
from rivus.core.trading.confirmations.trade_proposal import TradeProposal
from rivus.core.trading.confirmations.types import (
    ConfirmAccountState,
    ProposalSide,
    ProposalStatus,
)
from rivus.core.trading.confirmations.wire_exact import is_wire_exact
from rivus.core.trading.engine.account_comparison import (
    CONFIRM_GAP_SECONDS,
    PERIODIC_COMPARE_INTERVAL_SECONDS,
    InstrumentAccountState,
    InstrumentComparison,
)
from rivus.core.trading.engine.constant import (
    CONFIRM_PRICE_DRIFT_TOLERANCE,
    CONFIRM_REASON_NEW_ORDER,
    CONFIRM_REASON_ORDER_CANCELLED,
    CONFIRM_REASON_ORDER_KIND_UNSUPPORTED,
    CONFIRM_REASON_PRICE_DRIFT,
    CONFIRM_REASON_REPRICE_REFUSED,
    CONFIRM_REASON_REQUEST_CHANGED,
    CONFIRM_REASON_REQUEST_MOVED,
    CONFIRM_REASON_RESTART,
    CONFIRM_REASON_SEND_REFUSED,
    CONFIRM_REASON_TIME_IN_FORCE_CHANGED,
    CONFIRM_UNRESOLVED_HOLD_LOG_EVERY,
)
from rivus.core.trading.engine.error.errors import ProposalStoreUnavailableError
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    OrderTelemetryContext,
    apply_split_to_adapter,
    bind_price_scale_factor_resolver_for,
    confirm_fills_saved_for,
    execution_venue_for,
    max_participation_rate_for,
    read_broker_positions_for,
    resolve_split_ratio_for,
    supports_broker_position_reads_for,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter
from rivus.core.trading.engine.fee.rate_source import BoundedLogOnce
from rivus.core.trading.engine.fill.allowance import PriceScaleFactorResolver
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest, LimitRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest, SettledOrder
from rivus.core.trading.engine.proposal_port import EngineProposalPort
from rivus.core.trading.engine.venue.instrument import (
    classify_venue_instrument,
    is_equity_instrument,
)
from rivus.core.trading.engine.venue.reconciliation import (
    AccountCompareContext,
    AccountStartupSnapshot,
    CustomerOrderAtFirstStartError,
    is_first_start_bot,
    reconcile_instruments_against_account,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine
    from rivus.core.trading.live.execution_engine import VenuePosition


from rivus.core.trading.engine.confirm.errors import ConfirmLaunchRefusedError


class ConfirmVenueNotEligibleError(ConfirmLaunchRefusedError):
    """The execution venue cannot prove the time-in-force it sends, so the owner cannot approve
    it."""


logger = logging.getLogger(__name__)

_UNFILLED = FillResult(filled=False, fill_proportion=Decimal("0"), declined=None)
_CLOSED = FillResult(
    filled=False, fill_proportion=Decimal("0"), declined=OrderDeclineReason.CONFIRM_PROPOSAL_CLOSED
)
_STORE_DOWN = FillResult(
    filled=False,
    fill_proportion=Decimal("0"),
    declined=OrderDeclineReason.CONFIRM_STORE_UNAVAILABLE,
)
_KIND_UNSUPPORTED = FillResult(
    filled=False, fill_proportion=Decimal("0"), declined=OrderDeclineReason.ORDER_KIND_UNSUPPORTED
)
_LOCAL_INVALID = FillResult(
    filled=False,
    fill_proportion=Decimal("0"),
    declined=OrderDeclineReason.LOCAL_VALIDATION_FAILED,
)
_HELD = FillResult(
    filled=False, fill_proportion=Decimal("0"), declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED
)
_ROUNDS_TO_ZERO = FillResult(
    filled=False,
    fill_proportion=Decimal("0"),
    declined=OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO,
)
_GRID = Decimal(1).scaleb(-MAX_DECIMAL_PLACES)
_LOST_RACE = (ProposalConflictError, ProposalTransitionError, OrderHashMismatchError)
_SETTLE_REFUSED = (ProposalNotFoundError, *_LOST_RACE)
_OPEN = frozenset({ProposalStatus.PENDING, ProposalStatus.APPROVED})
_LIVE = _OPEN | {ProposalStatus.SUBMITTED}


@dataclass(frozen=True)
class _BarOrder:
    """One bar's ask for one engine limit order: everything but its side, size and price."""

    instrument_id: str
    order_id: str
    reduce_only: bool
    bar: Bar
    timestamp: datetime


@dataclass(frozen=True)
class _CustomerRestingOrder:
    instrument_id: str
    exchange_order_id: str
    client_order_id: str
    side: str
    size: str
    price: str


@runtime_checkable
class _LiveComparisonInner(Protocol):
    @property
    def compare_instruments(self) -> tuple[str, ...]: ...

    def comparison_blocks_opening(self, instrument_id: str, signed_quantity: Decimal) -> bool: ...


@runtime_checkable
class _AccountIdAdapter(Protocol):
    account_id: str


@runtime_checkable
class _AccountStateProposalPort(Protocol):
    def account_state(
        self,
        user_id: str,
        engine_id: str,
        account_id: str,
        instrument_ids: Sequence[str],
    ) -> Optional[ConfirmAccountState]: ...


def _canonical(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _wire_terms(quantity: Decimal, limit_price: Decimal) -> Optional[tuple[Decimal, Decimal]]:
    """The signed quantity and limit price as the proposal and the order body will carry them, or
    None when the engine's order cannot be proposed. The sizer's quotient has up to 28 digits
    (``SignalProcessor.target_quantity``) but a
    proposal holds ``MAX_DECIMAL_PLACES``: the quantity is cut down to that grid so the order
    never exceeds the sizer's intent, the price moves toward the engine's limit's safe side (a buy
    never pays more, a sell never receives less). The result must also survive the body's float
    round trip, or the gateway's recomputed hash could never match the approved one. A quantity
    needing more than ~17 significant digits after the cut (huge quantity at a tiny price) can
    never be float-exact and is always declined."""
    if not quantity.is_finite() or not limit_price.is_finite():
        return None
    if abs(quantity) >= MAX_QUANTITY or limit_price >= MAX_LIMIT_PRICE:
        return None
    buying = quantity > 0
    cut = abs(quantity).quantize(_GRID, rounding=ROUND_DOWN)
    price = limit_price.quantize(_GRID, rounding=ROUND_DOWN if buying else ROUND_CEILING)
    if (
        cut == 0
        or not (0 < price < MAX_LIMIT_PRICE)
        or not (is_wire_exact(cut) and is_wire_exact(price))
    ):
        return None
    return (cut if buying else -cut), price


class ConfirmGateAdapter:
    """``clock`` stamps proposal creation. A proposal's time-in-force is what ``inner`` reports the
    venue will send."""

    fills_after_bar = True

    def __init__(
        self,
        inner: LiveAdapter,
        port: EngineProposalPort,
        *,
        user_id: str,
        engine_id: str,
        clock: Callable[[], datetime],
    ) -> None:
        execution_venue = inner.execution_venue
        if execution_venue not in require_venue_descriptors().confirm_venues():
            raise ConfirmVenueNotEligibleError(
                f"confirm mode cannot run on {execution_venue}: only a venue whose "
                "parent-side submitter binds each order to its approved proposal can"
            )
        self.inner = inner
        self._port = port
        self._user_id = user_id
        self._engine_id = engine_id
        self._fractional_refusal_logged = BoundedLogOnce()
        self._clock = clock
        self._last_compare_at: Optional[datetime] = None
        self._compare_engine: Optional["TradingEngine"] = None
        # engine order id -> the store key of its current proposal; key -> last engine price.
        # In-process only: a restart supersedes every unsent proposal (reconcile_at_startup).
        self._keys: dict[str, str] = {}
        self._last_request_limit: dict[str, Decimal] = {}
        # key -> (proposal id, the engine's reduce_only when that proposal was created); the order
        # hash does not cover it, so a later bar asking otherwise is declined at the send. Bound
        # to the proposal id: another proposal for the same key never inherits the pin.
        self._reduce_only: dict[str, tuple[str, bool]] = {}
        self._holds: dict[str, int] = {}
        # order id -> consecutive bars its request named another ticker than its SUBMITTED proposal.
        self._swaps: dict[str, int] = {}
        # proposal id -> key: a venue result already reported to the engine whose proposal the
        # parent gateway has not yet ended. Waited for, never re-derived from ``inner``.
        self._settle_pending: dict[str, str] = {}
        # keys of cancelled orders whose store retire failed: never served again, retire retried.
        self._retired: set[str] = set()

    def _unsupported(self, kind: str, instrument_id: str, order_id: str) -> FillResult:
        logger.error(
            "confirm_mode_order_kind_unsupported",
            extra={"kind": kind, "instrument_id": instrument_id, "order_id": order_id},
        )
        return _KIND_UNSUPPORTED

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        return self._unsupported("market", request.instrument_id, request.order_id)

    def try_fill_market_order_on_close(
        self, instrument_id: str, order_id: str, quantity: Decimal, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._unsupported("market_on_close", instrument_id, order_id)

    def try_fill_stop_order(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        return self._unsupported("stop", request.instrument_id, request.order_id)

    def try_fill_limit_order(
        self,
        request: LimitFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        instrument_id = request.instrument_id
        order_id = request.order_id
        if request.post_only:
            return self._unsupported("post_only_limit", instrument_id, order_id)
        quantity = request.quantity
        limit_price = request.limit_price
        if (
            not quantity.is_finite()
            or not limit_price.is_finite()
            or quantity == 0
            or limit_price <= 0
        ):
            return _LOCAL_INVALID
        if self.inner.execution_venue in require_venue_descriptors().confirm_whole_share_venues():
            try:
                venue_instrument = classify_venue_instrument(instrument_id)
            except ValueError:
                return self._unsupported("unclassifiable_instrument", instrument_id, order_id)
            if venue_instrument.asset_class is not VenueAssetClass.EQUITY:
                return self._unsupported("non_equity_instrument", instrument_id, order_id)
            whole_quantity = quantity.to_integral_value(rounding=ROUND_DOWN)
            if whole_quantity == 0:
                if self._fractional_refusal_logged.first_time(instrument_id):
                    logger.warning(
                        "confirm_quantity_rounds_to_zero",
                        extra={
                            "engine_id": self._engine_id,
                            "instrument_id": instrument_id,
                            "order_id": order_id,
                            "quantity": str(quantity),
                        },
                    )
                return _ROUNDS_TO_ZERO
            quantity = whole_quantity
        terms = _wire_terms(quantity, limit_price)
        if terms is None and abs(quantity) < _GRID:
            logger.info(
                "confirm_order_below_proposal_grid",
                extra={"engine_id": self._engine_id, "order_id": order_id},
            )
            return _LOCAL_INVALID
        if terms is None:
            logger.error(
                "confirm_order_not_proposable",
                extra={"engine_id": self._engine_id, "order_id": order_id},
            )
            return _LOCAL_INVALID
        quantity, limit_price = terms
        side = ProposalSide.BUY if quantity > 0 else ProposalSide.SELL
        if not request.reduce_only and self._comparison_blocks_opening(instrument_id, quantity):
            return FillResult(filled=False, declined=OrderDeclineReason.HOLDINGS_UNRECONCILED)
        self._flush_pending()
        try:
            return self._advance(
                _BarOrder(instrument_id, order_id, request.reduce_only, bar, timestamp),
                side,
                abs(quantity),
                limit_price,
            )
        except ProposalStoreUnavailableError:
            logger.exception(
                "confirm_store_unavailable",
                extra={"engine_id": self._engine_id, "order_id": order_id},
            )
            return _STORE_DOWN
        except _LOST_RACE:
            logger.info(
                "confirm_proposal_changed_concurrently",
                extra={"engine_id": self._engine_id, "order_id": order_id},
            )
            return _UNFILLED

    def _advance(
        self, order: _BarOrder, side: ProposalSide, quantity: Decimal, limit_price: Decimal
    ) -> FillResult:
        order_id, bar = order.order_id, order.bar
        key = f"{order_id}:{side.value}:{_canonical(quantity)}"
        if key in self._retired:
            return _CLOSED
        held = self._supersede_replaced_request(order_id, key)
        if held is not None:
            return held
        proposal = self._port.get_by_engine_order(self._user_id, self._engine_id, key)
        if proposal is not None and self._needs_no_action(proposal, key):
            return _CLOSED
        if proposal is None:
            return self._propose(order, key, side, quantity, limit_price)
        moved = self._remember(order_id, key, limit_price)
        signed = quantity if side is ProposalSide.BUY else -quantity
        if proposal.status is ProposalStatus.SUBMITTED:
            return self._poll(proposal, order, signed)
        # Only an APPROVED proposal is ever delegated, by _send; the gateway moves it to SUBMITTED.
        if moved:
            return self._requote_moved_request(proposal, limit_price, order_id, bar)
        close = Decimal(str(bar.close))
        refreshed = self._quantized_close(close, proposal.limit_price)
        if refreshed is None:
            logger.error(
                "confirm_bar_close_unusable",
                extra={"engine_id": self._engine_id, "order_id": order_id, "close": str(close)},
            )
            return _LOCAL_INVALID
        # A waiting PENDING proposal is judged against the bot's own quote (a user edit is not
        # drift); an APPROVED one against the price the user approved, which is what would be sent.
        reference = (
            proposal.proposed_limit_price
            if proposal.status is ProposalStatus.PENDING
            else proposal.limit_price
        )
        if abs(reference - close) / close > CONFIRM_PRICE_DRIFT_TOLERANCE:
            return self._reprice(proposal, refreshed, CONFIRM_REASON_PRICE_DRIFT)
        if proposal.status is ProposalStatus.PENDING:
            return _UNFILLED
        return self._send(proposal, order, signed)

    def _propose(
        self,
        order: _BarOrder,
        key: str,
        side: ProposalSide,
        quantity: Decimal,
        limit_price: Decimal,
    ) -> FillResult:
        instrument_id, order_id = order.instrument_id, order.order_id
        try:
            time_in_force = self.inner.limit_time_in_force(instrument_id)
            venue_instrument = classify_venue_instrument(instrument_id)
        except ValueError:
            return self._unsupported("unclassifiable_instrument", instrument_id, order_id)
        if venue_instrument.asset_class is not VenueAssetClass.EQUITY:
            # The gateway serves only the equity limit route: a crypto order would be
            # refused after the owner approved it.
            return self._unsupported("non_equity_instrument", instrument_id, order_id)
        if self._sent_on_same_instrument(venue_instrument.symbol):
            return _UNFILLED
        created = TradeProposal.pending(
            OrderTerms(
                user_id=self._user_id,
                engine_id=self._engine_id,
                # The ticker the gateway hashes from the order body, so what the owner
                # approves is what the gateway recomputes (the engine id carries a
                # bar-source prefix).
                instrument=venue_instrument.symbol,
                side=side,
                quantity=quantity,
                limit_price=limit_price,
                time_in_force=time_in_force,
                proposal_id=uuid.uuid4().hex,
            ),
            engine_order_id=key,
            reason_code=CONFIRM_REASON_NEW_ORDER,
            created_at=self._clock(),
        )
        # Keyed and pinned before the create: a lost ack (store committed, call raised
        # unavailable) leaves a live proposal this adapter must still recognise, retire on
        # cancel and supersede on a re-issue. Only a refusal by the store, which proves
        # nothing was written, drops them.
        self._remember(order_id, key, limit_price)
        self._reduce_only[key] = (created.proposal_id, order.reduce_only)
        try:
            self._port.create(created)
        except _LOST_RACE:
            self._forget(key)
            raise
        return _UNFILLED

    def _sent_on_same_instrument(self, symbol: str) -> bool:
        """Whether another order for ``symbol`` is at the broker: the owner is asked about one at
        a time, or both could fill."""
        others = (
            self._port.get_by_engine_order(self._user_id, self._engine_id, key)
            for key in self._keys.values()
        )
        return any(
            other is not None
            and other.instrument == symbol
            and other.status is ProposalStatus.SUBMITTED
            for other in others
        )

    def _needs_no_action(self, proposal: TradeProposal, key: str) -> bool:
        """True when this bar has nothing to do for ``proposal``: its venue result only awaits its
        store record, or it already ended (its in-process bookkeeping is dropped)."""
        if proposal.proposal_id in self._settle_pending:
            return True
        if proposal.status not in _LIVE:
            self._forget(key)
            return True
        return False

    def _send(self, proposal: TradeProposal, order: _BarOrder, signed: Decimal) -> FillResult:
        instrument_id, order_id = order.instrument_id, order.order_id
        pin = self._reduce_only.get(proposal.engine_order_id)
        pinned = pin[1] if pin is not None and pin[0] == proposal.proposal_id else None
        if pinned is None:
            # A live proposal this process never pinned (a second adapter on the same store):
            # reduce_only is not in the order hash, so it cannot be inferred. Send nothing; the
            # proposal is superseded at the next restart.
            logger.error(
                "confirm_reduce_only_unpinned_proposal",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "proposal_id": proposal.proposal_id,
                },
            )
            return _LOCAL_INVALID
        if order.reduce_only != pinned:
            logger.error(
                "confirm_reduce_only_changed_after_proposal",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "proposal_id": proposal.proposal_id,
                    "reduce_only": order.reduce_only,
                },
            )
            return _LOCAL_INVALID
        try:
            venue_tif = self.inner.limit_time_in_force(instrument_id)
            venue_symbol = classify_venue_instrument(instrument_id).symbol
        except ValueError:
            if not self._close_unsent(proposal, CONFIRM_REASON_ORDER_KIND_UNSUPPORTED):
                return _CLOSED
            return self._unsupported("unclassifiable_instrument", instrument_id, order_id)
        if venue_symbol != proposal.instrument:
            # The same order id now names another ticker: the body would hash differently from
            # what the owner approved and the gateway would burn the approval. Close it unsent.
            logger.error(
                "confirm_instrument_changed_after_proposal",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "proposal_id": proposal.proposal_id,
                },
            )
            if not self._close_unsent(proposal, CONFIRM_REASON_REQUEST_CHANGED):
                return _CLOSED
            return _LOCAL_INVALID
        if venue_tif is not proposal.time_in_force:
            # The venue's time-in-force moved after the owner approved: what it would send is
            # not what was approved. Nothing is sent and the proposal never reaches SUBMITTED.
            logger.error(
                "confirm_time_in_force_changed_after_approval",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "proposal_id": proposal.proposal_id,
                    "approved": proposal.time_in_force.value,
                    "venue": venue_tif.value,
                },
            )
            if not self._close_unsent(proposal, CONFIRM_REASON_TIME_IN_FORCE_CHANGED):
                return _CLOSED
            return _LOCAL_INVALID
        # No SUBMITTED transition here: the parent-side gateway compare-and-sets APPROVED ->
        # SUBMITTED on the hash of the body it receives, then sends once. A refusal leaves the
        # proposal APPROVED (never retried: _settle supersedes it); an ambiguous send leaves it
        # SUBMITTED and ``inner`` holds the order, so nothing is ever sent twice.
        return self._settle(proposal, order_id, self._delegate(proposal, order, signed))

    def _close_unsent(self, proposal: TradeProposal, reason: str) -> bool:
        """Supersede a proposal that will not be sent. False when its row is gone (closed)."""
        try:
            self._port.supersede(self._user_id, self._engine_id, proposal.proposal_id, reason)
        except ProposalNotFoundError:
            self._forget(proposal.engine_order_id)
            return False
        self._forget(proposal.engine_order_id)
        return True

    def _requote_moved_request(
        self, proposal: TradeProposal, requested: Decimal, order_id: str, bar: Bar
    ) -> FillResult:
        """Reprice to the engine's new limit only while it is within the drift tolerance of the
        bar close; a request further from the market is re-quoted at the close."""
        close = Decimal(str(bar.close))
        refreshed = self._quantized_close(close, requested)
        if refreshed is None:
            logger.error(
                "confirm_bar_close_unusable",
                extra={"engine_id": self._engine_id, "order_id": order_id, "close": str(close)},
            )
            return _LOCAL_INVALID
        if abs(requested - close) / close > CONFIRM_PRICE_DRIFT_TOLERANCE:
            requested = refreshed
        if requested == proposal.limit_price:
            return _UNFILLED
        return self._reprice(proposal, requested, CONFIRM_REASON_REQUEST_MOVED)

    def _reprice(self, proposal: TradeProposal, limit_price: Decimal, reason: str) -> FillResult:
        try:
            self._port.reprice(
                self._user_id, self._engine_id, proposal.proposal_id, limit_price, reason
            )
        except ProposalTransitionError:
            return self._refused(proposal)
        return _UNFILLED

    def _refused(self, proposal: TradeProposal) -> FillResult:
        """The store refused a move of ``proposal``. Closed meanwhile: decline as closed. Still
        open and untouched by anyone else: the port's re-quote cap is spent, so retire it and let
        the
        engine propose afresh. Changed by someone else: wait for the next bar. Nothing is sent in
        any case."""
        latest = self._port.get_by_engine_order(
            self._user_id, self._engine_id, proposal.engine_order_id
        )
        if latest is None or latest.status not in _OPEN:
            return _CLOSED
        if (latest.status, latest.revision) != (proposal.status, proposal.revision):
            return _UNFILLED
        self._port.supersede(
            self._user_id, self._engine_id, proposal.proposal_id, CONFIRM_REASON_REPRICE_REFUSED
        )
        self._forget(proposal.engine_order_id)
        return _CLOSED

    def _delegate(self, proposal: TradeProposal, order: _BarOrder, signed: Decimal) -> FillResult:
        """The only call into ``inner`` that can place a venue order, at the APPROVED price and
        with the proposal id as the order's client id (what the gateway binds the order to)."""
        return self.inner.try_fill_limit_order(
            LimitFillRequest(
                instrument_id=order.instrument_id,
                order_id=order.order_id,
                quantity=signed,
                limit_price=proposal.limit_price,
                reduce_only=order.reduce_only,
            ),
            order.bar,
            order.timestamp,
            wire_client_order_id=proposal.proposal_id,
        )

    def _poll(self, proposal: TradeProposal, order: _BarOrder, signed: Decimal) -> FillResult:
        """SUBMITTED is poll-only: ``inner`` is called only while it still holds the venue order
        acknowledged, because ``try_fill_limit_order`` on an order it no longer tracks would send
        a NEW one with no new approval."""
        instrument_id, order_id = order.instrument_id, order.order_id
        if self.inner.has_acknowledged_order(order_id):
            self._holds.pop(order_id, None)
            try:
                venue_symbol: Optional[str] = classify_venue_instrument(instrument_id).symbol
            except ValueError:
                venue_symbol = None  # an id the venue cannot classify is a swap too
            swapped = venue_symbol != proposal.instrument
            # A swapped request still polls the resting order, on the instrument it rests on, so
            # a fill or end is observed; it never places, replaces or cancels anything.
            polled_instrument = (
                self.inner.resting_instrument_id(order_id) if swapped else instrument_id
            )
            if swapped:
                self._log_swap(proposal, order_id)
            else:
                self._swaps.pop(order_id, None)
            side = "buy" if signed > 0 else "sell"
            if not self.inner.has_resting_limit(
                order_id,
                LimitRequest(
                    instrument_id=polled_instrument,
                    side=side,
                    quantity=abs(signed),
                    limit_price=proposal.limit_price,
                    reduce_only=order.reduce_only,
                ),
            ):
                if swapped:
                    return _LOCAL_INVALID
                # What rests is not what is wanted (the engine's reduce-only flag changed):
                # delegating would cancel-replace on an approval already consumed.
                return self._close_mismatched(proposal, order_id)
            settled = self._settle(
                proposal,
                order_id,
                self._delegate(proposal, replace(order, instrument_id=polled_instrument), signed),
            )
            if swapped and not settled.filled and settled.declined is None:
                return _LOCAL_INVALID
            return settled
        if self.inner.has_tracked_order(order_id):
            # Ambiguous submission still unresolved: calling inner could resolve it as "not
            # found" and send again, so hold without calling. No public inner call resolves it
            # safely, so a stuck hold is made loud instead.
            self._alert_hold(order_id)
            return _HELD
        logger.error(
            "confirm_submitted_order_untracked",
            extra={"engine_id": self._engine_id, "order_id": order_id},
        )
        self._terminal(proposal)
        return _CLOSED

    def _log_swap(self, proposal: TradeProposal, order_id: str) -> None:
        """A request whose ticker is not the SUBMITTED proposal's: ERROR on the first bar and
        every CONFIRM_UNRESOLVED_HOLD_LOG_EVERY-th consecutive one, whatever the bar returns."""
        count = self._swaps.get(order_id, 0) + 1
        self._swaps[order_id] = count
        if count % CONFIRM_UNRESOLVED_HOLD_LOG_EVERY == 1:
            logger.error(
                "confirm_instrument_changed_while_submitted",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "proposal_id": proposal.proposal_id,
                    "consecutive_bars": count,
                },
            )

    def _close_mismatched(self, proposal: TradeProposal, order_id: str) -> FillResult:
        """The resting venue order no longer matches the approved request: take it off the venue,
        then fail the proposal. An unconfirmed cancel holds (retried next bar)."""
        logger.error(
            "confirm_resting_order_mismatch",
            extra={"engine_id": self._engine_id, "order_id": order_id},
        )
        try:
            cancelled = self.inner.cancel_order(order_id)
        except OrderCancelHeldError:
            return self._cancel_held(order_id)
        if not cancelled:
            return _UNFILLED
        self._terminal(proposal)
        return _CLOSED

    def _cancel_held(self, order_id: str) -> FillResult:
        """The venue cancel is state-unknown: the order may still rest, so nothing is re-sent and
        the proposal stays SUBMITTED; the next bar retries."""
        logger.error(
            "confirm_cancel_state_unknown_held",
            extra={"engine_id": self._engine_id, "order_id": order_id},
        )
        return _HELD

    def _alert_hold(self, order_id: str) -> None:
        """ERROR on the first unresolved bar and every CONFIRM_UNRESOLVED_HOLD_LOG_EVERY-th
        consecutive one, so an order held for hours is not silent."""
        count = self._holds.get(order_id, 0) + 1
        self._holds[order_id] = count
        if count % CONFIRM_UNRESOLVED_HOLD_LOG_EVERY == 1:
            logger.error(
                "confirm_submitted_order_unresolved_held",
                extra={
                    "engine_id": self._engine_id,
                    "order_id": order_id,
                    "consecutive_bars": count,
                },
            )

    def _settle(self, proposal: TradeProposal, order_id: str, result: FillResult) -> FillResult:
        """Move a SUBMITTED proposal to a terminal state as soon as ``inner`` has ended the
        order (filled, declined, timeout-cancelled), so no later bar can send it again. The venue
        result is returned unchanged even when the store cannot record it."""
        if result.filled and not result.partial:
            self._terminal(proposal)
            return result
        if result.declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED:
            # An ambiguous send held by ``inner``: the proposal is SUBMITTED, or still APPROVED when
            # the answer was lost before the gateway moved it. Either way it is never re-sent.
            self._alert_hold(order_id)
        declined = (
            result.declined is not None
            and result.declined is not OrderDeclineReason.ORDER_STATE_UNRESOLVED
        )
        if self.inner.has_tracked_order(order_id) and not declined:
            return result
        if result.filled:
            # inner retired a partial fill: the proposal ends here (the engine re-derives the
            # shortfall as a new order); the parent ledgers how it ended.
            self._terminal(proposal)
        elif declined:
            self._terminal(proposal)
        else:
            self._terminal(proposal)
        return result

    def _terminal(self, proposal: TradeProposal) -> None:
        for order_id in [o for o, k in self._keys.items() if k == proposal.engine_order_id]:
            self._swaps.pop(order_id, None)
        if proposal.proposal_id not in self._settle_pending:
            self._log_awaiting_parent(proposal.proposal_id)
        self._settle_pending[proposal.proposal_id] = proposal.engine_order_id
        self._flush_pending()

    def _flush_pending(self) -> None:
        """Retry store transitions that an outage left behind. Never raises: the venue results
        and cancels they belong to were already answered to the engine."""
        for proposal_id, key in list(self._settle_pending.items()):
            try:
                if self._awaits_parent(proposal_id, key):
                    continue
            except ProposalStoreUnavailableError:
                logger.exception(
                    "confirm_settle_pending_store_unavailable",
                    extra={"engine_id": self._engine_id, "proposal_id": proposal_id},
                )
                continue
            except _SETTLE_REFUSED:
                logger.exception(
                    "confirm_settle_pending_refused",
                    extra={"engine_id": self._engine_id, "proposal_id": proposal_id},
                )
            del self._settle_pending[proposal_id]
            self._forget(key)
        for key in list(self._retired):
            try:
                closed = self._retire(key)
            except ProposalStoreUnavailableError:
                continue
            if closed:
                self._retired.discard(key)

    def _awaits_parent(self, proposal_id: str, key: str) -> bool:
        """True while the parent gateway has not yet ended ``proposal_id``. A SUBMITTED proposal
        is the parent's to end from the broker's replies (the port refuses ``fail`` and ``fill``
        from this child), so the adapter keeps tracking it. Still APPROVED (the
        gateway refused before moving it, or the send never reached it): SUPERSEDED, because the
        approval is spent and one proposal id is never sent twice; the engine proposes afresh.
        Already closed (by the gateway): nothing to do."""
        latest = self._port.get_by_engine_order(self._user_id, self._engine_id, key)
        if latest is None or latest.proposal_id != proposal_id or latest.status not in _LIVE:
            return False
        if latest.status in _OPEN:
            self._port.supersede(
                self._user_id, self._engine_id, proposal_id, CONFIRM_REASON_SEND_REFUSED
            )
            return False
        return True

    def _log_awaiting_parent(self, proposal_id: str) -> None:
        logger.info(
            "confirm_submitted_proposal_awaits_parent_settlement",
            extra={"engine_id": self._engine_id, "proposal_id": proposal_id},
        )

    @staticmethod
    def _quantized_close(close: Decimal, limit_price: Decimal) -> Optional[Decimal]:
        """``close`` at the limit's tick, or None when the bar close cannot be a price."""
        if not close.is_finite() or close <= 0:
            return None
        try:
            quantized = close.quantize(limit_price)
        except InvalidOperation:
            return None
        return quantized if quantized > 0 and is_wire_exact(quantized) else None

    def _remember(self, order_id: str, key: str, limit_price: Decimal) -> bool:
        """Record the engine's price for ``key``; True when it moved since the last bar."""
        previous = self._last_request_limit.get(key)
        self._keys[order_id] = key
        self._last_request_limit[key] = limit_price
        return previous is not None and previous != limit_price

    def _forget(self, key: str) -> None:
        """Drop the in-process bookkeeping of a proposal that ended."""
        self._last_request_limit.pop(key, None)
        self._reduce_only.pop(key, None)
        for order_id in [o for o, k in self._keys.items() if k == key]:
            del self._keys[order_id]
            self._holds.pop(order_id, None)
            self._swaps.pop(order_id, None)

    def _supersede_replaced_request(self, order_id: str, key: str) -> Optional[FillResult]:
        """An order id re-issued with another side or size is a different order: retire the old
        proposal (it was never approved for this one). A SUBMITTED old one has a venue order,
        cancelled first; an unconfirmed cancel holds (``_UNFILLED``) and retries next bar."""
        old_key = self._keys.get(order_id)
        if old_key is None or old_key == key:
            return None
        old = self._port.get_by_engine_order(self._user_id, self._engine_id, old_key)
        if old is not None and old.proposal_id in self._settle_pending:
            # The venue result is already reported and only its store record is outstanding:
            # cancelling or failing now would ledger a finished order as failed.
            return _UNFILLED
        if old is not None and old.status in _OPEN:
            self._port.supersede(
                self._user_id, self._engine_id, old.proposal_id, CONFIRM_REASON_REQUEST_CHANGED
            )
        elif old is not None and old.status is ProposalStatus.SUBMITTED:
            try:
                cancelled = self.inner.cancel_order(order_id)
            except OrderCancelHeldError:
                return self._cancel_held(order_id)
            if not cancelled:
                return _UNFILLED
            # The venue order is gone; the parent gateway ends the SUBMITTED row from the broker's
            # own order reply (the child may not).
            self._log_awaiting_parent(old.proposal_id)
        self._forget(old_key)
        return None

    def has_tracked_order(self, engine_order_id: str) -> bool:
        """A proposal counts as sent, so each order is proposed once."""
        return engine_order_id in self._keys or self.inner.has_tracked_order(engine_order_id)

    def confirm_fills_saved(self) -> None:
        confirm_fills_saved_for(self.inner)

    def requires_order_approval(self) -> bool:
        return True

    def cancel_order(self, order_id: str) -> bool:
        key = self._keys.get(order_id)
        if key is None:
            return self.inner.cancel_order(order_id)
        self._flush_pending()
        if key in self._settle_pending.values():
            # The venue already ended this order and the engine was told; only its store record
            # is outstanding. Retiring now would ledger a fill as cancelled; the flush finishes it.
            return True
        # inner may raise OrderCancelHeldError for a SUBMITTED order; it propagates, keys untouched.
        if self.inner.has_tracked_order(order_id) and not self.inner.cancel_order(order_id):
            return False
        try:
            closed = self._retire(key)
        except ProposalStoreUnavailableError:
            logger.exception(
                "confirm_store_unavailable",
                extra={"engine_id": self._engine_id, "order_id": order_id},
            )
            closed = False
        if not closed:
            # True is the engine's only survivable answer; the key can never be served again.
            self._retired.add(key)
        self._forget(key)
        self._holds.pop(order_id, None)
        return True

    def _retire(self, key: str) -> bool:
        """Close the live proposal of ``key`` for a cancelled order; True when none is left live
        (including when the user closed it first)."""
        proposal = self._port.get_by_engine_order(self._user_id, self._engine_id, key)
        if proposal is None:
            return True
        try:
            if proposal.status in _OPEN:
                self._port.supersede(
                    self._user_id,
                    self._engine_id,
                    proposal.proposal_id,
                    CONFIRM_REASON_ORDER_CANCELLED,
                )
            elif proposal.status is ProposalStatus.SUBMITTED:
                # The cancelled venue order is ended in the store by the parent gateway.
                self._log_awaiting_parent(proposal.proposal_id)
        except ProposalNotFoundError:
            return True
        except _LOST_RACE:
            logger.info(
                "confirm_proposal_changed_concurrently",
                extra={"engine_id": self._engine_id, "proposal_id": proposal.proposal_id},
            )
            latest = self._port.get_by_engine_order(self._user_id, self._engine_id, key)
            return latest is None or latest.status not in _LIVE
        return True

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        return self.inner.settle_held_orders(position_of)

    def resolve_split_ratio(
        self,
        instrument_id: str,
        position: Optional[Position],
        bar: Bar,
    ) -> Optional[Decimal]:
        return resolve_split_ratio_for(self.inner, instrument_id, position, bar)

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None:
        apply_split_to_adapter(self.inner, instrument_id, ratio)

    def max_participation_rate_for(self, instrument_id: str) -> Decimal:
        return max_participation_rate_for(self.inner, instrument_id)

    def bind_price_scale_factor_resolver(
        self, resolver: Optional[PriceScaleFactorResolver]
    ) -> None:
        bind_price_scale_factor_resolver_for(self.inner, resolver)

    def update_account_comparison(self, comparison: InstrumentComparison) -> None:
        self.inner.update_account_comparison(comparison)

    def compare_after_fill(self, engine: object) -> None:
        """Compare record against account over the proposal port once a confirm fill books."""
        if (
            self._compare_engine is None
            or self._compare_engine is not engine
            or not self._instrument_ids
        ):
            return
        self._compare_confirm_account(
            self._compare_engine, self._instrument_ids, startup=False, state_lock=nullcontext()
        )

    def read_broker_positions(self) -> Optional[Mapping[str, "VenuePosition"]]:
        return read_broker_positions_for(self.inner)

    def supports_broker_position_reads(self) -> bool:
        return supports_broker_position_reads_for(self.inner)

    def execution_venue_id(self) -> Optional[LiveExecutionVenue]:
        return execution_venue_for(self.inner)

    @property
    def is_simulated(self) -> bool:
        return self.inner.is_simulated

    def reconcile_at_startup(self, engine: "TradingEngine") -> None:
        """``inner`` reconciles first. Then unsent proposals are superseded (the user approved an
        order
        for a process that is gone), and a SUBMITTED one the venue does not know fails: it is
        never resent."""
        self.inner.reconcile_at_startup(engine)
        self.reconcile_proposals_at_startup(engine)

    @property
    def _instrument_ids(self) -> tuple[str, ...]:
        if isinstance(self.inner, _LiveComparisonInner):
            return tuple(self.inner.compare_instruments)
        return ()

    def _comparison_blocks_opening(self, instrument_id: str, quantity: Decimal) -> bool:
        if isinstance(self.inner, _LiveComparisonInner):
            return self.inner.comparison_blocks_opening(instrument_id, quantity)
        return False

    def _confirm_account_id(self) -> str:
        adapter = self.inner.execution_engine.exchange_adapter
        if isinstance(adapter, _AccountIdAdapter):
            return str(adapter.account_id or "").strip()
        return ""

    def _read_confirm_account_state(
        self, instrument_ids: tuple[str, ...] | list[str]
    ) -> Optional[ConfirmAccountState]:
        account_id = self._confirm_account_id()
        if (
            not isinstance(self._port, _AccountStateProposalPort)
            or not account_id
            or not instrument_ids
        ):
            return None
        return self._port.account_state(
            self._user_id, self._engine_id, account_id, list(instrument_ids)
        )

    def _reconcile_confirm_startup(
        self,
        engine: "TradingEngine",
        instrument_ids: tuple[str, ...] | list[str],
        state_lock: AbstractContextManager[object],
        at: datetime,
        order_step: Callable[[str], Decimal],
    ) -> None:
        state = self._read_confirm_account_state(instrument_ids)
        if state is None:
            return
        with state_lock:
            if is_first_start_bot(engine) and state.customer_open_orders:
                ordered = sorted(state.customer_open_orders)
                raise CustomerOrderAtFirstStartError(
                    ordered[0],
                    [
                        _CustomerRestingOrder(
                            instrument_id=iid,
                            exchange_order_id=f"customer-{iid}",
                            client_order_id="",
                            side="buy" if iid in state.customer_open_buys else "sell",
                            size="",
                            price="",
                        )
                        for iid in ordered
                    ],
                )
            reconcile_instruments_against_account(
                engine,
                list(instrument_ids),
                AccountStartupSnapshot(
                    account_quantities=state.account_quantities,
                    free_quantities=state.account_quantities,
                    order_step=order_step,
                    is_contract=lambda _i: False,
                    is_equity=is_equity_instrument,
                    context=AccountCompareContext(explained_orders=state.explained_orders),
                ),
            )
            for iid in sorted(state.customer_open_buys):
                if iid in instrument_ids:
                    engine.record_account_comparison_unknown(iid, at)

    def _compare_confirm_account(
        self,
        engine: "TradingEngine",
        instrument_ids: tuple[str, ...] | list[str],
        *,
        startup: bool,
        state_lock: Optional[AbstractContextManager[object]] = None,
    ) -> None:
        if not instrument_ids or not isinstance(self._port, _AccountStateProposalPort):
            return
        if not self._confirm_account_id():
            return
        lock = nullcontext() if state_lock is None else state_lock
        with lock:
            self._compare_engine = engine
            at = self._clock()
            self._last_compare_at = at
            order_step = self.inner.execution_engine.order_step
            venue_name = str(self.inner.execution_venue)
        if startup:
            self._reconcile_confirm_startup(engine, instrument_ids, lock, at, order_step)
            return

        failure = False
        try:
            state = self._read_confirm_account_state(instrument_ids)
        except ProposalStoreUnavailableError:
            failure = True
            state = None
        if failure:
            with lock:
                for iid in instrument_ids:
                    engine.record_account_comparison_failure(iid, at, venue_label=venue_name)
            return
        if state is None:
            return
        with lock:
            for iid in instrument_ids:
                if iid in state.customer_open_buys:
                    engine.record_account_comparison_unknown(iid, at)
                    continue
                account_qty = state.account_quantities.get(iid, Decimal("0"))
                record_qty = engine._tracker.get_position_quantity(iid)
                step = Decimal("0") if record_qty == 0 and account_qty == 0 else order_step(iid)
                engine.record_account_comparison_sample(
                    InstrumentAccountState(
                        instrument_id=iid,
                        record_quantity=record_qty,
                        account_quantity=account_qty,
                        free_quantity=account_qty,
                        order_step=step,
                        is_contract=False,
                        is_equity=is_equity_instrument(iid),
                        settled_unclaimed=engine.is_settled_unclaimed(iid, account_qty, step),
                        explained_by_order=iid in state.explained_orders,
                    ),
                    at,
                )

    def compare_account(
        self, engine: "TradingEngine", instrument_ids: tuple[str, ...] | list[str]
    ) -> None:
        """Compare confirm account state against ``engine`` right now."""
        self._compare_confirm_account(engine, instrument_ids, startup=False)

    def compare_account_now_unlocked(
        self, engine: "TradingEngine", state_lock: AbstractContextManager[object]
    ) -> bool:
        """Compare confirm account state immediately outside ``state_lock`` I/O."""
        with state_lock:
            instruments = self._instrument_ids
        if not instruments:
            return False
        self._compare_confirm_account(engine, instruments, startup=False, state_lock=state_lock)
        return True

    def compare_account_now(self, engine: "TradingEngine") -> bool:
        """Compare confirm account state immediately without waiting for the 1-minute cadence."""
        return self.compare_account_now_unlocked(engine, nullcontext())

    def maybe_compare_periodic_unlocked(
        self, engine: "TradingEngine", state_lock: AbstractContextManager[object]
    ) -> bool:
        """Compare at 1-minute cadence, or 5-second cadence while a recheck/unclear state pends."""
        with state_lock:
            instruments = self._instrument_ids
            if not instruments:
                return False
            now = self._clock()
            elapsed = (
                float("inf")
                if self._last_compare_at is None
                else (now - self._last_compare_at).total_seconds()
            )
            fast = any(engine._account_comparisons.needs_fast_recheck(iid) for iid in instruments)
        interval = CONFIRM_GAP_SECONDS if fast else PERIODIC_COMPARE_INTERVAL_SECONDS
        if elapsed < interval:
            return False
        self._compare_confirm_account(engine, instruments, startup=False, state_lock=state_lock)
        return True

    def maybe_compare_periodic(self, engine: "TradingEngine") -> bool:
        """Compare at 1-minute cadence, or 5-second cadence while a recheck/unclear state pends."""
        return self.maybe_compare_periodic_unlocked(engine, nullcontext())

    def reconcile_proposals_at_startup(self, engine: Optional["TradingEngine"] = None) -> None:
        """The proposal half of :meth:`reconcile_at_startup`, for a caller whose own reconciler
        already ran ``inner``'s."""
        # An unreachable store raises: an engine that cannot supersede a pre-restart approval must
        # not start, or that approval could still be sent.
        for proposal in self._port.open_proposals(self._user_id, self._engine_id):
            if proposal.status in _OPEN:
                self._port.supersede(
                    self._user_id, self._engine_id, proposal.proposal_id, CONFIRM_REASON_RESTART
                )
                continue
            engine_order_id = proposal.engine_order_id.rsplit(":", 2)[0]
            if not self.inner.has_tracked_order(engine_order_id):
                # Never re-sent; ending it is the parent gateway's (it settles a SUBMITTED row
                # from broker replies), so a stuck row must not stop the engine from starting.
                logger.error(
                    "confirm_submitted_proposal_has_no_venue_order",
                    extra={"engine_id": self._engine_id, "proposal_id": proposal.proposal_id},
                )
        if engine is not None:
            self._compare_confirm_account(engine, self._instrument_ids, startup=True)

    def bind_telemetry_context(
        self,
        *,
        order_context: Callable[[str], Optional[OrderTelemetryContext]],
        book_quote: Callable[[str], BookQuote],
        mode: str,
    ) -> None:
        del mode
        self.inner.bind_telemetry_context(
            order_context=order_context,
            book_quote=book_quote,
            mode="confirm",
        )
