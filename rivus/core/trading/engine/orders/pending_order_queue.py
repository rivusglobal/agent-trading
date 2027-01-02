"""Pending Order Queue

All order types use next-bar fill semantics on a sealed bar:
- Market orders: queued, fill at next bar's OPEN
- Limit orders: queued, checked against next bar's OHLC
- Stop orders: queued, checked against next bar's OHLC (reduce-only)

Paper and live additionally call ``try_fill_stops_on_quote`` when a trade or
book update crosses a resting stop. Backtest does not: it only has the sealed
bar, and ``try_fill_all`` is unchanged.
"""

import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
from typing import (
    AbstractSet,
    Callable,
    Dict,
    Final,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade, TradeFillType, apply_trade
from rivus.core.contracts.signal import SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, PositionBasis
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.market_data.trading_calendar import is_calendar_bound_instrument
from rivus.core.prediction_markets.constant import DEFAULT_LIMIT_ORDER_TTL_BARS, GTC_TTL_BARS
from rivus.core.research.analysis.constant import FLAT_QUANTITY_EPSILON
from rivus.core.strategies.pipeline.constraint_resolver import (
    AdjustmentLayer,
    ConstraintAdjustment,
)
from rivus.core.trading.engine.constant import (
    CUT_BUY_STEP,
    MIN_CUT_BUY_NOTIONAL,
    PROTECTIVE_STOP_ORDER_ID_PREFIX,
)
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    FillResult,
    SimulatedAdapter,
    bar_volume_scope_for,
    fills_market_orders_at_open,
    is_unsent,
    release_bar_volume_for,
    sends_after_decision,
)
from rivus.core.trading.engine.fill.reachability import (
    LimitAtOpen,
    accepted_after,
    accepted_when_sent,
    limit_at_open,
    opens_session,
)
from rivus.core.trading.engine.fill.types import LimitFillPolicy
from rivus.core.trading.engine.orders import pending_order_book as book
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.open_exits import OpenExits
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import (
    StopFillRequest,
    StopSize,
    stop_crossed,
    whole_exit,
)
from rivus.core.trading.engine.orders.types import (
    BarTrade,
    BarTurn,
    MarketFillRequest,
    PartialRemainderPolicy,
    SettledOrder,
    TurnOffer,
)
from rivus.core.trading.engine.portfolio.contributions import MIN_MONTHLY_CONTRIBUTION_CASH
from rivus.core.trading.engine.risk.pre_trade_admission import (
    exposure_unit,
    is_binary_prediction_instrument,
)
from rivus.core.trading.live.constant import (
    PENDING_ORDERS_CHECKPOINT_READ_VERSIONS,
    PENDING_ORDERS_CHECKPOINT_REMEDY,
    PENDING_ORDERS_CHECKPOINT_WRITE_VERSION,
    PENDING_ORDERS_CLOSING_KEY,
    PENDING_ORDERS_PARTIAL_HISTORY_KEY,
)
from rivus.core.trading.live.state_records import StateCorruptionError

logger = logging.getLogger(__name__)

# Schema versions (written / readable) and the refusal remedy live in
# ``live/constant.py``: ``StateManager.recover_pending_orders`` checks the same
# readable set so its refusal can name the file. Bumping the WRITE version
# strands every older image on rollback -- keep a new field
# readable under the existing version instead.
CASH_REFUSAL_CODE: Final[str] = "ORDER_REFUSED_CASH"
_CASH_REFUSAL_DAYS_SHOWN: Final[int] = 20
_UPGRADED_ON_READ_VERSION = 2
_FILL_TYPE_BY_ORDER_TYPE: Final[Mapping[SignalOrderType, TradeFillType]] = {
    SignalOrderType.MARKET: "market",
    SignalOrderType.LIMIT: "limit",
    SignalOrderType.STOP: "stop",
}


def _upgrade_v2_orders(encoded_orders: object) -> list[dict]:
    """Fill ``entries_only=False``, ``valid_for=None`` and ``expires_at=None``
    into each encoded Signal / order that lacks them.

    Raises:
        StateCorruptionError: If the orders are not the codec's encoded
            ``PendingOrder`` list with an encoded ``signal`` on each.
    ``False`` is the legacy CANCEL scope; a present value is kept, and the codec still refuses any
    other missing or extra field.
    """
    if not isinstance(encoded_orders, list):
        raise StateCorruptionError(
            "malformed version-2 PendingOrderQueue checkpoint: orders is not a list. "
            f"{PENDING_ORDERS_CHECKPOINT_REMEDY}"
        )
    upgraded = []
    for index, order in enumerate(encoded_orders):
        fields = order.get("fields") if isinstance(order, dict) else None
        signal = fields.get("signal") if isinstance(fields, dict) else None
        if not isinstance(signal, dict) or not isinstance(signal.get("fields"), dict):
            raise StateCorruptionError(
                f"malformed version-2 PendingOrderQueue checkpoint: order {index} has no "
                f"encoded Signal fields. {PENDING_ORDERS_CHECKPOINT_REMEDY}"
            )
        signal_fields = {
            "entries_only": False,
            "valid_for": None,
            "post_only": False,
            "cancel_side": None,
            **signal["fields"],
        }
        order_fields = {
            "expires_at": None,
            "post_only": False,
            **order["fields"],
            "signal": {**signal, "fields": signal_fields},
        }
        upgraded.append({**order, "fields": order_fields})
    return upgraded


@dataclass(frozen=True)
class QueueDisposition:
    """Uniform three-bucket disposition returned by every queue-exit call
    (``try_fill_all``, ``tick``, ``expire_all``, ``cancel_for_instrument``).

    Buckets are disjoint by construction: ``filled`` orders are already
    reflected as returned ``Trade``s and are never also ``released`` --
    sending a venue cancel for an already-filled order is a live-capital
    bug, not a defensive redundancy. ``released`` orders left the queue with
    no venue-side terminal state and the caller owes ``adapter.cancel_order``
    for each of them. Degenerate buckets are expected: ``tick`` and
    ``cancel_for_instrument`` always have ``filled=[]``; ``expire_all``
    always has ``retained=[]``.
    """

    filled: List[Trade]
    released: List[PendingOrder]
    retained: List[PendingOrder]
    # The order each trade in ``filled`` belongs to, in the same sequence.
    filled_ids: Tuple[str, ...] = ()
    # Order id -> signed unfilled quantity dropped on a partial fill (entries under DROP,
    # non-simulated venue partials, or cash-guard clips). Absent for full fills (including
    # capped closes that flattened the held position) and resting remainders.
    dropped_remainders: Mapping[str, Decimal] = field(default_factory=dict)
    expired_ids: frozenset[str] = frozenset()
    declined_closes: Mapping[str, OrderDeclineReason] = field(default_factory=dict)


# On one instrument's open a MARKET order goes before the orders that a better open fills; buys that
# take cash go after all others.
_AT_OPEN: Final[Mapping[SignalOrderType, int]] = {
    SignalOrderType.MARKET: 0,
    SignalOrderType.LIMIT: 1,
    SignalOrderType.STOP: 2,
}


@dataclass(frozen=True)
class _BookedFill:
    """Result of booking one MARKET/LIMIT fill in ``PendingOrderQueue._book_fill``. With both
    set the order ends, and its remainder goes on as an order of its own after the pass."""

    remainder: Optional[PendingOrder] = None
    dropped: Optional[Decimal] = None


@dataclass(frozen=True)
class DecisionStepContext:
    """Decision-step inputs for live same-step submission on ``PendingOrderQueue``."""

    bar: Bar
    timestamp: datetime
    reference_bar: Optional[Bar] = None
    order_ids: Optional[frozenset[str]] = None


@dataclass
class _FillPass:
    """One ``try_fill_all`` pass: its bar, the book as it fills, and the three buckets so far.

    ``entry_portfolio`` is the book as the bar's pass started. ``closed`` is the signed quantity of
    the position that a fill of this pass closed. Only that makes a LIMIT/MARKET order a stale
    sibling, not an instrument that is merely flat: a fresh entry must still be allowed to fill.
    """

    bar: Bar
    timestamp: datetime
    adapter: ExecutionAdapter
    entry_portfolio: Portfolio
    portfolio: Portfolio
    reference_bar: Optional[Bar] = None
    close_only: bool = False
    # Only the orders of this turn; None is the last pass of the bar, for all that is left.
    turn: Optional[BarTurn] = None
    engine_stop: Optional[Decimal] = None
    trades: List[Trade] = field(default_factory=list)
    filled_ids: List[str] = field(default_factory=list)
    remaining: List[PendingOrder] = field(default_factory=list)
    # Never filled and handed back for the caller's adapter cancel (expired or refused).
    released: List[PendingOrder] = field(default_factory=list)
    dropped_remainders: Dict[str, Decimal] = field(default_factory=dict)
    expired_ids: set[str] = field(default_factory=set)
    declined_closes: Dict[str, OrderDeclineReason] = field(default_factory=dict)
    # A stop triggered or was sent without filling, so the book changed without a trade.
    stop_triggered: bool = False
    # Signed quantity that stops triggered within this bar still had to exit after their attempt.
    unfilled_stops: Decimal = Decimal("0")
    closed: Decimal = Decimal("0")
    # Whether the position from before this pass is gone, or was at any time during the pass.
    ended: bool = False
    # Live STOP order ids already offered & still resting at venue in this pass.
    rested_stops: set[str] = field(default_factory=set)
    # Triggered/filled STOP order ids no longer resting at venue.
    ended_stops: set[str] = field(default_factory=set)
    # Whether a LIMIT order filled in this pass (live triggered stops may need raising).
    limit_filled: bool = False
    # Optional sub-bar trades observed within ``bar`` for post-order market fills.
    bar_trades: Optional[Tuple[BarTrade, ...]] = None

    def __post_init__(self) -> None:
        self.ended = _held(self.portfolio, self.bar.instrument_id) == 0

    def book(self, order_id: str, trade: Trade, booked: _BookedFill) -> None:
        """Record a fill (and its resting or dropped remainder) and apply it to the book."""
        self.trades.append(trade)
        self.filled_ids.append(order_id)
        if booked.remainder is not None:
            self.remaining.append(booked.remainder)
        if booked.dropped is not None:
            self.dropped_remainders[order_id] = booked.dropped
        before = self.portfolio.get_position(trade.instrument_id)
        self.portfolio = apply_trade(self.portfolio, trade, self.timestamp)
        after = self.portfolio.get_position(trade.instrument_id)
        if before is not None and not before.is_flat and (after is None or after.is_flat):
            self.closed = before.quantity
        if before is not None and before.quantity * _held(self.portfolio, trade.instrument_id) <= 0:
            self.ended = True


def _less_done_before(order: PendingOrder, result: FillResult) -> PendingOrder:
    """``order`` without what its venue order had traded before a restart."""
    return order if result.exit_left is None else replace(order, quantity=result.exit_left)


class PendingOrderQueue:
    """Manages limit/stop/market orders waiting for fill."""

    def __init__(
        self,
        default_limit_ttl: int = DEFAULT_LIMIT_ORDER_TTL_BARS,
        reject_overdrawing_fills: bool = False,
        *,
        partial_remainder: PartialRemainderPolicy,
        allow_short: bool = True,
        max_gross_leverage: Optional[Decimal] = None,
    ):
        self.default_limit_ttl = default_limit_ttl
        self._partial_remainder = partial_remainder
        self._allow_short = allow_short
        self.max_gross_leverage = max_gross_leverage
        self.cash_budgeted_buys: bool = False
        # REST only: order id -> whether the order is a close (it may only shrink the position),
        # for every order that has been partly filled and still rests. Checkpointed.
        self._partial_history: Dict[str, bool] = {}
        # The late fill that left each market close its present quantity. Not saved.
        self._rest_left_by: Dict[str, str] = {}
        # Ids of queued orders that closed a position when they were queued. A closing order may
        # only shrink the position it was closing, so it is never sent on a book that no longer
        # holds it (``_fillable``). Checkpointed: a restart must not turn it into a fresh order.
        self._closing_order_ids: set[str] = set()
        # Orders an earlier turn of this step's bar was offered to: one bar fills an order once.
        self._offered_on_bar: set[str] = set()
        # Per instrument, for the last pass of the same bar: its end, the book before its stops,
        # what they could not exit and what they closed.
        self._stops_of_bar: Dict[str, Tuple[datetime, Portfolio, Decimal, Decimal]] = {}
        # Live only: plain stops whose answer has been missing since before a restart. They are
        # neither sent again nor do they expire before it is there (``note_answered``).
        self._unanswered_stops: set[str] = set()
        # Paper only: order id -> (wall-clock instant placed, the order as placed), and the
        # versions it superseded that late bars may still have to be matched against. Not
        # checkpointed: after a restart every processed bar is newer than the restored order.
        self._placed: Dict[str, Tuple[datetime, PendingOrder]] = {}
        self._superseded: Dict[str, List[Tuple[datetime, PendingOrder]]] = {}
        # order id -> (bar end timestamp, whether placement fell strictly inside that bar).
        self._market_bar_partial: Dict[str, Tuple[datetime, bool]] = {}
        # FULLY_COLLATERALIZED books (PreTradeLimits): a simulated fill that would
        # drive cash negative is refused here, the only place cash is mutated.
        self._reject_overdrawing_fills = reject_overdrawing_fills
        self._cash_refusals: Dict[str, List[datetime]] = {}
        self._orders: List[PendingOrder] = []
        self._orders_version: int = 0
        self._by_instrument: Dict[str, List[PendingOrder]] = {}
        self._recent_changes: deque[Tuple[int, Optional[str]]] = deque(maxlen=64)
        self._stop_count: int = 0

        # Statistics
        self.limit_order_fills: int = 0
        self.skipped_limit_orders: int = 0
        self.stop_order_fills: int = 0
        self.skipped_stop_orders: int = 0
        self.market_order_fills: int = 0
        self.market_order_retries: int = 0
        # How MARKET and LIMIT orders ended (not part of ``export_checkpoint_state``, which
        # live shares and an older image must keep reading; the backtest engine carries it).
        self.order_lifecycle = OrderLifecycleCounts()
        # When each instrument was last quoted, and why its live stop did not protect it since the
        # engine last asked.
        self._quoted_at: Dict[str, datetime] = {}
        self.stop_declines: Dict[str, OrderDeclineReason] = {}
        self.open_exits = OpenExits()
        # Orders that wait for the end of a live step and that no adapter was asked for yet. They
        # do not age. Not checkpointed: a restored order is an old decision and ages.
        self._never_offered: set[str] = set()
        # Order ids the ENGINE created for its own sub-minimum top-up (never a strategy-supplied
        # reason string, which a strategy could forge). Exempt from the fill-time cash guard.
        # Not checkpointed: after a restart a top-up in flight is guarded like any other order.
        self._engine_owned_order_ids: set[str] = set()
        # Optional venue rule consulted before a MARKET order fills on ``bar``: returns a
        # reason when the order may not fill there (A-share limit-lock). A refused
        # attempt keeps the order queued for the next bar, like any unfilled market order.
        self.market_fill_gate: Optional[Callable[[PendingOrder, Bar], Optional[str]]] = None
        # Optional source of observed sub-bar trade prints for post-order market fills: returns
        # ``None`` when the caller only has OHLCV data, or a sequence of trades inside ``bar``.
        self.bar_trades_source: Optional[Callable[[Bar], Optional[Sequence[BarTrade]]]] = None
        # Enforced during ``try_fill_all`` and ``fill_turn`` while the engine is in loss-guard
        # close-only mode: every non-engine-owned order is capped to reducing the live portfolio.
        self.close_only: bool = False
        # The venue's size rules applied to a buy cut to the cash there is: the size it may fill
        # at, zero when that is below the venue minimum or lot.
        self.cut_buy_size: Callable[[str, Decimal], Decimal] = lambda _instrument_id, size: size
        # How much of an order may trade on a bar, by the book before this pass.
        self.stop_size: StopSize = whole_exit
        self.limit_fill_policy = LimitFillPolicy.TOUCH
        self.primary_bar_delta: Optional[timedelta] = None

    def _queued_closing_ids(self) -> set[str]:
        """The closing ids whose order is still queued; an order that left is no longer one."""
        return self._closing_order_ids & {order.order_id for order in self._orders}

    @property
    def orders(self) -> List[PendingOrder]:
        return list(self._orders)

    @property
    def orders_version(self) -> int:
        """Monotonic counter incremented whenever the queued orders change."""
        return self._orders_version

    def orders_for_instrument(self, instrument_id: str) -> Tuple[PendingOrder, ...]:
        """Current queued orders for ``instrument_id`` in queue order."""
        bucket = self._by_instrument.get(instrument_id)
        return () if bucket is None else tuple(bucket)

    def has_orders_for(self, instrument_id: str) -> bool:
        """True when at least one pending order is queued for ``instrument_id``."""
        return instrument_id in self._by_instrument

    def has_any_orders(self) -> bool:
        """True when at least one pending order is queued for any instrument."""
        return bool(self._orders)

    def has_stop_orders(self) -> bool:
        """True when at least one STOP order is queued for any instrument."""
        return self._stop_count > 0

    def instrument_ids_with_orders(self) -> Tuple[str, ...]:
        """Instrument ids that currently have at least one queued order."""
        return tuple(self._by_instrument.keys())

    def changed_instruments_since(self, since_version: int) -> Optional[frozenset[str]]:
        """Instruments whose queued orders changed since ``since_version``, or ``None`` if a
        bulk mutation or ring overflow requires a full rebuild."""
        if since_version == self._orders_version:
            return frozenset()
        delta = self._orders_version - since_version
        if delta < 0 or delta > len(self._recent_changes):
            return None
        changed: set[str] = set()
        recent = self._recent_changes
        start = len(recent) - delta
        for i in range(start, len(recent)):
            _, inst = recent[i]
            if inst is None:
                return None
            changed.add(inst)
        return frozenset(changed)

    def _note_instrument_change(self, instrument_id: str) -> None:
        self._orders_version += 1
        self._recent_changes.append((self._orders_version, instrument_id))

    def _rebuild_order_index(self) -> None:
        by_inst: Dict[str, List[PendingOrder]] = {}
        stop_count = 0
        for order in self._orders:
            bucket = by_inst.get(order.instrument_id)
            if bucket is None:
                by_inst[order.instrument_id] = [order]
            else:
                bucket.append(order)
            if order.order_type is SignalOrderType.STOP:
                stop_count += 1
        self._by_instrument = by_inst
        self._stop_count = stop_count
        self._orders_version += 1
        self._recent_changes.append((self._orders_version, None))

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None:
        """Adjust open orders for ``instrument_id`` across a stock split of ``ratio``."""
        if not ratio.is_finite() or ratio <= 0:
            raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
        if ratio == Decimal("1") or not self.has_orders_for(instrument_id):
            return
        self._superseded.update(
            {
                order.order_id: [
                    (placed_at, _after_split(version, ratio))
                    for placed_at, version in self._superseded[order.order_id]
                ]
                for order in self.orders_for_instrument(instrument_id)
                if order.order_id in self._superseded
            }
        )
        self._keep(
            [
                _after_split(order, ratio) if order.instrument_id == instrument_id else order
                for order in self._orders
            ]
        )
        self._rebuild_order_index()

    @property
    def count(self) -> int:
        return len(self._orders)

    def mark_engine_owned(self, order_id: str) -> None:
        """Register an order the engine itself created (sub-minimum top-up); see
        ``_admit_for_cash``. Only the engine calls this, never a strategy-supplied value."""
        self._engine_owned_order_ids.add(order_id)

    def is_engine_owned(self, order_id: str) -> bool:
        """True when ``order_id`` was created by the engine itself (sub-minimum top-up)."""
        return order_id in self._engine_owned_order_ids

    def is_closing_order(self, order_id: str) -> bool:
        """True when ``order_id`` was queued as a close or is a resting partial close."""
        return self._is_closing_order(order_id)

    def add(
        self,
        order: PendingOrder,
        placed_at: Optional[datetime] = None,
        supersedes_order_id: Optional[str] = None,
    ) -> None:
        """Add a pending order to the queue. ``placed_at`` is the paper wall-clock instant: no
        price from before it may fill these terms; a bar that closed earlier is matched against the
        order it supersedes, which was still resting then. When sub-bar ``bar_trades`` are
        supplied via ``bar_trades_source``, ``TurnOffer.bar_trades``, or
        ``MarketFillRequest.bar_trades`` (not carried on ``Bar``), market fills only consider
        trades in ``[max(placed_at, bar.timestamp), bar.end_ts)`` (first eligible trade price and
        volume from that window only); OHLCV-only callers retain bar-level semantics because
        ``Bar`` carries no sub-bar trade timestamps. ``BarVolumeBudget`` caps conservatively
        bar-wide across competing fills in the same pass."""
        self._market_bar_partial.pop(order.order_id, None)
        if placed_at is not None:
            self._placed[order.order_id] = (placed_at, order)
            older = self._placed.pop(supersedes_order_id or "", None)
            if older is not None:
                chain = self._superseded.pop(older[1].order_id, [])
                self._superseded[order.order_id] = [*chain, older]
        else:
            self._placed.pop(order.order_id, None)
        insert_at = (
            next(
                (
                    idx
                    for idx, existing in enumerate(self._orders)
                    if existing.instrument_id == order.instrument_id
                    and existing.order_type is SignalOrderType.STOP
                    and existing.quantity * order.quantity < 0
                ),
                None,
            )
            if (
                supersedes_order_id is not None
                and order.order_type is SignalOrderType.MARKET
                and not order.reduce_only
            )
            else None
        )
        if insert_at is None:
            self._orders.append(order)
            bucket = self._by_instrument.get(order.instrument_id)
            if bucket is None:
                self._by_instrument[order.instrument_id] = [order]
            else:
                bucket.append(order)
            if order.order_type is SignalOrderType.STOP:
                self._stop_count += 1
            self._note_instrument_change(order.instrument_id)
        else:
            self._orders.insert(insert_at, order)
            self._rebuild_order_index()
        if order.order_type is not SignalOrderType.STOP:
            self.order_lifecycle += OrderLifecycleCounts(submitted=1)
        elif order.limit_price is not None:
            self.order_lifecycle += OrderLifecycleCounts(stop_limit_submitted=1)

    def remember_if_closing(
        self, order: PendingOrder, portfolio: Portfolio, *, in_flight: bool = False
    ) -> None:
        """Remember a queued MARKET/LIMIT order that closes a position in ``portfolio``, the
        book it was queued against, so the close survives that position going away (a held
        venue order, another fill or a restart) without turning into a fresh opposite order.

        ``in_flight``: so does a limit that closes what a queued market order has yet to open,
        however much of that order fills."""
        if order.order_type is SignalOrderType.STOP:
            return
        if self._is_reduce_only(order, portfolio) or (
            in_flight and self._closes_in_flight(order, portfolio)
        ):
            self._closing_order_ids.add(order.order_id)

    def _closes_in_flight(self, order: PendingOrder, portfolio: Portfolio) -> bool:
        if order.order_type is not SignalOrderType.LIMIT:
            return False
        committed = book.position_basis(
            self.orders_for_instrument(order.instrument_id),
            order.instrument_id,
            portfolio,
            order.created_bar_timestamp,
        ).committed_quantity
        return committed * order.quantity < 0 and abs(order.quantity) <= abs(committed)

    def wait_for_step_end(self, order: PendingOrder) -> None:
        """``send`` offers this live order; until then it does not age."""
        if order.order_type is not SignalOrderType.STOP:
            self._never_offered.add(order.order_id)

    def send(
        self,
        order: PendingOrder,
        bar: Bar,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> QueueDisposition:
        """Offer one order to a real venue at the end of a step, whichever bar decided it.

        While a market order of the instrument is unfilled, only a limit that closes units already
        held goes out."""
        siblings = self.orders_for_instrument(order.instrument_id)
        if (
            order.order_type is SignalOrderType.LIMIT
            and any(o.order_type is SignalOrderType.MARKET for o in siblings)
            and not (
                self._is_closing_order(order.order_id) and self._closable_units(order, portfolio)
            )
        ):
            return QueueDisposition(filled=[], released=[], retained=self._orders)
        run = _FillPass(bar, timestamp, adapter, entry_portfolio=portfolio, portfolio=portfolio)
        for pending in self._orders:
            if pending.order_id == order.order_id:
                self._fill_on_bar(pending, run)
            else:
                run.remaining.append(pending)
        return self._finish(run, release_flat_stops=bool(run.trades))

    def _resolve_bar_trades(
        self, bar: Bar, supplied: Optional[Tuple[BarTrade, ...]] = None
    ) -> Optional[Tuple[BarTrade, ...]]:
        if supplied is not None:
            return supplied
        if self.bar_trades_source is None:
            return None
        trades = self.bar_trades_source(bar)
        return None if trades is None else tuple(trades)

    def _placed_at_for(
        self, pending: PendingOrder, override: Optional[datetime]
    ) -> Optional[datetime]:
        if override is not None:
            return override
        placed_entry = self._placed.get(pending.order_id)
        return None if placed_entry is None else placed_entry[0]

    def try_fill_all(
        self,
        bar: Bar,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
        *,
        reference_bar: Optional[Bar] = None,
    ) -> QueueDisposition:
        """
        Try to fill all pending orders against the given bar.

        Handles market, limit, and stop orders. After calling, filled and
        released orders are removed from the queue.

        This method also handles:
        - Reduce-only enforcement for stops
        - Auto-release of sibling reduce-only STOPs once the instrument ends
          this call flat, by one ordering-independent post-pass over the
          fill loop's final remaining list -- NOT by filtering
          inline after each flattening fill, which only caught a sibling
          STOP processed before the flattening order in ``self._orders``.
        - A stop before a same-side LIMIT the same bar reaches (``_fill_sequence``)
        - Skip of a stale LIMIT/MARKET sibling once another fill in THIS call
          already flattened that instrument

        Multi-instrument: orders are only filled against their own instrument's
        bar (bar.instrument_id must match pending.instrument_id) and only when
        the candidate bar's end/actionable instant (the ``timestamp`` argument,
        ``bar.end_ts`` for stage-a bars) is strictly after the bar that
        created the order (next-bar fill semantics per instrument).

        Returns a :class:`QueueDisposition`: ``filled`` trades, ``released``
        orders the caller owes an adapter cancel for, and ``retained`` orders
        still queued.
        """
        return self._fill_all(
            _FillPass(
                bar,
                timestamp,
                adapter,
                entry_portfolio=portfolio,
                portfolio=portfolio,
                reference_bar=reference_bar,
                close_only=self.close_only,
                bar_trades=self._resolve_bar_trades(bar),
            )
        )

    def fill_turn(
        self, offer: TurnOffer, adapter: ExecutionAdapter, portfolio: Portfolio
    ) -> QueueDisposition:
        """``try_fill_all`` for the orders of one turn alone, up to the stops. The bar must come
        again for the rest, which does not offer it to these orders twice."""
        run = _FillPass(
            offer.bar,
            offer.end,
            adapter,
            entry_portfolio=portfolio,
            portfolio=portfolio,
            reference_bar=offer.reference_bar,
            close_only=self.close_only,
            turn=offer.turn,
            engine_stop=offer.engine_stop,
            bar_trades=self._resolve_bar_trades(offer.bar, offer.bar_trades),
        )
        disposition = self._fill_all(run)
        if offer.turn is BarTurn.STOP:
            self._stops_of_bar[offer.bar.instrument_id] = (
                offer.end,
                portfolio,
                run.unfilled_stops,
                run.closed,
            )
        return disposition

    def judge_waiting(self, bar: Bar, end: datetime) -> None:
        """Judge the limit orders that ``bar`` is not offered to, because an exit of the engine
        goes before them."""
        self._keep(
            [
                _after_offer(order, bar)
                if order.instrument_id == bar.instrument_id
                and order.order_type is SignalOrderType.LIMIT
                and order.created_bar_timestamp < end
                and not self._closed_before_placed(order, end)
                else order
                for order in self._orders
            ]
        )

    def _go_on_after_stops(self, run: _FillPass) -> None:
        """The last pass of a bar goes on from the book before the stops of that bar."""
        stops = self._stops_of_bar.pop(run.bar.instrument_id, None)
        if stops is not None and stops[0] == run.timestamp:
            _, run.entry_portfolio, run.unfilled_stops, run.closed = stops

    def _fill_all(self, run: _FillPass) -> QueueDisposition:
        bar, timestamp, adapter = run.bar, run.timestamp, run.adapter
        if run.turn is None:
            self._go_on_after_stops(run)
        turns = self._turns(run)
        sequence = self._fill_sequence(run, turns)
        offered: set[str] = set()
        with bar_volume_scope_for(adapter):
            for pending in sequence:
                # Multi-instrument next-bar semantics: only fill orders for this
                # instrument against this bar, and only on bars AFTER order creation.
                if pending.instrument_id != bar.instrument_id or (
                    pending.order_type is not SignalOrderType.STOP
                    and is_unsent(adapter, pending.order_id)
                ):
                    run.remaining.append(pending)
                    continue
                if pending.order_id in self._offered_on_bar:
                    run.remaining.append(pending)
                    if run.turn is None:
                        self._offered_on_bar.discard(pending.order_id)
                    continue
                resting = self._resting_during(pending, timestamp)
                if (
                    resting is None
                    or timestamp <= resting.created_bar_timestamp
                    or (run.turn is not None and turns.get(pending.order_id) != run.turn)
                ):
                    run.remaining.append(pending)
                    continue
                if (
                    resting.expires_at is not None
                    and timestamp > resting.expires_at
                    and not self.open_exits.sends(pending)
                ):
                    run.released.append(pending)
                    run.expired_ids.add(pending.order_id)
                    self._count_skipped(pending)
                    self._count_expired(pending)
                    self._log_order_expired(
                        pending, reason="expires_at", expires_at=resting.expires_at
                    )
                    continue

                if run.turn is not None:
                    offered.add(pending.order_id)
                if resting is pending:
                    self._note_market_bar(pending, bar, timestamp, bar_trades=run.bar_trades)
                    self._fill_on_bar(pending, run)
                else:
                    self._fill_superseded(pending, resting, run)

        if sequence is not self._orders:
            listed = {order.order_id: index for index, order in enumerate(self._orders)}
            tail = len(listed)
            run.remaining.sort(
                key=lambda order: listed[order.order_id] if order.order_id in listed else tail
            )
        if not adapter.is_simulated and run.limit_filled:
            self._offer_triggered_in_pass(run)
        return self._finish(run, release_flat_stops=True, offered=offered)

    def _finish(
        self,
        run: _FillPass,
        *,
        release_flat_stops: bool,
        offered: AbstractSet[str] = frozenset(),
    ) -> QueueDisposition:
        released_flat: List[PendingOrder] = []
        if not run.adapter.is_simulated:
            run.remaining = [
                self._as_own_order(order) if order.order_id in run.dropped_remainders else order
                for order in run.remaining
            ]
        final_retained = run.remaining
        if release_flat_stops:
            released_flat, final_retained = self._release_stops_of_earlier_position(run)
        self._keep(final_retained)
        self._offered_on_bar |= offered & {order.order_id for order in final_retained}
        if run.trades or run.released or released_flat or run.stop_triggered:
            self._rebuild_order_index()
        self._closing_order_ids = self._queued_closing_ids()
        return QueueDisposition(
            filled=run.trades,
            released=run.released + released_flat,
            retained=final_retained,
            filled_ids=tuple(run.filled_ids),
            dropped_remainders=run.dropped_remainders,
            expired_ids=frozenset(run.expired_ids),
            declined_closes=run.declined_closes,
        )

    def _release_stops_of_earlier_position(
        self, run: _FillPass
    ) -> Tuple[List[PendingOrder], List[PendingOrder]]:
        """Split what this pass left into (released, retained) stops of a position that is gone.
        Before the last pass of a bar a flat instrument keeps its stop: the entry limit it was sent
        with may still fill on that bar."""
        instrument_id = run.bar.instrument_id
        before = _held(run.entry_portfolio, instrument_id)
        now = _held(run.portfolio, instrument_id)
        released: List[PendingOrder] = []
        remaining = run.remaining
        if run.adapter.is_simulated and run.ended:
            # A new position on the same side may stand by now. A rest of this pass belongs to it,
            # unless this rest is waiting for the market entry queued ahead of it while flat.
            rests = {
                order.order_id
                for idx, order in enumerate(self._orders)
                if order.order_type is SignalOrderType.STOP
                and order.ttl_bars == GTC_TTL_BARS
                and not (before == 0 and self._has_waiting_market_entry(self._orders[:idx], order))
            }
            released = [
                order
                for order in remaining
                if order.instrument_id == instrument_id and order.order_id in rests
            ]
            remaining = [order for order in remaining if order not in released]
        if run.turn is not None and before * now > 0:
            return released, remaining
        if run.adapter.is_simulated and before == 0 and now != 0:
            # A stop is queued after the entry it was sent with.
            listed = [order.order_id for order in self._orders]
            entry = min(listed.index(order_id) for order_id in run.filled_ids)
            released += [
                order
                for order in remaining
                if order.instrument_id == instrument_id
                and order.order_type is SignalOrderType.STOP
                and listed.index(order.order_id) < entry
            ]
            remaining = [order for order in remaining if order not in released]
        if run.turn is not None and now == 0:
            return released, remaining
        of_old_side, retained = self._release_flat_stops(
            remaining,
            run,
            turned=run.adapter.is_simulated and before * now < 0,
        )
        return released + of_old_side, retained

    def _keep(self, retained: List[PendingOrder]) -> None:
        """Make ``retained`` the book. A later supersede must see an order as it rests now
        (smaller after a partial fill, or triggered), not as it was placed."""
        self._orders = retained
        for order in retained:
            if order.order_id in self._placed:
                self._placed[order.order_id] = (self._placed[order.order_id][0], order)

    def _turns(self, run: _FillPass) -> Dict[str, BarTurn]:
        """When each order of the bar's instrument fills on this bar.

        An instrument has one net position, so a LIMIT and a STOP on the same side exit the same
        units. When one bar reaches both, its prices cannot tell which came first and the stop,
        the worse exit, goes first. The LIMIT goes first only when the market has reached it by
        the open and not yet the stop, or when the stop already waits at a price further away. A
        LIMIT on the other side enters what the stop exits, and the price meets both on one way
        from the open: the nearer one goes first. A MARKET order fills at the open, so it goes
        before the stop; an execution policy may make a limit order of it, which goes after.

        On a real venue every LIMIT goes last: an exit clears the waiting ones first.
        """
        if not run.adapter.is_simulated:
            return {}
        due: List[Tuple[str, PendingOrder]] = []
        for order in self.orders_for_instrument(run.bar.instrument_id):
            resting = self._resting_during(order, run.timestamp)
            if resting is not None and run.timestamp > resting.created_bar_timestamp:
                due.append((order.order_id, resting))
        stops = [
            order
            for _, order in due
            if order.order_type is SignalOrderType.STOP
            and _stop_reached(order, run.bar.high if order.quantity > 0 else run.bar.low)
        ]
        if run.turn is BarTurn.AT_THE_OPEN:
            return {
                i: BarTurn.AT_THE_OPEN for i, order in due if self._fills_at_open(order, stops, run)
            }
        if not stops and run.engine_stop is None and run.turn is not BarTurn.ENTRY_BEFORE_STOP:
            return {}
        turns: Dict[str, BarTurn] = {}
        for order_id, order in due:
            if order.order_type is SignalOrderType.MARKET:
                at_open = self._fills_at_open(order, stops, run)
                turns[order_id] = BarTurn.AT_THE_OPEN if at_open else BarTurn.EXIT_AFTER_STOP
            elif order.order_type is SignalOrderType.LIMIT:
                at_open = self._fills_at_open(order, stops, run)
                turns[order_id] = _limit_turn(order, stops, run, at_open=at_open)
            elif order in stops:
                turns[order_id] = BarTurn.STOP
        return turns

    def _fills_at_open(
        self, order: PendingOrder, stops: Sequence[PendingOrder], run: _FillPass
    ) -> bool:
        """Whether the market has reached ``order`` by the open of the bar. At one price a stop
        goes first."""
        if order.order_type is SignalOrderType.MARKET:
            return fills_market_orders_at_open(run.adapter)
        if order.limit_price is None or (
            order.order_type is SignalOrderType.STOP and order.triggered_at is None
        ):
            return False
        at_open = limit_at_open(
            order.quantity,
            order.limit_price,
            run.bar,
            run.reference_bar,
            is_marketable=judged_when_sent(order, run.reference_bar).is_marketable is True,
        )
        if at_open is LimitAtOpen.EQUAL:
            if run.turn is BarTurn.ENTRY_BEFORE_STOP:
                # The turn at the open is over; the stop that held the order back then is gone.
                return False
            touches = self.limit_fill_policy is LimitFillPolicy.TOUCH
            return touches and not _stopped_by_open([s for s in stops if s is not order], run)
        return at_open is not LimitAtOpen.NOT_BEYOND

    def _fill_sequence(self, run: _FillPass, turns: Mapping[str, BarTurn]) -> List[PendingOrder]:
        """The book in the sequence this pass may fill it.

        On a real venue every LIMIT goes last: an exit clears the waiting ones first."""
        if not run.adapter.is_simulated:
            return sorted(self._orders, key=lambda o: o.order_type is SignalOrderType.LIMIT)
        if run.turn is BarTurn.AT_THE_OPEN:
            return sorted(
                self._orders,
                key=lambda order: (
                    self._goes_after_sales(order, run.portfolio),
                    self._way_to_open(order, run),
                    _AT_OPEN[order.order_type],
                ),
            )
        if not turns:
            return self._orders
        return sorted(
            self._orders,
            key=lambda o: turns[o.order_id] if o.order_id in turns else BarTurn.STOP,
        )

    def try_submit_same_step_live(
        self,
        context: DecisionStepContext,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> QueueDisposition:
        """Submit newly queued MARKET/LIMIT orders on their decision step for live venues.

        Never executes for simulated adapters (backtest and paper preserve strict Bar T+1 fill
        semantics) and never touches STOP orders or orders queued on earlier bars.
        """
        if adapter.is_simulated:
            return QueueDisposition(filled=[], released=[], retained=list(self._orders))
        run = _FillPass(
            context.bar,
            context.timestamp,
            adapter,
            entry_portfolio=portfolio,
            portfolio=portfolio,
            reference_bar=context.reference_bar,
        )
        with bar_volume_scope_for(adapter):
            for pending in self._orders:
                same_step = (
                    pending.order_id in context.order_ids
                    if context.order_ids is not None
                    else pending.created_bar_timestamp == context.timestamp
                )
                if (
                    pending.instrument_id != context.bar.instrument_id
                    or not same_step
                    or pending.order_type not in (SignalOrderType.MARKET, SignalOrderType.LIMIT)
                ):
                    run.remaining.append(pending)
                    continue
                self._fill_on_bar(pending, run)

        if not adapter.is_simulated and run.limit_filled:
            self._offer_triggered_in_pass(run)
        if run.trades:
            released_flat, final_retained = self._release_flat_stops(
                run.remaining,
                run,
                turned=False,
            )
        else:
            released_flat, final_retained = [], run.remaining
        self._orders = final_retained
        for order in final_retained:
            if order.order_id in self._placed:
                self._placed[order.order_id] = (self._placed[order.order_id][0], order)
        if run.trades or run.released or released_flat:
            self._rebuild_order_index()
        self._closing_order_ids = self._queued_closing_ids()
        return QueueDisposition(
            filled=run.trades,
            released=run.released + released_flat,
            retained=final_retained,
            filled_ids=tuple(run.filled_ids),
            dropped_remainders=run.dropped_remainders,
            expired_ids=frozenset(run.expired_ids),
            declined_closes=run.declined_closes,
        )

    @staticmethod
    def _goes_after_sales(order: PendingOrder, portfolio: Portfolio) -> bool:
        """At the open a purchase goes after the sales, but one that turns a short closes it first,
        like a sale. An exit of more than there is waits for the entry it was sent with."""
        held = _held(portfolio, order.instrument_id)
        return (order.quantity > 0 and held >= 0) or _up_to_target(order, held) != order.quantity

    def _way_to_open(self, order: PendingOrder, run: _FillPass) -> Tuple[bool, Decimal]:
        """In a market that trades on, the price meets the limits between the last close and the
        open one after the other: a sale the lowest first, a purchase the highest. What fills at
        the open itself goes before them."""
        if order.instrument_id != run.bar.instrument_id:
            return False, Decimal("0")
        judged = judged_when_sent(order, run.reference_bar)
        if (
            judged.limit_price is None
            or judged.is_marketable
            or opens_session(run.bar, run.reference_bar)
        ):
            return False, Decimal("0")
        return True, judged.limit_price if judged.quantity < 0 else -judged.limit_price

    def _fill_on_bar(
        self,
        pending: PendingOrder,
        run: _FillPass,
        *,
        placed_at: Optional[datetime] = None,
    ) -> None:
        if pending.order_type == SignalOrderType.STOP:
            self._fill_stop_on_bar(pending, run)
        elif pending.order_type == SignalOrderType.LIMIT:
            self._fill_limit_on_bar(pending, run)
        elif pending.order_type == SignalOrderType.MARKET:
            self._fill_market_on_bar(pending, run, placed_at=placed_at)

    def _resting_during(self, order: PendingOrder, price_end: datetime) -> Optional[PendingOrder]:
        """The terms of ``order`` that existed before a bar ending at ``price_end`` closed:
        itself, else the newest superseded version placed by then, else nothing."""
        if not self._closed_before_placed(order, price_end):
            self._superseded.pop(order.order_id, None)
            return order
        versions = self._superseded[order.order_id] if order.order_id in self._superseded else []
        for index in range(len(versions) - 1, -1, -1):
            placed_at, version = versions[index]
            if placed_at < price_end:
                # Bars only move forward, so anything older can never rest again.
                del versions[:index]
                return replace(version, order_id=order.order_id)
        return None

    def _fill_superseded(
        self, pending: PendingOrder, resting: PendingOrder, run: _FillPass
    ) -> None:
        """Match a late bar against the superseded terms. A fill consumes the replacement too
        (the venue would have refused to cancel a filled order); no fill leaves it queued."""
        trades, kept, released = len(run.trades), len(run.remaining), len(run.released)
        superseded_versions = self._superseded.get(pending.order_id)
        superseded_placed_at = superseded_versions[0][0] if superseded_versions else None
        self._fill_on_bar(resting, run, placed_at=superseded_placed_at)
        if len(run.trades) == trades:
            if len(run.remaining) > kept:
                versions = self._superseded[pending.order_id]
                versions[0] = (versions[0][0], run.remaining[kept])
            del run.remaining[kept:]
            del run.released[released:]
            run.remaining.append(pending)
            return
        placed_at, _ = self._superseded.pop(pending.order_id)[0]
        for remainder in run.remaining[kept:]:
            self._placed[remainder.order_id] = (placed_at, remainder)

    def book_settled(
        self,
        order_id: str,
        trade: Trade,
        parked: Optional[PendingOrder],
        portfolio: Portfolio,
    ) -> Trade:
        """Book a held venue order's late fill against the order that sent it: still queued,
        ``parked`` (its cancel was held), or a protective exit, which was never queued."""
        queued = next((o for o in self._orders if o.order_id == order_id), None)
        rest = next((o for o in self._orders if o.order_id.startswith(f"{order_id}-rest")), None)
        if queued is None and rest is not None:
            self._shrink(rest, trade.quantity)
            self._rest_left_by[rest.order_id] = trade.trade_id
            return self._apply_pending_metadata(trade, rest)
        pending = parked if queued is None else queued
        if pending is None:
            is_stop = order_id.startswith(PROTECTIVE_STOP_ORDER_ID_PREFIX)
            fill_type = SignalOrderType.STOP if is_stop else SignalOrderType.MARKET
            return replace(
                trade,
                reason="Protective exit (late fill)",
                fill_type=_FILL_TYPE_BY_ORDER_TYPE[fill_type],
            )
        booked = self._apply_pending_metadata(trade, pending)
        if queued is None:
            return booked
        remainder: Optional[PendingOrder] = None
        if queued.order_type is SignalOrderType.STOP:
            self.stop_order_fills += 1
            self.note_answered(order_id)
            remainder = _stop_rest(queued, trade, portfolio)
        else:
            if queued.order_type is SignalOrderType.LIMIT:
                self.limit_order_fills += 1
            else:
                self.market_order_fills += 1
            closing = self._is_closing_order(order_id) or self._is_reduce_only(queued, portfolio)
            rests = closing and queued.order_type is SignalOrderType.MARKET
            remainder = self._book_fill(
                queued, queued, booked, closing=closing, rests=rests
            ).remainder
            if remainder is not None:
                remainder = self._as_own_order(remainder)
                self._rest_left_by[remainder.order_id] = trade.trade_id
        self._orders = [
            kept
            for kept in (remainder if o is queued else o for o in self._orders)
            if kept is not None
        ]
        self._rebuild_order_index()
        return booked

    def _as_own_order(self, rest: PendingOrder) -> PendingOrder:
        """The rest of a part-filled close under an id of its own. Under the old one the venue
        would answer with the order that has ended, also after a restart."""
        self._partial_history.pop(rest.order_id, None)
        own = replace(rest, order_id=f"{rest.order_id}-rest")
        self._partial_history[own.order_id] = True
        return own

    def go_on_with_rest(self, settled: SettledOrder) -> bool:
        """Take what its order traded, which the book already holds after a restart, off a queued
        market close. False: ``settled`` is about no such order, or also brings a new trade, which
        ``book_settled`` books and then goes on."""
        if settled.booked is None or settled.trade is not None:
            return False
        close = next((o for o in self._orders if o.order_id == settled.order_id), None)
        if close is None:
            rest = next(
                (o for o in self._orders if o.order_id.startswith(f"{settled.order_id}-rest")),
                None,
            )
            if (
                rest is None
                or settled.newly_booked is None
                or rest.order_type is not SignalOrderType.MARKET
                or not self._is_closing_order(rest.order_id)
            ):
                return False
            self._shrink(rest, settled.newly_booked)
            return True
        if close.order_type is SignalOrderType.STOP:
            return False
        if close.order_type is SignalOrderType.MARKET and self._is_closing_order(close.order_id):
            left = close.quantity - settled.booked
            done = left * close.quantity <= 0 or abs(left) < FLAT_QUANTITY_EPSILON
            rest_orders = [] if done else [self._as_own_order(replace(close, quantity=left))]
        elif settled.booked != 0:
            rest_orders = []
        else:
            return False
        self._orders = [kept for o in self._orders for kept in (rest_orders if o is close else [o])]
        self._rebuild_order_index()
        return True

    def take_booked(self, settled: SettledOrder) -> None:
        """Take what the book already holds of a late trade's order off that order, when the queue
        was saved before the book had it. Later the close has another id and the stop its answer."""
        order = next((o for o in self._orders if o.order_id == settled.order_id), None)
        if settled.trade is None or settled.booked is None or order is None:
            return
        if (
            order.order_id in self._unanswered_stops
            or (
                order.order_type is SignalOrderType.STOP
                and order.limit_price is None
                and order.triggered_at is None
            )
            or (
                order.order_type is SignalOrderType.MARKET
                and self._is_closing_order(order.order_id)
            )
        ):
            self._shrink(order, settled.booked)

    def _shrink(self, order: PendingOrder, traded: Decimal) -> None:
        left = order.quantity - traded
        done = left * order.quantity <= 0 or abs(left) < FLAT_QUANTITY_EPSILON
        kept = [] if done else [replace(order, quantity=left)]
        self._orders = [each for o in self._orders for each in (kept if o is order else [o])]
        self._rebuild_order_index()

    def is_rest_due(self, order: PendingOrder, fills: Sequence[Trade], held: Decimal) -> bool:
        """Whether ``order`` is the rest of a close that ``fills`` do not make outdated: they are
        the fill that left it, or it closes all of what was ``held`` before them."""
        if self._partial_history.get(order.order_id) is not True:
            return False
        left_by = self._rest_left_by.get(order.order_id)
        if [fill.trade_id for fill in fills] == [left_by]:
            return True
        own = next((fill for fill in fills if fill.trade_id == left_by), None)
        due = held if own is None else held + own.quantity
        return due * order.quantity < 0 and abs(order.quantity) >= abs(due)

    def _has_unanswered_plain_stop(self, pending: PendingOrder) -> bool:
        """True while ``pending`` or a same-instrument plain STOP awaits venue resolution."""
        if (self._is_out(pending) and pending.limit_price is None) or (
            pending.limit_price is None
            and any(
                self._is_out(order) and order.limit_price is None
                for order in self.orders_for_instrument(pending.instrument_id)
            )
        ):
            self.stop_declines[pending.instrument_id] = OrderDeclineReason.ORDER_STATE_UNRESOLVED
            return True
        return False

    def _fill_stop_on_bar(
        self,
        pending: PendingOrder,
        run: _FillPass,
        *,
        check_due: bool = True,
    ) -> None:
        # The simulated adapter applies the trigger itself; a live one sends what it is given.
        already_resting = _is_resting_live_stop(run.adapter, pending)
        if not run.adapter.is_simulated and (
            (
                not already_resting
                and self.open_exits.covers(
                    pending.instrument_id, pending.quantity, pending.limit_price
                )
            )
            or self._has_unanswered_plain_stop(pending)
            or (check_due and not self._live_stop_due(pending, run.bar))
        ):
            run.remaining.append(pending)
            return
        result, offered, lift_order = self._try_fill_stop(pending, run)
        if lift_order is not None:
            run.remaining.append(lift_order)
            run.stop_triggered = True
        subject = pending if offered is None else offered
        if result is None or not (result.filled and result.trade):
            if run.adapter.is_simulated and result is not None and result.declined is not None:
                run.declined_closes[pending.instrument_id] = result.declined
            # Not filled this bar. `try_fill_all` always runs before
            # `tick()` for the same bar (TradingEngine._process_bar),
            # so no order reachable here can already be TTL-expired
            # -- tick() is the only place bars_elapsed is mutated and
            # the sole expiry mechanism. Keep queued.
            unserved = self._reached_without_volume(subject, result, run)
            if unserved is not None:
                run.remaining.append(unserved)
                run.unfilled_stops += unserved.quantity
                return
            kept = self._after_unfilled_stop(subject, result, run)
            if kept is None:
                run.released.append(pending)
                run.ended_stops.add(pending.order_id)
                return
            run.remaining.append(kept)
            run.stop_triggered = run.stop_triggered or kept is not pending
            waits = result is not None and result.stop_triggered
            if waits and kept.triggered_at is not None and run.bar.timestamp < kept.triggered_at:
                run.unfilled_stops += kept.quantity
            return
        self.stop_order_fills += 1
        run.ended_stops.add(pending.order_id)
        # Of what was held: a stop sized for entries that did not fill leaves no rest of them.
        # A live venue reports its rest without a sign.
        run.unfilled_stops += (
            result.remaining_quantity
            if run.adapter.is_simulated
            else subject.quantity - result.trade.quantity
        )
        rest = self._left_of_stop(subject, result, run)
        dropped = self._dropped_stop_remainder(subject, rest, result)
        run.book(
            subject.order_id,
            self._apply_pending_metadata(result.trade, subject),
            _BookedFill(rest, dropped),
        )
        self._cap_to_rest_after_stop(subject, result.trade, run.adapter, run.portfolio)

    @staticmethod
    def _dropped_stop_remainder(
        stop: PendingOrder, left: Optional[PendingOrder], result: FillResult
    ) -> Optional[Decimal]:
        """Signed unfilled size of a partial stop fill whose remainder does not rest in the book."""
        if (
            left is not None
            or not result.partial
            or abs(result.remaining_quantity) < FLAT_QUANTITY_EPSILON
        ):
            return None
        size = abs(result.remaining_quantity)
        return size if stop.quantity > 0 else -size

    def _left_of_stop(
        self, stop: PendingOrder, result: Optional[FillResult], run: _FillPass
    ) -> Optional[PendingOrder]:
        """The order that waits on after an attempt to fill ``stop``."""
        if result is None or not result.filled or not result.trade:
            unserved = None if result is None else self._reached_without_volume(stop, result, run)
            if unserved is not None:
                return unserved
            return self._after_unfilled_stop(stop, result, run)
        if not run.adapter.is_simulated:
            return _stop_rest(stop, result.trade, run.portfolio)
        if abs(result.remaining_quantity) < FLAT_QUANTITY_EPSILON:
            return None
        if stop.limit_price is None:
            return self._rest_of_stop(stop, result.remaining_quantity)
        waiting = self._triggered(stop, run)
        return replace(waiting, quantity=result.remaining_quantity)

    def _rest_of_stop(self, stop: PendingOrder, quantity: Decimal) -> PendingOrder:
        """What a bar left of a stop that has not triggered: a stop at its price until the strategy
        sends its stop again or the position is gone."""
        return replace(stop, quantity=quantity, ttl_bars=GTC_TTL_BARS, bars_elapsed=0)

    def _has_waiting_market_entry(self, orders: Sequence[PendingOrder], stop: PendingOrder) -> bool:
        return any(
            other.instrument_id == stop.instrument_id
            and other.order_type is SignalOrderType.MARKET
            and not other.reduce_only
            and other.quantity * stop.quantity < 0
            for other in orders
        )

    def _reached_without_volume(
        self, stop: PendingOrder, result: Optional[FillResult], run: _FillPass
    ) -> Optional[PendingOrder]:
        """The rest of a simulated stop that ``run.bar`` reached without volume for it, which does
        not trigger a stop-limit: other fills had taken it all, nobody traded on the bar, or none of
        the units of a plain stop may be sold yet. Also keeps a stop sent from flat with a market
        entry that did not fill on this bar."""
        position = run.portfolio.get_position(stop.instrument_id)
        if (
            stop.triggered_at is not None
            or (result is not None and result.stop_triggered and stop.limit_price is not None)
            or (result is not None and result.declined is not None)
            or not _stop_reached(stop, run.bar.high if stop.quantity > 0 else run.bar.low)
        ):
            return None
        if position is None or position.is_flat:
            if (
                run.adapter.is_simulated and run.bar.volume > 0
            ) or not self._has_waiting_market_entry(self._orders, stop):
                return None
            return self._rest_of_stop(stop, stop.quantity)
        if not run.adapter.is_simulated:
            return None
        # The units held at the fill cap it again.
        exits = self._reduce_only_quantity(stop.quantity, position) != 0
        return self._rest_of_stop(stop, stop.quantity) if exits else None

    def _cap_to_rest_after_stop(
        self, stop: PendingOrder, stopped: Trade, adapter: ExecutionAdapter, portfolio: Portfolio
    ) -> None:
        """An order on the side of a simulated stop, sized before it, may close what the stop left,
        never flip it."""
        if not adapter.is_simulated:
            return
        aim = stop.signal.value
        if stop.signal.signal_type is SignalType.PROBABILITY:
            aim -= Decimal("0.5")
        left = _held(portfolio, stopped.instrument_id)
        keep_limits = aim * stop.quantity >= 0 and abs(left) >= FLAT_QUANTITY_EPSILON
        self._closing_order_ids |= {
            order.order_id
            for order in self.orders_for_instrument(stopped.instrument_id)
            if order.order_type is not SignalOrderType.STOP
            and not (keep_limits and order.order_type is SignalOrderType.LIMIT)
            and order.quantity * stopped.quantity > 0
        }

    def note_answered(self, order_id: str) -> None:
        """The venue has said what became of this order."""
        self._unanswered_stops.discard(order_id)

    def _is_out(self, stop: PendingOrder) -> bool:
        """Whether ``stop`` waits at its limit, or as a plain stop for its answer."""
        return stop.triggered_at is not None and (
            stop.limit_price is not None or stop.order_id in self._unanswered_stops
        )

    def _live_stop_due(self, pending: PendingOrder, bar: Bar) -> bool:
        """Whether a finished bar triggers a live stop, or finds its limit order still waiting."""
        if pending.trigger_price is None:
            return False
        if self._has_unanswered_plain_stop(pending):
            return False
        if self._is_out(pending):
            return True
        extreme = bar.high if pending.quantity > 0 else bar.low
        if bar.volume > 0 and math.isfinite(extreme):
            return stop_crossed(pending.quantity, pending.trigger_price, Decimal(str(extreme)))
        # The bar only repeats an older price. The stop was still watched if a quote came in.
        quoted_at = self._quoted_at.get(pending.instrument_id)
        if quoted_at is None or quoted_at <= max(pending.created_bar_timestamp, bar.timestamp):
            self.stop_declines[pending.instrument_id] = OrderDeclineReason.PRICE_UNAVAILABLE
        return False

    def _after_unfilled_stop(
        self,
        pending: PendingOrder,
        result: Optional[FillResult],
        run: _FillPass,
    ) -> Optional[PendingOrder]:
        """``pending`` after an attempt that booked nothing; ``None`` when it leaves the book.

        A live stop that does not wait at its limit is an open exit from here on
        (``open_exits``): while that stands the queue does not offer it again and its lifetime does
        not run.
        """
        if result is None or (run.adapter.is_simulated and not result.stop_triggered):
            return pending
        if result.declined is OrderDeclineReason.ZERO_QUANTITY:
            return None
        if result.declined is OrderDeclineReason.ORDER_KIND_UNSUPPORTED:
            return pending
        if result.stop_triggered:
            return self._triggered(pending, run)
        pending = _less_done_before(pending, result)
        if pending.limit_price is None:
            # Without an open exit another try cannot help.
            sent = replace(pending, triggered_at=run.timestamp)
            return sent if self.open_exits.sends(sent) else None
        return self._triggered(replace(pending, triggered_at=None), run)

    def _triggered(self, pending: PendingOrder, run: _FillPass) -> PendingOrder:
        """A stop-limit that triggered, or what a thin bar left of it, is a waiting limit order
        from now on, sent at the close of the bar, so it also gets a limit order's lifetime. The bar
        still ages it once, so it gets one more; a lifetime of 0 has no end."""
        if pending.triggered_at is not None or pending.limit_price is None:
            return _after_offer(pending, run.bar)
        return replace(
            pending,
            triggered_at=run.timestamp,
            ttl_bars=self.default_limit_ttl and self.default_limit_ttl + 1,
            bars_elapsed=0,
            is_marketable=accepted_when_sent(pending.quantity, pending.limit_price, run.bar),
        )

    @staticmethod
    def _claimed_by_stop(order: PendingOrder, run: _FillPass) -> bool:
        """Whether ``order`` would exit units that a stop triggered within this bar could not.
        The bar cannot tell that the limit was reached before the trigger."""
        if run.unfilled_stops * order.quantity <= 0:
            return False
        held = abs(_held(run.portfolio, order.instrument_id))
        return abs(order.quantity) + abs(run.unfilled_stops) > held

    def _fill_limit_on_bar(self, pending: PendingOrder, run: _FillPass) -> None:
        pending = judged_when_sent(pending, run.reference_bar)
        kept = _after_offer(pending, run.bar)
        if self._kept_stale(kept, run, "limit_order_skipped_stale_after_flatten"):
            return
        if not run.adapter.is_simulated and (
            pending.instrument_id in self.open_exits
            or any(
                self._is_out(order) for order in self.orders_for_instrument(pending.instrument_id)
            )
        ):
            # A live exit is out and unfinished.
            run.remaining.append(pending)
            return
        fillable = self._fillable(pending, run.portfolio, close_only=run.close_only)
        if fillable is None:
            run.released.append(pending)
            self._count_unfilled_exit(pending)
            return
        wanted = fillable.quantity
        if run.adapter.is_simulated:
            wanted = _up_to_target(fillable, _held(run.portfolio, pending.instrument_id))
        tradable = self._tradable(pending.instrument_id, wanted, run)
        if tradable == 0 or self._claimed_by_stop(fillable, run):
            run.remaining.append(kept)
            return
        closing = self._is_reduce_only(fillable, run.portfolio)
        offered = replace(fillable, quantity=tradable)
        self._never_offered.discard(pending.order_id)
        result = self._try_fill_limit_result(offered, run, reduce_only=closing)
        if not (result.filled and result.trade):
            if result.declined is OrderDeclineReason.POST_ONLY_WOULD_CROSS:
                self._release_refused(pending, run)
                return
            if self._release_lapsed_entry(pending, result, closing, run):
                return
            if closing and result.declined is not None:
                run.declined_closes[pending.instrument_id] = result.declined
            # Not filled this bar; see `_fill_stop_on_bar` -- TTL expiry can
            # only ever be observed via tick().
            run.remaining.append(kept)
            return
        trade = result.trade
        admitted = self._admit_fill(run.portfolio, trade, run.timestamp, run.adapter, pending)
        if admitted is None:
            release_bar_volume_for(run.adapter, run.bar, trade.quantity)
            self._release_refused(pending, run)
            return
        if admitted.quantity != trade.quantity:
            release_bar_volume_for(run.adapter, run.bar, trade.quantity - admitted.quantity)
        booked = self._apply_pending_metadata(admitted, pending)
        self.limit_order_fills += 1
        run.limit_filled = True
        # A reversal held to its target drops what a thin bar leaves, like any other.
        aim = fillable.target if fillable.target is not None else fillable.signal.value
        if fillable.target is None and fillable.signal.signal_type is SignalType.PROBABILITY:
            aim -= Decimal("0.5")
        reverses = aim * fillable.quantity > 0
        rests = self._can_rest_remainder(
            closing=closing or (wanted != fillable.quantity and not reverses),
            admitted_full=admitted.quantity == trade.quantity,
            simulated=run.adapter.is_simulated,
        )
        run.book(
            pending.order_id,
            booked,
            self._book_fill(kept, fillable, booked, closing=closing, rests=rests),
        )

    def _fill_market_on_bar(
        self,
        pending: PendingOrder,
        run: _FillPass,
        *,
        placed_at: Optional[datetime] = None,
    ) -> None:
        if self._kept_stale(pending, run, "market_order_skipped_stale_after_flatten"):
            return
        fillable = self._fillable(pending, run.portfolio, close_only=run.close_only)
        if fillable is None:
            run.released.append(pending)
            self._count_unfilled_exit(pending)
            return
        if self.market_fill_gate is not None:
            gate_reason = self.market_fill_gate(fillable, run.bar)
            if gate_reason is not None:
                run.remaining.append(pending)
                self._log_gated_market_order(
                    pending, run.bar, gate_reason, bar_trades=run.bar_trades
                )
                return
        tradable = self._tradable(pending.instrument_id, fillable.quantity, run)
        if tradable == 0:
            run.remaining.append(pending)
            return
        closing = self._is_reduce_only(fillable, run.portfolio)
        order_qty = self._market_order_quantity(fillable, tradable, closing=closing, run=run)
        if order_qty is None:
            self._release_refused(pending, run)
            return
        live_close = closing and not run.adapter.is_simulated
        if live_close and self.open_exits.covers(fillable.instrument_id, fillable.quantity, None):
            run.remaining.append(pending)
            return
        self._never_offered.discard(pending.order_id)
        result = run.adapter.try_fill_market_order(
            MarketFillRequest(
                instrument_id=fillable.instrument_id,
                order_id=fillable.order_id,
                quantity=order_qty,
                reduce_only=closing,
                reference_bar=run.reference_bar,
                placed_at=self._placed_at_for(pending, placed_at),
                bar_trades=run.bar_trades,
            ),
            run.bar,
            run.timestamp,
        )
        if live_close:
            self._note_live_close(fillable, result, run)
        pending = self._with_live_offer_deadline(pending, run, closing=closing)
        if not (result.filled and result.trade):
            self._handle_unfilled_market_order(
                pending, result, run, closing=closing, live_close=live_close
            )
            return
        admitted = self._admit_fill(
            run.portfolio, result.trade, run.timestamp, run.adapter, pending
        )
        if admitted is None:
            release_bar_volume_for(run.adapter, run.bar, result.trade.quantity)
            self._release_refused(pending, run)
            return
        if admitted.quantity != result.trade.quantity:
            release_bar_volume_for(run.adapter, run.bar, result.trade.quantity - admitted.quantity)
        booked = self._apply_pending_metadata(admitted, pending)
        self.market_order_fills += 1
        rests = self._can_rest_remainder(
            closing=closing,
            admitted_full=admitted.quantity == result.trade.quantity,
            simulated=run.adapter.is_simulated,
        )
        goes_on = result.market_exit and admitted.quantity == result.trade.quantity
        fill = self._book_fill(pending, fillable, booked, closing=closing, rests=rests or goes_on)
        left = fill.remainder.quantity if goes_on and fill.remainder is not None else fill.dropped
        run.book(pending.order_id, booked, replace(fill, dropped=left))
        if live_close:
            self._send_cleared_stops_again(run)

    def _with_live_offer_deadline(
        self, pending: PendingOrder, run: _FillPass, *, closing: bool
    ) -> PendingOrder:
        """Stamp event-time ``expires_at`` when a live TTL-bounded entry MARKET order is offered.

        Live ``sends_after_decision`` entries start their fill-timeout window when offered to the
        venue (not while waiting in ``_never_offered``), so an unfilled entry returned to the
        queue expires on event time across later sparse bars instead of retrying hours later.
        Closing, reducing, or flipping orders are exempt so exits are never time-expired on
        sparse tape. Anchored to ``primary_bar_delta`` (matching ``ttl_bars``) and taken via
        ``min`` with any existing ``expires_at`` so an earlier offer or ``valid_for`` deadline is
        never extended, including across restarts.
        """
        position = run.portfolio.get_position(pending.instrument_id)
        if (
            run.adapter.is_simulated
            or closing
            or (
                position is not None and self._reduce_only_quantity(pending.quantity, position) != 0
            )
            or not pending.ttl_bars
            or self.open_exits.sends(pending)
        ):
            return pending
        bar_delta = (
            self.primary_bar_delta
            if self.primary_bar_delta is not None
            else FREQUENCY_DELTAS[run.bar.frequency]
        )
        offer_deadline = run.timestamp + pending.ttl_bars * bar_delta
        return replace(
            pending,
            expires_at=(
                offer_deadline
                if pending.expires_at is None
                else min(pending.expires_at, offer_deadline)
            ),
        )

    def _handle_unfilled_market_order(
        self,
        pending: PendingOrder,
        result: FillResult,
        run: _FillPass,
        *,
        closing: bool,
        live_close: bool,
    ) -> None:
        """Dispose of an unfilled market attempt: retire if exhausted, else keep for retry."""
        if self._is_given_up(pending, result):
            run.released.append(pending)
            run.expired_ids.add(pending.order_id)
            self._count_expired(pending)
            self._log_order_expired(
                pending,
                reason="exhausted" if result.declined is None else result.declined.value,
            )
            return
        if self._release_lapsed_entry(pending, result, closing, run):
            return
        if result.declined is OrderDeclineReason.BAR_VOLUME_TAKEN and (
            not self._can_rest_remainder(closing=closing, admitted_full=True, simulated=True)
        ):
            self._release_refused(pending, run)
            return
        if closing and result.declined is not None:
            run.declined_closes[pending.instrument_id] = result.declined
        # Not filled: retry next bar until tick() or expires_at releases it (ttl_bars>0 ->
        # released, never force-closed; ttl_bars=0 -> GTC venues).
        # A fresh signal supersedes this via cancel_for_instrument.
        run.remaining.append(_less_done_before(pending, result))
        if live_close:
            self._send_cleared_stops_again(run)
        if self._will_expire_on_tick(pending, run.bar, bar_trades=run.bar_trades):
            logger.info(
                "market_order_unfilled_at_ttl_limit",
                extra={
                    "order_id": pending.order_id,
                    "instrument_id": pending.instrument_id,
                    "quantity": str(pending.quantity),
                    "bars_elapsed": pending.bars_elapsed,
                    "ttl_bars": pending.ttl_bars,
                },
            )
        else:
            self.market_order_retries += 1
            logger.warning(
                "market_order_unfilled_kept_for_retry",
                extra={
                    "order_id": pending.order_id,
                    "instrument_id": pending.instrument_id,
                    "quantity": str(pending.quantity),
                    "bars_elapsed": pending.bars_elapsed,
                },
            )

    def _send_cleared_stops_again(self, run: _FillPass) -> None:
        """A live market exit ends the waiting limits first, also a stop-limit that this pass
        already looked at. It goes back for what the exit leaves, not one bar later. Only after the
        exit is booked: before that the stop would sell the same units again."""
        waiting = [
            order
            for order in run.remaining
            if order.instrument_id == run.bar.instrument_id
            and order.triggered_at is not None
            and order.limit_price is not None
        ]
        for order in waiting:
            run.remaining.remove(order)
            self._fill_stop_on_bar(order, run)

    def _is_given_up(self, order: PendingOrder, result: FillResult) -> bool:
        """Whether another try cannot help: the policy ended its chase, or the rest of a close is
        less than the venue takes."""
        return result.declined is OrderDeclineReason.EXECUTION_POLICY_CHASE_EXHAUSTED or (
            result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
            and self._partial_history.get(order.order_id) is True
        )

    def _market_order_quantity(
        self,
        fillable: PendingOrder,
        tradable: Decimal,
        *,
        closing: bool,
        run: _FillPass,
    ) -> Optional[Decimal]:
        if (
            self.cash_budgeted_buys
            and isinstance(run.adapter, SimulatedAdapter)
            and not closing
            and tradable > 0
            and fillable.signal.signal_type is SignalType.TARGET_WEIGHT
        ):
            return self._size_cash_budgeted_buy(fillable, run)
        return tradable

    def _size_cash_budgeted_buy(self, fillable: PendingOrder, run: _FillPass) -> Optional[Decimal]:
        """Size a recurring-contribution TARGET_WEIGHT buy to spend available cash at bar open."""
        if not isinstance(run.adapter, SimulatedAdapter):
            return fillable.quantity
        available_cash = run.portfolio.cash
        if available_cash < MIN_MONTHLY_CONTRIBUTION_CASH:
            return None
        weight = min(max(fillable.signal.value, Decimal("0")), Decimal("1"))
        if weight <= 0:
            return None
        peer_weight = sum(
            (
                min(max(order.signal.value, Decimal("0")), Decimal("1"))
                for order in self._orders
                if order.created_bar_timestamp == fillable.created_bar_timestamp
                and order.order_type is SignalOrderType.MARKET
                and order.quantity > 0
                and order.signal.signal_type is SignalType.TARGET_WEIGHT
            ),
            Decimal("0"),
        )
        share = min(Decimal("1"), weight / peer_weight) if peer_weight > 0 else Decimal("1")
        spend_cash = available_cash * share
        if spend_cash < MIN_MONTHLY_CONTRIBUTION_CASH:
            return None
        return run.adapter.quantity_for_cash_budget(fillable.instrument_id, run.bar, spend_cash)

    def _note_live_close(self, close: PendingOrder, result: FillResult, run: _FillPass) -> None:
        """A market close of the whole position is an exit like a stop. One that only shrinks the
        position is the strategy's to size again, and one that an execution policy works with limits
        must never go on as a market order."""
        position = run.portfolio.get_position(close.instrument_id)
        if position is None or position.quantity != -close.quantity or not result.market_exit:
            return
        self.note_exit(
            StopFillRequest(
                close.instrument_id,
                close.order_id,
                close.quantity,
                stop_price=Decimal(str(run.bar.close)),
                limit_price=None,
            ),
            result,
            run.timestamp,
        )

    def note_exit(self, request: StopFillRequest, result: FillResult, at: datetime) -> None:
        """Keep a live exit that did not trade all of ``request``, and why."""
        self.open_exits.note(request, result, at)
        if result.declined is OrderDeclineReason.ZERO_QUANTITY:
            return
        if result.trade is None or result.partial:
            self.stop_declines[request.instrument_id] = (
                result.declined or OrderDeclineReason.STOP_NOT_FILLED
            )

    def _kept_stale(self, pending: PendingOrder, run: _FillPass, event: str) -> bool:
        """Keep a LIMIT/MARKET order queued once an earlier fill in this pass closed the position
        that it would reduce too: filling it now would open the opposite one. A simulated order that
        adds to that position trades whether or not the units before it are gone; at a real venue it
        is sent on the next bar."""
        adds = run.closed * pending.quantity > 0
        if run.closed == 0 or (run.adapter.is_simulated and adds):
            return False
        run.remaining.append(pending)
        logger.warning(
            event,
            extra={
                "order_id": pending.order_id,
                "instrument_id": pending.instrument_id,
                "quantity": str(pending.quantity),
            },
        )
        return True

    def _release_refused(self, pending: PendingOrder, run: _FillPass) -> None:
        """A fill the admission check refused: the order leaves the book unfilled."""
        run.released.append(pending)
        self._count_skipped(pending)
        self._count_unfilled_exit(pending)

    def _release_lapsed_entry(
        self, pending: PendingOrder, result: FillResult, closing: bool, run: _FillPass
    ) -> bool:
        """Release an entry refused by a send-time fence (lapsed lease or unsaved loss-guard
        state): sent on recovery it would act on a stale signal. An order that also closes the
        held position (a flip) stays queued as a closing order, so only its exit part is retried.
        Exits are never released here."""
        if (
            result.declined
            not in (
                OrderDeclineReason.ENGINE_LEASE_UNPROVEN,
                OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED,
            )
            or closing
        ):
            return False
        position = run.portfolio.get_position(pending.instrument_id)
        if position is not None and self._reduce_only_quantity(pending.quantity, position):
            self._closing_order_ids.add(pending.order_id)
            return False
        self._release_refused(pending, run)
        return True

    def _release_flat_stops(
        self,
        remaining: List[PendingOrder],
        run: _FillPass,
        *,
        turned: bool,
    ) -> Tuple[List[PendingOrder], List[PendingOrder]]:
        """Split ``remaining`` into (released, retained): every reduce-only STOP on
        ``run.bar.instrument_id`` is released if that instrument ended the pass flat, by one
        ordering-independent pass. So is the old side's stop when this pass ``turned`` the
        position, and a triggered stop-limit whose position flipped earlier: neither may exit a
        later position. A stop protecting an active waiting entry LIMIT stays."""
        instrument_id = run.bar.instrument_id
        portfolio = run.portfolio
        timestamp = run.timestamp
        adapter = run.adapter
        released: List[PendingOrder] = []
        retained: List[PendingOrder] = []
        held = self.position_basis(instrument_id, portfolio, timestamp).settled_quantity
        waiting_limits = [
            o
            for o in remaining
            if o.instrument_id == instrument_id
            and not o.reduce_only
            and o.order_type is SignalOrderType.LIMIT
        ]
        resting_qty = Decimal("0")
        if not adapter.is_simulated and held != 0:
            resting_qty = sum(
                (
                    o.quantity
                    for o in remaining
                    if o.instrument_id == instrument_id
                    and _is_resting_live_stop(adapter, o)
                    and o.quantity * held < 0
                ),
                Decimal("0"),
            )
        uncovered = max(Decimal("0"), abs(held) - abs(resting_qty))
        for order in remaining:
            if (
                order.instrument_id != instrument_id
                or not order.reduce_only
                or order.order_type != SignalOrderType.STOP
            ):
                retained.append(order)
                continue
            of_other_side = held * order.quantity > 0
            protects_waiting = any(w.quantity * order.quantity < 0 for w in waiting_limits)
            is_resting = _is_resting_live_stop(adapter, order)
            unplaced_live = (
                not adapter.is_simulated
                and order.triggered_at is not None
                and not is_resting
                and not self.open_exits.sends(order)
            )
            if held == 0:
                if (
                    self._has_waiting_market_entry(remaining, order)
                    or (order.triggered_at is None and protects_waiting)
                    or (
                        unplaced_live
                        and protects_waiting
                        and sends_after_decision(adapter)
                        and any(
                            not is_unsent(adapter, w.order_id) and w.quantity * order.quantity < 0
                            for w in waiting_limits
                        )
                    )
                ):
                    retained.append(order)
                else:
                    released.append(order)
            elif of_other_side and (turned or order.triggered_at is not None):
                released.append(order)
            elif unplaced_live and not protects_waiting and uncovered == 0:
                released.append(order)
            else:
                retained.append(order)
        return released, retained

    def try_fill_stops_on_quote(
        self,
        instrument_id: str,
        quote: StopQuote,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> QueueDisposition:
        """Fill resting stops whose trigger this quote has crossed.

        Market and limit orders stay on the sealed-bar path. A stop created at
        ``timestamp`` does not fill on that same instant (the next-bar rule).
        A later quote in the still-open bar does.

        A sell stop (negative quantity) triggers when the bid is at or below
        the trigger. A buy stop triggers when the ask is at or above it. A
        stop-limit that already triggered is offered every later quote. On paper
        one whose market closes is left to the bars (``_only_bars_fill``). The
        fill itself still goes through ``adapter.try_fill_stop_order``. Paper's
        simulated adapter therefore prices the fill from this quote. Live
        submits one reduce-only order; further quotes do not submit again.
        """
        trades: List[Trade] = []
        filled_ids: List[str] = []
        dropped_remainders: Dict[str, Decimal] = {}
        remaining: List[PendingOrder] = []
        refused: List[PendingOrder] = []
        stop_triggered = False

        for pending in self._orders:
            if (
                pending.instrument_id != instrument_id
                or pending.order_type != SignalOrderType.STOP
                or timestamp <= pending.created_bar_timestamp
                or _only_bars_fill(pending, adapter)
                or pending.trigger_price is None
                or self._closed_before_placed(pending, timestamp)
            ):
                remaining.append(pending)
                continue
            position = portfolio.get_position(pending.instrument_id)
            if position is None or position.is_flat:
                remaining.append(pending)
                continue
            observed = quote.ask if pending.quantity > 0 else quote.bid
            if observed is None:
                remaining.append(pending)
                continue
            self._quoted_at[instrument_id] = timestamp
            # A triggered stop-limit is offered every later quote. Live already has its limit order
            # at the venue, which the next finished bar reads back.
            already_resting = _is_resting_live_stop(adapter, pending)
            covered = not already_resting and self.open_exits.covers(
                instrument_id, pending.quantity, pending.limit_price
            )
            if covered or not (
                adapter.is_simulated and pending.limit_price is not None
                if self._is_out(pending)
                else stop_crossed(pending.quantity, pending.trigger_price, observed)
            ):
                remaining.append(pending)
                continue

            quoted = quote_bar(instrument_id, timestamp, observed)
            run = _FillPass(
                quoted,
                timestamp,
                adapter,
                entry_portfolio=portfolio,
                portfolio=portfolio,
                trades=trades,
                remaining=remaining,
                released=refused,
                filled_ids=filled_ids,
                dropped_remainders=dropped_remainders,
            )
            self._apply_quote_stop(pending, observed, run)
            portfolio = run.portfolio
            stop_triggered = stop_triggered or run.stop_triggered

        # A simulated quote that filled nothing did not flatten anything: a stop on a flat
        # instrument still waits there for the buy it was placed with.
        released: List[PendingOrder] = []
        final_retained = list(remaining)
        if trades or not adapter.is_simulated:
            release_run = _FillPass(
                quote_bar(instrument_id, timestamp, quote.bid or quote.ask or Decimal("0")),
                timestamp,
                adapter,
                entry_portfolio=portfolio,
                portfolio=portfolio,
            )
            released, final_retained = self._release_flat_stops(
                remaining, release_run, turned=False
            )
        released = refused + released
        self._keep(final_retained)
        if trades or released or stop_triggered:
            self._rebuild_order_index()
        return QueueDisposition(
            filled=trades,
            released=released,
            retained=final_retained,
            filled_ids=tuple(filled_ids),
            dropped_remainders=dropped_remainders,
        )

    def _apply_quote_stop(
        self,
        pending: PendingOrder,
        observed: Decimal,
        run: _FillPass,
    ) -> None:
        """Try filling one quote-triggered stop and update ``run`` collections in place."""
        adapter = run.adapter
        result, offered, lift_order = self._try_fill_stop(pending, run)
        if lift_order is not None:
            run.remaining.append(lift_order)
            run.stop_triggered = True
        subject = pending if offered is None else offered
        if result is not None and result.filled and result.trade:
            left = (
                self._left_of_stop(subject, result, run)
                if adapter.is_simulated
                else _stop_rest(subject, result.trade, run.portfolio)
            )
            dropped = (
                self._dropped_stop_remainder(subject, left, result)
                if adapter.is_simulated
                else None
            )
            trade = self._apply_pending_metadata(result.trade, subject)
            self.stop_order_fills += 1
            run.book(subject.order_id, trade, _BookedFill(left, dropped))
            self._cap_to_rest_after_stop(subject, trade, adapter, run.portfolio)
            logger.info(
                "tick_stop_triggered",
                extra={
                    "instrument_id": pending.instrument_id,
                    "order_id": subject.order_id,
                    "trigger_price": str(subject.trigger_price),
                    "quote": str(observed),
                    "fill_price": str(trade.price),
                },
            )
            return
        kept = self._after_unfilled_stop(subject, result, run)
        if kept is None:
            run.released.append(pending)
            return
        run.remaining.append(kept)
        run.stop_triggered = run.stop_triggered or kept is not pending

    def expire_due(self, step_end: datetime) -> QueueDisposition:
        """Release every order whose ``expires_at`` is strictly before ``step_end``.

        Called once at the top of each engine step, whichever instrument's bar
        the step carries: a sparse market's order must lapse on the clock, not
        on its own (possibly hours-away) next bar. Event time only.
        An order with ``expires_at=None`` or an active live ``open_exits`` exit
        is never touched.
        The caller owes an adapter cancel for released orders.
        """
        expired: List[PendingOrder] = []
        remaining: List[PendingOrder] = []
        for order in self._orders:
            if (
                order.expires_at is not None
                and step_end > order.expires_at
                and not self.open_exits.sends(order)
            ):
                expired.append(order)
                self._count_skipped(order)
                self._count_expired(order)
                logger.info(
                    "pending_order_expired_valid_for",
                    extra={
                        "order_id": order.order_id,
                        "instrument_id": order.instrument_id,
                        "order_type": order.order_type.value,
                        "expires_at": order.expires_at.isoformat(),
                        "step_end": step_end.isoformat(),
                    },
                )
            else:
                remaining.append(order)
        self._orders = remaining
        if expired:
            for order in expired:
                self._market_bar_partial.pop(order.order_id, None)
            self._rebuild_order_index()
        return QueueDisposition(filled=[], released=expired, retained=remaining)

    def _is_closing_order(self, order_id: str) -> bool:
        """True when ``order_id`` was queued as a close or is a resting partial close."""
        return order_id in self._closing_order_ids or self._partial_history.get(order_id) is True

    def _count_expired(self, order: PendingOrder) -> None:
        if order.order_type is SignalOrderType.STOP:
            return
        if order.reduce_only or self._is_closing_order(order.order_id):
            logger.error(
                "closing_order_expired_unfilled",
                extra={
                    "order_id": order.order_id,
                    "instrument_id": order.instrument_id,
                    "unfilled_quantity": str(order.quantity),
                },
            )
        if not self._count_unfilled_exit(order):
            self.order_lifecycle += OrderLifecycleCounts(expired=1)

    def _count_unfilled_exit(self, order: PendingOrder) -> bool:
        """Book an order leaving the book without being filled whole.

        ``True`` when it was partly filled earlier (counted ``partially_filled``); ``False`` when it
        never filled and the caller books ``expired`` / ``pending_at_end``.
        """
        if self._partial_history.pop(order.order_id, None) is None:
            return False
        self.order_lifecycle += OrderLifecycleCounts(partially_filled=1)
        return True

    def _fillable(
        self, pending: PendingOrder, portfolio: Portfolio, *, close_only: bool = False
    ) -> Optional[PendingOrder]:
        """The order to try this bar, or ``None`` when a closing order has nothing left to close.

        An order that closed a position when it was queued, or a resting remainder of a close, may
        only shrink the position it was closing: it is capped to what is held now, so a position
        another fill, a held venue order or a restart already shrank is never flipped into a
        fresh opposite one. In ``close_only`` mode every non-engine-owned order is capped the same
        way (and an engine-owned top-up is dropped if the dust position is already flat). An order
        whose position is gone is dropped (the caller cancels it at the venue)."""
        if close_only:
            position = portfolio.get_position(pending.instrument_id)
            if pending.order_id in self._engine_owned_order_ids:
                return None if position is None or position.is_flat else pending
        elif not self._is_closing_order(pending.order_id):
            return pending
        quantity = self._closable_units(pending, portfolio)
        if quantity == 0:
            position = portfolio.get_position(pending.instrument_id)
            logger.warning(
                "closing_order_dropped_position_gone",
                extra={
                    "order_id": pending.order_id,
                    "instrument_id": pending.instrument_id,
                    "quantity": str(pending.quantity),
                    "held_quantity": "0" if position is None else str(position.quantity),
                },
            )
            return None
        return pending if quantity == pending.quantity else replace(pending, quantity=quantity)

    def _tradable(self, instrument_id: str, quantity: Decimal, run: _FillPass) -> Decimal:
        """How much of an order a rule of the venue lets trade on this bar. The rule knows the book
        before this pass, not what the pass already closed."""
        closed = sum(
            (trade.quantity for trade in run.trades if trade.quantity * quantity > 0), Decimal("0")
        )
        allowed = self.stop_size(instrument_id, quantity + closed, run.bar)
        if allowed == quantity + closed:
            return quantity
        return allowed - closed if (allowed - closed) * quantity > 0 else Decimal("0")

    def _closable_units(self, order: PendingOrder, portfolio: Portfolio) -> Decimal:
        position = portfolio.get_position(order.instrument_id)
        if position is None:
            return Decimal("0")
        return self._reduce_only_quantity(order.quantity, position)

    def _can_rest_remainder(self, *, closing: bool, admitted_full: bool, simulated: bool) -> bool:
        """Whether an unfilled partial remainder may keep resting in this queue.

        Cash-guard clips (``admitted_full`` False) are never retried. Under REST every partial
        remainder rests. Under DROP only a simulated closing order's remainder rests so exits keep
        working until flat; a live venue owns its order, so there the remainder is dropped here.
        Only a real market exit goes on, as an order of its own (``_fill_market_on_bar``)."""
        if not admitted_full:
            return False
        if self._partial_remainder is PartialRemainderPolicy.REST:
            return True
        return closing and simulated

    def _book_fill(
        self,
        pending: PendingOrder,
        fillable: PendingOrder,
        trade: Trade,
        *,
        closing: bool,
        rests: bool,
    ) -> _BookedFill:
        """Count a MARKET/LIMIT fill and return its resting or dropped remainder, if any.

        ``fillable`` is ``pending`` as tried this bar (a closing remainder capped to the held
        position). The order is finished when ``trade`` fills all of ``fillable`` (or leaves only
        sub-``FLAT_QUANTITY_EPSILON`` closing dust). Otherwise it rests when ``rests`` is True
        and is dropped as a partial fill when ``rests`` is False."""
        unfilled = fillable.quantity - trade.quantity
        if abs(trade.quantity) >= abs(fillable.quantity) or (
            closing and abs(unfilled) < FLAT_QUANTITY_EPSILON
        ):
            self._partial_history.pop(pending.order_id, None)
            self.order_lifecycle += OrderLifecycleCounts(fully_filled=1)
            return _BookedFill()
        if not rests:
            self._partial_history.pop(pending.order_id, None)
            self.order_lifecycle += OrderLifecycleCounts(partially_filled=1)
            return _BookedFill(dropped=unfilled)
        self._partial_history[pending.order_id] = closing or (
            self._partial_history.get(pending.order_id) is True
        )
        return _BookedFill(remainder=replace(pending, quantity=unfilled))

    def _count_skipped(self, order: PendingOrder) -> None:
        if order.order_type == SignalOrderType.LIMIT:
            self.skipped_limit_orders += 1
        elif order.order_type == SignalOrderType.STOP:
            self.skipped_stop_orders += 1

    def _closed_before_placed(self, order: PendingOrder, price_end: datetime) -> bool:
        placed = self._placed.get(order.order_id)
        return placed is not None and price_end <= placed[0]

    def _note_market_bar(
        self,
        pending: PendingOrder,
        bar: Bar,
        timestamp: datetime,
        *,
        bar_trades: Optional[Tuple[BarTrade, ...]] = None,
    ) -> None:
        if pending.order_type is SignalOrderType.MARKET:
            self._market_bar_partial[pending.order_id] = (
                timestamp,
                self._is_bar_partial_for(pending, bar, bar_trades=bar_trades),
            )

    def _log_gated_market_order(
        self,
        pending: PendingOrder,
        bar: Bar,
        gate_reason: str,
        *,
        bar_trades: Optional[Tuple[BarTrade, ...]] = None,
    ) -> None:
        if self._will_expire_on_tick(pending, bar, bar_trades=bar_trades):
            logger.info(
                "market_order_gated_at_ttl_limit",
                extra={
                    "order_id": pending.order_id,
                    "instrument_id": pending.instrument_id,
                    "quantity": str(pending.quantity),
                    "reason": gate_reason,
                    "bars_elapsed": pending.bars_elapsed,
                    "ttl_bars": pending.ttl_bars,
                },
            )
            return
        self.market_order_retries += 1
        logger.warning(
            "market_order_gated_kept_for_retry",
            extra={
                "order_id": pending.order_id,
                "instrument_id": pending.instrument_id,
                "quantity": str(pending.quantity),
                "reason": gate_reason,
            },
        )

    def _is_bar_partial_for(
        self,
        order: PendingOrder,
        bar: Bar,
        *,
        bar_trades: Optional[Tuple[BarTrade, ...]] = None,
    ) -> bool:
        if order.order_type is not SignalOrderType.MARKET:
            return False
        if self.bar_trades_source is not None and bar_trades is None:
            return False
        placed = self._placed.get(order.order_id)
        return placed is not None and bar.timestamp < placed[0] < bar.end_ts

    def _is_partial_placement_bar(self, order: PendingOrder, at: Optional[datetime]) -> bool:
        if order.order_type is not SignalOrderType.MARKET:
            return False
        recorded = self._market_bar_partial.get(order.order_id)
        if recorded is not None:
            recorded_ts, is_partial = recorded
            if at is None:
                self._market_bar_partial.pop(order.order_id, None)
                return is_partial
            if at <= recorded_ts:
                return is_partial
            self._market_bar_partial.pop(order.order_id, None)
        placed = self._placed.get(order.order_id)
        if at is None or placed is None or self.primary_bar_delta is None:
            return False
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError(f"tick timestamp must be timezone-aware, got {at!r}")
        placed_at = placed[0]
        if placed_at.tzinfo is None or placed_at.utcoffset() is None:
            raise ValueError(f"placed_at must be timezone-aware, got {placed_at!r}")
        at_utc = at.astimezone(timezone.utc)
        placed_utc = placed_at.astimezone(timezone.utc)
        return at_utc - self.primary_bar_delta < placed_utc < at_utc

    def _will_expire_on_tick(
        self,
        order: PendingOrder,
        bar: Bar,
        *,
        bar_trades: Optional[Tuple[BarTrade, ...]] = None,
    ) -> bool:
        if (
            order.ttl_bars is None
            or order.ttl_bars == 0
            or self.open_exits.sends(order)
            or order.order_id in self._never_offered
            or order.order_id in self._unanswered_stops
            or self._is_bar_partial_for(order, bar, bar_trades=bar_trades)
        ):
            return False
        return order.bars_elapsed + 1 >= order.ttl_bars

    def _log_order_expired(
        self,
        order: PendingOrder,
        *,
        reason: str,
        expires_at: Optional[datetime] = None,
    ) -> None:
        extra: Dict[str, Union[str, int, None]] = {
            "order_id": order.order_id,
            "instrument_id": order.instrument_id,
            "order_type": order.order_type.value,
            "quantity": str(order.quantity),
            "limit_price": None if order.limit_price is None else str(order.limit_price),
            "ttl_bars": order.ttl_bars,
            "bars_elapsed": order.bars_elapsed,
            "reason": reason,
        }
        if expires_at is not None:
            extra["expires_at"] = expires_at.isoformat()
        logger.warning("pending_order_expired", extra=extra)

    def tick(
        self, instrument_id: Optional[str] = None, at: Optional[datetime] = None
    ) -> QueueDisposition:
        """Age pending orders by one bar and remove expired ones.

        Pass ``instrument_id`` to tick only its orders, so instruments sharing a timestamp do not
        double-count elapsed bars.
        """
        expired: List[PendingOrder] = []
        remaining: List[PendingOrder] = []

        for order in self._orders:
            if instrument_id is not None and order.instrument_id != instrument_id:
                remaining.append(order)
                continue
            if at is not None and (
                at <= order.created_bar_timestamp or self._closed_before_placed(order, at)
            ):
                remaining.append(order)
                continue
            if (
                self.open_exits.sends(order)
                or order.order_id in self._never_offered
                or order.order_id in self._unanswered_stops
                or self._is_partial_placement_bar(order, at)
            ):
                remaining.append(order)
                continue
            order = replace(order, bars_elapsed=order.bars_elapsed + 1)
            if order.is_expired:
                expired.append(order)
                self._count_expired(order)
                if order.order_type == SignalOrderType.LIMIT:
                    self.skipped_limit_orders += 1
                elif order.order_type == SignalOrderType.STOP:
                    self.skipped_stop_orders += 1
                self._log_order_expired(order, reason="ttl_exhausted")
            else:
                remaining.append(order)

        self._orders = remaining
        retained_ids = {order.order_id for order in remaining}
        self._never_offered &= retained_ids
        if self._market_bar_partial:
            self._market_bar_partial = {
                order_id: entry
                for order_id, entry in self._market_bar_partial.items()
                if order_id in retained_ids
            }
        if expired or self._orders:
            self._rebuild_order_index()
        return QueueDisposition(filled=[], released=expired, retained=remaining)

    def cancel_for_instrument(
        self,
        instrument_id: str,
        order_type: Optional[SignalOrderType] = None,
        direction_positive: Optional[bool] = None,
        order_filter: Optional[Callable[[PendingOrder], bool]] = None,
    ) -> QueueDisposition:
        """Cancel an instrument's pending orders, filtered by type, direction or predicate.

        Returns a :class:`QueueDisposition` with the cancelled orders as ``released``. The caller
        must NOT also route them through ``_cancel_expired_orders``:
        ``_cancel_pending_orders_for_instrument`` already confirms the adapter cancel (via
        ``find_for_cancel``) BEFORE calling this.
        """
        cancelled = self.find_for_cancel(
            instrument_id, order_type, direction_positive, order_filter
        )
        if cancelled:
            self._orders = [
                o
                for o in self._orders
                if not book.matches_cancel(o, instrument_id, order_type, direction_positive)
                or (order_filter is not None and not order_filter(o))
            ]
            inst_orders = [o for o in self._orders if o.instrument_id == instrument_id]
            if inst_orders:
                self._by_instrument[instrument_id] = inst_orders
            else:
                self._by_instrument.pop(instrument_id, None)
            self._note_instrument_change(instrument_id)
            for order in cancelled:
                if order.order_type is SignalOrderType.STOP:
                    self._stop_count -= 1
                self._market_bar_partial.pop(order.order_id, None)
                self._count_unfilled_exit(order)
        return QueueDisposition(filled=[], released=cancelled, retained=self._orders)

    def find_for_cancel(
        self,
        instrument_id: str,
        order_type: Optional[SignalOrderType] = None,
        direction_positive: Optional[bool] = None,
        order_filter: Optional[Callable[[PendingOrder], bool]] = None,
    ) -> List[PendingOrder]:
        """Return pending orders matching cancel criteria without mutating state."""
        return book.find_for_cancel(
            self._orders, instrument_id, order_type, direction_positive, order_filter
        )

    def in_flight_market_quantities(self, *, excluding_instrument: str) -> Dict[str, Decimal]:
        """See :func:`pending_order_book.in_flight_market_quantities`."""
        return book.in_flight_market_quantities(
            self._orders, excluding_instrument=excluding_instrument
        )

    def in_flight_limit_entries(
        self, *, excluding_instrument: str
    ) -> Dict[str, Tuple[Decimal, Decimal]]:
        """See :func:`pending_order_book.in_flight_limit_entries`."""
        return book.in_flight_limit_entries(self._orders, excluding_instrument=excluding_instrument)

    def _admit_fill(
        self,
        portfolio: Portfolio,
        trade: Trade,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        pending: PendingOrder,
    ) -> Optional[Trade]:
        """The trade to book for ``trade`` under the fill-time no-short and cash guards, or
        ``None`` when refused.

        When ``allow_short`` is False (simulated fills), any sell that would take the settled
        position below zero is refused (if flat or already short) or capped to close the held
        long to flat (fees apportioned by quantity).

        A sign flip is split here: the closing portion (the held quantity) always fills, and only
        the opening portion is cash-checked, against the book after the close. If the opening
        portion passes, the original trade is returned whole; if it does not, the closing portion
        alone is returned (fees apportioned by quantity) and the opening portion is dropped."""
        held = portfolio.get_position(trade.instrument_id)
        if not self._allow_short and adapter.is_simulated and trade.quantity < 0:
            held_qty = Decimal("0") if held is None else held.quantity
            if held_qty + trade.quantity < 0:
                if held_qty <= 0:
                    logger.warning(
                        "fill_rejected_short_not_allowed",
                        extra={
                            "instrument_id": trade.instrument_id,
                            "quantity": str(trade.quantity),
                            "held_quantity": str(held_qty),
                        },
                    )
                    return None
                share = held_qty / abs(trade.quantity)
                closing = replace(trade, quantity=-held_qty, fees=trade.fees * share)
                logger.warning(
                    "fill_clipped_to_close_short_not_allowed",
                    extra={
                        "instrument_id": trade.instrument_id,
                        "requested_quantity": str(trade.quantity),
                        "closing_quantity": str(closing.quantity),
                        "held_quantity": str(held_qty),
                    },
                )
                trade = closing
        is_flip = (
            held is not None
            and held.quantity * trade.quantity < 0
            and abs(trade.quantity) > abs(held.quantity)
            and (self._reject_overdrawing_fills or self.max_gross_leverage is not None)
            and adapter.is_simulated
        )
        if not is_flip:
            return self._admit_non_flip_fill(portfolio, trade, timestamp, adapter, pending)
        assert held is not None
        share = abs(held.quantity) / abs(trade.quantity)
        closing = replace(trade, quantity=-held.quantity, fees=trade.fees * share)
        opening = replace(
            trade, quantity=trade.quantity + held.quantity, fees=trade.fees - closing.fees
        )
        after_close = apply_trade(portfolio, closing, timestamp)
        admitted_opening = self._admit_non_flip_fill(
            after_close, opening, timestamp, adapter, pending
        )
        if admitted_opening is opening:
            return trade
        if admitted_opening is not None:
            return replace(
                trade,
                quantity=closing.quantity + admitted_opening.quantity,
                fees=closing.fees + admitted_opening.fees,
                ordered_quantity=trade.ordered_quantity or trade.quantity,
            )
        logger.warning(
            "flip_opening_portion_refused_closing_portion_filled",
            extra={
                "instrument_id": trade.instrument_id,
                "closing_quantity": str(closing.quantity),
                "refused_opening_quantity": str(opening.quantity),
            },
        )
        return closing

    def _admit_non_flip_fill(
        self,
        portfolio: Portfolio,
        trade: Trade,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        pending: PendingOrder,
    ) -> Optional[Trade]:
        """The cash guard, then the gross room for what the cash left."""
        admitted = self._admit_for_cash(portfolio, trade, timestamp, adapter, pending)
        if admitted is None:
            return None
        return self._admit_gross_leverage(portfolio, admitted, timestamp, adapter, pending)

    def _admit_gross_leverage(
        self,
        portfolio: Portfolio,
        trade: Trade,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        pending: PendingOrder,
    ) -> Optional[Trade]:
        """Keep a simulated opening/adding fill within ``max_gross_leverage`` of equity.

        Reductions (flips already split) and engine-owned top-ups are exempt. When an exit
        queued in the same step did not fill, an opening is cut to the remaining gross room
        that is really there, or refused when what fits is below the venue minimum / lot."""
        limit = self.max_gross_leverage
        if (
            limit is None
            or not adapter.is_simulated
            or pending.order_id in self._engine_owned_order_ids
        ):
            return trade
        held = portfolio.get_position(trade.instrument_id)
        if (
            held is not None
            and held.quantity * trade.quantity < 0
            and abs(trade.quantity) <= abs(held.quantity)
        ):
            return trade
        after = apply_trade(portfolio, trade, timestamp)
        gross_after = _portfolio_gross(after)
        if gross_after <= limit * after.total_equity:
            return trade
        binary = is_binary_prediction_instrument(trade.instrument_id)
        open_unit = exposure_unit(trade.quantity, trade.price, binary)
        abs_qty = abs(trade.quantity)
        base_gross = gross_after - abs_qty * open_unit
        base_equity = after.total_equity + trade.fees
        room = limit * base_equity - base_gross
        fee_per_unit = trade.fees / abs_qty if abs_qty > 0 else Decimal("0")
        denom = open_unit + limit * fee_per_unit
        if room > 0 and denom > 0:
            raw_size = (room / denom).quantize(CUT_BUY_STEP, rounding=ROUND_DOWN)
            size = self.cut_buy_size(trade.instrument_id, raw_size)
            if size > 0 and size * open_unit >= MIN_CUT_BUY_NOTIONAL:
                signed_size = size if trade.quantity > 0 else -size
                logger.warning(
                    "fill_cut_to_gross_leverage",
                    extra={
                        "instrument_id": trade.instrument_id,
                        "quantity": str(trade.quantity),
                        "cut_quantity": str(signed_size),
                        "price": str(trade.price),
                        "gross_before": str(base_gross),
                        "equity": str(base_equity),
                        "max_gross_leverage": str(limit),
                    },
                )
                return replace(
                    trade,
                    quantity=signed_size,
                    fees=trade.fees * size / abs_qty,
                    ordered_quantity=trade.ordered_quantity or trade.quantity,
                )
        logger.warning(
            "fill_rejected_would_exceed_gross_leverage",
            extra={
                "instrument_id": trade.instrument_id,
                "quantity": str(trade.quantity),
                "price": str(trade.price),
                "gross_before": str(base_gross),
                "equity": str(base_equity),
                "max_gross_leverage": str(limit),
            },
        )
        return None

    def _cut_to_cash(
        self, portfolio: Portfolio, trade: Trade, cash_after: Decimal, timestamp: datetime
    ) -> Optional[Trade]:
        """The part of an overdrawing BUY that ``portfolio``'s cash covers, fees included, or
        None (noted as refused) for a sale or when that part is below what the venue accepts."""
        if trade.quantity > 0 and portfolio.cash > 0:
            unit_cost = (portfolio.cash - cash_after) / trade.quantity
            size = self.cut_buy_size(
                trade.instrument_id,
                (portfolio.cash / unit_cost).quantize(CUT_BUY_STEP, rounding=ROUND_DOWN),
            )
            if size * trade.price >= MIN_CUT_BUY_NOTIONAL:
                logger.warning(
                    "fill_cut_to_cash",
                    extra={
                        "instrument_id": trade.instrument_id,
                        "quantity": str(trade.quantity),
                        "cut_quantity": str(size),
                        "price": str(trade.price),
                        "cash": str(portfolio.cash),
                    },
                )
                return replace(
                    trade,
                    quantity=size,
                    fees=trade.fees * size / trade.quantity,
                    ordered_quantity=trade.ordered_quantity or trade.quantity,
                )
        logger.warning(
            "fill_rejected_would_overdraw_cash",
            extra={
                "instrument_id": trade.instrument_id,
                "quantity": str(trade.quantity),
                "price": str(trade.price),
                "cash_before": str(portfolio.cash),
            },
        )
        self._note_cash_refusal(trade.instrument_id, timestamp)
        return None

    def _opens_with_a_buy(self, order: PendingOrder, portfolio: Portfolio) -> bool:
        return (
            order.quantity > 0
            and _held(portfolio, order.instrument_id) >= 0
            and not self._is_reduce_only(order, portfolio)
        )

    def opening_buys_last(self, bars: Sequence[Bar], portfolio: Portfolio) -> List[Bar]:
        """The step's bars in the order their orders fill: first every instrument with a pure
        reduction (or no active opening order), then the short openings and short-turning buys,
        then the opening buys, both by their earliest queued order (oldest first, and within one
        decision the order the strategy listed them). A far limit order that this bar does not
        reach does not change an instrument's place."""
        bars_by_inst = {bar.instrument_id: bar for bar in bars}
        has_reduction: set[str] = set()
        first_sale: Dict[str, int] = {}
        first_buy: Dict[str, int] = {}
        for index, order in enumerate(self._orders):
            if order.order_type is SignalOrderType.STOP:
                continue
            bar = bars_by_inst.get(order.instrument_id)
            if bar is not None and not _limit_reaches_bar(order, bar):
                continue
            if self._is_reduce_only(order, portfolio):
                has_reduction.add(order.instrument_id)
                continue
            first = first_buy if self._opens_with_a_buy(order, portfolio) else first_sale
            first.setdefault(order.instrument_id, index)

        def turn(bar: Bar) -> Tuple[int, int]:
            if bar.instrument_id in has_reduction:
                return 0, 0
            if bar.instrument_id in first_sale:
                return 1, first_sale[bar.instrument_id]
            if bar.instrument_id in first_buy:
                return 2, first_buy[bar.instrument_id]
            return 0, 0

        return sorted(bars, key=turn)

    def _admit_for_cash(
        self,
        portfolio: Portfolio,
        trade: Trade,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        pending: PendingOrder,
    ) -> Optional[Trade]:
        """Admit a simulated ``trade`` under the fully-collateralized cash guard, cut an
        overdrawing BUY to what cash covers, or return ``None`` (noting the refusal once).

        Fills that add cash never overdraw, and a fill that reduces an existing position is
        never refused (a sign flip is split by ``_admit_fill`` before this runs). The
        engine-owned sub-minimum top-up BUY (an order id registered via ``mark_engine_owned``)
        is exempt: it is one venue-minimum lot, bounded by ``max_topup_cost_usd``, and sold
        immediately after; refusing it would strand the dust position the exit exists to clear."""
        if not self._reject_overdrawing_fills or not adapter.is_simulated:
            return trade
        if pending.order_id in self._engine_owned_order_ids:
            return trade
        held = portfolio.get_position(trade.instrument_id)
        if (
            held is not None
            and held.quantity * trade.quantity < 0
            and abs(trade.quantity) <= abs(held.quantity)
        ):
            return trade
        cash_after = apply_trade(portfolio, trade, timestamp).cash
        if is_binary_prediction_instrument(trade.instrument_id):
            # A binary short adds cash (the sale proceeds) but owes the full share count if
            # YES settles at 1: refuse a fill that grows the short past what cash can cover.
            held_quantity = Decimal("0") if held is None else held.quantity
            short_after = -(held_quantity + trade.quantity)
            if trade.quantity < 0 and short_after > 0 and cash_after - short_after < 0:
                logger.warning(
                    "fill_rejected_short_binary_worst_case",
                    extra={
                        "instrument_id": trade.instrument_id,
                        "quantity": str(trade.quantity),
                        "price": str(trade.price),
                        "cash_after": str(cash_after),
                        "worst_case_cash": str(cash_after - short_after),
                    },
                )
                self._note_cash_refusal(trade.instrument_id, timestamp)
                return None
        if not (cash_after < 0 and cash_after < portfolio.cash):
            return trade
        return self._cut_to_cash(portfolio, trade, cash_after, timestamp)

    def refuse_unsent_for_cash(self, instrument_id: str, decided_at: datetime) -> None:
        """Count an order refused when it was decided: it never entered the queue."""
        self.order_lifecycle += OrderLifecycleCounts(submitted=1)
        self._note_cash_refusal(instrument_id, decided_at)

    def _note_cash_refusal(self, instrument_id: str, refused_at: datetime) -> None:
        self._cash_refusals.setdefault(instrument_id, []).append(refused_at)
        self.order_lifecycle += OrderLifecycleCounts(refused_for_cash=1)

    def note_stop_limit_submitted(self, count: int = 1) -> None:
        """Count protective stop-limit orders armed outside the pending queue."""
        if count < 0:
            raise ValueError("stop_limit_submitted count must be >= 0")
        if count > 0:
            self.order_lifecycle += OrderLifecycleCounts(stop_limit_submitted=count)

    def cash_refusals(self) -> Tuple[ConstraintAdjustment, ...]:
        """One result warning per instrument with orders refused because cash did not cover
        them, when decided or at the fill price: how many, and on which days."""
        return tuple(
            _cash_refusal_warning(instrument_id, times)
            for instrument_id, times in sorted(self._cash_refusals.items())
        )

    def position_basis(
        self,
        instrument_id: str,
        portfolio: Portfolio,
        as_of: datetime,
        *,
        exclude_predicates: Sequence[Tuple[SignalOrderType, Optional[bool]]] = (),
    ) -> PositionBasis:
        """See :func:`pending_order_book.position_basis`."""
        return book.position_basis(
            self._orders,
            instrument_id,
            portfolio,
            as_of,
            exclude_predicates=exclude_predicates,
        )

    def expire_all(self) -> QueueDisposition:
        """Expire all remaining orders (called at end of backtest).

        The caller must route released orders through the adapter's cancel path.
        """
        expired = list(self._orders)
        never_filled = 0
        for order in expired:
            if order.order_type is not SignalOrderType.STOP and not self._count_unfilled_exit(
                order
            ):
                never_filled += 1
        self.order_lifecycle += OrderLifecycleCounts(pending_at_end=never_filled)
        for order in self._orders:
            if order.order_type == SignalOrderType.STOP:
                self.skipped_stop_orders += 1
            elif order.order_type == SignalOrderType.LIMIT:
                self.skipped_limit_orders += 1
            logger.debug(
                "PendingOrder expired via expire_all: id=%s inst=%s type=%s "
                "qty=%s price=%s ttl_bars=%s bars_elapsed=%s",
                order.order_id,
                order.instrument_id,
                order.order_type.value,
                order.quantity,
                order.limit_price,
                order.ttl_bars,
                order.bars_elapsed,
            )
        self._orders = []
        self._market_bar_partial.clear()
        self._rebuild_order_index()
        return QueueDisposition(filled=[], released=expired, retained=[])

    def export_checkpoint_state(
        self, decided_exits: Sequence[PendingOrder] = ()
    ) -> dict[str, object]:
        """``decided_exits`` are written as closing orders ahead of the queued ones."""
        # An open exit is not saved, and a stop-limit read back would count as one that rests at
        # the venue.
        orders = [
            order
            for order in self._orders
            if order.limit_price is None or not self.open_exits.sends(order)
        ]
        saved_ids = {order.order_id for order in orders}
        state: dict[str, object] = {
            "schema_version": PENDING_ORDERS_CHECKPOINT_WRITE_VERSION,
            "default_limit_ttl": self.default_limit_ttl,
            "orders": encode_checkpoint_value(
                [self._as_saved(order) for order in (*decided_exits, *orders)]
            ),
            "limit_order_fills": self.limit_order_fills,
            "skipped_limit_orders": self.skipped_limit_orders,
            "stop_order_fills": self.stop_order_fills,
            "skipped_stop_orders": self.skipped_stop_orders,
            "market_order_fills": self.market_order_fills,
            "market_order_retries": self.market_order_retries,
        }
        history = {i: closed for i, closed in self._partial_history.items() if i in saved_ids}
        if history:
            state[PENDING_ORDERS_PARTIAL_HISTORY_KEY] = history
        closing = (self._closing_order_ids & saved_ids) | {o.order_id for o in decided_exits}
        # A waiting stop-limit is saved as a limit order, which only this list keeps from opening
        # the opposite position on an image that does not know it was a stop.
        closing |= {order.order_id for order in orders if order.triggered_at is not None}
        if closing:
            state[PENDING_ORDERS_CLOSING_KEY] = sorted(closing)
        return state

    def _as_saved(self, order: PendingOrder) -> PendingOrder:
        """A plain stop keeps ``triggered_at`` only while its answer is missing. Of another that was
        sent, the signal says MARKET: its next order needs a new venue id."""
        if order.signal_bar_price is not None:
            order = replace(order, signal_bar_price=None)
        if order.order_type is not SignalOrderType.STOP or order.limit_price is not None:
            return _as_saved(order)
        if order.triggered_at is None or order.order_id in self._unanswered_stops:
            return order
        if self.open_exits.unclear(order):
            return order
        return replace(
            order,
            signal=replace(order.signal, order_type=SignalOrderType.MARKET),
            created_bar_timestamp=order.triggered_at,
            triggered_at=None,
        )

    def restore_checkpoint_state(self, state: Mapping[str, object]) -> None:

        expected = {
            "schema_version",
            "default_limit_ttl",
            "orders",
            "limit_order_fills",
            "skipped_limit_orders",
            "stop_order_fills",
            "skipped_stop_orders",
            "market_order_fills",
            "market_order_retries",
        }
        optional = {PENDING_ORDERS_PARTIAL_HISTORY_KEY, PENDING_ORDERS_CLOSING_KEY}
        if set(state) - optional != expected:
            raise ValueError("PendingOrderQueue checkpoint fields do not match schema")
        version = state["schema_version"]
        if version not in PENDING_ORDERS_CHECKPOINT_READ_VERSIONS:
            raise StateCorruptionError(
                f"PendingOrderQueue checkpoint has schema_version {version!r}; this image "
                f"reads {sorted(PENDING_ORDERS_CHECKPOINT_READ_VERSIONS)} and writes "
                f"{PENDING_ORDERS_CHECKPOINT_WRITE_VERSION}. {PENDING_ORDERS_CHECKPOINT_REMEDY}"
            )
        encoded_orders = state["orders"]
        if version == _UPGRADED_ON_READ_VERSION:
            encoded_orders = _upgrade_v2_orders(encoded_orders)
        if state["default_limit_ttl"] != self.default_limit_ttl:
            raise ValueError("PendingOrderQueue default_limit_ttl mismatch")
        orders = decode_checkpoint_value(encoded_orders)
        if not isinstance(orders, list) or not all(
            isinstance(item, PendingOrder) for item in orders
        ):
            raise ValueError("invalid PendingOrderQueue orders")
        history = state.get(PENDING_ORDERS_PARTIAL_HISTORY_KEY, {})
        if not isinstance(history, dict) or not all(
            isinstance(key, str) and isinstance(value, bool) for key, value in history.items()
        ):
            raise ValueError("invalid PendingOrderQueue partial_history")
        orphans = sorted(set(history) - {order.order_id for order in orders})
        if orphans:
            raise ValueError(
                f"PendingOrderQueue partial_history names orders that are not pending: {orphans}; "
                "the checkpoint is corrupt, restore it from the previous snapshot"
            )
        closing = state.get(PENDING_ORDERS_CLOSING_KEY, [])
        if not isinstance(closing, list) or not all(isinstance(item, str) for item in closing):
            raise ValueError("invalid PendingOrderQueue closing_order_ids")
        closing_orphans = sorted(set(closing) - {order.order_id for order in orders})
        if closing_orphans:
            raise ValueError(
                f"PendingOrderQueue closing_order_ids names orders that are not pending: "
                f"{closing_orphans}; the checkpoint is corrupt, restore it from the previous "
                "snapshot"
            )
        self._orders = [_from_saved(order) for order in orders]
        self._unanswered_stops = {
            order.order_id
            for order in orders
            if order.order_type is SignalOrderType.STOP and order.triggered_at is not None
        }
        self._rebuild_order_index()
        self._partial_history = dict(history)
        self._closing_order_ids = set(closing)
        self._market_bar_partial.clear()
        for name in expected - {"schema_version", "default_limit_ttl", "orders"}:
            value = state[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid PendingOrderQueue counter {name}")
            setattr(self, name, value)

    def take_decided_exits(self) -> List[PendingOrder]:
        """Remove and return the protective exits a restored book holds as orders."""
        taken = [o for o in self._orders if o.order_id.startswith(PROTECTIVE_STOP_ORDER_ID_PREFIX)]
        if taken:
            self._orders = [o for o in self._orders if o not in taken]
            self._rebuild_order_index()
            for order in taken:
                self._partial_history.pop(order.order_id, None)
                self._market_bar_partial.pop(order.order_id, None)
        return taken

    def _all_active_orders(self, run: _FillPass) -> List[PendingOrder]:
        by_id: Dict[str, PendingOrder] = {o.order_id: o for o in self._orders}
        for order in run.remaining:
            by_id[order.order_id] = order
        for ended_id in run.ended_stops:
            by_id.pop(ended_id, None)
        return list(by_id.values())

    def _offer_triggered_in_pass(self, run: _FillPass) -> None:
        """Offer live stops that can cover units a limit fill just added in this pass."""
        candidates = [
            o
            for o in run.remaining
            if o.instrument_id == run.bar.instrument_id
            and o.order_type is SignalOrderType.STOP
            and o.order_id not in run.ended_stops
            and not _is_resting_live_stop(run.adapter, o)
            and (o.triggered_at is not None or self._live_stop_due(o, run.bar))
        ]
        if not candidates:
            return
        candidate_ids = {o.order_id for o in candidates}
        run.remaining = [o for o in run.remaining if o.order_id not in candidate_ids]
        for pending in candidates:
            self._fill_stop_on_bar(pending, run, check_due=pending.triggered_at is None)

    def offer_triggered_stops(
        self,
        instrument_ids: set[str],
        bar_for: Callable[[str], Optional[Bar]],
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> QueueDisposition:
        """Offer unplaced triggered live stops (e.g. a split raise) after a limit fill."""
        if adapter.is_simulated or not instrument_ids:
            return QueueDisposition(filled=[], released=[], retained=list(self._orders))
        all_trades: List[Trade] = []
        all_filled_ids: List[str] = []
        all_released: List[PendingOrder] = []
        stop_triggered = False
        for instrument_id in sorted(instrument_ids):
            targets = [
                o
                for o in self._orders
                if o.instrument_id == instrument_id
                and o.order_type is SignalOrderType.STOP
                and o.triggered_at is not None
                and not _is_resting_live_stop(adapter, o)
                and not self.open_exits.covers(o.instrument_id, o.quantity, o.limit_price)
            ]
            if not targets:
                continue
            bar = bar_for(instrument_id)
            if bar is None:
                continue
            target_ids = {o.order_id for o in targets}
            run = _FillPass(
                bar,
                timestamp,
                adapter,
                entry_portfolio=portfolio,
                portfolio=portfolio,
                remaining=[o for o in self._orders if o.order_id not in target_ids],
            )
            for pending in targets:
                self._fill_stop_on_bar(pending, run, check_due=False)
            disposition = self._finish(run, release_flat_stops=True)
            portfolio = run.portfolio
            all_trades.extend(disposition.filled)
            all_filled_ids.extend(disposition.filled_ids)
            all_released.extend(disposition.released)
            stop_triggered = stop_triggered or bool(disposition.released or disposition.filled)
        if all_trades or all_released or stop_triggered:
            self._rebuild_order_index()
        return QueueDisposition(
            filled=all_trades,
            released=all_released,
            retained=list(self._orders),
            filled_ids=tuple(all_filled_ids),
        )

    def _uncovered_stop_position(
        self,
        pending: PendingOrder,
        run: _FillPass,
        pos_qty: Decimal,
        active: Sequence[PendingOrder],
    ) -> Optional[Decimal]:
        """Signed quantity of ``pos_qty`` not yet covered by other resting live stops."""
        if run.adapter.is_simulated:
            return pos_qty
        other_resting = sum(
            (
                o.quantity
                for o in active
                if o.order_id != pending.order_id
                and o.instrument_id == pending.instrument_id
                and o.order_type is SignalOrderType.STOP
                and o.triggered_at is not None
                and o.quantity * pending.quantity > 0
                and (_is_resting_live_stop(run.adapter, o) or o.order_id in run.rested_stops)
            ),
            Decimal("0"),
        )
        if other_resting == 0:
            return pos_qty
        net = pos_qty + other_resting
        return net if net * pos_qty > 0 else None

    def _try_fill_stop(
        self, pending: PendingOrder, run: _FillPass
    ) -> Tuple[Optional[FillResult], Optional[PendingOrder], Optional[PendingOrder]]:
        """Offer a stop to the adapter; returns ``(result, offered_order, lift_order)``.

        In live, a stop sized for held units plus waiting entry limits offers only what is held
        and uncovered by already-resting stops; any remainder for waiting limits stays as
        ``lift_order`` and is placed when those limits fill.
        """
        position = run.portfolio.get_position(pending.instrument_id)
        if position is None or position.is_flat:
            if not run.adapter.is_simulated:
                return None, None, None  # Position already closed
            # A stop-limit that the bar triggered before the engine's stop sold still covers an
            # entry after it.
            triggered = run.turn is BarTurn.STOP and run.engine_stop is not None
            return (
                FillResult(
                    filled=False, stop_triggered=triggered and _reached_by_bar(pending, run.bar)
                ),
                None,
                None,
            )

        trigger_price = pending.trigger_price
        if trigger_price is None:
            return None, None, None

        already_resting = _is_resting_live_stop(run.adapter, pending)
        active = self._all_active_orders(run) if not run.adapter.is_simulated else ()
        net_qty = self._uncovered_stop_position(pending, run, position.quantity, active)
        if net_qty is None:
            return (
                FillResult(filled=False, stop_triggered=pending.triggered_at is not None),
                None,
                None,
            )

        # Cap quantity to current uncovered position (never send > held to the exchange)
        fill_qty = self._reduce_only_quantity(pending.quantity, replace(position, quantity=net_qty))
        if fill_qty == 0:
            return None, None, None

        lift_order: Optional[PendingOrder] = None
        offered = pending
        if not run.adapter.is_simulated and abs(fill_qty) < abs(pending.quantity):
            excess = pending.quantity - fill_qty
            if abs(excess) >= FLAT_QUANTITY_EPSILON:
                lift_id = _next_lift_order_id(active, pending.order_id)
                lift_ttl = (
                    self.default_limit_ttl and self.default_limit_ttl + 1
                    if pending.limit_price is not None and pending.triggered_at is None
                    else pending.ttl_bars
                )
                lift_elapsed = (
                    0
                    if pending.limit_price is not None and pending.triggered_at is None
                    else pending.bars_elapsed
                )
                lift_order = replace(
                    pending,
                    order_id=lift_id,
                    quantity=excess,
                    triggered_at=pending.triggered_at or run.timestamp,
                    ttl_bars=lift_ttl,
                    bars_elapsed=lift_elapsed,
                )
            offered = replace(pending, quantity=fill_qty)

        allowed = self._tradable(pending.instrument_id, fill_qty, run)
        if allowed == 0:
            return (
                FillResult(filled=False, stop_triggered=_reached_by_bar(pending, run.bar)),
                offered,
                lift_order,
            )

        limit_price = pending.limit_price
        request = StopFillRequest(
            instrument_id=pending.instrument_id,
            order_id=pending.order_id,
            quantity=allowed,
            stop_price=trigger_price,
            limit_price=limit_price,
            triggered_at=pending.triggered_at,
            reference_bar=run.reference_bar,
            is_marketable=pending.is_marketable is True,
        )
        result = run.adapter.try_fill_stop_order(request, run.bar, run.timestamp)
        if not run.adapter.is_simulated:
            keep_existing = already_resting and (
                result.filled or (result.stop_triggered and result.blocked_by is None)
            )
            if not keep_existing:
                self.note_exit(request, result, run.timestamp)
            if limit_price is not None and not result.filled and result.stop_triggered:
                run.rested_stops.add(pending.order_id)
        if allowed == fill_qty or not result.filled:
            return result, offered, lift_order
        return (
            replace(result, remaining_quantity=result.remaining_quantity + fill_qty - allowed),
            offered,
            lift_order,
        )

    @staticmethod
    def _apply_pending_metadata(trade: Trade, pending: PendingOrder) -> Trade:
        """Attach pending-order execution metadata to a filled trade."""
        reason = pending.signal.reason
        fill_type = _FILL_TYPE_BY_ORDER_TYPE[pending.order_type]
        if reason and trade.reason is None:
            return replace(
                trade,
                reason=reason,
                fill_type=fill_type,
            )
        return replace(trade, fill_type=fill_type)

    def _try_fill_limit_result(
        self, pending: PendingOrder, run: _FillPass, *, reduce_only: bool
    ) -> FillResult:
        """Try to fill a limit order and return the adapter's ``FillResult``."""
        # Type-narrowing only, not a runtime guard: PendingOrder.__post_init__
        # already guarantees limit_price is set for every LIMIT order --
        # `try_fill_limit_order` had exactly this dead runtime guard removed
        # for the same reason.
        assert pending.limit_price is not None
        return run.adapter.try_fill_limit_order(
            LimitFillRequest(
                instrument_id=pending.instrument_id,
                order_id=pending.order_id,
                quantity=pending.quantity,
                limit_price=pending.limit_price,
                reduce_only=reduce_only,
                post_only=pending.post_only,
                reference_bar=run.reference_bar,
                is_marketable=pending.is_marketable,
            ),
            run.bar,
            run.timestamp,
        )

    @classmethod
    def _is_reduce_only(cls, pending: PendingOrder, portfolio: Portfolio) -> bool:
        """Whether a MARKET/LIMIT order may only shrink the position it trades.

        True for an order flagged reduce-only, and for a strategy order that
        closes or partly closes the engine's current position without flipping
        it. Decided at fill time against ``portfolio`` (which already carries
        earlier fills of this same call), not at queue time: the position the
        order acts on is the one it fills against. Live venues that support it
        enforce this exchange-side; a venue with no reduce-only flag
        has its adapter enforce it by routing (it only ever
        sells the token the order closes). Either way a close
        sized off a stale engine position is refused instead of opening the
        opposite side. Simulated adapters do not enforce the flag, but in every
        mode, simulated included, an order that was closing when queued is capped
        to the position it closes, or dropped once that position is gone
        (``remember_if_closing``, ``_fillable``). Not stored on
        ``PendingOrder.reduce_only``: that flag also excludes an order from
        in-flight netting (``position_basis``).
        """
        if pending.reduce_only:
            return True
        position = portfolio.get_position(pending.instrument_id)
        return (
            position is not None
            and pending.quantity != 0
            and cls._reduce_only_quantity(pending.quantity, position) == pending.quantity
        )

    @staticmethod
    def _reduce_only_quantity(requested_qty: Decimal, position) -> Decimal:
        """Cap fill quantity so it only reduces (never flips) the position."""
        pos_qty = position.quantity

        if requested_qty < 0:
            # Selling to exit long — can't sell more than we hold
            if pos_qty <= 0:
                return Decimal("0")
            return max(requested_qty, -pos_qty)
        elif requested_qty > 0:
            # Buying to exit short — can't buy more than we're short
            if pos_qty >= 0:
                return Decimal("0")
            return min(requested_qty, -pos_qty)
        return Decimal("0")


def _portfolio_gross(portfolio: Portfolio) -> Decimal:
    total = Decimal("0")
    for instrument_id, position in portfolio.positions.items():
        if position.is_flat:
            continue
        binary = is_binary_prediction_instrument(instrument_id)
        total += abs(position.quantity) * exposure_unit(
            position.quantity, position.current_price, binary
        )
    return total


def _cash_refusal_warning(instrument_id: str, refused_at: List[datetime]) -> ConstraintAdjustment:
    count = len(refused_at)
    # A refusal is timed at its bar's close, so that bar's day is just before it.
    days = sorted({(t - timedelta(microseconds=1)).date().isoformat() for t in refused_at})
    shown = ", ".join(days[:_CASH_REFUSAL_DAYS_SHOWN])
    if len(days) > _CASH_REFUSAL_DAYS_SHOWN:
        shown += f" and {len(days) - _CASH_REFUSAL_DAYS_SHOWN} more days"
    return ConstraintAdjustment(
        code=CASH_REFUSAL_CODE,
        constraint=f"cash_at_fill.{instrument_id}",
        requested=str(count),
        applied="0",
        reason=(
            f"{instrument_id}: {count} order(s) not filled because cash did not cover the fill "
            f"price (on {shown}). Those trades are missing from this result."
        ),
        layer=AdjustmentLayer.ENGINE,
        count=count,
    )


def _limit_reaches_bar(order: PendingOrder, bar: Bar) -> bool:
    """Whether a LIMIT order's price is within ``bar``'s traded range (non-LIMIT always True)."""
    if order.order_type is not SignalOrderType.LIMIT or order.limit_price is None:
        return True
    bound = bar.low if order.quantity > 0 else bar.high
    if not math.isfinite(bound):
        return True
    price = Decimal(str(bound))
    return price <= order.limit_price if order.quantity > 0 else price >= order.limit_price


def _stop_crossed(quantity: Decimal, trigger: Decimal, observed: Decimal) -> bool:
    """A sell stop crosses on a bid at or below the trigger; a buy stop on an ask at or above."""
    if quantity < 0:
        return observed <= trigger
    if quantity > 0:
        return observed >= trigger
    return False


def _stop_rest(stop: PendingOrder, trade: Trade, before: Portfolio) -> Optional[PendingOrder]:
    """What ``trade`` left a live plain stop to close. It stays in the book although an open exit
    goes on with it, because open exits are not saved."""
    position = before.get_position(stop.instrument_id)
    if stop.limit_price is not None or position is None:
        return None
    side = 1 if stop.quantity > 0 else -1
    left = min(
        side * (stop.quantity - trade.quantity), -side * (position.quantity + trade.quantity)
    )
    if left < FLAT_QUANTITY_EPSILON:
        return None
    return replace(stop, quantity=side * left, triggered_at=stop.triggered_at or trade.timestamp)


def _stop_reached(stop: PendingOrder, price: float | Decimal) -> bool:
    """Whether ``stop`` has triggered by the time ``price`` traded."""
    if stop.triggered_at is not None:
        return True
    return (
        stop.trigger_price is not None
        and math.isfinite(price)
        and stop_crossed(stop.quantity, stop.trigger_price, Decimal(str(price)))
    )


def _reached_by_bar(stop: PendingOrder, bar: Bar) -> bool:
    return bar.volume > 0 and _stop_reached(stop, bar.high if stop.quantity > 0 else bar.low)


def judged_when_sent(order: PendingOrder, last_bar: Optional[Bar]) -> PendingOrder:
    """A limit order with the market's first answer to it, from the last bar before it was sent.
    Without that bar a post-only order still has none: the bar it is offered to first decides."""
    if order.order_type is not SignalOrderType.LIMIT or order.limit_price is None:
        return order
    if order.is_marketable is not None or (order.post_only and last_bar is None):
        return order
    accepted = accepted_when_sent(order.quantity, order.limit_price, last_bar)
    return replace(order, is_marketable=accepted)


def _after_split(order: PendingOrder, ratio: Decimal) -> PendingOrder:
    """``order`` in the shares and prices after a split. Its signal stays what the strategy sent:
    an order in the book reads only the sign of that."""
    return replace(
        order,
        quantity=order.quantity * ratio,
        trigger_price=None if order.trigger_price is None else order.trigger_price / ratio,
        limit_price=None if order.limit_price is None else order.limit_price / ratio,
        target=None if order.target is None else order.target * ratio,
    )


def _after_offer(order: PendingOrder, bar: Bar) -> PendingOrder:
    """What is left of a limit order after ``bar``. A post-only order that has to be refused stays
    so until it is offered to a bar."""
    if order.limit_price is None:
        return order
    accepted = order.is_marketable is True
    if not order.post_only:
        accepted = accepted_after(order.quantity, order.limit_price, bar, accepted=accepted)
    return order if order.is_marketable is accepted else replace(order, is_marketable=accepted)


def _as_saved(order: PendingOrder) -> PendingOrder:
    """The order in fields that an older image knows too, with the rest told by its signal.

    A stop-limit that waits is saved as the limit order it has become, so that an image that
    does not know ``triggered_at`` keeps it at its limit. Its signal still says it was a stop.
    The signal of either says MARKET when the order acts like one (``is_marketable``).
    A signal for a quantity names the ``target``. Runtime-only telemetry fields
    (``signal_bar_price``) are cleared so checkpoints stay readable by older images."""
    if order.signal_bar_price is not None:
        order = replace(order, signal_bar_price=None)
    if order.target is not None:
        signal = replace(order.signal, signal_type=SignalType.TARGET_QUANTITY, value=order.target)
        order = replace(order, signal=signal, target=None)
    if order.triggered_at is None or order.limit_price is None:
        if order.is_marketable is None:
            return order
        signal = order.signal
        if order.is_marketable:
            signal = replace(
                signal, order_type=SignalOrderType.MARKET, stop_price=None, post_only=False
            )
        return replace(order, signal=signal, is_marketable=None)
    signal = replace(
        order.signal,
        order_type=SignalOrderType.MARKET if order.is_marketable else SignalOrderType.STOP,
        stop_price=order.trigger_price,
        limit_price=order.limit_price,
    )
    return replace(
        order,
        signal=signal,
        order_type=SignalOrderType.LIMIT,
        trigger_price=None,
        created_bar_timestamp=order.triggered_at,
        triggered_at=None,
        is_marketable=None,
    )


def _from_saved(order: PendingOrder) -> PendingOrder:
    signal = order.signal
    if order.order_type is SignalOrderType.STOP and signal.order_type is SignalOrderType.MARKET:
        return replace(
            order,
            signal=replace(signal, order_type=SignalOrderType.STOP),
            triggered_at=order.created_bar_timestamp,
        )
    if order.order_type is not SignalOrderType.LIMIT:
        return order
    is_marketable = signal.order_type is SignalOrderType.MARKET
    if signal.order_type is SignalOrderType.STOP or (is_marketable and signal.stop_price):
        return replace(
            order,
            signal=replace(signal, order_type=SignalOrderType.STOP),
            order_type=SignalOrderType.STOP,
            trigger_price=signal.stop_price,
            triggered_at=order.created_bar_timestamp,
            is_marketable=is_marketable,
        )
    target = signal.value if signal.signal_type is SignalType.TARGET_QUANTITY else None
    if is_marketable:
        signal = replace(signal, order_type=SignalOrderType.LIMIT, post_only=order.post_only)
    return replace(order, signal=signal, is_marketable=is_marketable, target=target)


def _stopped_by_open(stops: Sequence[PendingOrder], run: _FillPass) -> bool:
    """Whether the open has reached one of ``stops`` or the engine's stop."""
    if any(_stop_reached(stop, run.bar.open) for stop in stops):
        return True
    held = _held(run.portfolio, run.bar.instrument_id)
    opened = Decimal(str(run.bar.open))
    return run.engine_stop is not None and stop_crossed(-held, run.engine_stop, opened)


def _limit_turn(
    order: PendingOrder, stops: Sequence[PendingOrder], run: _FillPass, *, at_open: bool
) -> BarTurn:
    """The turn of a limit order on a bar that reaches ``stops`` or the engine's stop. An entry
    without a stop of its own goes before the stops of other names, which must not pay for it."""
    if at_open and not any(
        stop.quantity * order.quantity > 0 and _stop_reached(stop, run.bar.open) for stop in stops
    ):
        return BarTurn.AT_THE_OPEN
    rivals = [stop for stop in stops if stop.quantity * order.quantity > 0]
    exits = order.quantity * _held(run.portfolio, order.instrument_id) < 0
    if rivals or (exits and (run.engine_stop is not None or not stops)):
        first = (
            bool(rivals)
            and run.engine_stop is None
            and all(
                _stop_reached(stop, run.bar.open) and _waits_beyond(stop, order, run.bar.open)
                for stop in rivals
            )
        )
        return BarTurn.ENTRY_BEFORE_STOP if first else BarTurn.EXIT_AFTER_STOP
    prices = [stop.trigger_price for stop in stops if stop.triggered_at is None]
    if run.engine_stop is not None:
        prices.append(run.engine_stop)
    before = all(
        price is not None and _met_on_the_way(order, price, run.bar.open) for price in prices
    )
    return BarTurn.ENTRY_BEFORE_STOP if before else BarTurn.ENTRY_AFTER_STOP


def _met_on_the_way(order: PendingOrder, stop_price: Decimal, bar_open: float | Decimal) -> bool:
    """Whether the price, going from ``bar_open`` to ``stop_price``, meets the limit of an entry
    that the stop would exit."""
    if order.limit_price is None or not math.isfinite(bar_open):
        return False
    opened = Decimal(str(bar_open))
    starts_before = (
        order.limit_price <= opened if order.quantity > 0 else order.limit_price >= opened
    )
    return starts_before and book.enters_before_stop(order, stop_price)


def _held(portfolio: Portfolio, instrument_id: str) -> Decimal:
    position = portfolio.get_position(instrument_id)
    return Decimal("0") if position is None else position.quantity


def _up_to_target(order: PendingOrder, held: Decimal) -> Decimal:
    """How much of ``order`` may fill on ``held`` without a position beyond its target, or, when
    that is not known, on a side that its signal does not aim at."""
    if order.target is not None:
        missing = order.target - held
        if abs(missing - order.quantity) < FLAT_QUANTITY_EPSILON:
            return order.quantity
        if missing * order.quantity <= 0 or abs(missing) < FLAT_QUANTITY_EPSILON:
            return Decimal("0")
        return missing if abs(missing) < abs(order.quantity) else order.quantity
    aim = order.signal.value
    if order.signal.signal_type is SignalType.PROBABILITY:
        aim -= Decimal("0.5")
    if aim * order.quantity > 0:
        return order.quantity
    if held * order.quantity >= 0:
        return Decimal("0")
    return order.quantity if abs(order.quantity) <= abs(held) else -held


def _waits_beyond(stop: PendingOrder, order: PendingOrder, bar_open: float | Decimal) -> bool:
    """Whether a stop-limit reached by the open waits at a price that the market, coming back
    from ``bar_open``, only meets after the limit of ``order``."""
    if stop.limit_price is None or order.limit_price is None or not math.isfinite(bar_open):
        return False
    opened = Decimal(str(bar_open))
    if stop.quantity > 0:
        return stop.limit_price < min(order.limit_price, opened)
    return stop.limit_price > max(order.limit_price, opened)


def _only_bars_fill(stop: PendingOrder, adapter: ExecutionAdapter) -> bool:
    """Whether a quote says too little for this simulated stop-limit: its market closes, so it can
    get a better price at the open of a session. The stock feed reports each finished bar as one
    trade at its close, stamped with the start of the bar and sent just before it. Taken as a quote
    it would fill ahead of the open, or trigger the stop as if the whole bar came after it."""
    return (
        adapter.is_simulated
        and stop.limit_price is not None
        and is_calendar_bound_instrument(stop.instrument_id)
    )


def quote_bar(instrument_id: str, timestamp: datetime, price: Decimal) -> Bar:
    """One-price bar so the simulated stop fill is priced from this quote.

    Volume is large on purpose. A tick stop is an exit, not a participation
    slice of one print. The sealed-bar path still caps quantity by that bar's
    real volume.
    """
    level = float(price)
    return Bar(
        instrument_id=instrument_id,
        timestamp=timestamp,
        frequency=Frequency.S_1,
        open=level,
        high=level,
        low=level,
        close=level,
        volume=1e18,
        trade_count=1,
        is_sealed=False,
    )


def _is_resting_live_stop(adapter: ExecutionAdapter, order: PendingOrder) -> bool:
    """Whether ``order`` is a triggered live stop-limit already resting at the venue."""
    return (
        order.order_type is SignalOrderType.STOP
        and order.limit_price is not None
        and order.triggered_at is not None
        and sends_after_decision(adapter)
        and not is_unsent(adapter, order.order_id)
    )


def _next_lift_order_id(existing: Sequence[PendingOrder], base_id: str) -> str:
    """Unique child order id for raising a live stop when waiting limit entries fill."""
    used = {order.order_id for order in existing}
    candidate = f"{base_id}-lift"
    index = 2
    while candidate in used:
        candidate = f"{base_id}-lift-{index}"
        index += 1
    return candidate
