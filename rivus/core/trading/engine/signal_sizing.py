"""TradingEngine methods moved verbatim from ``trading_engine.py``: signal_sizing."""

import logging
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal, localcontext
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import CancelSide, Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, PositionBasis
from rivus.core.market_data.bars.bar_builder import (
    Bar,
)
from rivus.core.prediction_markets.constant import GTC_TTL_BARS
from rivus.core.prediction_markets.order_lifetime_policy import resolve_order_lifetime_policy
from rivus.core.research.analysis.constant import FLAT_QUANTITY_EPSILON
from rivus.core.strategies.pipeline.constraint_resolver import (
    merge_adjustments,
)
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.constant import (
    A_SHARE_BELOW_ONE_LOT_REASON,
    ADMISSION_PRECISION,
    ADMISSION_QUANTITY_QUANTUM,
    BINARY_PRICE_OUT_OF_RANGE_REASON,
    BPS_PER_UNIT,
    COPIED_EXIT_BELOW_VENUE_MIN_REASON,
    HELD_BACK_REASON,
    IN_FLIGHT_ORDER_UNPRICED_DETAIL_MAX_CHARS,
    IN_FLIGHT_ORDER_UNPRICED_REASON,
    LIMIT_CLIPPED_TO_ZERO_REASON,
    LIMIT_EXCEEDED_AFTER_VENUE_ROUNDING_REASON,
    LONG_ONLY_SHORT_NOT_SENT_REASON,
    LOSS_RECORD_LOST_CLOSE_ONLY_REASON,
    MIN_CUT_BUY_NOTIONAL,
    PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS,
    QUANTITY_TOO_SMALL_REASON,
    SKIPPED_ENTRY_BLOCKED_REASON,
    SUB_MINIMUM_TOP_UP_REASON,
    TOO_SMALL_FOR_ONE_SHARE_REASON,
)
from rivus.core.trading.engine.exchange import Exchange
from rivus.core.trading.engine.execution.adapter import (
    fee_schedule_for_adapter,
    is_unsent,
    sends_after_decision,
)
from rivus.core.trading.engine.fee.model import FeeModelKind, compute_fee
from rivus.core.trading.engine.fill.modelling import instrument_prefix
from rivus.core.trading.engine.market.price_domain import is_price_admitted
from rivus.core.trading.engine.orders import pending_order_book as order_book
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.portfolio.contributions import MIN_MONTHLY_CONTRIBUTION_CASH
from rivus.core.trading.engine.risk.exit_sizing import (
    MinimumSizingAction,
    VenueSizingVerdict,
    size_order_against_minimum,
)
from rivus.core.trading.engine.risk.pre_trade_admission import (
    AdmissionBook,
    AdmissionOrder,
    BinaryPriceOutOfRangeError,
    admit_order,
    exposure_unit,
    is_binary_prediction_instrument,
)
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.engine.risk.sub_minimum_exit import (
    SubMinimumPosition,
    SubMinimumResidual,
)
from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
from rivus.core.trading.engine.skipped.item import SkippedItem
from rivus.core.trading.engine.skipped.types import SkippedItemKind
from rivus.core.trading.engine.structured_logger import (
    QueuedOrder,
    log_order_submitted,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.engine.types import AdmissionVerdict
from rivus.core.trading.engine.venue.fee_schedule import MIN_FEE, VenueFeeSchedule

logger = logging.getLogger(__name__)

# order-admission rejection reason when a LIMIT/STOP signal's price
# falls outside the configured EngineConfig.price_domain. Named constant (not
# a duplicated bare string in each branch) so the LIMIT and STOP branches
# cannot silently drift into two different reason codes.
_PRICE_OUTSIDE_DOMAIN = "price_outside_domain"

# A signal whose cancel-before-queue hit an order the adapter
# holds (venue state unresolved). No replacement is queued; the next bar retries.
_PENDING_ORDER_CANCEL_HELD = "pending_order_cancel_held"

_ZERO = Decimal("0")
_ONE = Decimal("1")
_NEG_ONE = Decimal("-1")


def _slipped_schedule_price(price: Decimal, slippage_rate: Decimal) -> Decimal:
    """Buy execution price after adverse slippage, clamped to the binary payout ceiling."""
    if not (_ZERO < price <= _ONE) or slippage_rate <= _ZERO:
        return price
    return min(price * (_ONE + slippage_rate), _ONE)


def _schedule_taker_fee_rate(
    schedule: VenueFeeSchedule,
    price: Decimal,
    slippage_rate: Decimal = _ZERO,
) -> Decimal:
    """Effective taker fee plus slippage per unit unslipped notional for ``schedule``."""
    if not (_ZERO < price <= _ONE):
        return _ZERO
    execution_price = _slipped_schedule_price(price, slippage_rate)
    if not schedule.fees_enabled or schedule.rate == _ZERO:
        return slippage_rate
    unit_fee = schedule.rate * (execution_price * (_ONE - execution_price)) ** schedule.exponent
    return (execution_price + unit_fee) / price - _ONE


def _shrink_buy_to_schedule_cash(
    opening_quantity: Decimal,
    price: Decimal,
    available_cash: Decimal,
    slippage_rate: Decimal,
    schedule: VenueFeeSchedule,
) -> Decimal:
    """Round down ``opening_quantity`` so slipped notional and exact ``schedule.fee`` at the
    slipped execution price fit strictly inside ``available_cash`` (or ``_ZERO`` if impossible)."""
    if (
        opening_quantity <= _ZERO
        or price <= _ZERO
        or not schedule.fees_enabled
        or schedule.rate == _ZERO
    ):
        return opening_quantity
    execution_price = _slipped_schedule_price(price, slippage_rate)
    unit_fee = schedule.rate * (execution_price * (_ONE - execution_price)) ** schedule.exponent
    if available_cash <= _ZERO or (unit_fee > _ZERO and available_cash <= MIN_FEE):
        return _ZERO
    if (
        opening_quantity * execution_price + schedule.fee(opening_quantity, execution_price, False)
        <= available_cash
    ):
        return opening_quantity
    unit_cost = execution_price + unit_fee
    with localcontext() as context:
        context.prec = ADMISSION_PRECISION
        candidate = min(
            opening_quantity,
            (available_cash / unit_cost).quantize(ADMISSION_QUANTITY_QUANTUM, rounding=ROUND_DOWN),
        )
        fee = schedule.fee(candidate, execution_price, is_maker=False)
        if candidate * execution_price + fee <= available_cash:
            return candidate
        # schedule.fee is monotonically non-decreasing in quantity, so backing out fee
        # from available_cash yields candidate_1 * execution_price + fee_1 <= available_cash
        # in one step even across ROUND_HALF_UP and MIN_FEE cliffs.
        if fee >= available_cash:
            return _ZERO
        candidate = ((available_cash - fee) / execution_price).quantize(
            ADMISSION_QUANTITY_QUANTUM, rounding=ROUND_DOWN
        )
        if candidate <= _ZERO:
            return _ZERO
        if candidate * execution_price + schedule.fee(candidate, execution_price, False) <= (
            available_cash
        ):
            return candidate
    return _ZERO


@dataclass(frozen=True)
class OtherBookExposureLookup:
    """Book exposure outside the sized instrument, or the blocking unpriced instrument id."""

    exposure: Optional[Tuple[Decimal, Decimal]]
    unpriced_instrument_id: Optional[str] = None


def format_in_flight_order_unpriced_reason(blocking_instrument_id: Optional[str]) -> str:
    """Suppression reason naming the unpriced other instrument that blocked sizing."""
    if not blocking_instrument_id:
        return IN_FLIGHT_ORDER_UNPRICED_REASON
    clean = " ".join(blocking_instrument_id.split()).replace(")", "_")[
        :IN_FLIGHT_ORDER_UNPRICED_DETAIL_MAX_CHARS
    ]
    if not clean:
        return IN_FLIGHT_ORDER_UNPRICED_REASON
    return f"{IN_FLIGHT_ORDER_UNPRICED_REASON}:{clean}"


def _unpriced_non_binary_exposure(
    orders: Sequence[PendingOrder], has_market: bool
) -> Tuple[bool, Optional[Tuple[Decimal, Decimal]]]:
    """Conservative exposure for an unpriced non-binary instrument.

    Any MARKET order or LIMIT SELL is unbounded without a mark -> fail closed ``(False, None)``.
    Resting LIMIT BUYs with finite positive ``limit_price`` fill at ``<= limit_price``, so
    ``qty * limit_price`` bounds both gross exposure and buy notional.
    """
    if has_market:
        return (False, None)
    limit_buy_gross = _ZERO
    for order in orders:
        if order.reduce_only or order.order_type is not SignalOrderType.LIMIT:
            continue
        limit_price = order.limit_price
        if (
            order.quantity <= _ZERO
            or limit_price is None
            or not limit_price.is_finite()
            or limit_price <= _ZERO
        ):
            return (False, None)
        limit_buy_gross += order.quantity * limit_price
    return (True, (limit_buy_gross, limit_buy_gross))


def _unpriced_binary_exposure(
    orders: Sequence[PendingOrder], in_flight: Decimal
) -> Tuple[bool, Optional[Tuple[Decimal, Decimal]]]:
    """Conservative exposure for an unpriced 0/1 binary prediction instrument.

    Max unit cost/liability is ``$1.00``/share (``_ONE``), so MARKET orders (and any unpriced
    LIMIT) are bounded at ``_ONE``/share. Resting LIMIT orders with ``limit_price`` validate
    ``[0, 1]`` via ``exposure_unit`` and value longs at ``limit_price`` and shorts at
    ``1 - limit_price``.
    """
    limit_long_gross = _ZERO
    limit_short_gross = _ZERO
    limit_long_buys = _ZERO
    for order in orders:
        if order.reduce_only or order.order_type is not SignalOrderType.LIMIT:
            continue
        qty = order.quantity
        limit_price = order.limit_price
        if limit_price is not None:
            unit = exposure_unit(_ONE if qty > _ZERO else _NEG_ONE, limit_price, True)
            buy_price = limit_price
        else:
            unit = _ONE
            buy_price = _ONE
        if qty > _ZERO:
            limit_long_gross += qty * unit
            limit_long_buys += qty * buy_price
        else:
            limit_short_gross += (-qty) * unit

    if in_flight > _ZERO:
        gross = in_flight * _ONE + limit_long_gross
    elif in_flight < _ZERO:
        gross = (-in_flight) * _ONE + limit_short_gross
    else:
        gross = max(limit_long_gross, limit_short_gross)
    buys = max(in_flight, _ZERO) * _ONE + limit_long_buys + limit_short_gross
    return (True, (gross, buys))


def _binary_short_limit_collateral(orders: Sequence[PendingOrder], settled: Decimal) -> Decimal:
    """Worst-case collateral reserved by resting binary short (sell) limit orders.

    A held long position (``settled > 0``) offsets up to ``settled`` shares of selling without
    opening a binary short. Offsets are applied to the lowest-collateral (highest limit price)
    sell legs first so the remaining opening shares carry the exact worst-case ``1 - limit_price``
    collateral per share.
    """
    short_legs: List[Tuple[Decimal, Decimal]] = []
    for order in orders:
        if (
            order.reduce_only
            or order.order_type is not SignalOrderType.LIMIT
            or order.quantity >= _ZERO
        ):
            continue
        unit = (
            exposure_unit(_NEG_ONE, order.limit_price, True)
            if order.limit_price is not None
            else _ONE
        )
        short_legs.append((unit, -order.quantity))
    if not short_legs:
        return _ZERO
    short_legs.sort(key=lambda item: item[0])
    remaining_close = max(settled, _ZERO)
    collateral = _ZERO
    for unit, qty in short_legs:
        if remaining_close >= qty:
            remaining_close -= qty
            continue
        open_qty = qty - remaining_close
        remaining_close = _ZERO
        collateral += open_qty * unit
    return collateral


def _unpriced_orders_exposure(
    instrument_id: str,
    orders: Sequence[PendingOrder],
    in_flight: Decimal,
    has_market: bool,
) -> Tuple[bool, Optional[Tuple[Decimal, Decimal]]]:
    """Conservative worst-case ``(gross, buys)`` when ``price_for(instrument_id)`` is ``None``."""
    if is_binary_prediction_instrument(instrument_id):
        return _unpriced_binary_exposure(orders, in_flight)
    return _unpriced_non_binary_exposure(orders, has_market)


def _order_flow_for_instrument(
    orders: Sequence[PendingOrder],
) -> Tuple[bool, Decimal, bool, Decimal, Decimal]:
    """Summarize non-reduce-only MARKET and LIMIT orders for a single instrument."""
    in_flight = _ZERO
    has_market = False
    limit_long = _ZERO
    limit_short = _ZERO
    has_limit = False
    for order in orders:
        if order.reduce_only:
            continue
        if order.order_type is SignalOrderType.MARKET:
            in_flight += order.quantity
            has_market = True
        elif order.order_type is SignalOrderType.LIMIT:
            if order.quantity > 0:
                limit_long += order.quantity
            else:
                limit_short -= order.quantity
            has_limit = True
    return has_market, in_flight, has_limit, limit_long, limit_short


def _single_instrument_exposure(
    instrument_id: str,
    portfolio: Portfolio,
    orders: Sequence[PendingOrder],
    price_for: Callable[[str], Optional[Decimal]],
) -> Optional[Tuple[bool, Optional[Tuple[Decimal, Decimal]]]]:
    """Compute one instrument's ``(gross, buy_notional)`` contribution to book exposure.

    Returns ``None`` when the instrument has neither a position nor any non-reduce-only
    MARKET/LIMIT order; ``(False, None)`` when it is in the book but unpriced; or
    ``(True, (gross, buys))`` when valued. Raises ``BinaryPriceOutOfRangeError`` if its
    binary mark or limit price is outside ``[0, 1]``.
    """
    position = portfolio.get_position(instrument_id)
    has_market, in_flight, has_limit, limit_long, limit_short = _order_flow_for_instrument(orders)
    if position is None and not has_market and not has_limit:
        return None
    if position is not None:
        settled = position.quantity
        price: Optional[Decimal] = position.current_price
    else:
        settled = _ZERO
        price = price_for(instrument_id)
    if price is None:
        return _unpriced_orders_exposure(instrument_id, orders, in_flight, has_market)
    committed = settled + in_flight
    if committed > 0:
        limit_increase = limit_long
    elif committed < 0:
        limit_increase = limit_short
    else:
        limit_increase = max(limit_long, limit_short)
    opens_short = committed < 0 or (committed == 0 and limit_short > limit_long)
    is_binary = is_binary_prediction_instrument(instrument_id)
    unit = exposure_unit(
        _NEG_ONE if opens_short else _ONE,
        price,
        is_binary,
    )
    gross = (abs(committed) + limit_increase) * unit
    buys = (max(in_flight, _ZERO) + limit_long) * price
    if is_binary and limit_short > _ZERO:
        buys += _binary_short_limit_collateral(orders, settled)
    return (True, (gross, buys))


class _BookExposureCache:
    """Incrementally maintained per-instrument ``(gross, buy_notional)`` book cache.

    Rebuilds when ``portfolio`` identity, bar storage version, or current order-book
    snapshots change, and updates only mutated instruments when ``SimulationExchange``
    submits or cancels orders within a step. Sums precomputed per-instrument contributions
    in exact sorted instrument order so 28-digit Decimal rounding is bit-for-bit identical
    to a full scan.
    """

    def __init__(self) -> None:
        self._portfolio: Optional[Portfolio] = None
        self._bar_store_version: int = -1
        self._books_key: Tuple[Tuple[str, int], ...] = ()
        self._orders_version: int = -1
        self._per_inst: Dict[str, Tuple[Decimal, Decimal]] = {}
        self._sorted_entries: List[Tuple[str, Decimal, Decimal]] = []
        self._sorted_dirty: bool = False
        self._unpriced: Set[str] = set()
        self._bad_binary: Dict[str, BinaryPriceOutOfRangeError] = {}

    def invalidate(self) -> None:
        self._portfolio = None
        self._orders_version = -1

    def _rebuild(
        self,
        portfolio: Portfolio,
        bar_store_version: int,
        books_key: Tuple[Tuple[str, int], ...],
        exchange: Exchange,
        price_for: Callable[[str], Optional[Decimal]],
    ) -> None:
        all_insts = set(portfolio.positions) | set(exchange.open_order_instruments())
        per_inst: Dict[str, Tuple[Decimal, Decimal]] = {}
        sorted_entries: List[Tuple[str, Decimal, Decimal]] = []
        unpriced: Set[str] = set()
        bad_binary: Dict[str, BinaryPriceOutOfRangeError] = {}
        for inst in sorted(all_insts):
            try:
                entry = _single_instrument_exposure(
                    inst, portfolio, exchange.orders_for_instrument(inst), price_for
                )
            except BinaryPriceOutOfRangeError as exc:
                bad_binary[inst] = exc
                continue
            if entry is None:
                continue
            priced, values = entry
            if not priced or values is None:
                unpriced.add(inst)
                continue
            gross, buys = values
            per_inst[inst] = (gross, buys)
            sorted_entries.append((inst, gross, buys))
        self._portfolio = portfolio
        self._bar_store_version = bar_store_version
        self._books_key = books_key
        self._orders_version = exchange.orders_version
        self._per_inst = per_inst
        self._sorted_entries = sorted_entries
        self._sorted_dirty = False
        self._unpriced = unpriced
        self._bad_binary = bad_binary

    def _update_instrument(
        self,
        inst: str,
        portfolio: Portfolio,
        exchange: Exchange,
        price_for: Callable[[str], Optional[Decimal]],
    ) -> None:
        self._unpriced.discard(inst)
        self._bad_binary.pop(inst, None)
        self._per_inst.pop(inst, None)
        self._sorted_dirty = True
        try:
            entry = _single_instrument_exposure(
                inst, portfolio, exchange.orders_for_instrument(inst), price_for
            )
        except BinaryPriceOutOfRangeError as exc:
            self._bad_binary[inst] = exc
            return
        if entry is None:
            return
        priced, values = entry
        if not priced or values is None:
            self._unpriced.add(inst)
            return
        self._per_inst[inst] = values

    def _sync(
        self,
        portfolio: Portfolio,
        state_key: Tuple[int, Tuple[Tuple[str, int], ...]],
        exchange: Exchange,
        price_for: Callable[[str], Optional[Decimal]],
    ) -> None:
        bar_store_version, books_key = state_key
        if (
            self._portfolio is not portfolio
            or self._bar_store_version != bar_store_version
            or self._books_key != books_key
        ):
            self._rebuild(portfolio, bar_store_version, books_key, exchange, price_for)
            return
        changed = exchange.changed_instruments_since(self._orders_version)
        if changed is None:
            self._rebuild(portfolio, bar_store_version, books_key, exchange, price_for)
            return
        if changed:
            for inst in changed:
                self._update_instrument(inst, portfolio, exchange, price_for)
            self._orders_version = exchange.orders_version

    def _check_other_faults(self, instrument_id: str) -> Optional[str]:
        """Return the first unpriced other instrument id, or ``None``; raise on binary fault."""
        if not self._unpriced and not self._bad_binary:
            return None
        faults = (self._unpriced | self._bad_binary.keys()) - {instrument_id}
        if not faults:
            return None
        first_fault = min(faults)
        if first_fault in self._unpriced:
            logger.warning(
                "in_flight_order_unpriced",
                extra={"instrument_id": first_fault, "blocked_instrument_id": instrument_id},
            )
            return first_fault
        raise self._bad_binary[first_fault]

    def other_book_exposure_lookup(
        self,
        instrument_id: str,
        portfolio: Portfolio,
        state_key: Tuple[int, Tuple[Tuple[str, int], ...]],
        exchange: Exchange,
        price_for: Callable[[str], Optional[Decimal]],
    ) -> OtherBookExposureLookup:
        self._sync(portfolio, state_key, exchange, price_for)
        unpriced_id = self._check_other_faults(instrument_id)
        if unpriced_id is not None:
            return OtherBookExposureLookup(None, unpriced_id)
        if self._sorted_dirty:
            self._sorted_entries = [
                (inst, *self._per_inst[inst]) for inst in sorted(self._per_inst)
            ]
            self._sorted_dirty = False
        other_gross = _ZERO
        other_buys = _ZERO
        for inst, g, b in self._sorted_entries:
            if inst != instrument_id:
                other_gross += g
                other_buys += b
        return OtherBookExposureLookup((other_gross, other_buys), None)

    def other_book_exposure(
        self,
        instrument_id: str,
        portfolio: Portfolio,
        state_key: Tuple[int, Tuple[Tuple[str, int], ...]],
        exchange: Exchange,
        price_for: Callable[[str], Optional[Decimal]],
    ) -> Optional[Tuple[Decimal, Decimal]]:
        return self.other_book_exposure_lookup(
            instrument_id, portfolio, state_key, exchange, price_for
        ).exposure


# Signal types whose value 0 means a flat target. PROBABILITY is excluded: its
# value 0 means a full short.
_FLAT_TARGET_SIGNAL_TYPES = frozenset(
    {
        SignalType.TARGET_WEIGHT,
        SignalType.TARGET_NOTIONAL,
        SignalType.TARGET_QUANTITY,
        SignalType.ALPHA_SCORE,
    }
)


@dataclass(frozen=True)
class _SignalDispatchContext:
    signal: Signal
    as_of: datetime
    sizing_basis: PositionBasis
    signal_bar_price: Optional[Decimal] = None


class EngineSignalSizing(TradingEngineState):
    @property
    def sub_minimum_residuals(self) -> Dict[str, SubMinimumResidual]:
        """Positions the venue minimum leaves un-exitable, by instrument."""
        return self._sub_minimum.residuals

    def _is_exact_share_reduction(self, signal: Signal, basis: PositionBasis, qty: Decimal) -> bool:
        """``qty`` reduces the position toward a share-exact target (D2 r4): same side,
        never through zero. Only such an order is exempt from the band and the widening."""
        committed = basis.committed_quantity
        return (
            signal.signal_id in self._exact_share_signal_ids
            and committed != 0
            and qty * committed < 0
            and abs(qty) < abs(committed)
        )

    def _pure_close_quantity(self, signal: Signal, basis: PositionBasis, qty: Decimal) -> Decimal:
        """The fallback close for a refused order: the full position, except for a
        share-exact reduction, which keeps its unrelated shares (D2 r4, N2)."""
        if self._is_exact_share_reduction(signal, basis, qty):
            return qty
        return -basis.committed_quantity

    def _clear_copied_exit_below_venue_min(self, instrument_id: str) -> None:
        """The copied exit placed or is no longer needed: drop its status item and count."""
        if self.copied_exit_below_venue_min_ticks.pop(instrument_id, None) is not None:
            self.skipped_ledger.clear(SkippedItemKind.COPIED_EXIT_BELOW_VENUE_MIN, instrument_id)

    def _skip_copied_exit_below_venue_min(
        self, signal: Signal, basis: PositionBasis, qty: Decimal, min_size: Decimal
    ) -> VenueSizingVerdict:
        """N1 (the user's decision): a copier sells only the exposure it copied, so a
        copied exit below the venue minimum is never widened into unrelated shares. It is
        skipped loudly instead -- counted, a WARNING, and a ``copied_exit_below_venue_min``
        item on the skipped ledger (run status) -- and retried on every later tick."""
        instrument_id = signal.instrument_id
        ticks = self.copied_exit_below_venue_min_ticks.get(instrument_id, 0) + 1
        self.copied_exit_below_venue_min_ticks[instrument_id] = ticks
        logger.warning(
            COPIED_EXIT_BELOW_VENUE_MIN_REASON,
            extra={
                "event": COPIED_EXIT_BELOW_VENUE_MIN_REASON,
                "instrument_id": instrument_id,
                "requested_quantity": str(qty),
                "committed_quantity": str(basis.committed_quantity),
                "venue_minimum": str(min_size),
                "consecutive_ticks": ticks,
            },
        )
        self.skipped_ledger.record(
            SkippedItem.create(
                SkippedItemKind.COPIED_EXIT_BELOW_VENUE_MIN,
                instrument_id,
                instrument_id,
                "copied exit below the venue minimum: unrelated shares are never sold to "
                "reach it; retried every tick",
            )
        )
        return VenueSizingVerdict(qty, COPIED_EXIT_BELOW_VENUE_MIN_REASON)

    def _size_whole_share_equity(
        self,
        signal: Signal,
        basis: PositionBasis,
        qty: Decimal,
        min_size: Decimal,
    ) -> VenueSizingVerdict:
        """Whole-share equity sizing: floor entries/exits toward zero and never loop on dust.

        Entries/adds and partial exits under 1 share are suppressed with
        ``TOO_SMALL_FOR_ONE_SHARE_REASON``. A held fractional position (e.g. ``2.5`` shares) exits
        its whole-share portion (``-2``) immediately and logs the fractional residual (``0.5``)
        rather than stranding the whole position or triggering an infinite ``TOP_UP_AND_SELL``
        buy-1/sell-1 loop.
        """
        committed = basis.committed_quantity
        reduces = committed != 0 and (committed > 0) != (qty > 0) and abs(qty) <= abs(committed)
        whole_qty = qty.to_integral_value(rounding=ROUND_DOWN)
        if not reduces:
            if whole_qty == 0:
                logger.warning(
                    "order_too_small_for_one_share",
                    extra={
                        "instrument_id": signal.instrument_id,
                        "requested_quantity": str(qty),
                    },
                )
                return VenueSizingVerdict(qty, TOO_SMALL_FOR_ONE_SHARE_REASON)
            return VenueSizingVerdict(whole_qty, None)

        whole_committed = committed.to_integral_value(rounding=ROUND_DOWN)
        if abs(committed) < min_size:
            logger.error(
                "whole_share_fractional_position_unexitable",
                extra={
                    "instrument_id": signal.instrument_id,
                    "committed_quantity": str(committed),
                    "requested_quantity": str(qty),
                },
            )
            return VenueSizingVerdict(qty, TOO_SMALL_FOR_ONE_SHARE_REASON)
        if whole_qty == 0:
            logger.warning(
                "order_too_small_for_one_share",
                extra={
                    "instrument_id": signal.instrument_id,
                    "requested_quantity": str(qty),
                    "committed_quantity": str(committed),
                },
            )
            return VenueSizingVerdict(qty, TOO_SMALL_FOR_ONE_SHARE_REASON)
        remainder = committed + whole_qty
        if abs(remainder) < min_size:
            if committed != whole_committed:
                logger.warning(
                    "whole_share_exit_leaves_fractional_residual",
                    extra={
                        "instrument_id": signal.instrument_id,
                        "committed_quantity": str(committed),
                        "whole_exit_quantity": str(-whole_committed),
                        "residual_quantity": str(committed - whole_committed),
                    },
                )
            return VenueSizingVerdict(-whole_committed, None)
        return VenueSizingVerdict(whole_qty, None)

    def _size_against_venue_minimum(
        self, signal: Signal, basis: PositionBasis, qty: Decimal, price: Decimal
    ) -> VenueSizingVerdict:
        """Apply the venue minimum to a sized order: the quantity to queue, or the
        reject reason. The same rule runs in backtest, paper and live.

        A share-exact reduction is never widened to a full exit or a dust
        exit: it places as asked when at least the venue minimum, else it is skipped
        loudly (``_skip_copied_exit_below_venue_min``). Every other order is unchanged.
        """
        constraints = self._venue_constraints.constraints_for(signal.instrument_id)
        if constraints is not None and constraints.whole_share_only:
            return self._size_whole_share_equity(signal, basis, qty, constraints.min_size)
        exact = self._is_exact_share_reduction(signal, basis, qty)
        if exact and constraints is not None and abs(qty) < constraints.min_size:
            return self._skip_copied_exit_below_venue_min(signal, basis, qty, constraints.min_size)
        if exact or signal.signal_id in self._exact_share_signal_ids:
            self._clear_copied_exit_below_venue_min(signal.instrument_id)
        if exact or constraints is None:
            return VenueSizingVerdict(qty, None)
        sizing = size_order_against_minimum(basis.committed_quantity, qty, constraints.min_size)
        extra = {
            "instrument_id": signal.instrument_id,
            "requested_quantity": str(qty),
            "committed_quantity": str(basis.committed_quantity),
            "venue_minimum": str(constraints.min_size),
        }
        if sizing.action is MinimumSizingAction.PASS:
            return VenueSizingVerdict(qty, None)
        if sizing.action is MinimumSizingAction.WIDEN_TO_FULL_EXIT:
            logger.info(
                "partial_exit_widened_to_full_exit",
                extra={**extra, "widened_quantity": str(sizing.quantity)},
            )
            return VenueSizingVerdict(sizing.quantity, None)
        if sizing.action is MinimumSizingAction.REJECT_BELOW_MINIMUM:
            logger.warning("order_below_venue_minimum_rejected", extra=extra)
            return VenueSizingVerdict(qty, "below_venue_minimum")
        return VenueSizingVerdict(
            qty,
            self._handle_sub_minimum_dust(
                SubMinimumPosition(
                    instrument_id=signal.instrument_id,
                    held_quantity=basis.committed_quantity,
                    price=price,
                    venue_minimum=constraints.min_size,
                    timestamp=signal.timestamp,
                ),
                exit_signal=signal,
            ),
        )

    def _admit_against_pre_trade_limits(
        self,
        signal: Signal,
        basis: PositionBasis,
        qty: Decimal,
        price: Decimal,
        decided_at: datetime,
    ) -> VenueSizingVerdict:
        """Admit ``qty``; a binary mark outside [0, 1] (this instrument's or another's) is a
        typed refusal, never an exception through the signal path. A flip falls back to its
        pure close, so a protective close is never stranded by a bad mark."""
        try:
            return self._clip_to_pre_trade_limits(signal, basis, qty, price, decided_at)
        except BinaryPriceOutOfRangeError as exc:
            logger.warning(
                "pre_trade_admission_binary_price_out_of_range",
                extra={"instrument_id": signal.instrument_id, "detail": str(exc)},
            )
            committed = basis.committed_quantity
            if committed * qty < 0:
                close = self._pure_close_quantity(signal, basis, qty)
                return self._size_against_venue_minimum(signal, basis, close, price)
            return VenueSizingVerdict(qty, BINARY_PRICE_OUT_OF_RANGE_REASON)

    def _slippage_rate(self, instrument_id: str) -> Decimal:
        prefix = instrument_prefix(instrument_id)
        slippage_bps = self._config.slippage_bps
        if (
            prefix is not None
            and self._config.slippage_bps_by_prefix is not None
            and prefix in self._config.slippage_bps_by_prefix
        ):
            slippage_bps = self._config.slippage_bps_by_prefix[prefix]
        return Decimal(str(slippage_bps)) / BPS_PER_UNIT

    def _apply_schedule_cash_cap(
        self,
        order: AdmissionOrder,
        book: AdmissionBook,
        limits: Optional[PreTradeLimits],
        closing_quantity: Decimal,
        verdict: AdmissionVerdict,
    ) -> AdmissionVerdict:
        """Enforce exact rounded ``VenueFeeSchedule.fee`` cash headroom on opening buys."""
        if (
            order.quantity <= _ZERO
            or limits is None
            or limits.collateral is not CollateralMode.FULLY_COLLATERALIZED
            or not (_ZERO < order.price <= _ONE)
        ):
            return verdict
        schedule = self._fee_schedule_for(order.instrument_id)
        if schedule is None:
            return verdict
        opening_qty = max(verdict.quantity - closing_quantity, _ZERO)
        closing_notional = closing_quantity * order.price
        closing_cash = -closing_notional if closing_quantity else _ZERO
        available_cash = (
            book.cash
            + closing_cash
            - closing_notional * book.cost_rate
            - limits.cash_floor
            - book.other_in_flight_buy_notional
            - max(book.in_flight_quantity, _ZERO) * order.price
        )
        shrunk_opening = _shrink_buy_to_schedule_cash(
            opening_qty,
            order.price,
            available_cash,
            self._slippage_rate(order.instrument_id),
            schedule,
        )
        if shrunk_opening == opening_qty:
            return verdict
        return replace(verdict, quantity=closing_quantity + shrunk_opening)

    def _fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
        prefix = instrument_prefix(instrument_id)
        fee_model = self._config.fee_model
        if (
            prefix is not None
            and self._config.fee_model_by_prefix is not None
            and prefix in self._config.fee_model_by_prefix
        ):
            fee_model = self._config.fee_model_by_prefix[prefix]
        if fee_model is None or fee_model.kind is not FeeModelKind.VENUE_SCHEDULE:
            return None
        return fee_schedule_for_adapter(self._adapter, instrument_id)

    def _admission_cost_rate(self, instrument_id: str, price: Decimal) -> Decimal:
        """Fee plus slippage per unit notional used when admitting an order against the limits."""
        prefix = instrument_prefix(instrument_id)
        fee_model = self._config.fee_model
        if (
            prefix is not None
            and self._config.fee_model_by_prefix is not None
            and prefix in self._config.fee_model_by_prefix
        ):
            fee_model = self._config.fee_model_by_prefix[prefix]
        slippage_rate = self._slippage_rate(instrument_id)
        if fee_model is not None and fee_model.kind is not FeeModelKind.VENUE_SCHEDULE:
            fee_rate = compute_fee(fee_model, Decimal("1"), price, is_maker=False)
            return fee_rate + slippage_rate
        schedule = (
            fee_schedule_for_adapter(self._adapter, instrument_id)
            if fee_model is not None
            else None
        )
        if schedule is not None:
            return _schedule_taker_fee_rate(schedule, price, slippage_rate)
        return Decimal(str(self._config.fees_bps)) / BPS_PER_UNIT + slippage_rate

    def _other_book_exposure_lookup(
        self, instrument_id: str, portfolio: Portfolio
    ) -> OtherBookExposureLookup:
        """Gross exposure and in-flight buy notional of the book outside ``instrument_id``,
        or the blocking unpriced instrument id when one has no price to value it at."""
        books_key = (
            tuple((k, id(v)) for k, v in self._current_books.items()) if self._current_books else ()
        )
        return self._book_exposure_cache.other_book_exposure_lookup(
            instrument_id,
            portfolio,
            (self._bar_store_version, books_key),
            self._exchange,
            self._execution_price_for,
        )

    def _other_book_exposure(
        self, instrument_id: str, portfolio: Portfolio
    ) -> Optional[Tuple[Decimal, Decimal]]:
        """Gross exposure and in-flight buy notional of the book outside ``instrument_id``,
        or ``None`` when one of those instruments has no price to value it at."""
        return self._other_book_exposure_lookup(instrument_id, portfolio).exposure

    def _other_book_exposure_full_scan(
        self, instrument_id: str, portfolio: Portfolio
    ) -> Optional[Tuple[Decimal, Decimal]]:
        """Brute-force O(N) scan of the book outside ``instrument_id``."""
        orders_by_inst: Dict[str, List[PendingOrder]] = {}
        for order in self._exchange.open_orders():
            if order.instrument_id != instrument_id:
                orders_by_inst.setdefault(order.instrument_id, []).append(order)
        other_gross = _ZERO
        other_buys = _ZERO
        # The per-instrument USD cap needs nothing from the rest of the book; scanning it
        # could only refuse an order on an unrelated unpriced instrument.
        others = (set(portfolio.positions) | set(orders_by_inst)) - {instrument_id}
        for other_id in sorted(others):
            entry = _single_instrument_exposure(
                other_id, portfolio, orders_by_inst.get(other_id, ()), self._execution_price_for
            )
            if entry is None:
                continue
            priced, values = entry
            if not priced or values is None:
                logger.warning(
                    "in_flight_order_unpriced",
                    extra={"instrument_id": other_id, "blocked_instrument_id": instrument_id},
                )
                return None
            gross, buys = values
            other_gross += gross
            other_buys += buys
        return other_gross, other_buys

    def _clip_to_pre_trade_limits(
        self,
        signal: Signal,
        basis: PositionBasis,
        qty: Decimal,
        price: Decimal,
        decided_at: datetime,
    ) -> VenueSizingVerdict:
        """Clip the exposure-increasing part of a sized order to the book's room
        under ``EngineConfig.limits`` and ``max_position_usd``. A clip to zero is
        a suppression; a venue minimum that pushes the clipped order back over its
        room is a typed refusal."""
        limits = self._config.limits
        position_cap_usd = (
            None
            if self._config.max_position_usd is None
            else Decimal(str(self._config.max_position_usd))
        )
        instrument_id = signal.instrument_id
        # A purely reducing order adds no exposure: admit it before any book scan so a
        # protective exit can never be blocked by valuing unrelated orders. When shorting
        # is disallowed, an unfilled in-flight buy is not settled shares a sell may close;
        # a STOP is reduce-only and rests, so it protects the position that buy will open.
        committed = basis.committed_quantity
        reducing_basis = (
            basis.settled_quantity
            if limits is not None
            and not limits.allow_short
            and qty < 0
            and signal.order_type is not SignalOrderType.STOP
            else committed
        )
        if reducing_basis * qty < 0 and abs(qty) <= abs(reducing_basis):
            return VenueSizingVerdict(qty, None)
        portfolio = self._portfolio_after_decided_exits()
        position = portfolio.get_position(instrument_id)
        other_lookup = self._other_book_exposure_lookup(instrument_id, portfolio)
        if other_lookup.exposure is None:
            return VenueSizingVerdict(
                qty, format_in_flight_order_unpriced_reason(other_lookup.unpriced_instrument_id)
            )
        other_gross, other_buys = other_lookup.exposure
        cost_rate = self._admission_cost_rate(instrument_id, price)
        book = AdmissionBook(
            equity=basis.equity,
            cash=portfolio.cash,
            settled_quantity=basis.settled_quantity,
            entry_price=None if position is None else position.entry_price,
            in_flight_quantity=basis.in_flight_quantity,
            other_gross=other_gross,
            other_in_flight_buy_notional=other_buys,
            cost_rate=cost_rate,
        )

        def admit(quantity: Decimal) -> AdmissionVerdict:
            return admit_order(
                limits,
                AdmissionOrder(instrument_id, quantity, price),
                book,
                position_cap_usd=position_cap_usd,
            )

        verdict = admit(qty)
        closing_quantity = min(abs(qty), abs(committed)) if committed * qty < 0 else _ZERO
        verdict = self._apply_schedule_cash_cap(
            AdmissionOrder(instrument_id, qty, price),
            book,
            limits,
            closing_quantity,
            verdict,
        )
        if verdict.adjustment is None and verdict.quantity == qty:
            return VenueSizingVerdict(qty, None)
        cut = (
            LONG_ONLY_SHORT_NOT_SENT_REASON
            if (
                verdict.adjustment is not None
                and verdict.adjustment.constraint == "pre_trade_limits.allow_short"
            )
            else None
        )
        unit = exposure_unit(qty, price, is_binary_prediction_instrument(instrument_id))
        opening = (abs(verdict.quantity) - closing_quantity) * unit
        # A rounding rest of the room would open a position that counts as held.
        nothing_opens = self._adapter.is_simulated and 0 <= opening < MIN_CUT_BUY_NOTIONAL
        if verdict.adjustment is not None:
            if (
                nothing_opens
                and qty > 0
                and verdict.adjustment.constraint == "pre_trade_limits.cash_floor"
            ):
                # A purchase refused for cash, not a clamp: nothing of the clamped order is sent.
                self._exchange.note_cash_refusal(instrument_id, decided_at)
            else:
                merge_adjustments(self._limit_adjustments, verdict.adjustment)
        if nothing_opens:
            verdict = replace(verdict, quantity=closing_quantity.copy_sign(qty))
        if verdict.quantity == 0:
            return VenueSizingVerdict(qty, cut or LIMIT_CLIPPED_TO_ZERO_REASON)
        resized = self._size_against_venue_minimum(signal, basis, verdict.quantity, price)
        refused = resized.reject_reason is not None or (
            resized.quantity != verdict.quantity and admit(resized.quantity).adjustment is not None
        )
        if not refused:
            return VenueSizingVerdict(resized.quantity, None, cut)
        if committed * qty < 0:
            # A flip: the limit only constrains its opening leg, so a refusal must never take
            # the closing leg down with it (a protective stop sized as a flip would strand the
            # position). Fall back to the pure close, sized by the venue rules as any exit.
            # The clip recorded above describes an opening leg that is now dropped whole, so
            # the recorded adjustment reads as "clipped" for an order sent as a pure close.
            close = self._pure_close_quantity(signal, basis, qty)
            closing = self._size_against_venue_minimum(signal, basis, close, price)
            return replace(closing, cut_reason=cut)
        if resized.reject_reason is not None:
            return resized
        return VenueSizingVerdict(qty, LIMIT_EXCEEDED_AFTER_VENUE_ROUNDING_REASON)

    def _protective_exit_not_submitted(
        self,
        instrument_id: str,
        declined: OrderDeclineReason,
        previous: Optional[ProtectiveExitNotSubmitted],
    ) -> ProtectiveExitNotSubmitted:
        """Record one more consecutive bar this exit did not protect its position, and
        log ERROR on the first bar and every ``PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS``
        after it."""
        blocked = ProtectiveExitNotSubmitted(
            instrument_id=instrument_id,
            position_quantity=self._tracker.get_position_quantity(instrument_id),
            decline_reason=declined,
            consecutive_bars=1 if previous is None else previous.consecutive_bars + 1,
        )
        if (
            blocked.consecutive_bars == 1
            or blocked.consecutive_bars % PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS == 0
        ):
            logger.error("protective_exit_not_submitted", extra=blocked.to_record())
        return blocked

    def _has_open_entry_for_position(self, instrument_id: str, held_quantity: Decimal) -> bool:
        """Whether a strategy entry order on ``instrument_id`` is still filling on the held side."""
        return any(
            not order.reduce_only
            and order.order_type is not SignalOrderType.STOP
            and order.signal.reason != SUB_MINIMUM_TOP_UP_REASON
            and order.quantity * held_quantity > 0
            for order in self._exchange.orders_for_instrument(instrument_id)
        )

    def _handle_sub_minimum_dust(
        self, position: SubMinimumPosition, exit_signal: Optional[Signal] = None
    ) -> str:
        """The whole position is under the venue minimum: apply the configured
        disposition (alert / accept / top-up-and-sell) and return the reject reason."""
        instrument_id, held_quantity = position.instrument_id, position.held_quantity
        if self._has_open_entry_for_position(instrument_id, held_quantity):
            return "sub_minimum_exit_refused"
        timestamp = position.timestamp
        decision = self._sub_minimum.handle(
            instrument_id,
            held_quantity,
            position.price,
            position.venue_minimum,
            timestamp,
        )
        if decision.top_up_quantity is None:
            return "sub_minimum_exit_refused"
        if exit_signal is None:
            signal = Signal(
                signal_id=str(uuid.uuid4()),
                strategy_id=type(self._strategy).__name__,
                instrument_id=instrument_id,
                timestamp=timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=held_quantity + decision.top_up_quantity,
                confidence=1.0,
                reason=SUB_MINIMUM_TOP_UP_REASON,
            )
            self._deferred_top_ups.append((signal, decision.top_up_quantity))
        else:
            # Stamp engine ownership onto the strategy exit signal so
            # entry-retraction (pipeline CANCEL / flat-target MARKET hook)
            # leaves the top-up alone. Without this the queued order inherits
            # reason=None and is mistaken for a strategy entry.
            signal = replace(exit_signal, reason=SUB_MINIMUM_TOP_UP_REASON)
            self._queue_market_order(signal, decision.top_up_quantity, timestamp, engine_owned=True)
        return "sub_minimum_exit_top_up_queued"

    @staticmethod
    def _order_expires_at(
        signal: Signal, created_at: datetime, qty: Decimal, sizing_basis: PositionBasis
    ) -> Optional[datetime]:
        """Event-time deadline from ``signal.valid_for`` for an entry: decision step end +
        ``valid_for``.

        ``None`` when the strategy set no bound or the order reduces or flips the committed
        position: ``valid_for`` applies to entries only (same sign test as
        ``_cancel_pending_entries_for_instrument``). Never wall-clock.
        """
        if signal.valid_for is None:
            return None
        committed = sizing_basis.committed_quantity
        if committed != 0 and (qty > 0) != (committed > 0):
            return None
        return created_at + signal.valid_for

    def _market_order_fill_timeout(
        self,
        signal: Signal,
        qty: Decimal,
        sizing_basis: PositionBasis,
    ) -> Optional[timedelta]:
        """Fill-timeout duration for a simulated entry MARKET order, or ``None``.

        Exits (orders that reduce or flip the committed position) are never time-expired,
        matching ``_order_expires_at`` so closing orders on sparse contracts survive until the
        contract's next own bar rather than expiring unfilled. Live ``sends_after_decision``
        entries start their fill-timeout deadline on their first venue offer instead, so
        replay/waiting orders keep their one-try-from-offer contract. ``GTC`` families return
        ``None``.

        Returned as a duration rather than a pre-computed timestamp so ``SimulationExchange``
        anchors the deadline to ``max(created_at, placed_at)`` when a paper ``placement_clock``
        is active (preventing entries placed after a sealing hold or barrier wait from expiring
        before any post-``placed_at`` bar can fill).
        """
        committed = sizing_basis.committed_quantity
        if committed != 0 and (qty > 0) != (committed > 0):
            return None
        if sends_after_decision(self._adapter):
            return None
        return self._market_order_ttl_duration(signal.instrument_id)

    def _queue_market_order(
        self, signal: Signal, qty: Decimal, created_at: datetime, *, engine_owned: bool = False
    ) -> None:
        bar_price = self._execution_price_for(signal.instrument_id)
        if bar_price is not None and not bar_price.is_finite():
            bar_price = None
        pending = self._submit_order(
            SubmitOrder(
                order_id=str(uuid.uuid4()),
                signal=signal,
                instrument_id=signal.instrument_id,
                quantity=qty,
                order_type=SignalOrderType.MARKET,
                stop_price=None,
                limit_price=None,
                created_bar_end=created_at,
                ttl_bars=self._market_order_ttl_bars(signal.instrument_id),
                expires_at=None,
                signal_bar_price=bar_price,
            ),
            engine_owned=engine_owned,
        )
        if self._on_order_queued:
            self._on_order_queued(pending)

    def _reconcile_sub_minimum_state(self, timestamp: datetime) -> None:
        """After fills: retire residuals that are now flat, and once a top-up buy
        has filled sell the whole (now above-minimum) position."""
        for signal, top_up_quantity in self._deferred_top_ups:
            self._queue_market_order(signal, top_up_quantity, timestamp, engine_owned=True)
        self._deferred_top_ups.clear()
        for instrument_id in list(self._sub_minimum.residuals):
            self._sub_minimum.clear_if_flat(
                instrument_id, self._tracker.get_position_quantity(instrument_id)
            )
        for instrument_id, expected_held in self._sub_minimum.top_ups_in_flight.items():
            held = self._tracker.get_position_quantity(instrument_id)
            # Sell only when the position is EXACTLY what the top-up buy produces:
            # a superseded/partially-filled buy leaves some other position that
            # the strategy (or a stop) now owns, and liquidating it would override
            # them.
            if held == expected_held:
                signal = Signal(
                    signal_id=str(uuid.uuid4()),
                    strategy_id=type(self._strategy).__name__,
                    instrument_id=instrument_id,
                    timestamp=timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    confidence=1.0,
                    reason="sub_minimum_top_up_exit",
                )
                try:
                    self._cancel_pending_orders_for_instrument(
                        instrument_id, order_type=SignalOrderType.MARKET
                    )
                except OrderCancelHeldError:
                    # No exit queued while an order on this
                    # instrument is held; the top-up stays in flight and the
                    # next bar retries.
                    continue
                self._queue_market_order(signal, -held, timestamp)
                self._sub_minimum.top_up_done(instrument_id)
                logger.warning(
                    "sub_minimum_top_up_filled_exiting",
                    extra={"instrument_id": instrument_id, "exit_quantity": str(-held)},
                )
            elif not any(o.instrument_id == instrument_id for o in self._exchange.open_orders()):
                self._sub_minimum.top_up_done(instrument_id)
                logger.error(
                    "sub_minimum_top_up_abandoned",
                    extra={
                        "instrument_id": instrument_id,
                        "held_quantity": str(held),
                        "expected_quantity": str(expected_held),
                    },
                )

    def _sizing_basis_for_signal(
        self, signal: Signal, price: Optional[Decimal], as_of: datetime
    ) -> PositionBasis:
        """Build the ``PositionBasis`` used to size this signal's order, excluding a stale in-flight
        MARKET order that its cancel-before-queue is about to supersede (else a restated target
        sizes ``target - (stale + new)`` and under-sizes). Only MARKET orders count in
        ``in_flight_quantity``.

        The excluded direction must match the sign of the ACTUAL order, not of the target (settled
        100, target 80 gives qty -20), so an unexcluded probe derives that sign first.
        STOP/CANCEL/TRAIL signals get no exclusions.
        """
        orders = self._exchange.orders_for_instrument(signal.instrument_id)
        portfolio = self._portfolio_after_decided_exits()
        unexcluded_basis = order_book.position_basis(orders, signal.instrument_id, portfolio, as_of)
        if not orders or signal.order_type not in (
            SignalOrderType.MARKET,
            SignalOrderType.LIMIT,
        ):
            return unexcluded_basis
        target_qty = self._signal_processor.target_quantity(signal, unexcluded_basis.equity, price)
        provisional_order_qty = (
            None if target_qty is None else target_qty - unexcluded_basis.committed_quantity
        )
        # When target already equals committed_quantity (e.g. a LIMIT replacing an equal-size
        # MARKET order, including a short close), provisional_order_qty is 0; derive the
        # replacement order's side against settled_quantity instead of defaulting to sell (False).
        order_side_qty = (
            target_qty - unexcluded_basis.settled_quantity
            if (
                target_qty is not None
                and provisional_order_qty is not None
                and abs(provisional_order_qty) < FLAT_QUANTITY_EPSILON
            )
            else provisional_order_qty
        )
        direction_positive = order_side_qty is not None and order_side_qty > 0

        exclude_predicates: List[Tuple[SignalOrderType, Optional[bool]]] = []
        if signal.order_type == SignalOrderType.MARKET:
            # Mirrors the unconditional MARKET cancel: any prior MARKET
            # order for this instrument is superseded, regardless of
            # direction (see the MARKET branch below).
            exclude_predicates = [(SignalOrderType.MARKET, None)]
        elif signal.order_type == SignalOrderType.LIMIT:
            # An unconditional MARKET close to flat queued in this step always wins
            # over a passive take-profit LIMIT targeting flat (both long and short);
            # an unfilled MARKET close from an earlier step still gives way to a later LIMIT.
            if (
                target_qty == 0
                and provisional_order_qty is not None
                and abs(provisional_order_qty) < FLAT_QUANTITY_EPSILON
                and unexcluded_basis.settled_quantity * unexcluded_basis.in_flight_quantity < 0
                and any(
                    order.order_id in self._step_queued_market_order_ids
                    and not order.reduce_only
                    and order.order_type is SignalOrderType.MARKET
                    and order.quantity * unexcluded_basis.settled_quantity < 0
                    for order in orders
                )
            ):
                return unexcluded_basis
            # Mirrors the symmetric same-direction MARKET cancel
            # (see the LIMIT branch below).
            exclude_predicates = [(SignalOrderType.MARKET, direction_positive)]

        return order_book.position_basis(
            orders,
            signal.instrument_id,
            portfolio,
            as_of,
            exclude_predicates=exclude_predicates,
        )

    def _is_pure_market_reduction(self, signal: Signal, as_of: datetime) -> bool:
        """Whether the signal's sized MARKET order only shrinks the committed position
        (opposite sign, no larger than it); a flip, a flat-to-open order or any
        LIMIT/STOP/TRAIL/CANCEL signal is not."""
        if signal.order_type is not SignalOrderType.MARKET:
            return False
        price = self._get_execution_price(signal)
        if price is None:
            return False
        basis = self._sizing_basis_for_signal(signal, price, as_of)
        quantity = self._signal_processor.compute_order_quantity(
            signal,
            basis,
            price,
            exact_shares=signal.signal_id in self._exact_share_signal_ids,
        )
        if quantity is None:
            return False
        committed = basis.committed_quantity
        return committed * quantity < 0 and abs(quantity) <= abs(committed)

    def _process_signal_with_reason(
        self,
        signal: Signal,
        current_bar: Bar,
    ) -> Optional[str]:
        """Process a signal against the instrument's own stored bar (see ``_process_signal_at``)."""
        return self._process_signal_at(
            signal, self._bar_end_instant(current_bar, self._config.primary_frequency), current_bar
        )

    def _process_signal_at(
        self,
        signal: Signal,
        as_of: datetime,
        current_bar: Optional[Bar],
    ) -> Optional[str]:
        """Process a signal: session gate -> quantity -> route by order type.

        ``as_of`` stamps every order. ``current_bar`` is the instrument's own stored bar, or
        None for a quote-priced followed market that never traded; the caller
        guarantees such an instrument is not calendar-bound and has no A-share policy, so the
        session and A-share gates that read the bar are skipped for it.

        Orders are queued as pending and filled on the next bar (Bar T+1).
        Returns None when queued, else why the signal was suppressed.
        """
        # Equity trading-session gate: refuse before any pricing or quantity work.
        session_reason = (
            None if current_bar is None else self._check_trading_session(signal, current_bar)
        )
        if session_reason is not None:
            return session_reason

        if signal.order_type == SignalOrderType.CANCEL:
            self._cancel_for_signal(signal)
            return None

        # A MARKET FLAT target retracts any unfilled ENTRY for this instrument
        # before sizing. An in-flight MARKET entry is part of PositionBasis, so
        # without this a FLAT target would size a real close against a position
        # that never filled (or leave the entry alive to open a position after
        # the strategy said flat). Closes of filled positions are untouched.
        # Gated to MARKET: a protective STOP or LIMIT that is flat-valued is an
        # exit to be queued, not a retraction, and must not cancel a same-bar
        # entry. This is not redundant with the CANCEL branch: it covers the
        # ordinary TARGET_* flat signals that never carry CANCEL.
        if (
            signal.order_type == SignalOrderType.MARKET
            and signal.signal_type in _FLAT_TARGET_SIGNAL_TYPES
            and signal.value == 0
        ):
            self._cancel_pending_entries_for_instrument(
                signal.instrument_id, SignalOrderType.MARKET, for_exit=True
            )

        # Get execution price for quantity calculation (engine-internal pricing).
        price = self._get_execution_price(signal)
        if price is None:
            return "no_price"

        # Route by order type — Signal.order_type has a dataclass default of
        # SignalOrderType.MARKET so it is never None; use directly.
        order_type = signal.order_type

        # Compute order quantity against the instrument's committed
        # PositionBasis (settled + in-flight, exclusion-aware for this
        # signal's own supersede-cancel -- see _sizing_basis_for_signal),
        # not raw settled Portfolio. compute_order_quantity applies the
        # economic no-trade band and returns None below its own threshold —
        # single threshold, single place (no duplicate MIN_ORDER_SIZE check).
        sizing_basis = self._sizing_basis_for_signal(signal, price, as_of)
        if order_type is SignalOrderType.STOP and signal.stop_price is not None:
            instrument_orders = self._exchange.orders_for_instrument(signal.instrument_id)
            if not self._adapter.is_simulated and order_book.stop_waits_for_limit_turn(
                sizing_basis, instrument_orders, signal.stop_price, price
            ):
                return QUANTITY_TOO_SMALL_REASON
            is_flat_target = signal.signal_type in _FLAT_TARGET_SIGNAL_TYPES and signal.value == 0
            sizing_basis = order_book.stop_basis(
                sizing_basis,
                instrument_orders,
                signal.stop_price,
                price,
                to_flat=is_flat_target,
            )
        verdict = self._size_signal(signal, sizing_basis, price, current_bar, as_of)
        if verdict.reject_reason is not None:
            return verdict.reject_reason
        if self._is_instrument_close_only(signal.instrument_id):
            capped = self._close_only_quantity(signal.instrument_id, verdict.quantity)
            if capped is None:
                return (
                    LOSS_RECORD_LOST_CLOSE_ONLY_REASON
                    if self.loss_limits_record_lost
                    else "account_comparison_mismatch"
                )
            if capped != verdict.quantity:
                held = self._tracker.get_position_quantity(signal.instrument_id)
                verdict = replace(verdict, quantity=capped, target_quantity=held + capped)

        signal_bar_price = _signal_bar_price(current_bar, price)
        dispatch_ctx = _SignalDispatchContext(
            signal=signal,
            as_of=as_of,
            sizing_basis=sizing_basis,
            signal_bar_price=signal_bar_price,
        )
        reject_reason = self._dispatch_sized_signal(dispatch_ctx, order_type, verdict)
        # A queued close whose short part was dropped reports the drop, not "queued".
        return reject_reason or verdict.cut_reason

    def _dispatch_sized_signal(
        self,
        ctx: _SignalDispatchContext,
        order_type: SignalOrderType,
        verdict: VenueSizingVerdict,
    ) -> Optional[str]:
        signal = ctx.signal
        qty = verdict.quantity
        newly_queued = True
        if order_type == SignalOrderType.MARKET:
            pending = self._queue_market_signal(
                signal, qty, ctx.as_of, ctx.sizing_basis, signal_bar_price=ctx.signal_bar_price
            )
        elif order_type == SignalOrderType.LIMIT:
            limit_price = signal.limit_price
            if limit_price is None:
                self._exchange.record_unsubmitted(SignalOrderType.LIMIT)
                return "no_limit_price"
            limit_reason = self._limit_price_reject_reason(signal, limit_price)
            if limit_reason is not None:
                return limit_reason
            pending, newly_queued = self._queue_limit_signal(ctx, limit_price, verdict)
        elif order_type == SignalOrderType.STOP:
            stop_price = signal.stop_price
            if stop_price is None:
                self._exchange.record_unsubmitted(SignalOrderType.STOP)
                return "no_stop_price"
            stop_reason = self._stop_price_reject_reason(signal, stop_price)
            if stop_reason is not None:
                return stop_reason
            pending, newly_queued = self._queue_stop_signal(ctx, stop_price, qty)
        if newly_queued:
            self._announce_queued_order(signal, pending, qty, order_type)
        return None

    def _announce_queued_order(
        self, signal: Signal, pending: PendingOrder, qty: Decimal, order_type: SignalOrderType
    ) -> None:
        if self._on_order_queued:
            self._on_order_queued(pending)

        # Structured logging: order submitted
        log_order_submitted(
            signal.timestamp,
            QueuedOrder(
                order_id=pending.order_id,
                instrument_id=signal.instrument_id,
                side="buy" if qty > 0 else "sell",
                quantity=abs(qty),
                order_type=order_type.value,
                price=pending.limit_price,
            ),
            reason=signal.reason,
        )

        # Plaintext twin of the structured event above; per-order, so DEBUG
        # (the structured channel carries it at INFO for live/paper).
        logger.debug(
            "ORDER_SUBMITTED: id=%s side=%s qty=%s price=%s type=%s inst=%s",
            pending.order_id,
            "buy" if qty > 0 else "sell",
            abs(qty),
            pending.limit_price if order_type != SignalOrderType.MARKET else "MARKET",
            order_type.value,
            signal.instrument_id,
        )

    def _cancel_for_signal(self, signal: Signal) -> None:
        """A CANCEL signal: retract this instrument's pending orders it scopes; queue nothing."""
        direction_positive: Optional[bool] = (
            None if signal.cancel_side is None else signal.cancel_side is CancelSide.BUY
        )
        if signal.entries_only:
            # Pipeline OrderType.CANCEL (undirected): retract pending
            # ENTRIES only, LIMIT and MARKET. Closes of a filled position
            # (take-profit LIMIT) and protective STOPs are never matched.
            # No new order is queued, so this skips the price/quantity/
            # A-share-policy gates below, which exist only to size one.
            self._cancel_pending_entries_for_instrument(
                signal.instrument_id,
                SignalOrderType.LIMIT,
                direction_positive=direction_positive,
            )
            self._cancel_pending_entries_for_instrument(
                signal.instrument_id,
                SignalOrderType.MARKET,
                direction_positive=direction_positive,
            )
            return
        # Scoped to LIMIT only (both sides when cancel_side is None, or the requested side only):
        # never touches protective STOPs or in-flight MARKET orders.
        self._cancel_pending_orders_for_instrument(
            signal.instrument_id,
            order_type=SignalOrderType.LIMIT,
            direction_positive=direction_positive,
        )

    def _apply_a_share_sizing(
        self,
        signal: Signal,
        qty: Decimal,
        current_bar: Optional[Bar],
        decided_at: datetime,
        sizing_basis: PositionBasis,
    ) -> VenueSizingVerdict:
        if self._a_share_policy is None or signal.signal_type is SignalType.TARGET_QUANTITY:
            return VenueSizingVerdict(qty, None)
        if (
            current_bar is not None
            and self._a_share_policy.session_block_reason(signal.instrument_id, now=decided_at)
            is not None
        ):
            a_share_reason = self._check_a_share_policy(
                signal, qty, signal.order_type, current_bar, sizing_basis
            )
            if a_share_reason is not None:
                return VenueSizingVerdict(Decimal("0"), a_share_reason)
        rounded = self._a_share_policy.round_sized_quantity(
            qty, signal.instrument_id, now=decided_at
        )
        if rounded == 0:
            return VenueSizingVerdict(rounded, A_SHARE_BELOW_ONE_LOT_REASON)
        return VenueSizingVerdict(rounded, None)

    def _size_signal(
        self,
        signal: Signal,
        sizing_basis: PositionBasis,
        price: Decimal,
        current_bar: Optional[Bar],
        decided_at: datetime,
    ) -> VenueSizingVerdict:
        """Size ``signal`` and pass it through every pre-queue gate: the no-trade band, the
        skipped-instrument entry block, the venue minimum, the pre-trade limits and the A-share
        rules. The verdict is the quantity to queue or the reason it is not queued."""
        exact_shares = signal.signal_id in self._exact_share_signal_ids
        bypass_rebalance_band = (
            self._config.monthly_contribution is not None
            and self._tracker.cash >= MIN_MONTHLY_CONTRIBUTION_CASH
        )
        sized = self._signal_processor.size_order(
            signal,
            sizing_basis,
            price,
            exact_shares=exact_shares,
            bypass_rebalance_band=bypass_rebalance_band,
        )
        if sized.quantity is None:
            if exact_shares:
                # Already at the share target: no copied exit is pending any more.
                self._clear_copied_exit_below_venue_min(signal.instrument_id)
            return VenueSizingVerdict(
                Decimal("0"), sized.reject_reason or QUANTITY_TOO_SMALL_REASON
            )
        qty = sized.quantity
        target_override: Optional[Decimal] = None
        # A step with a refused intent: nothing new or larger, against what is really held.
        # A reversal keeps the part that closes the held position.
        if signal.signal_id in self._reduce_only_signal_ids:
            position = self._tracker.portfolio.get_position(signal.instrument_id)
            held = Decimal("0") if position is None else position.quantity
            if held * qty >= 0:
                return VenueSizingVerdict(qty, HELD_BACK_REASON)
            if abs(qty) > abs(held):
                qty = -held
                target_override = Decimal("0")
        # Standing order 13: a skipped instrument (no warmup history, or an open
        # gap in its bars) may not open or grow exposure via a NEW signal;
        # reduce-only exits pass. NOT covered (needs the user's go, standing order 13
        # forbids new order behaviour): entry orders already resting in the pending
        # queue (a cancel would go at ``_cancel_pending_entries_for_instrument``,
        # the same site the settlement path uses) and the sub-minimum top-up in
        # ``_size_against_venue_minimum``. Resting orders surface as
        # ``pending_order_ids`` on the unmanaged-position alert.
        if signal.instrument_id in self.skipped_ledger.entry_blocked_instruments():
            committed = sizing_basis.committed_quantity
            after = committed + qty
            reduces_only = (
                committed != 0 and after * committed >= 0 and abs(after) <= abs(committed)
            )
            if not reduces_only:
                logger.warning(
                    "skipped_instrument_entry_suppressed",
                    extra={"instrument_id": signal.instrument_id, "quantity": str(qty)},
                )
                return VenueSizingVerdict(qty, SKIPPED_ENTRY_BLOCKED_REASON)
        venue_verdict = self._size_against_venue_minimum(signal, sizing_basis, qty, price)
        if venue_verdict.reject_reason is not None:
            return venue_verdict
        qty = venue_verdict.quantity

        limit_verdict = self._admit_against_pre_trade_limits(
            signal, sizing_basis, qty, price, decided_at
        )
        if limit_verdict.reject_reason is not None:
            return limit_verdict
        target_override = _clipped_limit_target(
            sizing_basis, qty, limit_verdict.cut_reason, target_override
        )
        qty = limit_verdict.quantity

        # Under the A-share policy an engine-sized order (weight, notional, score)
        # becomes a legal A-share size: buys round DOWN to 100-share lots, sells to whole
        # shares. An exact TARGET_QUANTITY is left as asked so a bad lot is still rejected.
        a_share_size = self._apply_a_share_sizing(
            signal, qty, current_bar, decided_at, sizing_basis
        )
        if a_share_size.reject_reason is not None:
            return a_share_size
        qty = a_share_size.quantity

        # A-share pre-trade market-rule gate. When enabled, reject
        # orders that violate T+1 / lot-size / price-band / no-short rules
        # before they are queued. prev_close is the current sealed session
        # close (the reference for the next session's price band); the ledger
        # day is derived from the bar timestamp (Asia/Shanghai).
        a_share_reason = (
            None
            if current_bar is None
            else self._check_a_share_policy(
                signal, qty, signal.order_type, current_bar, sizing_basis
            )
        )
        if a_share_reason is not None:
            return VenueSizingVerdict(qty, a_share_reason)
        return VenueSizingVerdict(qty, None, limit_verdict.cut_reason, target_override)

    def _queue_market_signal(
        self,
        signal: Signal,
        qty: Decimal,
        as_of: datetime,
        sizing_basis: PositionBasis,
        *,
        signal_bar_price: Optional[Decimal] = None,
    ) -> PendingOrder:
        # A market order is the strategy's CURRENT target for this
        # instrument, sized as a delta (target - current position) at THIS
        # tick. Cancel any earlier unfilled market order for the same
        # instrument first so the fresh target supersedes the stale one —
        # mirrors the LIMIT/STOP cancel-before-queue paths below.
        #
        # Without this, market orders ACCUMULATE whenever the instrument's
        # own bars are sparser than the tick cadence — e.g. a rolling
        # prediction contract whose exit intent is re-emitted every engine
        # tick off a reference bar, while the contract itself only prints a
        # bar every few minutes. try_fill_all only fills an order against a
        # bar for its OWN instrument, so N delta-sized orders pile up and
        # then BURST-FILL together on the contract's next bar: the first
        # fill reaches the target (e.g. flat), and every extra fill reverses
        # and grows the position. Because each bar re-sizes the exit against
        # the now-larger position, |position| compounds by ~N per bar and
        # explodes geometrically. Cancel-before-queue guarantees at most one pending market
        # order per instrument, so the burst becomes a single correct fill.
        superseded_market = order_book.find_for_cancel(
            self._exchange.open_orders(),
            signal.instrument_id,
            order_type=SignalOrderType.MARKET,
        )
        held = sizing_basis.settled_quantity
        reduces = held * qty < 0 and abs(qty) <= abs(held)
        self._cancel_pending_orders_for_instrument(
            signal.instrument_id,
            order_type=SignalOrderType.MARKET,
            for_exit=reduces,
        )

        # A fresh MARKET order also
        # supersedes a stale, same-direction pending LIMIT order for the
        # same instrument (e.g. a stop-limit escalating to a stop-market
        # once the escalation window elapses). Without this, both orders
        # can be pending when a later bar's OHLC finally satisfies the
        # LIMIT's price condition, and try_fill_all fills BOTH in that
        # one call: the LIMIT flattens the position, then the
        # unconditional, non-reduce-only MARKET fill executes its full,
        # stale pre-flatten size on top, flipping the position to the
        # opposite side.
        self._cancel_pending_orders_for_instrument(
            signal.instrument_id,
            order_type=SignalOrderType.LIMIT,
            direction_positive=(qty > 0),
            for_exit=reduces,
        )
        self._cancel_waiting_stop_limits(signal.instrument_id, qty, for_exit=reduces)

        # Queue for next bar, fills at next bar's OPEN.
        # Market orders fill on the very next bar for their instrument;
        # if a bar-volume cap leaves a remainder, the order is filled partially and
        # (PartialRemainderPolicy) the remainder is dropped or keeps resting; an unfilled order
        # is retried until ttl_bars or event-time expires_at elapses, then released (see
        # _market_order_ttl_bars and _market_order_ttl_duration). This is
        # correct for multi-instrument strategies where different instruments' bars arrive at
        # the same timestamp; the timestamp check in try_fill_all enforces next-bar semantics.
        created_at = as_of
        pending = self._submit_order(
            SubmitOrder(
                # Full UUID4, not truncated: since cancel confirmation began keying on it,
                # order_id is a correctness-critical dict key in
                # IntentEmittingAdapter (not just a log label) — a truncated
                # 32-bit id risks a collision over a long-running engine's
                # lifetime; the full 122 bits makes that negligible.
                order_id=str(uuid.uuid4()),
                signal=signal,
                instrument_id=signal.instrument_id,
                quantity=qty,
                order_type=SignalOrderType.MARKET,
                stop_price=None,
                limit_price=None,
                created_bar_end=created_at,
                ttl_bars=self._market_order_ttl_bars(signal.instrument_id),
                expires_at=self._order_expires_at(signal, created_at, qty, sizing_basis),
                fill_timeout_duration=self._market_order_fill_timeout(signal, qty, sizing_basis),
                after_decided_exit=self._protective_exit.is_exit_decided(signal.instrument_id),
                supersedes_order_id=next(
                    (o.order_id for o in superseded_market if (o.quantity > 0) == (qty > 0)),
                    None,
                ),
                signal_bar_price=signal_bar_price,
            )
        )
        if superseded_market and sizing_basis.settled_quantity == 0:
            self._cancel_orphaned_flat_stops(signal.instrument_id)
        self._step_queued_market_order_ids.add(pending.order_id)
        for old in superseded_market:
            logger.info(
                "pending_order_superseded",
                extra={
                    "order_id": old.order_id,
                    "replaced_by": pending.order_id,
                    "instrument_id": old.instrument_id,
                    "quantity": str(old.quantity),
                    "bars_elapsed": old.bars_elapsed,
                },
            )
        return pending

    def _limit_price_reject_reason(self, signal: Signal, limit_price: Decimal) -> Optional[str]:
        """Why a LIMIT signal at ``limit_price`` cannot be queued (a price outside the domain)."""
        if self._config.price_domain is not None and not is_price_admitted(
            self._config.price_domain, limit_price
        ):
            logger.warning(
                _PRICE_OUTSIDE_DOMAIN,
                extra={
                    "instrument_id": signal.instrument_id,
                    "order_type": "limit",
                    "price": str(limit_price),
                    "domain_min": str(self._config.price_domain.min_price),
                    "domain_max": str(self._config.price_domain.max_price),
                },
            )
            return _PRICE_OUTSIDE_DOMAIN
        return None

    def _cancel_waiting_stop_limits(
        self,
        instrument_id: str,
        qty: Decimal,
        limit_price: Optional[Decimal] = None,
        *,
        triggered_before: Optional[datetime] = None,
        for_exit: bool = False,
    ) -> None:
        """Cancel the triggered stop-limits that a new order for ``qty`` replaces: it exits all
        the units they still can, at the market, or at a ``limit_price`` the market meets no later.
        After a part sale, or beside a take-profit further away, the stop-limit still protects the
        rest of the position. One for a part of the position would sell too much after that sale,
        and so would what a thin bar left of a stop for a part that has not triggered."""
        held = abs(self._tracker.get_position_quantity(instrument_id))

        def is_no_further(limit: Decimal, price: Optional[Decimal]) -> bool:
            return price is not None and (limit >= price if qty > 0 else limit <= price)

        def is_replaced(order: PendingOrder) -> bool:
            if order.triggered_at is None:
                # A rest without a lifetime. One of a stop to flat, or past it, stays.
                return (
                    order.ttl_bars == GTC_TTL_BARS
                    and order.signal.value * order.quantity < 0
                    and (limit_price is None or is_no_further(limit_price, order.trigger_price))
                )
            if order.limit_price is None:
                return False
            if triggered_before is not None and order.triggered_at >= triggered_before:
                return False
            if abs(qty) < held and order.signal.value * order.quantity >= 0:
                return False
            return limit_price is None or is_no_further(limit_price, order.limit_price)

        self._cancel_pending_orders_for_instrument(
            instrument_id,
            order_type=SignalOrderType.STOP,
            direction_positive=(qty > 0),
            order_filter=is_replaced,
            for_exit=for_exit,
        )

    def _queue_limit_signal(
        self,
        ctx: _SignalDispatchContext,
        limit_price: Decimal,
        verdict: VenueSizingVerdict,
    ) -> Tuple[PendingOrder, bool]:
        signal = ctx.signal
        as_of = ctx.as_of
        sizing_basis = ctx.sizing_basis
        signal_bar_price = ctx.signal_bar_price
        qty = verdict.quantity
        self._cancel_waiting_stop_limits(signal.instrument_id, qty, limit_price)
        target = (
            (
                sizing_basis.committed_quantity + qty
                if verdict.target_quantity is None
                else verdict.target_quantity
            )
            if self._adapter.is_simulated
            else None
        )

        # Preserve an unchanged resting LIMIT order on the same instrument+side (identical price,
        # remaining quantity, target, and post_only flag) so order identity, queue priority, and
        # resting age survive across bars without cancel-replace churn.
        existing_limits = order_book.find_for_cancel(
            self._exchange.open_orders(),
            signal.instrument_id,
            order_type=SignalOrderType.LIMIT,
            direction_positive=(qty > 0),
        )
        if (
            len(existing_limits) == 1
            and existing_limits[0].limit_price == limit_price
            and existing_limits[0].quantity == qty
            and existing_limits[0].post_only == signal.post_only
            and (
                target is None
                or (
                    existing_limits[0].target is not None
                    and abs(existing_limits[0].target - target) < FLAT_QUANTITY_EPSILON
                )
            )
        ):
            self._cancel_pending_orders_for_instrument(
                signal.instrument_id,
                order_type=SignalOrderType.MARKET,
                direction_positive=(qty > 0),
            )
            return existing_limits[0], False

        # Cancel existing pending limits for same instrument+direction
        self._cancel_pending_orders_for_instrument(
            signal.instrument_id,
            order_type=SignalOrderType.LIMIT,
            direction_positive=(qty > 0),
        )

        # Symmetric: also cancel a
        # stale, same-direction pending MARKET order for this
        # instrument, so the fix holds regardless of which order type
        # the strategy happens to queue first (PendingOrderQueue.add()
        # just appends -- order type is never sorted). See
        # fill_semantics.md.
        self._cancel_pending_orders_for_instrument(
            signal.instrument_id,
            order_type=SignalOrderType.MARKET,
            direction_positive=(qty > 0),
        )

        # Queue for next bar
        created_at = as_of
        pending = self._submit_order(
            SubmitOrder(
                # Full UUID4, not truncated (see the MARKET branch above).
                order_id=str(uuid.uuid4()),
                signal=signal,
                instrument_id=signal.instrument_id,
                quantity=qty,
                order_type=SignalOrderType.LIMIT,
                stop_price=None,
                limit_price=limit_price,
                created_bar_end=created_at,
                ttl_bars=resolve_order_lifetime_policy(signal.instrument_id).limit_ttl_bars(
                    self._config.limit_order_ttl_bars
                ),
                expires_at=self._order_expires_at(signal, created_at, qty, sizing_basis),
                post_only=signal.post_only,
                after_decided_exit=self._protective_exit.is_exit_decided(signal.instrument_id),
                supersedes_order_id=next((o.order_id for o in existing_limits), None),
                target=target,
                signal_bar_price=signal_bar_price,
            )
        )
        return pending, True

    def _stop_price_reject_reason(self, signal: Signal, stop_price: Decimal) -> Optional[str]:
        """Why a STOP at ``stop_price`` cannot be queued (a price outside the domain)."""
        # A STOP signal is a stop-limit only when the strategy supplies the
        # limit price; a bare STOP is a market stop. None is how
        # PendingOrder.limit_price says "no limit cap", which routes
        # ExecutionAdapter.try_fill_stop_order to its pure-stop branch and
        # applies slippage adversely. Passing stop_price unconditionally
        # made every plain stop fill at exactly its own trigger with ZERO
        # slippage — strictly optimistic, and it left the adapter's
        # pure-stop branch dead. The production TRAIL path builds an
        # adverse limit itself (protective_exit.py: effective_stop scaled by
        # stop_limit_slip_bps) and is unaffected.
        stop_limit_price = signal.limit_price

        if self._config.price_domain is not None:
            # Both venue-facing prices are checked for full symmetry with
            # the LIMIT branch: stop_price is the trigger the venue quotes
            # against, and stop_limit_price (when set -- None means "no
            # cap", not a real price) is a second real order price on a
            # genuine stop-limit.
            stop_price_admitted = is_price_admitted(self._config.price_domain, stop_price)
            stop_limit_price_admitted = stop_limit_price is None or is_price_admitted(
                self._config.price_domain, stop_limit_price
            )
            if not (stop_price_admitted and stop_limit_price_admitted):
                logger.warning(
                    _PRICE_OUTSIDE_DOMAIN,
                    extra={
                        "instrument_id": signal.instrument_id,
                        "order_type": "stop",
                        "price": str(stop_price),
                        "stop_limit_price": str(stop_limit_price),
                        "domain_min": str(self._config.price_domain.min_price),
                        "domain_max": str(self._config.price_domain.max_price),
                    },
                )
                return _PRICE_OUTSIDE_DOMAIN
        return None

    def _queue_stop_signal(
        self,
        ctx: _SignalDispatchContext,
        stop_price: Decimal,
        qty: Decimal,
    ) -> Tuple[PendingOrder, bool]:
        signal = ctx.signal
        as_of = ctx.as_of
        sizing_basis = ctx.sizing_basis
        signal_bar_price = ctx.signal_bar_price
        stop_limit_price = signal.limit_price
        superseded = order_book.find_for_cancel(
            self._exchange.open_orders(),
            signal.instrument_id,
            order_type=SignalOrderType.STOP,
            direction_positive=(qty > 0),
        )
        # A stop whose live exit is open stays triggered, whatever stop the strategy sends now.
        for order in superseded:
            if self._exchange.open_exits.sends(order):
                return order, False
        # An unchanged stop-limit that already triggered keeps waiting: replacing it would make
        # the same stop trigger a second time, and a split raise keeps its old piece at the
        # exchange. Only pieces already at the venue stay; unplaced split remainders are retired
        # so a stale trigger never fires on a subsequent entry.
        resting_triggered = [
            o
            for o in superseded
            if stop_limit_price is not None
            and o.triggered_at is not None
            and o.trigger_price == stop_price
            and o.limit_price == stop_limit_price
            and not is_unsent(self._adapter, o.order_id)
        ]
        covered = sum((abs(o.quantity) for o in resting_triggered), Decimal("0"))
        target_abs = abs(qty)
        exact_cover = min(covered, abs(sizing_basis.committed_quantity)) == target_abs
        keep_resting = bool(resting_triggered) and (
            exact_cover or (sends_after_decision(self._adapter) and target_abs > covered)
        )
        if keep_resting:
            resting_ids = {o.order_id for o in resting_triggered}
            stale = [o for o in superseded if o.order_id not in resting_ids]
            if stale:
                self._cancel_pending_orders_for_instrument(
                    signal.instrument_id,
                    order_type=SignalOrderType.STOP,
                    direction_positive=(qty > 0),
                    order_filter=lambda o: o.order_id not in resting_ids,
                    for_exit=True,
                )
            if exact_cover:
                return resting_triggered[0], False
            qty = Decimal(target_abs) if qty > 0 else Decimal(-target_abs)
            qty = qty - sum((o.quantity for o in resting_triggered), Decimal("0"))
            superseded = stale
        elif superseded:
            # Cancel existing pending stops for same instrument+direction
            self._cancel_pending_orders_for_instrument(
                signal.instrument_id,
                order_type=SignalOrderType.STOP,
                direction_positive=(qty > 0),
                for_exit=True,
            )

        # STOP TTL from the family policy (1 bar): strategy resubmits every bar
        pending = self._submit_order(
            SubmitOrder(
                # Full UUID4, not truncated (see the MARKET branch above).
                order_id=str(uuid.uuid4()),
                signal=signal,
                instrument_id=signal.instrument_id,
                quantity=qty,
                order_type=SignalOrderType.STOP,
                stop_price=stop_price,
                limit_price=stop_limit_price,
                created_bar_end=as_of,
                ttl_bars=resolve_order_lifetime_policy(signal.instrument_id).stop_ttl_bars,
                reduce_only=True,
                after_decided_exit=self._protective_exit.is_exit_decided(signal.instrument_id),
                supersedes_order_id=next((o.order_id for o in superseded), None),
                signal_bar_price=signal_bar_price,
            )
        )
        return pending, True


def _signal_bar_price(
    current_bar: Optional[Bar], fallback_price: Optional[Decimal]
) -> Optional[Decimal]:
    """Close price of the bar that triggered the signal, falling back to the sizing price."""
    if current_bar is not None:
        close_price = Decimal(str(current_bar.close))
        if close_price.is_finite():
            return close_price
    if fallback_price is not None and fallback_price.is_finite():
        return fallback_price
    return None


def _clipped_limit_target(
    sizing_basis: PositionBasis,
    pre_limit_qty: Decimal,
    cut_reason: Optional[str],
    existing: Optional[Decimal],
) -> Optional[Decimal]:
    """Post-limit target when ``allow_short=False`` clipped a sell against settled shares."""
    if cut_reason == LONG_ONLY_SHORT_NOT_SENT_REASON:
        return max(sizing_basis.committed_quantity + pre_limit_qty, Decimal("0"))
    return existing
