"""Bar Snapshot"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import List, Optional

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams, ProtectiveExitState
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.market_data.bars.bar_builder import Bar


@dataclass(frozen=True)
class PendingOrderSnapshot:
    """Immutable snapshot of a pending order at a point in time."""

    order_id: str
    instrument_id: str
    order_type: str  # "market", "limit", "stop"
    quantity: Decimal
    # Fill price the queue would execute at: the limit price for LIMIT, the
    # stop-limit cap for STOP (None when the stop is uncapped), None for MARKET.
    price: Optional[Decimal]
    trigger_price: Optional[Decimal]  # Stop trigger level (None for market/limit)
    created_bar_timestamp: datetime
    ttl_bars: Optional[int]  # None or 0 = GTC / no expiry
    bars_elapsed: int


@dataclass(frozen=True)
class ProtectiveStopSnapshot:
    """The engine's own stop of one position as it stands after a bar.

    The distances are the ones the strategy sent, negative values included.
    """

    instrument_id: str
    position_side: int  # +1 long, -1 short
    entry_price: Decimal
    hard_stop_distance: Decimal
    arm_distance: Decimal
    trail_distance: Decimal
    trail_stop: Optional[Decimal]
    trail_active: bool

    @property
    def stop_price(self) -> Optional[Decimal]:
        """The tighter of the hard stop and the active trail.

        None when a distance is negative: what that means differs between fill rules 1 and 2.
        """
        if min(self.hard_stop_distance, self.arm_distance, self.trail_distance) < 0:
            return None
        hard_stop = self.entry_price - self.position_side * self.hard_stop_distance
        if not self.trail_active or self.trail_stop is None:
            return hard_stop
        tighter = max if self.position_side > 0 else min
        return tighter(hard_stop, self.trail_stop)


@dataclass(frozen=True)
class BarSnapshot:
    """Immutable snapshot of the engine state at a single bar."""

    timestamp: datetime
    bar_index: int
    bar: Bar
    signals_generated: List[Signal]
    signals_suppressed: List[Signal]
    suppression_reasons: List[str]
    trades_filled: List[Trade]
    pending_orders: List[PendingOrderSnapshot]
    orders_expired: List[PendingOrderSnapshot]
    portfolio: Portfolio
    equity: Decimal
    is_warmup: bool = False
    protective_stops: List[ProtectiveStopSnapshot] = field(default_factory=list)


def snapshot_protective_stop(
    state: ProtectiveExitState, params: ProtectiveExitParams
) -> ProtectiveStopSnapshot:
    return ProtectiveStopSnapshot(
        instrument_id=state.instrument_id,
        position_side=state.position_side,
        entry_price=state.entry_price,
        hard_stop_distance=params.hard_stop_distance,
        arm_distance=params.arm_distance,
        trail_distance=params.trail_distance,
        trail_stop=state.trail_stop,
        trail_active=state.trail_active,
    )


def snapshot_pending_order(order: PendingOrder) -> PendingOrderSnapshot:
    """Convert a mutable PendingOrder to an immutable PendingOrderSnapshot.

    Prices are read from the order's own execution fields — the ones
    ``PendingOrderQueue`` fills against — not from the originating Signal, so a
    recorded timeline describes the fill that could actually occur.
    """
    # Determine price based on order type
    if order.order_type == SignalOrderType.LIMIT:
        # A LIMIT order is matched against order.limit_price.
        price = order.limit_price
        trigger_price = None
    elif order.order_type == SignalOrderType.STOP:
        # _try_fill_stop triggers on order.trigger_price and caps the fill at
        # order.limit_price, where None means "no limit cap" (plain stop).
        price = order.limit_price
        trigger_price = order.trigger_price
    else:
        # Market orders: no price (fills at next bar open)
        price = order.limit_price
        trigger_price = None

    return PendingOrderSnapshot(
        order_id=order.order_id,
        instrument_id=order.instrument_id,
        order_type=order.order_type.value,
        quantity=order.quantity,
        price=price,
        trigger_price=trigger_price,
        created_bar_timestamp=order.created_bar_timestamp,
        ttl_bars=order.ttl_bars,
        bars_elapsed=order.bars_elapsed,
    )
