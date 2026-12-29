"""The engine's implementation of ``PendingOrderView`` over its ``Exchange`` book."""

from __future__ import annotations

from typing import Final, Mapping, Optional, Tuple

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.views.pending_order_view import PendingOrderInfo
from rivus.core.trading.engine.exchange import Exchange

_ORDER_TYPE_MAP: Final[Mapping[SignalOrderType, OrderType]] = {
    SignalOrderType.MARKET: OrderType.MARKET,
    SignalOrderType.LIMIT: OrderType.LIMIT,
    SignalOrderType.STOP: OrderType.STOP,
}


def _to_info(order: PendingOrder) -> PendingOrderInfo:
    if order.quantity > 0:
        side = Side.LONG
    elif order.quantity < 0:
        side = Side.SHORT
    else:
        side = Side.FLAT
    return PendingOrderInfo(
        order_id=order.order_id,
        instrument_id=order.instrument_id,
        side=side,
        order_type=_ORDER_TYPE_MAP[order.order_type],
        remaining_quantity=abs(order.quantity),
        limit_price=order.limit_price,
        stop_price=order.trigger_price,
        post_only=order.post_only,
        bars_resting=order.bars_elapsed,
        created_at=order.created_bar_timestamp,
        ttl_bars=order.ttl_bars,
        expires_at=order.expires_at,
        reduce_only=order.reduce_only,
    )


class QueuePendingOrderView:
    """Read-only: answers from the live book on every call, holds no copy."""

    def __init__(self, exchange: Exchange) -> None:
        self._exchange = exchange

    def has_pending(self, instrument_id: str) -> bool:
        return bool(self._exchange.orders_for_instrument(instrument_id))

    def pending_orders(
        self,
        instrument_id: str,
        *,
        side: Optional[Side] = None,
        order_type: Optional[OrderType] = None,
    ) -> Tuple[PendingOrderInfo, ...]:
        out = []
        for order in self._exchange.orders_for_instrument(instrument_id):
            info = _to_info(order)
            if side is not None and info.side is not side:
                continue
            if order_type is not None and info.order_type is not order_type:
                continue
            out.append(info)
        return tuple(out)

    def all_pending_orders(self) -> Tuple[PendingOrderInfo, ...]:
        return tuple(_to_info(order) for order in self._exchange.open_orders())
