"""Read-only view of an ``Exchange``'s book and fill counters (exchange-client refactor)."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.strategies.pipeline.constraint_resolver import ConstraintAdjustment
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts


@dataclass(frozen=True)
class ExchangeSnapshot:
    orders: tuple[PendingOrder, ...]
    order_lifecycle: OrderLifecycleCounts
    limit_order_fills: int
    skipped_limit_orders: int
    stop_order_fills: int
    skipped_stop_orders: int
    market_order_fills: int
    market_order_retries: int
    cash_refusals: tuple[ConstraintAdjustment, ...]
