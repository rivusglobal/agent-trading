"""``PendingOrderViewConsumer`` -- a pipeline strategy that
reads the engine's pending-order view.
Checked with ``issubclass(type(...))`` at one site, ``TradingEngine.__init__``, which injects the
view before the first evaluation in backtest, paper and live.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.strategies.pipeline.views.pending_order_view import PendingOrderView


@runtime_checkable
class PendingOrderViewConsumer(Protocol):
    """A strategy that needs to know whether its own orders are still in flight.

    ``TradingEngine.__init__`` injects the view before the first evaluation in every run mode.
    """

    def set_pending_order_view(self, view: PendingOrderView) -> None: ...
