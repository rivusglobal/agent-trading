"""Strategy — the single engine-facing pipeline contract.

Exactly one interface the engine calls: ``target_intents(ctx, portfolio) ->
list[TradingIntent]``. The portfolio is an ARGUMENT, never a context member.
A strategy reads the world through the :class:`DataContext` and
returns the target book as a list of :class:`TradingIntent`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.trading_intent import TradingIntent


@runtime_checkable
class Strategy(Protocol):
    """The engine-facing strategy contract."""

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        """Return the target book as of ``ctx.timestamp``.

        Parameters
        ----------
        ctx:
            Read-only, clock-bound, universe-bound data capability.
        portfolio:
            The SETTLED portfolio state, EXCLUSIVE of the current bar's own
            pending-order fills (an argument, not a context member). Order
            sizing (``SignalProcessor.compute_order_quantity``) resolves
            separately, against the post-fill committed ``PositionBasis``
            (settled position + in-flight commitments, built fresh from
            ``PendingOrderQueue`` + the tracker's live portfolio at sizing
            time) -- not against this argument. A strategy that restates an
            unchanged target therefore observes its own same-bar fills one
            bar late: the engine, not the strategy, is responsible for
            sizing that restatement down to (near) zero rather than a
            fee/price-drift residual. See ``PositionBasis``.
        """
        ...
