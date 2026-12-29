"""Paper orders under a late bar feed: a re-signalled order must still fill, and only at the
terms that were resting when the filling bar traded."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine

_INST = "coinbase_spot:BTC-USD"
_T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
_MINUTE = timedelta(minutes=1)


def _size(step: int) -> Decimal:
    return Decimal(10 + step)


class _Resignal(StrategyBase):
    """Re-signals every bar with terms that name the bar: size (market), price (limit, stop)."""

    def __init__(self, order_type: SignalOrderType) -> None:
        self._order_type = order_type

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        step = (context.timestamp - _T0) // _MINUTE - 1
        held = context.portfolio.get_position(_INST) is not None
        kind = self._order_type
        target, order_type = _size(step), SignalOrderType.MARKET
        limit_price: Decimal | None = None
        stop_price: Decimal | None = None
        if kind is SignalOrderType.STOP:
            target = Decimal("10")
            if held:
                target, order_type = Decimal("0"), kind
                stop_price = Decimal("99.5") - Decimal("0.01") * step
        elif held:
            return []
        elif kind is SignalOrderType.LIMIT:
            target, order_type = Decimal("10"), kind
            limit_price = Decimal("99.1") + Decimal("0.01") * step
        return [
            Signal(
                signal_id=f"s{step}",
                strategy_id="t",
                instrument_id=_INST,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=target,
                order_type=order_type,
                limit_price=limit_price,
                stop_price=stop_price,
            )
        ]


@pytest.mark.parametrize(
    "order_type", [SignalOrderType.MARKET, SignalOrderType.LIMIT, SignalOrderType.STOP]
)
@pytest.mark.parametrize("lag_seconds", [1, 61, 150])
def test_resignalled_order_fills_at_the_terms_resting_when_the_bar_traded(
    order_type: SignalOrderType, lag_seconds: int
) -> None:
    wall = [_T0]
    config = EngineConfig(
        initial_capital=Decimal("100000"), primary_frequency="1m", frequencies=["1m"]
    )
    engine = TradingEngine(
        strategy=_Resignal(order_type),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=config,
        exchange=SimulationExchange.for_config(config, lambda: wall[0]),
    )

    def placed_after(step: int) -> datetime:
        return _T0 + (step + 1) * _MINUTE + timedelta(seconds=lag_seconds)

    for step in range(14):
        opened = _T0 + step * _MINUTE
        wall[0] = placed_after(step)
        engine.process_step(
            [
                Bar(
                    instrument_id=_INST,
                    timestamp=opened,
                    frequency=Frequency.M_1,
                    open=100.0,
                    high=100.0,
                    low=99.0,
                    close=100.0,
                    volume=1_000_000.0,
                    trade_count=1,
                    is_sealed=True,
                )
            ]
        )

    side = -1 if order_type is SignalOrderType.STOP else 1
    fill = next(t for t in engine.trades if t.quantity * side > 0)
    fill_step = (fill.timestamp - _T0) // _MINUTE - 1
    # The last signal whose order existed before the filling bar closed.
    resting = max(s for s in range(fill_step) if placed_after(s) < fill.timestamp)
    if order_type is SignalOrderType.MARKET:
        assert fill.quantity == _size(resting)
    elif order_type is SignalOrderType.LIMIT:
        assert fill.price == Decimal("99.1") + Decimal("0.01") * resting
    else:
        assert fill.quantity == Decimal("-10")
        assert fill.price == Decimal("99.5") - Decimal("0.01") * resting
