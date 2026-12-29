"""A stop placed in the same decision as its buy protects the bar the buy fills on."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine

_BTC = "coinbase_spot:BTC-USD"
_START = datetime(2026, 1, 5, tzinfo=timezone.utc)
# Open, high, low, close: the entry bar trades through the stop at 95, then the price rises.
_DIP_THEN_RISE = [(100, 100, 100, 100), (100, 100, 94, 100), (100, 150, 100, 150)]


class _BuyWithStop(StrategyBase):
    """Buys 900 and places its stop at 95 in the first decision, then stays silent."""

    def __init__(self, *, stop_first: bool = False) -> None:
        self._decided = False
        self._stop_first = stop_first

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if self._decided:
            return []
        self._decided = True
        common: dict[str, Any] = {
            "strategy_id": "t",
            "instrument_id": _BTC,
            "timestamp": context.timestamp,
            "confidence": 1.0,
            "signal_type": SignalType.TARGET_QUANTITY,
        }
        signals = [
            Signal(signal_id="buy", value=Decimal(900), **common),
            Signal(
                signal_id="stop",
                value=Decimal(0),
                order_type=SignalOrderType.STOP,
                stop_price=Decimal(95),
                **common,
            ),
        ]
        return signals[::-1] if self._stop_first else signals


def _run(
    path: list[tuple[int, int, int, int]], *, allow_short: bool, stop_first: bool = False
) -> TradingEngine:
    engine = TradingEngine(
        strategy=_BuyWithStop(stop_first=stop_first),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal(100_000),
            primary_frequency="1h",
            frequencies=["1h"],
            limits=replace(default_pre_trade_limits(), allow_short=allow_short),
        ),
    )
    for hour, (open_, high, low, close) in enumerate(path):
        engine.process_step(
            [
                Bar(
                    instrument_id=_BTC,
                    timestamp=_START + timedelta(hours=hour),
                    frequency=Frequency.H_1,
                    open=float(open_),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    volume=1e9,
                    trade_count=1,
                    is_sealed=True,
                )
            ]
        )
    return engine


@pytest.mark.parametrize("stop_first", [False, True], ids=["buy-first", "stop-first"])
@pytest.mark.parametrize("allow_short", [True, False], ids=["shorting-allowed", "long-only"])
def test_a_stop_placed_with_its_buy_sells_on_the_entry_bar(
    allow_short: bool, stop_first: bool
) -> None:
    engine = _run(_DIP_THEN_RISE, allow_short=allow_short, stop_first=stop_first)

    assert [(trade.quantity, trade.price) for trade in engine.trades] == [(900, 100), (-900, 95)]
    assert engine.portfolio.total_equity == 95_500


def test_the_stop_never_sells_more_than_a_cut_buy_bought() -> None:
    # The buy was sized at 100 and opens at 125: the cash covers 800 of the 900.
    engine = _run([(100, 100, 100, 100), (125, 125, 94, 100)], allow_short=False)

    assert [trade.quantity for trade in engine.trades] == [800, -800]
