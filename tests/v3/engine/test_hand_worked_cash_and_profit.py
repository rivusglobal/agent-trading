"""Cash, fees, average entry price and realized profit over buy, add, reduce, flip,
short add, partial cover and close,
worked by hand. 10 bps taker fee, no slippage, fills at the next bar's open."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine

_DAY = datetime(2026, 11, 2, tzinfo=timezone.utc)
_AAPL = "us_equity:AAPL"


class _Targets(StrategyBase):
    def __init__(self, targets: list[int]) -> None:
        self._targets = list(targets)

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if not self._targets:
            return []
        return [
            Signal(
                signal_id=f"s{len(self._targets)}",
                strategy_id="t",
                instrument_id=_AAPL,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal(self._targets.pop(0)),
                confidence=1.0,
            )
        ]


def test_cash_fees_and_profit_match_the_hand_calculation() -> None:
    engine = TradingEngine(
        strategy=_Targets([10, 20, 5, -10, -20, -5, 0]),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=10.0, fees_taker_bps=10.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"), primary_frequency="1d", frequencies=["1d"]
        ),
    )
    # (open, cash after the step, (quantity, entry price, realized profit) or None when flat)
    steps: list[tuple[int, str, tuple[int, int, int] | None]] = [
        (100, "100000", None),
        (100, "98999.00", (10, 100, 0)),  # buy 10 at 100, fee 1.00
        (110, "97897.90", (20, 105, 0)),  # add 10 at 110, fee 1.10
        (130, "99845.95", (5, 105, 375)),  # sell 15 at 130, fee 1.95, profit 15 * 25
        (90, "101194.60", (-10, 90, 300)),  # sell 15 at 90, fee 1.35, loss 5 * 15
        (70, "101893.90", (-20, 80, 300)),  # sell 10 more at 70, fee 0.70
        (60, "100993.00", (-5, 80, 600)),  # buy 15 at 60, fee 0.90, profit 15 * 20
        (80, "100592.60", None),  # buy 5 at 80, fee 0.40
    ]
    for n, (price, cash, held) in enumerate(steps):
        engine.process_step(
            [
                Bar(
                    instrument_id=_AAPL,
                    timestamp=_DAY + timedelta(days=n + 2 * (n // 5)),  # weekdays only
                    frequency=Frequency.D_1,
                    open=price,
                    high=price + 5,
                    low=price - 5,
                    close=price + 3,  # a fill at the close would not match the cash below
                    volume=1_000_000.0,
                    trade_count=1,
                    is_sealed=True,
                )
            ]
        )
        position = engine.portfolio.get_position(_AAPL)
        assert engine.portfolio.cash == Decimal(cash), f"step {n}"
        assert (
            None
            if position is None
            else (position.quantity, position.entry_price, position.realized_pnl)
        ) == held, f"step {n}"
    assert sum(t.fees for t in engine.trades) == Decimal("7.40")
