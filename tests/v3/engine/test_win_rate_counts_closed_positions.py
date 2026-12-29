"""``win_rate`` is the share of closed positions that made money, not the share of buy fills."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.run.result import BacktestResult
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine

_DAY = datetime(2026, 11, 2, tzinfo=timezone.utc)
_AAPL = "us_equity:AAPL"


class _Targets(StrategyBase):
    """Holds ``targets[n]`` shares after its n-th evaluation."""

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


def _win_rate(targets: list[int], opens: list[float]) -> float | None:
    engine = TradingEngine(
        strategy=_Targets(targets),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"), primary_frequency="1d", frequencies=["1d"]
        ),
    )
    for n, price in enumerate(opens):
        engine.process_step(
            [
                Bar(
                    instrument_id=_AAPL,
                    timestamp=_DAY + timedelta(days=n),
                    frequency=Frequency.D_1,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=1_000_000.0,
                    trade_count=1,
                    is_sealed=True,
                )
            ]
        )
    result = engine.get_result()
    assert BacktestResult.from_engine_result(result).win_rate == result.win_rate
    return result.win_rate


@pytest.mark.parametrize(
    ("targets", "opens", "expected"),
    [
        # Three round trips, all sold below the buy: fills are half buys, wins are none.
        ([10, 0, 10, 0, 10, 0], [100, 100, 90, 90, 80, 80, 70], 0.0),
        # One winner (+10 a share), then two losers (-20 and -10 a share).
        ([10, 0, 10, 0, 10, 0], [100, 100, 110, 110, 90, 90, 80], pytest.approx(100 / 3)),
        # Nothing was ever traded.
        ([], [100, 100], None),
    ],
)
def test_win_rate_counts_closed_positions(
    targets: list[int], opens: list[float], expected: float | None
) -> None:
    assert _win_rate(targets, opens) == expected
