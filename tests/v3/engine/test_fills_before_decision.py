"""A strategy decides on a portfolio that already holds the fills of the bar that just closed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.strategies.pipeline.trading_intent import Side, TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine

_T0 = datetime(2026, 3, 2, tzinfo=timezone.utc)


class _Watcher:
    """Orders ``weight`` once, then only records what it holds at each decision."""

    def __init__(self, instrument_id: str, weight: str) -> None:
        self._instrument_id, self._weight = instrument_id, Decimal(weight)
        self.seen: list[Decimal] = []

    def required_warmup_bars(self) -> dict[str, int]:
        return {}

    def target_intents(self, ctx: object, portfolio: Portfolio) -> list[TradingIntent]:
        position = portfolio.get_position(self._instrument_id)
        self.seen.append(Decimal(0) if position is None else position.quantity)
        if len(self.seen) > 1:
            return []
        side = Side.LONG if self._weight > 0 else Side.SHORT
        return [TradingIntent(self._instrument_id, side, self._weight, "t")]


@pytest.mark.parametrize("frequency", ["1d", "1h", "1m"])
@pytest.mark.parametrize(
    ("instrument_id", "weight"),
    [("us_equity:AAA", "0.5"), ("okx_perp:BTC-USDT-SWAP", "-0.5")],
)
def test_the_decision_after_a_fill_holds_it(
    instrument_id: str, weight: str, frequency: str
) -> None:
    strategy = _Watcher(instrument_id, weight)
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(SimulatedFillSettings()),
        config=EngineConfig(
            initial_capital=Decimal(10000),
            primary_frequency=frequency,
            frequencies=[frequency],
            max_position_pct=None,
        ),
    )
    step = {"1d": timedelta(days=1), "1h": timedelta(hours=1), "1m": timedelta(minutes=1)}
    for index in range(3):
        engine.process_step(
            [
                Bar(
                    instrument_id=instrument_id,
                    timestamp=_T0 + index * step[frequency],
                    frequency=Frequency(frequency),
                    open=100.0,
                    high=100.0,
                    low=100.0,
                    close=100.0,
                    volume=1_000_000.0,
                    trade_count=1,
                    is_sealed=True,
                )
            ]
        )

    filled = engine.portfolio.positions[instrument_id].quantity
    assert filled != 0
    assert strategy.seen == [0, filled, filled]


class _EntryThenHold:
    """Enters while it sees no position, then re-states the weight it holds."""

    def __init__(self, instrument_id: str) -> None:
        self._instrument_id = instrument_id
        self.entries = 0

    def required_warmup_bars(self) -> dict[str, int]:
        return {}

    def target_intents(self, ctx: object, portfolio: Portfolio) -> list[TradingIntent]:
        weight = portfolio.position_weights().get(self._instrument_id)
        if weight is None:
            self.entries += 1
            weight = Decimal("0.24")
        return [TradingIntent(self._instrument_id, Side.LONG, weight, "t")]


def test_an_entry_is_sent_once_and_holding_it_trades_nothing_back_and_forth() -> None:
    instrument_id = "us_equity:AAA"
    strategy = _EntryThenHold(instrument_id)
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(SimulatedFillSettings()),
        config=EngineConfig(
            initial_capital=Decimal(10000),
            primary_frequency="1d",
            frequencies=["1d"],
            rebalance_band_pct=Decimal(0),
            min_trade_notional=Decimal(0),
            max_position_pct=None,
        ),
    )
    for index, price in enumerate([100.0, 100.0, 120.0, 90.0, 130.0, 80.0]):
        engine.process_step(
            [
                Bar(
                    instrument_id=instrument_id,
                    timestamp=_T0 + timedelta(days=index),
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

    assert strategy.entries == 1
    assert len(engine.trades) == 1
