"""A mixed universe steps on 24/7 bars while an equity is closed: its stop must wait for its
own next bar."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine

_AAPL = "alpaca_equity:AAPL"
_BTC = "coinbase_spot:BTC-USD"
_THURSDAY = datetime(2026, 11, 19, tzinfo=timezone.utc)
_FRIDAY, _SATURDAY, _SUNDAY, _MONDAY = (_THURSDAY + timedelta(days=n) for n in (1, 2, 3, 4))
_STOP = Decimal("0.05")


class _BuyThenTrail(StrategyBase):
    """Buys AAPL on the step opening on ``buy_day``; emits a 5% hard stop on ``trail_days``."""

    def __init__(self, trail_days: set[datetime], buy_day: datetime = _THURSDAY) -> None:
        self._trail_days = trail_days
        self._buy_day = buy_day

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        opened = context.timestamp - timedelta(days=1)
        common: dict[str, Any] = {
            "strategy_id": "t",
            "instrument_id": _AAPL,
            "timestamp": context.timestamp,
            "confidence": 1.0,
        }
        signals = []
        if opened == self._buy_day:
            signals.append(
                Signal(
                    signal_id="buy",
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("10"),
                    **common,
                )
            )
        if opened in self._trail_days:
            signals.append(
                Signal(
                    signal_id=f"trail-{opened.day}",
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    order_type=SignalOrderType.TRAIL,
                    trail_distance=Decimal("50"),
                    arm_distance=Decimal("50"),
                    hard_stop_distance=_STOP,
                    min_hold_bars=0,
                    min_hold_seconds=0,
                    **common,
                )
            )
        return signals


def _bar(instrument_id: str, opened: datetime, low: float) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=opened,
        frequency=Frequency.D_1,
        open=100.0,
        high=100.0,
        low=low,
        close=100.0,
        volume=1_000_000.0,
        trade_count=1,
        is_sealed=True,
    )


def _engine(strategy: StrategyBase) -> TradingEngine:
    return TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"), primary_frequency="1d", frequencies=["1d"]
        ),
    )


@pytest.mark.parametrize(
    ("trail_days", "armed_before_weekend", "exits"),
    [
        # Stop already armed: the weekend must not run it against Friday's low.
        (set(), True, [_MONDAY]),
        # Stop parameters offered only while AAPL is closed: never applied.
        ({_SATURDAY, _SUNDAY}, False, []),
    ],
)
def test_a_closed_equity_is_not_exited_on_another_markets_step(
    trail_days: set[datetime], armed_before_weekend: bool, exits: list[datetime]
) -> None:
    engine = _engine(_BuyThenTrail(trail_days))
    engine.process_step([_bar(_AAPL, _THURSDAY, 100.0), _bar(_BTC, _THURSDAY, 100.0)])
    # Buys at Friday's open; Friday's low is already through the stop.
    engine.process_step([_bar(_AAPL, _FRIDAY, 90.0), _bar(_BTC, _FRIDAY, 100.0)])
    if armed_before_weekend:
        engine._protective_exit.update_params(
            _AAPL,
            ProtectiveExitParams(
                instrument_id=_AAPL,
                trail_distance=Decimal("50"),
                arm_distance=Decimal("50"),
                hard_stop_distance=_STOP,
                min_hold_bars=0,
                min_hold_seconds=0,
            ),
        )

    engine.process_step([_bar(_BTC, _SATURDAY, 100.0)])
    engine.process_step([_bar(_BTC, _SUNDAY, 100.0)])
    assert [t.quantity for t in engine.trades] == [Decimal("10")]

    engine.process_step([_bar(_AAPL, _MONDAY, 90.0), _bar(_BTC, _MONDAY, 100.0)])
    assert [(t.quantity, t.timestamp) for t in engine.trades[1:]] == [
        (Decimal("-10"), day + timedelta(days=1)) for day in exits
    ]


def test_an_equity_entry_decided_while_closed_is_sent_on_its_next_bar() -> None:
    engine = _engine(_BuyThenTrail(set(), buy_day=_SATURDAY))
    engine.process_step([_bar(_AAPL, _FRIDAY, 100.0), _bar(_BTC, _FRIDAY, 100.0)])
    engine.process_step([_bar(_BTC, _SATURDAY, 100.0)])
    engine.process_step([_bar(_BTC, _SUNDAY, 100.0)])
    assert engine.trades == []

    engine.process_step([_bar(_AAPL, _MONDAY, 100.0), _bar(_BTC, _MONDAY, 100.0)])
    assert [t.timestamp for t in engine.trades] == [_MONDAY + timedelta(days=1)]
