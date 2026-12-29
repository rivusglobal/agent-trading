"""An armed stop on a name with an empty span: it waits like any closed market, and a delisting
close retires the position before any fill."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.untradable_span import UntradableReason, UntradableSpan
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine

_AAPL = "alpaca_equity:AAPL"
_BTC = "coinbase_spot:BTC-USD"
_THURSDAY = datetime(2026, 11, 19, tzinfo=timezone.utc)
_FRIDAY, _SATURDAY, _MONDAY, _TUESDAY = (_THURSDAY + timedelta(days=n) for n in (1, 2, 4, 5))


class _Buy(StrategyBase):
    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if context.timestamp - timedelta(days=1) != _THURSDAY:
            return []
        return [
            Signal(
                signal_id="buy",
                strategy_id="t",
                instrument_id=_AAPL,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("10"),
            )
        ]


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


@pytest.mark.parametrize(
    ("start", "end", "reason", "exits"),
    [
        (_SATURDAY, _TUESDAY, UntradableReason.NO_VENDOR_BARS, [("stop", _TUESDAY)]),
        (_MONDAY, None, UntradableReason.DELISTED, [("delisted_close", _MONDAY)]),
    ],
)
def test_an_armed_stop_never_fills_inside_an_empty_span(
    start: datetime,
    end: datetime | None,
    reason: UntradableReason,
    exits: list[tuple[str, datetime]],
) -> None:
    engine = TradingEngine(
        strategy=_Buy(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            untradable_spans=(UntradableSpan(_AAPL, "1d", start, end, reason),),
        ),
    )
    engine.process_step([_bar(_AAPL, _THURSDAY, 100.0), _bar(_BTC, _THURSDAY, 100.0)])
    # Buys at Friday's open; Friday's low is already through the stop armed afterwards.
    engine.process_step([_bar(_AAPL, _FRIDAY, 90.0), _bar(_BTC, _FRIDAY, 100.0)])
    engine._protective_exit.update_params(
        _AAPL,
        ProtectiveExitParams(
            instrument_id=_AAPL,
            trail_distance=Decimal("50"),
            arm_distance=Decimal("50"),
            hard_stop_distance=Decimal("0.05"),
            min_hold_bars=0,
            min_hold_seconds=0,
        ),
    )
    delisted = reason is UntradableReason.DELISTED
    # The name is still evaluated (and its stop armed) before the span; a delisted name may
    # then still be handed a bar inside it, and no stop may fill on that bar.
    engine.process_step(
        [_bar(_BTC, _SATURDAY, 100.0), *([_bar(_AAPL, _SATURDAY, 100.0)] * delisted)]
    )
    engine.process_step([_bar(_BTC, _MONDAY, 100.0), *([_bar(_AAPL, _MONDAY, 90.0)] * delisted)])
    last = [_bar(_BTC, _TUESDAY, 100.0)]
    engine.process_step(last + ([_bar(_AAPL, _TUESDAY, 90.0)] if end else []))

    closes = engine.trades[1:]
    assert [(t.quantity, t.timestamp) for t in closes] == [
        (Decimal("-10"), day + timedelta(days=1)) for _, day in exits
    ]
    assert [str(t.reason).startswith("delisted_close") for t in closes] == [
        kind == "delisted_close" for kind, _ in exits
    ]
