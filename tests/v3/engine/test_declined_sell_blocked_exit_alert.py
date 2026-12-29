"""Declined strategy sells surface through ``protective_exits_not_submitted``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    MarketFillRequest,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.trading_engine import TradingEngine

_AAPL = "alpaca_equity:AAPL"
_DAY0 = datetime(2026, 11, 16, tzinfo=timezone.utc)


class _BuyOnceThenExit(StrategyBase):
    """Buys 10 shares on day 0, then targets 0 on every subsequent bar."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        opened = context.timestamp - timedelta(days=1)
        target = Decimal("10") if opened == _DAY0 else Decimal("0")
        return [
            Signal(
                signal_id=f"sig-{opened.day}",
                strategy_id="t",
                instrument_id=_AAPL,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=target,
                confidence=1.0,
            )
        ]


class _DecliningSellAdapter(SimulatedAdapter):
    """Fills buys normally; declines reduce-only sells while ``decline_sells`` is set."""

    def __init__(self, decline_reason: Optional[OrderDeclineReason]) -> None:
        super().__init__(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        )
        self.decline_sells = decline_reason

    def try_fill_market_order(
        self, request: MarketFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        if request.reduce_only and self.decline_sells is not None:
            return FillResult(filled=False, declined=self.decline_sells)
        return super().try_fill_market_order(request, bar, timestamp)


def _bar(day_offset: int) -> Bar:
    return Bar(
        instrument_id=_AAPL,
        timestamp=_DAY0 + timedelta(days=day_offset),
        frequency=Frequency.D_1,
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=1_000_000.0,
        trade_count=1,
        is_sealed=True,
    )


def test_declined_closing_sell_reaches_blocked_exit_threshold_and_clears_on_fill() -> None:
    adapter = _DecliningSellAdapter(OrderDeclineReason.VENUE_UNREACHABLE)
    engine = TradingEngine(
        strategy=_BuyOnceThenExit(),
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency=Frequency.D_1,
            frequencies=[Frequency.D_1],
        ),
    )
    engine.process_bar(_bar(0))
    engine.process_bar(_bar(1))
    assert engine.portfolio.get_position(_AAPL) is not None
    assert engine.protective_exits_not_submitted == ()

    for expected_bars in range(1, PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS + 1):
        engine.process_bar(_bar(1 + expected_bars))
        assert len(engine.protective_exits_not_submitted) == 1
        blocked = engine.protective_exits_not_submitted[0]
        assert blocked.instrument_id == _AAPL
        assert blocked.position_quantity == Decimal("10")
        assert blocked.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE
        assert blocked.consecutive_bars == expected_bars

    adapter.decline_sells = None
    engine.process_bar(_bar(2 + PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS))
    assert engine.protective_exits_not_submitted == ()


def test_dust_and_confirm_close_declines_do_not_trigger_blocked_exit_alert() -> None:
    for reason in (
        OrderDeclineReason.BELOW_VENUE_MINIMUM,
        OrderDeclineReason.CONFIRM_PROPOSAL_CLOSED,
        OrderDeclineReason.CONFIRM_ENGINE_CANNOT_SEND,
    ):
        adapter = _DecliningSellAdapter(reason)
        engine = TradingEngine(
            strategy=_BuyOnceThenExit(),
            execution_adapter=adapter,
            config=EngineConfig(
                initial_capital=Decimal("10000"),
                primary_frequency=Frequency.D_1,
                frequencies=[Frequency.D_1],
            ),
        )
        engine.process_bar(_bar(0))
        engine.process_bar(_bar(1))
        for offset in range(1, PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS + 2):
            engine.process_bar(_bar(1 + offset))
        assert engine.protective_exits_not_submitted == ()
