"""The engine refuses Signal fields it cannot enforce, and says when it cannot know how an
instrument settles."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import cast

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits, default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine

_DAY = datetime(2026, 11, 16, tzinfo=timezone.utc)  # a Monday


class _Buy(StrategyBase):
    def __init__(
        self,
        stop_loss_pct: float | None = None,
        max_position_size: Decimal | None = None,
        quantity: Decimal = Decimal("10"),
    ) -> None:
        self._quantity = quantity
        self._stop_loss_pct = stop_loss_pct
        self._max_position_size = max_position_size

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [
            Signal(
                signal_id="buy",
                strategy_id="t",
                instrument_id="us_equity:AAPL",
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=self._quantity,
                confidence=1.0,
                stop_loss_pct=self._stop_loss_pct,
                max_position_size=self._max_position_size,
            )
        ]


def _engine(strategy: StrategyBase, limits: PreTradeLimits | None = None) -> TradingEngine:
    return TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limits=limits or default_pre_trade_limits(),
        ),
    )


def _bar(instrument_id: str, day: int = 0, low: float = 100.0) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=_DAY + timedelta(days=day),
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
    ("strategy", "alternative"),
    [
        (_Buy(stop_loss_pct=0.02), "SignalOrderType.STOP"),
        (_Buy(max_position_size=Decimal("5")), "limits.instrument_cost_cap_pct"),
    ],
)
def test_the_engine_refuses_a_signal_limit_it_would_ignore(
    strategy: StrategyBase, alternative: str
) -> None:
    # The Signal itself still builds, so recordings holding these values keep loading.
    engine = _engine(strategy)
    with pytest.raises(CandidateContractViolationError, match=alternative):
        engine.process_step([_bar("us_equity:AAPL")])
    assert engine.pending_order_count == 0


def test_signals_that_are_yielded_are_still_traded() -> None:
    class _Yields(_Buy):
        def generate_signals(self, context: MarketContext) -> list[Signal]:
            signals = super().generate_signals(context)
            return cast("list[Signal]", (signal for signal in signals))

    engine = _engine(_Yields())
    engine.process_step([_bar("us_equity:AAPL")])
    engine.process_step([_bar("us_equity:AAPL", day=1)])
    assert [t.quantity for t in engine.trades] == [Decimal("10")]


def test_the_cap_the_size_refusal_names_limits_the_position() -> None:
    limits = replace(default_pre_trade_limits(), instrument_cost_cap_pct=Decimal("0.05"))
    engine = _engine(_Buy(quantity=Decimal("900")), limits=limits)
    engine.process_step([_bar("us_equity:AAPL")])
    engine.process_step([_bar("us_equity:AAPL", day=1)])
    # 5% of 100,000 at 100 a share.
    assert [t.quantity for t in engine.trades] == [Decimal("50")]


def test_the_stop_the_loss_refusal_describes_closes_the_position() -> None:
    class _Protected(_Buy):
        entered = False

        def generate_signals(self, context: MarketContext) -> list[Signal]:
            entry = super().generate_signals(context)[0]
            if not self.entered:
                return [entry]
            return [
                replace(
                    entry,
                    signal_id=f"stop-{context.timestamp.day}",
                    value=Decimal("0"),
                    order_type=SignalOrderType.STOP,
                    stop_price=Decimal("95"),
                )
            ]

    strategy = _Protected()
    engine = _engine(strategy)
    engine.process_step([_bar("us_equity:AAPL")])
    strategy.entered = True
    for day, low in ((1, 100.0), (2, 100.0), (3, 80.0)):
        engine.process_step([_bar("us_equity:AAPL", day=day, low=low)])
    assert [(t.quantity, t.price) for t in engine.trades] == [
        (Decimal("10"), Decimal("100")),
        (Decimal("-10"), Decimal("95")),
    ]


def test_no_prefix_a_venue_declares_is_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    prefixes = require_venue_descriptors().declared_prefixes()
    assert "polymarket_sports" in prefixes
    engine = _engine(_Buy())
    with caplog.at_level(logging.WARNING):
        for prefix in sorted(prefixes):
            engine._store_bar_at_frequency(_bar(f"{prefix}:x"), "1d")
    assert "unknown instrument prefix" not in caplog.text


def test_an_unknown_prefix_is_warned_about_once(caplog: pytest.LogCaptureFixture) -> None:
    engine = _engine(_Buy())
    with caplog.at_level(logging.WARNING):
        engine.process_step(
            [
                _bar(i)
                for i in (
                    "us_equity:AAPL",
                    "coinbase_spot:BTC-USD",
                    "myvenue:game-1-yes",
                    "myvenue:game-2-yes",
                )
            ]
        )
    messages = [r.getMessage() for r in caplog.records]
    warned = [m for m in messages if "unknown instrument prefix" in m]
    assert len(warned) == 1
    assert "myvenue" in warned[0]
