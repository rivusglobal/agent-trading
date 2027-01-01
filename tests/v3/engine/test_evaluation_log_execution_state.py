"""Verify ``execution_state`` is emitted on zero-signal ``STRATEGY_EVALUATED`` events."""

from __future__ import annotations

import json
import logging
from collections.abc import Generator
from contextlib import contextmanager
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
from rivus.core.trading.engine.structured_logger import (
    EvaluationSignals,
    EvaluationSpan,
    StrategyEvaluationState,
    StrategyExecutionState,
    StructuredEventType,
    log_strategy_evaluated,
    structured_logger,
)
from rivus.core.trading.engine.trading_engine import TradingEngine

_INST = "okx_spot:BTC-USDT"
_T0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)


def _bar(ts: datetime, close: Decimal = Decimal("100")) -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=ts,
        frequency=Frequency.H_1,
        open=close,
        high=close + Decimal("1"),
        low=close - Decimal("1"),
        close=close,
        volume=Decimal("1000"),
        trade_count=10,
    )


class _ScriptedStrategy(StrategyBase):
    strategy_id = "test-zero-signal-state"

    def __init__(
        self,
        *,
        diagnostic_bars: set[int] | None = None,
        signal_bars: set[int] | None = None,
    ) -> None:
        self._diagnostic_bars = diagnostic_bars or set()
        self._signal_bars = signal_bars or set()
        self._calls = 0

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._calls += 1
        if self._calls in self._diagnostic_bars:
            self.set_evaluation_diagnostics("waiting for entry", {"bar": self._calls})
        if self._calls in self._signal_bars:
            return [
                Signal(
                    signal_id=f"sig-{self._calls}",
                    strategy_id=self.strategy_id,
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("1"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                    reason="entry",
                )
            ]
        return []


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: list[dict[str, object]] = []

    def emit(self, record: logging.LogRecord) -> None:
        payload = json.loads(record.getMessage())
        if payload.get("event_type") == StructuredEventType.STRATEGY_EVALUATED.value:
            self.events.append(payload)


@contextmanager
def _capture_strategy_evaluated() -> Generator[list[dict[str, object]], None, None]:
    handler = _CaptureHandler()
    previous_level = structured_logger.level
    structured_logger.setLevel(logging.INFO)
    structured_logger.addHandler(handler)
    try:
        yield handler.events
    finally:
        structured_logger.removeHandler(handler)
        structured_logger.setLevel(previous_level)


def _engine(
    strategy: StrategyBase,
    *,
    start_trading_date: datetime | None = None,
    evaluate_alpha_only: bool = False,
) -> TradingEngine:
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        slippage_bps=0.0,
        start_trading_date=start_trading_date,
        evaluate_alpha_only=evaluate_alpha_only,
    )
    return TradingEngine(
        strategy,
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config,
        exchange=SimulationExchange.for_config(config, placement_clock=lambda: _T0),
    )


@pytest.mark.parametrize(
    "state",
    [
        StrategyExecutionState.WARMUP_SUPPRESSED,
        StrategyExecutionState.EXECUTION_ELIGIBLE,
        StrategyExecutionState.ALPHA_ONLY,
    ],
)
def test_log_strategy_evaluated_emits_execution_state_on_zero_signal(
    state: StrategyExecutionState,
) -> None:
    span = EvaluationSpan(_T0, _INST, "1h", count=1, first_at=_T0, last_at=_T0)
    with _capture_strategy_evaluated() as events:
        log_strategy_evaluated(
            span,
            StrategyEvaluationState.HOLD,
            signal_count=0,
            signals=EvaluationSignals(state, []),
        )
    assert len(events) == 1
    assert events[0]["signal_count"] == 0
    assert events[0]["execution_state"] == state.value
    assert "decision_stage" not in events[0]
    assert "authoritative_execution_event" not in events[0]
    assert "signal_details" not in events[0]


def test_log_strategy_evaluated_omits_execution_state_when_unset_and_keeps_signal_state() -> None:
    span = EvaluationSpan(_T0, _INST, "1h", count=1, first_at=_T0, last_at=_T0)
    detail: dict[str, object] = {
        "signal_instrument_id": _INST,
        "signal_type": "target_quantity",
        "effective_direction": "buy",
        "target_value": Decimal("1"),
        "current_position_quantity": Decimal("0"),
        "effective_order_quantity": Decimal("1"),
        "target_position_quantity": Decimal("1"),
        "order_type": "MARKET",
        "reason": "entry",
    }
    with _capture_strategy_evaluated() as events:
        log_strategy_evaluated(span, StrategyEvaluationState.HOLD, signal_count=0)
        log_strategy_evaluated(
            span,
            StrategyEvaluationState.BUY,
            signal_count=1,
            signals=EvaluationSignals(StrategyExecutionState.EXECUTION_ELIGIBLE, [detail]),
        )
    assert len(events) == 2
    assert "execution_state" not in events[0]
    assert events[1]["execution_state"] == StrategyExecutionState.EXECUTION_ELIGIBLE.value
    assert events[1]["signal_count"] == 1


def test_engine_emits_execution_state_across_warmup_transition_and_signal() -> None:
    # Bar 1..5 close at _T0+1h .. _T0+5h (warmup); Bar 6..8 close at _T0+6h .. _T0+8h (eligible).
    start_trading_date = _T0 + timedelta(hours=6)
    engine = _engine(
        _ScriptedStrategy(diagnostic_bars={3}, signal_bars={8}),
        start_trading_date=start_trading_date,
    )
    with _capture_strategy_evaluated() as events:
        for idx in range(8):
            engine.process_bar(_bar(_T0 + timedelta(hours=idx)))

    summary = [
        (
            event["evaluation_state"],
            event["evaluation_count"],
            event["signal_count"],
            event.get("execution_state"),
            "diagnostics" in event,
        )
        for event in events
    ]
    assert summary == [
        ("hold", 1, 0, "warmup_suppressed", False),
        ("hold", 1, 0, "warmup_suppressed", False),
        ("hold", 1, 0, "warmup_suppressed", True),
        ("hold", 1, 0, "warmup_suppressed", False),
        ("hold", 1, 0, "warmup_suppressed", False),
        ("hold", 1, 0, "execution_eligible", False),
        ("hold", 1, 0, "execution_eligible", False),
        ("buy", 1, 1, "execution_eligible", False),
    ]


def test_engine_emits_alpha_only_on_zero_signal_checks() -> None:
    engine = _engine(_ScriptedStrategy(), evaluate_alpha_only=True)
    with _capture_strategy_evaluated() as events:
        engine.process_bar(_bar(_T0))
    assert len(events) == 1
    assert events[0]["signal_count"] == 0
    assert events[0]["execution_state"] == StrategyExecutionState.ALPHA_ONLY.value


def test_restored_hold_aggregate_without_state_omits_execution_state_on_flush() -> None:
    engine = _engine(_ScriptedStrategy())
    key = (_INST, "1h")
    t_prev = _T0
    engine._hold_evaluations[key] = (2, t_prev, t_prev + timedelta(hours=1))
    with _capture_strategy_evaluated() as events:
        engine.process_bar(_bar(_T0 + timedelta(hours=2)))
    assert len(events) == 2
    assert events[0]["evaluation_count"] == 2
    assert "execution_state" not in events[0]
    assert events[1]["evaluation_count"] == 1
    assert events[1]["execution_state"] == StrategyExecutionState.EXECUTION_ELIGIBLE.value
