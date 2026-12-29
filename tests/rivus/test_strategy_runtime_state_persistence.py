"""Unit and engine-level tests for strategy runtime state persistence across restarts."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.ml.model_store import ModelStore
from rivus.core.strategies.pipeline.books.ml_score_book import MLScoreBookStrategy, RebalanceCadence
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.strategy_state import StrategyStateKind, StrategyStateTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.live.state_records import StateCorruptionError
from rivus.core.trading.stale_price_exit_tracker import StalePriceExitTracker

_INSTRUMENT = "okx:BTC-USDT"
_T0 = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


class _Regime(StrEnum):
    RISK_ON = "risk_on"
    RISK_OFF = "risk_off"


@dataclass
class _PositionMemory:
    bars: int = 0
    low_close: float = float("inf")
    days: set[date] = field(default_factory=set)
    regime: _Regime = _Regime.RISK_ON


class _WeeklyPipelineStrategy:
    def __init__(self, rebalance_days: int = 7) -> None:
        self._rebalance_days = rebalance_days
        self._last_rebalance_ts: datetime | None = None
        self._bar: int = 0
        self._picks: list[str] = []

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1h": 1}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self._bar += 1
        if self._last_rebalance_ts is not None and (
            ctx.timestamp - self._last_rebalance_ts
        ) < timedelta(days=self._rebalance_days):
            return []
        self._last_rebalance_ts = ctx.timestamp
        self._picks = [_INSTRUMENT]
        current = portfolio.position_weights().get(_INSTRUMENT, Decimal("0"))
        return [
            TradingIntent(
                instrument_id=_INSTRUMENT,
                side=Side.LONG,
                target_weight=min(Decimal("1.0"), current + Decimal("0.20")),
                reason="weekly",
            )
        ]


class _RichTypesStrategy:
    def __init__(self) -> None:
        self._ts: datetime | None = None
        self._naive_ts: datetime | None = None
        self._dec: Decimal = Decimal("0")
        self._delta: timedelta = timedelta(0)
        self._window: deque[float] = deque(maxlen=3)
        self._flags: frozenset[str] = frozenset()
        self._tuple_key_map: dict[tuple[str, int], Decimal] = {}
        self._dollar_key_map: dict[str, int] = {}
        self._memories: dict[str, _PositionMemory] = {}
        self._side: Side = Side.FLAT
        self._nan_val: float = 0.0
        self._stale = StalePriceExitTracker()

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1h": 1}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return []


class _ExplicitRuntimeStrategy:
    def __init__(self) -> None:
        self.counter = 0

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1h": 1}

    def export_runtime_state(self) -> dict[str, object]:
        return {"counter": self.counter}

    def restore_runtime_state(self, state: Mapping[str, object]) -> None:
        raw = state["counter"]
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise TypeError("counter must be int")
        self.counter = raw

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self.counter += 1
        return []


class _ExplicitBacktestStrategy(StrategyBase):
    def __init__(self) -> None:
        self.seen_bars = 0

    @classmethod
    def supports_backtest_continuation(cls) -> bool:
        return True

    def export_backtest_state(self) -> dict[str, object]:
        return {"seen_bars": self.seen_bars}

    def restore_backtest_state(self, state: Mapping[str, object]) -> None:
        raw = state["seen_bars"]
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise TypeError("seen_bars must be int")
        self.seen_bars = raw

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self.seen_bars += 1
        return [
            Signal(
                signal_id=f"s-{self.seen_bars}",
                strategy_id="explicit",
                instrument_id=_INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_WEIGHT,
                value=Decimal("0.1"),
                confidence=1.0,
            )
        ]


class _WrappedMLStrategy:
    """Matches ``templates._ML_SCORE_SOURCE_TEMPLATE`` wrapping ``MLScoreBookStrategy``."""

    def __init__(self) -> None:
        self._strategy = MLScoreBookStrategy(
            [_INSTRUMENT],
            cast(ModelStore, object()),
            model_version="v1",
            cadence=RebalanceCadence(rebalance_bars=24, primary_frequency="1h"),
            max_gross=Decimal("1.0"),
        )

    def required_warmup_bars(self) -> Mapping[str, int]:
        return self._strategy.required_warmup_bars()

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return self._strategy.target_intents(ctx, portfolio)


def _bar(open_ts: datetime, price: float = 100.0) -> Bar:
    return Bar(
        instrument_id=_INSTRUMENT,
        timestamp=open_ts,
        frequency=Frequency.H_1,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=10_000.0,
    )


def test_rich_types_and_nested_helpers_round_trip(tmp_path: Path) -> None:
    s1 = _RichTypesStrategy()
    tracker1 = StrategyStateTracker(s1)
    assert tracker1.kind is StrategyStateKind.ATTRIBUTES
    assert tracker1.export_if_changed() is None

    s1._ts = _T0
    s1._naive_ts = datetime(2026, 12, 16, 12, 0)
    s1._dec = Decimal("123.45")
    s1._delta = timedelta(hours=168)
    s1._window.extend([1.0, 2.0, 3.0, 4.0])
    s1._flags = frozenset({"a", "b"})
    s1._tuple_key_map = {("BTC", 1): Decimal("0.25")}
    s1._dollar_key_map = {"$custom": 9}
    s1._memories[_INSTRUMENT] = _PositionMemory(
        bars=5,
        low_close=float("inf"),
        days={date(2026, 12, 16), date(2026, 12, 17)},
        regime=_Regime.RISK_OFF,
    )
    s1._side = Side.LONG
    s1._nan_val = np.float64("nan")
    s1._stale.observe_missing(_INSTRUMENT, _T0)

    payload = tracker1.export_if_changed()
    assert payload is not None
    tracker1.mark_persisted(payload)
    assert tracker1.export_if_changed() is None

    with StateManager(tmp_path / "state", min_disk_space_mb=0) as sm:
        sm.save_strategy_state(payload)
        recovered = sm.recover_strategy_state()
    assert recovered is not None

    s2 = _RichTypesStrategy()
    tracker2 = StrategyStateTracker(s2)
    tracker2.restore(recovered)
    assert s2._ts == _T0
    assert s2._naive_ts == datetime(2026, 12, 16, 12, 0)
    assert s2._dec == Decimal("123.45")
    assert s2._delta == timedelta(hours=168)
    assert list(s2._window) == [2.0, 3.0, 4.0]
    assert s2._window.maxlen == 3
    assert s2._flags == frozenset({"a", "b"})
    assert s2._tuple_key_map == {("BTC", 1): Decimal("0.25")}
    assert s2._dollar_key_map == {"$custom": 9}
    assert s2._memories[_INSTRUMENT] == _PositionMemory(
        bars=5,
        low_close=float("inf"),
        days={date(2026, 12, 16), date(2026, 12, 17)},
        regime=_Regime.RISK_OFF,
    )
    assert s2._side is Side.LONG
    assert np.isnan(s2._nan_val)
    assert s2._stale.observe_missing(_INSTRUMENT, _T0 + timedelta(seconds=30)) == 30.0


def test_updated_strategy_params_are_not_overwritten_on_restart() -> None:
    """Only mutated attributes are persisted, so a new ``rebalance_days`` param survives restart."""
    s1 = _WeeklyPipelineStrategy(rebalance_days=7)
    t1 = StrategyStateTracker(s1)
    s1._last_rebalance_ts = _T0
    s1._bar = 4
    payload = t1.export_if_changed()
    assert payload is not None

    s2 = _WeeklyPipelineStrategy(rebalance_days=14)
    t2 = StrategyStateTracker(s2)
    t2.restore(payload)
    assert s2._rebalance_days == 14
    assert s2._last_rebalance_ts == _T0
    assert s2._bar == 4


def test_wrapped_ml_score_book_strategy_persists_last_rebalance_period() -> None:
    s1 = _WrappedMLStrategy()
    t1 = StrategyStateTracker(s1)
    assert t1.export_if_changed() is None

    s1._strategy._last_rebalance_period = 20_500
    payload = t1.export_if_changed()
    assert payload is not None

    s2 = _WrappedMLStrategy()
    assert s2._strategy._last_rebalance_period is None
    StrategyStateTracker(s2).restore(payload)
    assert s2._strategy._last_rebalance_period == 20_500


def test_explicit_runtime_and_backtest_contracts_take_priority() -> None:
    r1 = _ExplicitRuntimeStrategy()
    rt1 = StrategyStateTracker(r1)
    assert rt1.kind is StrategyStateKind.EXPLICIT_RUNTIME
    r1.counter = 9
    r_payload = rt1.export_if_changed()
    assert r_payload is not None
    r2 = _ExplicitRuntimeStrategy()
    StrategyStateTracker(r2).restore(r_payload)
    assert r2.counter == 9

    b1 = _ExplicitBacktestStrategy()
    bt1 = StrategyStateTracker(b1)
    assert bt1.kind is StrategyStateKind.EXPLICIT_BACKTEST
    b1.seen_bars = 12
    b_payload = bt1.export_if_changed()
    assert b_payload is not None
    b2 = _ExplicitBacktestStrategy()
    StrategyStateTracker(b2).restore(b_payload)
    assert b2.seen_bars == 12


class _EphemeralAttrStrategy(_WeeklyPipelineStrategy):
    def __init__(self) -> None:
        super().__init__()
        self._ephemeral: object = None


def test_unserializable_dynamic_attribute_skipped_while_schedule_persists(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s1 = _EphemeralAttrStrategy()
    t1 = StrategyStateTracker(s1)
    s1._last_rebalance_ts = _T0
    s1._ephemeral = object()

    with caplog.at_level("WARNING"):
        payload = t1.export_if_changed()
    assert payload is not None
    assert any(r.message == "strategy_state_attribute_unserializable" for r in caplog.records)

    s2 = _EphemeralAttrStrategy()
    StrategyStateTracker(s2).restore(payload)
    assert s2._last_rebalance_ts == _T0


def test_corrupt_or_mismatched_strategy_state_raises(tmp_path: Path) -> None:
    s1 = _WeeklyPipelineStrategy()
    t1 = StrategyStateTracker(s1)
    s1._bar = 5
    payload = t1.export_if_changed()
    assert payload is not None

    with pytest.raises(StateCorruptionError, match="class mismatch"):
        StrategyStateTracker(_RichTypesStrategy()).restore(payload)

    with pytest.raises(StateCorruptionError, match="schema_version"):
        StrategyStateTracker(_WeeklyPipelineStrategy()).restore({**payload, "schema_version": 999})

    with StateManager(tmp_path / "state", min_disk_space_mb=0) as sm:
        (tmp_path / "state" / "strategy_state.json").write_text("{bad json", encoding="utf-8")
        with pytest.raises(StateCorruptionError):
            sm.recover_strategy_state()

    # Mock strategies in unit tests stay NOOP without crashing.
    mock_tracker = StrategyStateTracker(MagicMock())
    assert mock_tracker.kind is StrategyStateKind.NOOP
    assert mock_tracker.export_if_changed() is None


def test_trading_engine_persists_and_restores_weekly_schedule_across_restarts(
    tmp_path: Path,
) -> None:
    """Engine-level restart check: weekly strategy restarted twice within a week trades once."""
    state_dir = tmp_path / "engine_state"
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        primary_frequency="1h",
        frequencies=["1h"],
        fees_bps=0.0,
        slippage_bps=0.0,
    )

    def run_engine(bars: list[Bar]) -> tuple[_WeeklyPipelineStrategy, TradingEngine]:
        with StateManager(state_dir, min_disk_space_mb=0) as sm:
            strategy = _WeeklyPipelineStrategy(rebalance_days=7)
            engine = TradingEngine(
                strategy=strategy,
                execution_adapter=SimulatedAdapter(
                    SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
                ),
                config=config,
                attachments=EngineAttachments(state_persistence=sm),
            )
            pending = sm.recover_pending_orders()
            if pending is not None:
                engine._exchange.restore(pending)
            saved_strategy = sm.recover_strategy_state()
            if saved_strategy is not None:
                engine.restore_strategy_state(saved_strategy)
            _, trades = sm.recover()
            for trade in trades:
                engine._tracker.apply_trade(trade)
            engine._trades.extend(trades)
            for bar in bars:
                engine.process_step([bar])
            return strategy, engine

    s1, e1 = run_engine([_bar(_T0), _bar(_T0 + timedelta(hours=1))])
    assert len(e1.trades) == 1
    assert s1._bar == 2

    s2, e2 = run_engine([_bar(_T0 + timedelta(hours=17)), _bar(_T0 + timedelta(hours=18))])
    assert len(e2.trades) == 1
    assert s2._bar == 4

    s3, e3 = run_engine([_bar(_T0 + timedelta(hours=22)), _bar(_T0 + timedelta(hours=23))])
    assert len(e3.trades) == 1
    assert s3._bar == 6

    s4, e4 = run_engine([_bar(_T0 + timedelta(days=7)), _bar(_T0 + timedelta(days=7, hours=1))])
    assert len(e4.trades) == 2
    assert s4._bar == 8


class _ReadOnlyAndSlottedStrategy:
    __slots__ = ("_bar",)

    def __init__(self) -> None:
        self._bar: int = 0

    @property
    def readonly_value(self) -> int:
        return self._bar

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1h": 1}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return []


class _NumpyAndPandasStrategy:
    def __init__(self) -> None:
        self._nan_f64: object = 0.0
        self._inf_f64: object = 0.0
        self._ninf_f64: object = 0.0
        self._int64: object = 0
        self._bool_np: object = False
        self._pd_ts: object = None
        self._pd_nat: object = None
        self._np_nat: object = None
        self._schedule_ts: datetime | None = None

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1h": 1}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return []


def test_numpy_non_finite_floats_and_pandas_nat_never_brick_restart(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Finding 1: raw ``np.float64('nan'/'inf'/'-inf')`` round-trip cleanly and ``pd.NaT`` /
    ``np.datetime64('NaT')`` are skipped with a warning rather than writing unreadable JSON."""
    s1 = _NumpyAndPandasStrategy()
    t1 = StrategyStateTracker(s1)
    s1._nan_f64 = np.float64("nan")
    s1._inf_f64 = np.float64("inf")
    s1._ninf_f64 = np.float64("-inf")
    s1._int64 = np.int64(42)
    s1._bool_np = np.bool_(True)
    s1._pd_ts = pd.Timestamp("2026-12-16T12:00:00+00:00")
    s1._pd_nat = pd.NaT
    s1._np_nat = np.datetime64("NaT")
    s1._schedule_ts = _T0

    with caplog.at_level("WARNING"):
        payload = t1.export_if_changed()
    assert payload is not None
    assert any(r.message == "strategy_state_attribute_unserializable" for r in caplog.records)

    with StateManager(tmp_path / "state", min_disk_space_mb=0) as sm:
        sm.save_strategy_state(payload)
        recovered = sm.recover_strategy_state()
    assert recovered is not None

    s2 = _NumpyAndPandasStrategy()
    StrategyStateTracker(s2).restore(recovered)
    assert isinstance(s2._nan_f64, float) and np.isnan(s2._nan_f64)
    assert s2._inf_f64 == float("inf")
    assert s2._ninf_f64 == float("-inf")
    assert s2._int64 == 42
    assert s2._bool_np is True
    assert s2._pd_ts == _T0
    assert s2._pd_nat is None
    assert s2._np_nat is None
    assert s2._schedule_ts == _T0


class _PlainStrategyBase(StrategyBase):
    def __init__(self) -> None:
        self._bar = 0

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return []


def test_dunder_method_and_engine_skip_attribute_injection_is_refused() -> None:
    """Finding 2: crafted ``__dict__``, ``__class__``, method shadowing, and
    ``_STRATEGY_BASE_SKIP_ATTRS`` payloads are rejected with ``StateCorruptionError``."""
    base_payload: dict[str, object] = {
        "schema_version": 1,
        "strategy_class": "_WeeklyPipelineStrategy",
        "kind": "attributes",
        "attrs": {},
        "nested": {},
        "deleted": [],
    }

    s_params = _WeeklyPipelineStrategy(rebalance_days=14)
    with pytest.raises(StateCorruptionError, match="dunder"):
        StrategyStateTracker(s_params).restore(
            {**base_payload, "attrs": {"__dict__": {"_rebalance_days": 0}}}
        )
    assert s_params._rebalance_days == 14

    for bad_payload in (
        {**base_payload, "attrs": {"__class__": "anything"}},
        {**base_payload, "deleted": ["__dict__"]},
        {**base_payload, "attrs": {"target_intents": 123}},
        {**base_payload, "attrs": {"not-an-identifier": 1}},
        {
            **base_payload,
            "attrs": {"_x": {"$strategy_instance": "_PositionMemory", "attrs": {"__dict__": {}}}},
        },
    ):
        with pytest.raises(StateCorruptionError):
            StrategyStateTracker(_WeeklyPipelineStrategy()).restore(bad_payload)

    sb = _PlainStrategyBase()
    sb_payload: dict[str, object] = {
        "schema_version": 1,
        "strategy_class": "_PlainStrategyBase",
        "kind": "attributes",
        "attrs": {"_signal_cache_buffer": []},
        "nested": {},
        "deleted": [],
    }
    with pytest.raises(StateCorruptionError, match="engine-managed"):
        StrategyStateTracker(sb).restore(sb_payload)


def test_malformed_json_shapes_and_missing_ml_key_fail_closed_with_state_corruption_error() -> None:
    """Finding 3: deeply nested, unhashable, overflowing, unbounded-Decimal, enum-instance,
    read-only/slotted targets, and missing-key ``MLScoreBookStrategy`` payloads all fail closed."""
    base_payload: dict[str, object] = {
        "schema_version": 1,
        "strategy_class": "_WeeklyPipelineStrategy",
        "kind": "attributes",
        "attrs": {},
        "nested": {},
        "deleted": [],
    }

    deep: object = 1
    for _ in range(350):
        deep = {"$tuple": [deep]}

    malformed_values: list[object] = [
        deep,
        {"$set": [[1, 2]]},
        {"$frozenset": [[1, 2]]},
        {"$dict": [[[1], 2]]},
        {"$timedelta_us": 10**30},
        {"$deque": [1], "maxlen": -1},
        {"$deque": [1], "maxlen": 10**30},
        {"$decimal": "1E999999999"},
        {"$decimal": "9" * 2000},
        {"$strategy_instance": "_Regime", "attrs": {}},
        {"$strategy_dataclass": "_PositionMemory", "fields": {"unknown_field": 1}},
    ]
    for bad_val in malformed_values:
        with pytest.raises(StateCorruptionError):
            StrategyStateTracker(_WeeklyPipelineStrategy()).restore(
                {**base_payload, "attrs": {"_bar": bad_val}}
            )

    slotted_base: dict[str, object] = {
        "schema_version": 1,
        "strategy_class": "_ReadOnlyAndSlottedStrategy",
        "kind": "attributes",
        "attrs": {},
        "nested": {},
        "deleted": [],
    }
    with pytest.raises(StateCorruptionError, match="read-only property"):
        StrategyStateTracker(_ReadOnlyAndSlottedStrategy()).restore(
            {**slotted_base, "attrs": {"readonly_value": 5}}
        )
    with pytest.raises(StateCorruptionError):
        StrategyStateTracker(_ReadOnlyAndSlottedStrategy()).restore(
            {**slotted_base, "attrs": {"undeclared_slot": 5}}
        )

    ml_strategy = _WrappedMLStrategy()
    ml_strategy._strategy._last_rebalance_period = 20_500
    with pytest.raises(KeyError, match="last_rebalance_period"):
        ml_strategy._strategy.restore_runtime_state({})
    assert ml_strategy._strategy._last_rebalance_period == 20_500

    ml_bad_payload: dict[str, object] = {
        "schema_version": 1,
        "strategy_class": "_WrappedMLStrategy",
        "kind": "attributes",
        "attrs": {},
        "nested": {
            "_strategy": {
                "kind": "explicit_runtime",
                "class_name": "MLScoreBookStrategy",
                "state": {},
            }
        },
        "deleted": [],
    }
    with pytest.raises(StateCorruptionError):
        StrategyStateTracker(_WrappedMLStrategy()).restore(ml_bad_payload)
