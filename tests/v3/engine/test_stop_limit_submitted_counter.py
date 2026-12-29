"""Regression tests for ``OrderLifecycleCounts.stop_limit_submitted``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy
from rivus.core.trading.engine.trading_engine import TradingEngine

_D = Decimal
_INST = "coinbase_spot:BTC-USD"
_T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
_MINUTE = timedelta(minutes=1)
_FLAT = (100.0, 100.0, 100.0, 100.0)


def _bar(step: int, ohlc: tuple[float, float, float, float], volume: float = 1e6) -> Bar:
    open_, high, low, close = ohlc
    return Bar(
        instrument_id=_INST,
        timestamp=_T0 + step * _MINUTE,
        frequency=Frequency.M_1,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        trade_count=1,
        is_sealed=True,
    )


def _pending(
    order_id: str,
    order_type: SignalOrderType,
    *,
    trigger_price: Decimal | None = None,
    limit_price: Decimal | None = None,
) -> PendingOrder:
    ts = _T0 + _MINUTE
    signal = Signal(
        signal_id=f"sig-{order_id}",
        strategy_id="stop-limit-test",
        instrument_id=_INST,
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=_D("0") if order_type is SignalOrderType.STOP else _D("5"),
        confidence=1.0,
        order_type=order_type,
        stop_price=trigger_price,
        limit_price=limit_price,
    )
    return PendingOrder(
        order_id=order_id,
        signal=signal,
        instrument_id=_INST,
        quantity=_D("-5") if order_type is SignalOrderType.STOP else _D("5"),
        order_type=order_type,
        trigger_price=trigger_price,
        limit_price=limit_price,
        created_bar_timestamp=ts,
        ttl_bars=1,
    )


class _ContinuableStopStrategy(StrategyBase):
    """Stateful strategy supporting checkpoint continuation for protective and queued stops."""

    def __init__(
        self,
        *,
        hard_stop: Decimal | None = None,
        queued_stop_limit: tuple[Decimal, Decimal | None] | None = None,
        reenter_on_step: int | None = None,
    ) -> None:
        self._hard_stop = hard_stop
        self._queued_stop_limit = queued_stop_limit
        self._reenter_on_step = reenter_on_step
        self._step = -1

    def supports_backtest_continuation(self) -> bool:
        return True

    def export_backtest_state(self) -> dict[str, object]:
        return {"step": self._step}

    def restore_backtest_state(self, state: dict[str, object]) -> None:
        step = state["step"]
        assert isinstance(step, int)
        self._step = step

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        signals: list[Signal] = []
        pos = context.portfolio.get_position(_INST)
        flat = pos is None or pos.is_flat

        if flat and (self._step == 0 or self._step == self._reenter_on_step):
            signals.append(
                Signal(
                    signal_id=f"buy-{self._step}",
                    strategy_id="stop-limit-counter",
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=_D("10"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                )
            )
        if self._hard_stop is not None and (not flat or self._step >= 1):
            params = ProtectiveExitParams(
                instrument_id=_INST,
                trail_distance=_D("1000000"),
                arm_distance=_D("0"),
                hard_stop_distance=self._hard_stop,
                min_hold_bars=0,
                min_hold_seconds=0,
            )
            signals.append(
                Signal(
                    signal_id=f"trail-{self._step}",
                    strategy_id="stop-limit-counter",
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=_D("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.TRAIL,
                    trail_distance=params.trail_distance,
                    arm_distance=params.arm_distance,
                    hard_stop_distance=params.hard_stop_distance,
                    stop_limit_slip_bps=params.stop_limit_slip_bps,
                    exit_on_arm=params.exit_on_arm,
                    min_hold_bars=params.min_hold_bars,
                    min_hold_seconds=params.min_hold_seconds,
                )
            )
        if self._queued_stop_limit is not None and not flat and self._step == 1:
            stop_price, limit_price = self._queued_stop_limit
            signals.append(
                Signal(
                    signal_id=f"stop-{self._step}",
                    strategy_id="stop-limit-counter",
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=_D("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.STOP,
                    stop_price=stop_price,
                    limit_price=limit_price,
                )
            )
        return signals


def _make_engine(
    strategy: StrategyBase,
    *,
    model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT,
) -> TradingEngine:
    config = EngineConfig(
        initial_capital=_D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        max_position_pct=None,
        max_historical_bars=50,
        stop_fill_model=model,
        limit_order_ttl_bars=4,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            stop_fill_model=model,
        )
    )
    return TradingEngine(strategy=strategy, execution_adapter=adapter, config=config)


def _run_bars(
    strategy: StrategyBase,
    bars: Sequence[Bar],
    *,
    model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT,
) -> TradingEngine:
    engine = _make_engine(strategy, model=model)
    for bar in bars:
        engine.process_bar(bar)
    return engine


def test_order_lifecycle_counts_stop_limit_defaults_add_and_serialization() -> None:
    empty = OrderLifecycleCounts()
    assert empty.stop_limit_submitted == 0
    assert empty.cancelled == 0

    with_stops = OrderLifecycleCounts(submitted=2, fully_filled=1, stop_limit_submitted=3)
    assert with_stops.cancelled == 1
    assert with_stops.to_block()["stop_limit_submitted"] == 3
    assert empty.to_block()["stop_limit_submitted"] == 0

    combined = with_stops + OrderLifecycleCounts(submitted=1, expired=1, stop_limit_submitted=2)
    assert combined == OrderLifecycleCounts(
        submitted=3, fully_filled=1, expired=1, stop_limit_submitted=5
    )
    assert combined.cancelled == 1

    unknown = OrderLifecycleCounts(submitted=1, stop_limit_submitted=None)
    assert (unknown + with_stops).stop_limit_submitted is None
    assert (with_stops + unknown).stop_limit_submitted is None
    assert (unknown + unknown).stop_limit_submitted is None

    unknown_block = unknown.to_block()
    assert "stop_limit_submitted" not in unknown_block

    parsed_legacy = OrderLifecycleCounts.from_block(unknown_block)
    assert parsed_legacy.stop_limit_submitted is None
    assert parsed_legacy == unknown

    parsed_zero = OrderLifecycleCounts.from_block(empty.to_block())
    assert parsed_zero.stop_limit_submitted == 0
    assert parsed_zero == empty

    parsed_positive = OrderLifecycleCounts.from_block(with_stops.to_block())
    assert parsed_positive.stop_limit_submitted == 3
    assert parsed_positive == with_stops


@pytest.mark.parametrize("bad_value", [None, True, False, -1, "1", 1.5])
def test_order_lifecycle_counts_rejects_invalid_stop_limit_block_value(bad_value: object) -> None:
    block = {**OrderLifecycleCounts().to_block(), "stop_limit_submitted": bad_value}
    with pytest.raises(ValueError, match="stop_limit_submitted"):
        OrderLifecycleCounts.from_block(block)


def test_order_lifecycle_counts_rejects_negative_stop_limit_submitted() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        OrderLifecycleCounts(stop_limit_submitted=-1)


def test_pending_order_queue_counts_only_stop_orders_with_limit_price() -> None:
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue.add(_pending("m1", SignalOrderType.MARKET))
    queue.add(_pending("l1", SignalOrderType.LIMIT, limit_price=_D("99")))
    queue.add(_pending("s-mkt", SignalOrderType.STOP, trigger_price=_D("95"), limit_price=None))
    assert queue.order_lifecycle == OrderLifecycleCounts(submitted=2, stop_limit_submitted=0)

    queue.add(
        _pending("s-lmt", SignalOrderType.STOP, trigger_price=_D("95"), limit_price=_D("94.5"))
    )
    assert queue.order_lifecycle == OrderLifecycleCounts(submitted=2, stop_limit_submitted=1)
    assert queue.order_lifecycle.cancelled == 2


def test_protective_stop_limit_counts_once_across_bars_and_for_unfilled_gap() -> None:
    # Unfilled gapped stop-limit on final bar: open 90, high 93 (< limit 94.905), low 88, close 92.
    gap_bars = [_bar(0, _FLAT), _bar(1, _FLAT), _bar(2, (90.0, 93.0, 88.0, 92.0))]
    gap_engine = _run_bars(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        gap_bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    gap_result = gap_engine.get_result()
    assert len(gap_result.trades) == 2  # entry + end-of-backtest settlement (stop did not fill)
    assert gap_result.order_lifecycle.stop_limit_submitted == 1

    # Multiple bars evaluating the same armed StandingStop do not over-count.
    steady_bars = [_bar(step, _FLAT) for step in range(6)]
    steady_engine = _run_bars(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        steady_bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    assert steady_engine.get_result().order_lifecycle.stop_limit_submitted == 1

    # Exiting and opening a second guarded position counts each armed position once.
    reentry_bars = [
        _bar(0, _FLAT),
        _bar(1, _FLAT),
        _bar(2, (99.0, 99.0, 94.0, 98.0)),  # fills hard stop at 95
        _bar(3, _FLAT),  # re-enter signal on step 3
        _bar(4, _FLAT),  # fills re-entry + sends TRAIL
        _bar(5, _FLAT),  # second protective stop-limit armed
        _bar(6, _FLAT),  # same armed stop; must not over-count
    ]
    reentry_engine = _run_bars(
        _ContinuableStopStrategy(hard_stop=_D("5"), reenter_on_step=3),
        reentry_bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    assert reentry_engine.get_result().order_lifecycle.stop_limit_submitted == 2


def test_market_worst_of_bar_and_zero_stop_runs_record_zero_stop_limit_submitted() -> None:
    bars = [_bar(0, _FLAT), _bar(1, _FLAT), _bar(2, (90.0, 93.0, 88.0, 92.0)), _bar(3, _FLAT)]

    worst_engine = _run_bars(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        bars,
        model=StopFillModel.MARKET_WORST_OF_BAR,
    )
    assert worst_engine.get_result().order_lifecycle.stop_limit_submitted == 0

    zero_stop_engine = _run_bars(
        _ContinuableStopStrategy(hard_stop=None),
        bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    assert zero_stop_engine.get_result().order_lifecycle.stop_limit_submitted == 0


def test_queued_unfilled_gapped_stop_limit_records_one_without_overcounting() -> None:
    bars = [
        _bar(0, _FLAT),
        _bar(1, _FLAT),  # enters long + submits STOP(95, limit=94.9)
        _bar(2, (90.0, 93.0, 88.0, 92.0)),  # triggers stop-limit, gaps below limit, stays resting
        _bar(3, (91.0, 92.0, 90.0, 91.0)),  # still below limit; resting order must not re-count
    ]
    engine = _run_bars(
        _ContinuableStopStrategy(queued_stop_limit=(_D("95"), _D("94.9"))),
        bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    result = engine.get_result()
    assert result.order_lifecycle.stop_limit_submitted == 1
    assert result.order_lifecycle.submitted == 1

    # Pure market stop (limit_price=None) leaves stop_limit_submitted at 0.
    market_stop_engine = _run_bars(
        _ContinuableStopStrategy(queued_stop_limit=(_D("95"), None)),
        bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    assert market_stop_engine.get_result().order_lifecycle.stop_limit_submitted == 0


def test_checkpoint_roundtrip_preserves_stop_limit_submitted_and_avoids_double_count() -> None:
    bars = [_bar(step, _FLAT) for step in range(6)]
    full_result = _run_bars(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        bars,
        model=StopFillModel.LEGACY_STOP_LIMIT,
    ).get_result()
    assert full_result.order_lifecycle.stop_limit_submitted == 1

    # Split after bar 2 (stop-limit already armed on bar 2); restored engine runs bars 3..5.
    first = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    for bar in bars[:3]:
        first.process_bar(bar)
    engine_state, strategy_state = first.export_checkpoint_state()
    engine_state_json = json.loads(json.dumps(engine_state))
    strategy_state_json = json.loads(json.dumps(strategy_state))
    assert engine_state_json["order_lifecycle"]["stop_limit_submitted"] == 1
    assert engine_state_json["order_lifecycle"]["protective_stop_limit_armed"] == [_INST]
    pe_fields = engine_state_json["protective_exit"]["states"][_INST]["fields"]
    assert "stop_limit_armed" not in pe_fields
    assert "protective_stop_limit_armed" not in full_result.order_lifecycle.to_block()

    second = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    second.restore_checkpoint_state(engine_state_json, strategy_state_json)
    chained_result = second.run(iter(bars[3:]))
    assert chained_result.order_lifecycle == full_result.order_lifecycle
    assert chained_result.order_lifecycle.stop_limit_submitted == 1

    # Exiting and re-entering after checkpoint restore counts the new armed position.
    reentry_bars = [
        _bar(0, _FLAT),
        _bar(1, _FLAT),
        _bar(2, _FLAT),  # armed on bar 2; checkpoint here
        _bar(3, (99.0, 99.0, 94.0, 98.0)),  # hard stop fills at 95
        _bar(4, _FLAT),  # re-enter signal on step 4
        _bar(5, _FLAT),  # fills re-entry + sends TRAIL
        _bar(6, _FLAT),  # second protective stop-limit armed
        _bar(7, _FLAT),  # same armed stop; must not over-count
    ]
    reentry_first = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5"), reenter_on_step=4),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    for bar in reentry_bars[:3]:
        reentry_first.process_bar(bar)
    re_eng, re_strat = reentry_first.export_checkpoint_state()
    reentry_second = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5"), reenter_on_step=4),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    reentry_second.restore_checkpoint_state(
        json.loads(json.dumps(re_eng)), json.loads(json.dumps(re_strat))
    )
    assert reentry_second.run(iter(reentry_bars[3:])).order_lifecycle.stop_limit_submitted == 2

    # Zero-stop checkpoint round-trip preserves 0 and omits armed metadata.
    zero_first = _make_engine(_ContinuableStopStrategy(hard_stop=None))
    for bar in bars[:3]:
        zero_first.process_bar(bar)
    zero_eng, zero_strat = zero_first.export_checkpoint_state()
    zero_eng_json = json.loads(json.dumps(zero_eng))
    zero_strat_json = json.loads(json.dumps(zero_strat))
    assert zero_eng_json["order_lifecycle"]["stop_limit_submitted"] == 0
    assert "protective_stop_limit_armed" not in zero_eng_json["order_lifecycle"]
    zero_second = _make_engine(_ContinuableStopStrategy(hard_stop=None))
    zero_second.restore_checkpoint_state(zero_eng_json, zero_strat_json)
    assert zero_second.run(iter(bars[3:])).order_lifecycle.stop_limit_submitted == 0


def test_legacy_checkpoint_without_stop_limit_field_restores_as_none() -> None:
    bars = [_bar(step, _FLAT) for step in range(5)]
    first = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    for bar in bars[:3]:
        first.process_bar(bar)
    engine_state, strategy_state = first.export_checkpoint_state()
    legacy_engine_state = json.loads(json.dumps(engine_state))
    legacy_strategy_state = json.loads(json.dumps(strategy_state))

    # Strip new keys to simulate a pre-field legacy checkpoint.
    del legacy_engine_state["order_lifecycle"]["stop_limit_submitted"]
    legacy_engine_state["order_lifecycle"].pop("protective_stop_limit_armed", None)

    restored = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    restored.restore_checkpoint_state(legacy_engine_state, legacy_strategy_state)
    reexported, _ = restored.export_checkpoint_state()
    reexported_lifecycle = json.loads(json.dumps(reexported))["order_lifecycle"]
    assert "stop_limit_submitted" not in reexported_lifecycle
    assert "protective_stop_limit_armed" not in reexported_lifecycle

    # Running more bars (even with new stop-limit armings) stays None (None-preserving).
    result = restored.run(iter(bars[3:]))
    assert result.order_lifecycle.stop_limit_submitted is None


def test_checkpoint_rejects_malformed_protective_stop_limit_armed() -> None:
    bars = [_bar(step, _FLAT) for step in range(3)]
    first = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    for bar in bars:
        first.process_bar(bar)
    engine_state, strategy_state = first.export_checkpoint_state()
    bad_engine_state = json.loads(json.dumps(engine_state))
    bad_engine_state["order_lifecycle"]["protective_stop_limit_armed"] = "not-a-list"

    restored = _make_engine(
        _ContinuableStopStrategy(hard_stop=_D("5")),
        model=StopFillModel.LEGACY_STOP_LIMIT,
    )
    with pytest.raises(ValueError, match="protective_stop_limit_armed"):
        restored.restore_checkpoint_state(bad_engine_state, json.loads(json.dumps(strategy_state)))
