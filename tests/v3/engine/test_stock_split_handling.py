"""Stock-split handling for paper and live trading engines."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.market_event import BarValues, EventHeader, MarketEvent
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.rest_conversion import convert_rest_bars_to_engine_bars
from rivus.core.market_data.client import Bar as ClientBar
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    OrderState,
    _RestingVenueOrder,
)
from rivus.core.trading.engine.market.bar_data_producer import BarDataProducer
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

_T0 = datetime(2026, 11, 30, tzinfo=timezone.utc)
_SYM = "us_equity:NVDA"
_ALPACA_SYM = "alpaca_equity:AAPL"


class _TargetWeightStrategy(StrategyBase):
    def __init__(self, instrument_id: str, weight: Decimal) -> None:
        self._instrument_id = instrument_id
        self.weight = weight
        self._seq = 0

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        self._seq += 1
        return [
            Signal(
                signal_id=f"sig-{self._seq}",
                strategy_id="split-test",
                instrument_id=self._instrument_id,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_WEIGHT,
                value=self.weight,
                confidence=0.9,
                order_type=SignalOrderType.MARKET,
            )
        ]


def _bar(
    instrument_id: str,
    day_offset: int,
    price: float,
    *,
    split_factor: float = float("nan"),
) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=_T0 + timedelta(days=day_offset),
        frequency=Frequency.D_1,
        open=price,
        high=price * 1.004,
        low=price * 0.996,
        close=price,
        volume=1e7,
        trade_count=50,
        vwap=price,
        is_sealed=True,
        split_factor=split_factor,
    )


def _paper_engine(
    strategy: StrategyBase,
    *,
    instrument_id: str = _SYM,
    state_manager: Optional[StateManager] = None,
    realtime: bool = True,
) -> TradingEngine:
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        frequencies=["1d"],
        primary_frequency="1d",
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=config,
        attachments=EngineAttachments(state_persistence=state_manager),
    )
    if realtime:
        engine.enable_realtime_resolution_handling()
    return engine


def test_paper_10_for_1_split_adjusts_shares_and_entry_price_before_bar_evaluation() -> None:
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine = _paper_engine(strategy)

    for day in range(3):
        engine.process_bar(_bar(_SYM, day, 1000.0))

    assert engine._tracker.get_position_quantity(_SYM) == Decimal("50")
    assert engine._tracker.get_entry_price(_SYM) == Decimal("1000")
    assert engine.portfolio.total_equity == Decimal("100000")

    engine.process_bar(_bar(_SYM, 3, 100.0, split_factor=10.0))
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("500")
    assert engine._tracker.get_entry_price(_SYM) == Decimal("100")
    assert engine.portfolio.total_equity == Decimal("100000")

    engine.process_bar(_bar(_SYM, 4, 100.0))
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("500")
    assert engine.portfolio.total_equity == Decimal("100000")


def test_paper_1_for_10_reverse_split_allows_clean_exit() -> None:
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine = _paper_engine(strategy)

    for day in range(3):
        engine.process_bar(_bar(_SYM, day, 100.0))
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("500")

    engine.process_bar(_bar(_SYM, 3, 1000.0, split_factor=0.1))
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("50")
    assert engine._tracker.get_entry_price(_SYM) == Decimal("1000")
    assert engine.portfolio.total_equity == Decimal("100000")

    strategy.weight = Decimal("0")
    engine.process_bar(_bar(_SYM, 4, 1000.0))
    engine.process_bar(_bar(_SYM, 5, 1000.0))
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("0")
    assert engine.portfolio.cash == Decimal("100000")


def test_backtest_does_not_apply_realtime_split_to_pre_adjusted_bars() -> None:
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine = _paper_engine(strategy, realtime=False)

    engine.process_bar(_bar(_SYM, 0, 100.0, split_factor=10.0))
    engine.process_bar(_bar(_SYM, 1, 100.0, split_factor=10.0))
    engine.process_bar(_bar(_SYM, 2, 100.0, split_factor=1.0))

    assert engine._tracker.get_position_quantity(_SYM) == Decimal("500")
    assert engine.portfolio.total_equity == Decimal("100000")


def test_split_persists_adjusted_position_across_state_manager_recovery(tmp_path: Path) -> None:
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    sm = StateManager(storage_path=tmp_path)
    try:
        engine = _paper_engine(strategy, state_manager=sm)
        for day in range(3):
            engine.process_bar(_bar(_SYM, day, 1000.0))
        engine.process_bar(_bar(_SYM, 3, 100.0, split_factor=10.0))
    finally:
        sm.close()

    sm2 = StateManager(storage_path=tmp_path)
    try:
        recovered_portfolio, post_trades = sm2.recover()
        assert recovered_portfolio is None
        snapshot = json.loads(sm2._latest_snapshot_path.read_text())
        pos = snapshot["positions"][_SYM]
        assert Decimal(pos["quantity"]) == Decimal("500")
        assert Decimal(pos["entry_price"]) == Decimal("100")
        assert len(post_trades) == 1
        assert post_trades[0].quantity == Decimal("50")
    finally:
        sm2.close()


class _FakeStockBroker:
    """Minimal ExchangeAdapter matching Alpaca/Robinhood whole-share fill & split behavior."""

    execution_venue: LiveExecutionVenue = LiveExecutionVenue("alpaca_equity")

    def __init__(self, instrument_id: str) -> None:
        self.instrument_id = instrument_id
        self.held = Decimal("0")
        self.avg_entry = Decimal("100")
        self.price = Decimal("100")
        self.placed: List[tuple[str, Decimal]] = []
        self._fills: Dict[str, List[Fill]] = {}
        self._exchange_ids: Dict[str, str] = {}
        self.get_positions_calls = 0

    def submit_order(self, order: Order) -> OrderSubmission:
        qty = order.quantity.to_integral_value()
        if order.side == "sell" and qty > self.held:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message=f"insufficient shares: selling {qty}, held {self.held}",
            )
        self.held += qty if order.side == "buy" else -qty
        self.placed.append((order.side, qty))
        venue_id = f"v-{len(self.placed)}"
        fill = Fill(
            fill_id=f"f-{venue_id}",
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            timestamp=_T0,
            quantity=qty,
            price=self.price,
            fees=Decimal("0"),
        )
        self._fills[order.order_id] = [fill]
        self._fills[venue_id] = [fill]
        self._exchange_ids[order.order_id] = venue_id
        self._exchange_ids[venue_id] = venue_id
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=venue_id,
        )

    def cancel_order(self, order_id: str) -> bool:
        del order_id
        return True

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        fills = self._fills.get(order_id, [])
        if not fills:
            return None
        filled = sum((f.quantity for f in fills), Decimal("0"))
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=self._exchange_ids.get(order_id, order_id),
            status=OrderStatus.FILLED,
            filled_quantity=filled,
            average_fill_price=self.price,
        )

    def get_fills(self, order_id: str) -> List[Fill]:
        return list(self._fills.get(order_id, []))

    def get_positions(self) -> Dict[str, VenuePosition]:
        self.get_positions_calls += 1
        if self.held == 0:
            return {}
        return {
            self.instrument_id: VenuePosition(
                instrument_id=self.instrument_id,
                quantity=self.held,
                entry_price=self.avg_entry,
                mark_price=self.price,
            )
        }

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("1")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        del instrument_id
        return ProposalTimeInForce.DAY


def _live_engine(
    broker: _FakeStockBroker, strategy: StrategyBase
) -> tuple[TradingEngine, LiveAdapter]:
    clock = [0.0]

    def _now() -> float:
        clock[0] += 0.01
        return clock[0]

    exec_engine = ExecutionEngine(exchange_adapter=broker)
    adapter = LiveAdapter(
        execution_engine=exec_engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=_now, fill_timeout_seconds=0.0),
    )
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        frequencies=["1d"],
        primary_frequency="1d",
    )
    engine = TradingEngine(strategy=strategy, execution_adapter=adapter, config=config)
    engine.enable_realtime_resolution_handling()
    return engine, adapter


def test_live_10_for_1_split_confirms_with_broker_and_avoids_extra_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeStockBroker(_ALPACA_SYM)
    strategy = _TargetWeightStrategy(_ALPACA_SYM, Decimal("0.5"))
    engine, _ = _live_engine(broker, strategy)

    for day in range(3):
        engine.process_bar(_bar(_ALPACA_SYM, day, 100.0))
    assert engine._tracker.get_position_quantity(_ALPACA_SYM) == Decimal("500")
    assert broker.held == Decimal("500")
    assert broker.placed == [("buy", Decimal("500"))]

    # 10-for-1 split at broker overnight: 500 -> 5000 shares, avg_entry 100 -> 10, price -> 10.
    broker.held = Decimal("5000")
    broker.avg_entry = Decimal("10")
    broker.price = Decimal("10")

    for day in range(3, 6):
        engine.process_bar(_bar(_ALPACA_SYM, day, 10.0))

    assert engine._tracker.get_position_quantity(_ALPACA_SYM) == Decimal("5000")
    assert engine._tracker.get_entry_price(_ALPACA_SYM) == Decimal("10")
    assert engine.portfolio.total_equity == Decimal("100000")
    # Still at 50% weight: no extra buy orders sent.
    assert broker.placed == [("buy", Decimal("500"))]

    # Strategy exits cleanly: sells all 5,000 shares, leaving 0 unmanaged shares at broker.
    strategy.weight = Decimal("0")
    for day in range(6, 9):
        engine.process_bar(_bar(_ALPACA_SYM, day, 10.0))
    assert engine._tracker.get_position_quantity(_ALPACA_SYM) == Decimal("0")
    assert broker.held == Decimal("0")
    assert broker.placed[-1] == ("sell", Decimal("5000"))


def test_live_1_for_10_reverse_split_confirms_with_broker_and_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeStockBroker(_ALPACA_SYM)
    strategy = _TargetWeightStrategy(_ALPACA_SYM, Decimal("0.5"))
    engine, _ = _live_engine(broker, strategy)

    for day in range(3):
        engine.process_bar(_bar(_ALPACA_SYM, day, 100.0))
    assert broker.held == Decimal("500")

    # 1-for-10 reverse split at broker: 500 -> 50 shares, avg_entry 100 -> 1000, price -> 1000.
    broker.held = Decimal("50")
    broker.avg_entry = Decimal("1000")
    broker.price = Decimal("1000")

    for day in range(3, 6):
        engine.process_bar(_bar(_ALPACA_SYM, day, 1000.0))
    assert engine._tracker.get_position_quantity(_ALPACA_SYM) == Decimal("50")
    assert engine._tracker.get_entry_price(_ALPACA_SYM) == Decimal("1000")

    strategy.weight = Decimal("0")
    for day in range(6, 9):
        engine.process_bar(_bar(_ALPACA_SYM, day, 1000.0))
    assert engine._tracker.get_position_quantity(_ALPACA_SYM) == Decimal("0")
    assert broker.held == Decimal("0")
    assert broker.placed[-1] == ("sell", Decimal("50"))


def test_live_does_not_split_before_broker_updates_or_on_hand_trade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeStockBroker(_ALPACA_SYM)
    strategy = _TargetWeightStrategy(_ALPACA_SYM, Decimal("0.5"))
    engine, adapter = _live_engine(broker, strategy)

    for day in range(3):
        engine.process_bar(_bar(_ALPACA_SYM, day, 100.0))
    pos = engine._tracker.portfolio.get_position(_ALPACA_SYM)
    assert pos is not None

    # Bar says 10:1 split, but broker still holds 500 shares -> do not jump ahead of broker.
    assert (
        adapter.resolve_split_ratio(_ALPACA_SYM, pos, _bar(_ALPACA_SYM, 3, 10.0, split_factor=10.0))
        is None
    )

    # Customer sells half by hand while price drops 20% -> cost basis not conserved -> not a split.
    broker.held = Decimal("250")
    broker.avg_entry = Decimal("100")
    assert adapter.resolve_split_ratio(_ALPACA_SYM, pos, _bar(_ALPACA_SYM, 3, 80.0)) is None


def test_bar_values_round_trips_split_factor_through_bar_data_producer() -> None:
    producer = BarDataProducer(instrument_ids=[_SYM], frequencies=["1d"], primary_frequency="1d")
    plain = MarketEvent.create_bar_event(
        EventHeader(instrument_id=_SYM, timestamp=_T0, sequence=1, provider="stored_daily"),
        "1d",
        BarValues(open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0),
    )
    assert "split_factor" not in plain.payload

    split_event = MarketEvent.create_bar_event(
        EventHeader(
            instrument_id=_SYM,
            timestamp=_T0 + timedelta(days=1),
            sequence=2,
            provider="stored_daily",
        ),
        "1d",
        BarValues(open=10.0, high=10.5, low=9.5, close=10.0, volume=10000.0, split_factor=10.0),
    )
    assert split_event.payload["split_factor"] == 10.0
    (bar,) = producer.process_event(split_event)
    assert bar.split_factor == 10.0


def test_split_day_fill_survives_crash_recovery_without_being_dropped(tmp_path: Path) -> None:
    """Blocking #2: split snapshot must never be stamped >= step_timestamp (e.g. wall-clock now),
    otherwise fills executed on split day are dropped on crash recovery."""
    state = StateManager(tmp_path)
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine = _paper_engine(strategy, state_manager=state)
    # Seed a recovered pre-split position WITHOUT calling mark_to_market first (leaving tracker's
    # default wall-clock _latest_timestamp > Day 3's historical step timestamp).
    engine._tracker.seed_position(
        instrument_id=_SYM,
        quantity=Decimal("50"),
        entry_price=Decimal("1000"),
        current_price=Decimal("1000"),
    )
    engine._tracker.seed_cash(Decimal("50000"))

    # On split day (Day 3), strategy raises weight to 0.7 -> engine fills an extra buy on Day 3.
    strategy.weight = Decimal("0.7")
    day3 = _bar(_SYM, 3, 100.0, split_factor=10.0)
    engine.process_bar(day3)

    # Order queued on Day 3 fills on Day 4; verify Day 3 fill on a pre-existing pending order too.
    day4 = _bar(_SYM, 4, 100.0)
    engine.process_bar(day4)
    assert engine._tracker.get_position_quantity(_SYM) == Decimal("700")

    # Simulate a split day that immediately fills an already-pending order on the split bar itself:
    state2 = StateManager(tmp_path / "split_same_day")
    strategy2 = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine2 = _paper_engine(strategy2, state_manager=state2)
    engine2.process_bar(_bar(_SYM, 0, 1000.0))
    engine2.process_bar(_bar(_SYM, 1, 1000.0))
    assert engine2._tracker.get_position_quantity(_SYM) == Decimal("50")
    # Queue a buy on Day 2 (fills on Day 3 = split day).
    strategy2.weight = Decimal("0.7")
    engine2.process_bar(_bar(_SYM, 2, 1000.0))
    # Force tracker timestamp into the future to simulate wall-clock seed without seed_timestamp.
    engine2._tracker.seed_timestamp(datetime(2099, 1, 1, tzinfo=timezone.utc))
    engine2.process_bar(_bar(_SYM, 3, 100.0, split_factor=10.0))

    # Crash before an end-of-step snapshot could overwrite the split snapshot: recover from state2.
    recovered, wal_trades = state2.recover()
    assert recovered is None
    snapshot = json.loads(state2._latest_snapshot_path.read_text())
    step3_end = _bar(_SYM, 3, 100.0).end_ts
    assert datetime.fromisoformat(snapshot["timestamp"]) < step3_end
    day3_trades = [t for t in wal_trades if t.timestamp == step3_end]
    assert len(day3_trades) == 1
    assert day3_trades[0].quantity == Decimal("200")


def test_catchup_history_bars_not_double_scaled_on_split_step() -> None:
    """Blocking #3: post-split catch-up history bars ingested before a split step must stay in
    their post-split basis (not divided by ratio again), while future splits still scale them."""
    strategy = _TargetWeightStrategy(_SYM, Decimal("0.5"))
    engine = _paper_engine(strategy)
    engine.process_bar(_bar(_SYM, 0, 1000.0))
    engine.process_bar(_bar(_SYM, 1, 1000.0))

    # Overnight 10:1 split + Day 2 was late; Day 2 arrives already post-split ($100) as catch-up.
    converted = convert_rest_bars_to_engine_bars(
        {
            _SYM: {
                "1d": [
                    ClientBar(
                        instrument_id=_SYM,
                        timestamp=_T0 + timedelta(days=2),
                        open=100.0,
                        high=101.0,
                        low=99.0,
                        close=100.0,
                        volume=10000.0,
                        split_factor=1.0,
                    )
                ]
            }
        }
    )
    catchup_bar = converted[_SYM]["1d"][0]
    assert catchup_bar.split_factor == 1.0
    engine.ingest_catchup_history_bar(catchup_bar)

    # Day 3 arrives carrying the 10:1 split ratio.
    engine.process_bar(_bar(_SYM, 3, 105.0, split_factor=10.0))
    hist = engine._historical_bars[_SYM]["1d"]
    assert [b.close for b in hist] == [100.0, 100.0, 100.0, 105.0]

    # A subsequent 2:1 split on Day 4 MUST scale Day 2's bar too (catch-up marker cleared).
    engine.process_bar(_bar(_SYM, 4, 52.5, split_factor=2.0))
    hist_after = engine._historical_bars[_SYM]["1d"]
    assert [b.close for b in hist_after] == [50.0, 50.0, 50.0, 52.5, 52.5]


def test_live_split_entry_price_none_guards_and_resting_order_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-blocking #3 & #4: guard entry_price=None against small hand trades / conflicting
    explicit factors, scale LiveAdapter resting venue orders, and invalidate book exposure cache."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeStockBroker(_ALPACA_SYM)
    strategy = _TargetWeightStrategy(_ALPACA_SYM, Decimal("0.5"))
    engine, adapter = _live_engine(broker, strategy)

    for day in range(3):
        engine.process_bar(_bar(_ALPACA_SYM, day, 100.0))
    pos = engine._tracker.portfolio.get_position(_ALPACA_SYM)
    assert pos is not None

    # Broker omits entry_price; small 1.25x manual buy during a 20% drop must NOT trigger a split.
    broker.held = Decimal("625")
    broker.avg_entry = Decimal("0")

    def _positions_no_entry() -> Dict[str, VenuePosition]:
        return {
            _ALPACA_SYM: VenuePosition(
                instrument_id=_ALPACA_SYM,
                quantity=broker.held,
                entry_price=None,
                mark_price=Decimal("80"),
            )
        }

    monkeypatch.setattr(broker, "get_positions", _positions_no_entry)
    assert adapter.resolve_split_ratio(_ALPACA_SYM, pos, _bar(_ALPACA_SYM, 3, 80.0)) is None

    # Explicit 10:1 bar factor contradicted by broker 2x qty -> rejected.
    broker.held = Decimal("1000")
    assert (
        adapter.resolve_split_ratio(_ALPACA_SYM, pos, _bar(_ALPACA_SYM, 3, 50.0, split_factor=10.0))
        is None
    )

    # Track a resting venue order on LiveAdapter and verify apply_split scales it + clears cache.
    adapter._resting_venue_orders["ord-1"] = _RestingVenueOrder(
        venue_order_id="cid-1",
        instrument_id=_ALPACA_SYM,
        side="sell",
        quantity=Decimal("100"),
        limit_price=Decimal("120"),
        reduce_only=True,
        state=OrderState.RESTING,
        position_baseline=Decimal("500"),
    )
    engine._book_exposure_cache._portfolio = engine._tracker.portfolio
    assert engine._book_exposure_cache._portfolio is not None
    engine.apply_split(_ALPACA_SYM, Decimal("10"))
    assert engine._book_exposure_cache._portfolio is None
    resting = adapter._resting_venue_orders["ord-1"]
    assert resting.quantity == Decimal("1000")
    assert resting.limit_price == Decimal("12")
    assert resting.position_baseline == Decimal("5000")
