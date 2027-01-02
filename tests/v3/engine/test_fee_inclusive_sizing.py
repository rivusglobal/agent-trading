"""Fee-inclusive sizing for venue fee schedules, zero-fee parity, and rounding edge cases."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, List, Optional

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import LIMIT_CLIPPED_TO_ZERO_REASON
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
    fee_schedule_for_adapter,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine
from rivus.core.trading.engine.venue.constraints_source import (
    NoVenueConstraints,
    StaticVenueConstraints,
)
from rivus.core.trading.engine.venue.fee_schedule import FEE_QUANTUM, MIN_FEE, VenueFeeSchedule
from rivus.core.trading.exchange import Fill, Order
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

_INST = "polymarket:0xabc123"
_T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
_D = Decimal


class _StaticFeeRates:
    def __init__(self, schedule: VenueFeeSchedule) -> None:
        self._schedule = schedule

    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        return self._schedule


def _schedule(
    rate: str = "0.07",
    *,
    exponent: int = 1,
    fees_enabled: bool = True,
) -> VenueFeeSchedule:
    return VenueFeeSchedule(
        condition_id="0xabc123",
        captured_at=_T0,
        source_host="gamma-api.polymarket.com",
        fee_type="sports_taker" if fees_enabled else None,
        fees_enabled=fees_enabled,
        rate=_D(rate),
        exponent=exponent,
        taker_only=True,
        rebate_rate=_D("0"),
    )


class _OneShotWeight(StrategyBase):
    def __init__(self, weight: Decimal, *, then_exit: bool = False) -> None:
        self._weight = weight
        self._then_exit = then_exit
        self._step = 0

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        if self._step == 1:
            return [
                Signal(
                    signal_id="sig-entry",
                    strategy_id="t",
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=self._weight,
                    confidence=1.0,
                )
            ]
        if self._then_exit and self._step == 2:
            return [
                Signal(
                    signal_id="sig-exit",
                    strategy_id="t",
                    instrument_id=_INST,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=_D("0"),
                    confidence=1.0,
                )
            ]
        return []


def _bar(offset_minutes: int, price: str, volume: str = "1000000") -> Bar:
    val = _D(price)
    return Bar(
        instrument_id=_INST,
        timestamp=_T0 + timedelta(minutes=offset_minutes),
        frequency=Frequency.M_1,
        open=val,
        high=val,
        low=val,
        close=val,
        volume=val * 0 + _D(volume),
        trade_count=10,
        is_sealed=True,
    )


def _engine(
    *,
    cash: Decimal,
    strategy: StrategyBase,
    schedule: VenueFeeSchedule | None,
    min_order_size: Decimal | None = None,
) -> TradingEngine:
    constraints = (
        NoVenueConstraints() if min_order_size is None else StaticVenueConstraints(min_order_size)
    )
    if schedule is not None:
        fee_model = FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0)
        adapter = SimulatedAdapter(
            SimulatedFillSettings(
                fees_maker_bps=0.0,
                fees_taker_bps=0.0,
                slippage_bps=0.0,
                fee_model=fee_model,
            ),
            fee_rates=_StaticFeeRates(schedule),
            venue_constraints=constraints,
        )
    else:
        fee_model = None
        adapter = SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0),
            venue_constraints=constraints,
        )
    return TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=cash,
            primary_frequency=Frequency.M_1,
            frequencies=[Frequency.M_1],
            fees_bps=0.0,
            slippage_bps=0.0,
            fee_model=fee_model,
        ),
        attachments=EngineAttachments(venue_constraints=constraints),
    )


@pytest.mark.parametrize(
    ("weight", "price"),
    [
        ("0.98", "0.35"),
        ("0.98", "0.50"),
        ("1.00", "0.35"),
        ("1.00", "0.50"),
        ("1.00", "0.01"),
        ("1.00", "0.99"),
    ],
)
def test_venue_schedule_buy_fits_strictly_within_cash_after_fees(weight: str, price: str) -> None:
    cash = _D("100")
    schedule = _schedule("0.07", exponent=1)
    engine = _engine(cash=cash, strategy=_OneShotWeight(_D(weight)), schedule=schedule)

    engine.process_bar(_bar(0, price))
    open_orders = engine._exchange.open_orders()
    assert len(open_orders) == 1
    qty = open_orders[0].quantity
    assert qty > 0
    fee = schedule.fee(qty, _D(price), is_maker=False)
    assert qty * _D(price) + fee <= cash

    engine.process_bar(_bar(1, price))
    position = engine.portfolio.get_position(_INST)
    assert position is not None
    assert position.quantity == qty
    assert engine.portfolio.cash >= _D("0")


def test_venue_schedule_exponent_2_buy_fits_strictly_within_cash_after_fees() -> None:
    cash = _D("100")
    price = _D("0.35")
    schedule = _schedule("0.20", exponent=2)
    engine = _engine(cash=cash, strategy=_OneShotWeight(_D("1.00")), schedule=schedule)

    engine.process_bar(_bar(0, "0.35"))
    (order,) = engine._exchange.open_orders()
    fee = schedule.fee(order.quantity, price, is_maker=False)
    assert order.quantity * price + fee <= cash

    engine.process_bar(_bar(1, "0.35"))
    position = engine.portfolio.get_position(_INST)
    assert position is not None
    assert position.quantity == order.quantity
    assert engine.portfolio.cash >= _D("0")


def test_venue_schedule_rounding_boundary_never_overshoots_cash() -> None:
    # Choose cash so raw_fee lands squarely on a half-quantum that ROUND_HALF_UP bumps upward.
    price = _D("0.50")
    schedule = _schedule("0.07", exponent=1)
    # raw fee = shares * 0.07 * 0.25 = shares * 0.0175
    # With shares = 100.000285714285714286 -> notional = 50.000142857142857143
    # raw_fee = 1.750005 -> rounded HALF_UP = 1.75001 (overshoots by 0.000005 if unrounded!)
    raw_qty = _D("100.000285714285714286")
    raw_fee = raw_qty * schedule.rate * (price * (_D("1") - price))
    exact_total = raw_qty * price + raw_fee
    rounded_fee = schedule.fee(raw_qty, price, is_maker=False)
    assert rounded_fee > raw_fee
    assert raw_qty * price + rounded_fee > exact_total

    engine = _engine(cash=exact_total, strategy=_OneShotWeight(_D("1.00")), schedule=schedule)
    engine.process_bar(_bar(0, "0.50"))
    (order,) = engine._exchange.open_orders()
    actual_fee = schedule.fee(order.quantity, price, is_maker=False)
    assert order.quantity > 0
    assert order.quantity * price + actual_fee <= exact_total
    assert exact_total - (order.quantity * price + actual_fee) <= FEE_QUANTUM * 20

    engine.process_bar(_bar(1, "0.50"))
    position = engine.portfolio.get_position(_INST)
    assert position is not None
    assert engine.portfolio.cash >= _D("0")


@pytest.mark.parametrize("cash_str", [str(MIN_FEE), "0.000005"])
def test_tiny_balance_below_min_fee_clips_cleanly_to_zero(cash_str: str) -> None:
    cash = _D(cash_str)
    schedule = _schedule("0.07", exponent=1)
    engine = _engine(cash=cash, strategy=_OneShotWeight(_D("0")), schedule=schedule)
    bar = _bar(0, "0.50")
    engine.process_bar(bar)

    reason = engine._process_signal_at(
        Signal(
            signal_id="sig-tiny",
            strategy_id="t",
            instrument_id=_INST,
            timestamp=_T0,
            signal_type=SignalType.TARGET_WEIGHT,
            value=_D("1.00"),
            confidence=1.0,
        ),
        _T0,
        bar,
    )

    assert reason == LIMIT_CLIPPED_TO_ZERO_REASON
    assert not engine._exchange.open_orders()


def test_fee_adjusted_size_below_venue_minimum_is_rejected_cleanly() -> None:
    # At price 0.50 with 50% rate -> 25% fee rate. $2.60 cash gives 5.2 shares pre-fee
    # (above min_size=5), but only 4.16 shares after fees (below min_size=5).
    schedule = _schedule("0.50", exponent=1)
    engine = _engine(
        cash=_D("2.60"),
        strategy=_OneShotWeight(_D("0")),
        schedule=schedule,
        min_order_size=_D("5"),
    )
    bar = _bar(0, "0.50")
    engine.process_bar(bar)

    reason = engine._process_signal_at(
        Signal(
            signal_id="sig-min",
            strategy_id="t",
            instrument_id=_INST,
            timestamp=_T0,
            signal_type=SignalType.TARGET_WEIGHT,
            value=_D("1.00"),
            confidence=1.0,
        ),
        _T0,
        bar,
    )

    assert reason == "below_venue_minimum"
    assert not engine._exchange.open_orders()


def test_zero_fee_venues_keep_exact_unhaired_size() -> None:
    cash = _D("100")
    price = _D("0.50")
    zero_schedule = _schedule("0", fees_enabled=False)
    for schedule in (None, zero_schedule):
        engine = _engine(cash=cash, strategy=_OneShotWeight(_D("1.00")), schedule=schedule)
        engine.process_bar(_bar(0, "0.50"))
        (order,) = engine._exchange.open_orders()
        assert order.quantity == _D("200")
        assert order.quantity * price == cash


def test_sell_exit_is_untouched_under_venue_schedule() -> None:
    cash = _D("100")
    schedule = _schedule("0.07", exponent=1)
    engine = _engine(
        cash=cash,
        strategy=_OneShotWeight(_D("1.00"), then_exit=True),
        schedule=schedule,
    )

    engine.process_bar(_bar(0, "0.35"))
    (buy_order,) = engine._exchange.open_orders()
    engine.process_bar(_bar(1, "0.35"))
    (sell_order,) = engine._exchange.open_orders()
    assert sell_order.quantity == -buy_order.quantity


@pytest.mark.parametrize(
    ("price_str", "rate_str", "weight_str", "cash_str"),
    [
        ("0.01", "0.25", "1.00", "10"),
        ("0.15", "0.10", "0.98", "250.33"),
        ("0.35", "0.07", "0.98", "100"),
        ("0.50", "0.07", "0.98", "100"),
        ("0.50", "0.25", "1.00", "2"),
        ("0.73", "0.12", "0.99", "999.99"),
        ("0.99", "0.25", "1.00", "10000"),
    ],
)
def test_fee_inclusive_grid_never_exceeds_cash(
    price_str: str, rate_str: str, weight_str: str, cash_str: str
) -> None:
    cash = _D(cash_str)
    price = _D(price_str)
    schedule = _schedule(rate_str, exponent=1)
    engine = _engine(cash=cash, strategy=_OneShotWeight(_D(weight_str)), schedule=schedule)

    engine.process_bar(_bar(0, price_str))
    (order,) = engine._exchange.open_orders()
    assert order.quantity > 0
    fee = schedule.fee(order.quantity, price, is_maker=False)
    assert order.quantity * price + fee <= cash


def test_fee_adjusted_opening_below_min_cut_notional_suppresses_cleanly() -> None:
    # $1 cash at price 0.50 and rate 0.25 -> 12.5% fee rate -> $0.8888 < MIN_CUT_BUY_NOTIONAL ($1).
    schedule = _schedule("0.25", exponent=1)
    engine = _engine(cash=_D("1"), strategy=_OneShotWeight(_D("1.00")), schedule=schedule)
    engine.process_bar(_bar(0, "0.50"))
    assert not engine._exchange.open_orders()


def test_live_adapter_exposes_fee_schedule_for_sizing() -> None:
    schedule = _schedule("0.07", exponent=1)

    class _ScheduledExchange:
        execution_venue = LiveExecutionVenue("polymarket")

        def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
            return schedule if instrument_id == _INST else None

        def submit_order(self, order: Order) -> OrderSubmission:
            raise AssertionError("unused")

        def cancel_order(self, order_id: str) -> bool:
            return False

        def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
            return None

        def get_positions(self) -> Dict[str, VenuePosition]:
            return {}

        def get_fills(self, order_id: str) -> List[Fill]:
            return []

        def position_visibility_threshold(self, instrument_id: str) -> Decimal:
            return _D("0")

        def position_quantum(self, instrument_id: str) -> Decimal:
            return _D("0")

        def unplaceable_below(self, instrument_id: str) -> Decimal:
            return _D("0")

        def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
            return ProposalTimeInForce.GTC

    live = LiveAdapter(
        execution_engine=ExecutionEngine(exchange_adapter=_ScheduledExchange()),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            poll_interval_seconds=0.0,
            sleeper=lambda _: None,
            clock=time.monotonic,
        ),
    )
    assert fee_schedule_for_adapter(live, _INST) is schedule
    assert fee_schedule_for_adapter(live, "polymarket:0xother") is None
