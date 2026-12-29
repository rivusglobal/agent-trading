"""Live: exits, stops and reductions are never blocked, delayed or enlarged; buys are not cut."""

from __future__ import annotations

from decimal import Decimal

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.contracts.signal import Signal
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.live.execution_engine import ExecutionEngine
from tests.v3.engine import test_size_after_same_bar_fill as harness

A, B = harness.A, harness.B


class _FailsOnStep(harness._Script):
    def __init__(self, plan: harness.Plan, fail_step: int) -> None:
        super().__init__(plan)
        self._fail_step = fail_step

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        if self._step == self._fail_step:
            raise RuntimeError("strategy failed")
        return signals


class _RecordingScript(harness._Script):
    def __init__(self, plan: harness.Plan) -> None:
        super().__init__(plan)
        self.seen_held: list[Decimal] = []

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        pos = context.portfolio.get_position(A)
        self.seen_held.append(Decimal(0) if pos is None else pos.quantity)
        return super().generate_signals(context)


def _live_engine(
    strategy: harness._Script, venue: harness._Venue, *, margin: bool = True
) -> TradingEngine:
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=LiveAdapter(
            ExecutionEngine(venue),
            order_admission=harness._AdmitAll(),
            pacing=LiveAdapterPacing(
                sleeper=lambda _seconds: None, clock=lambda: 0.0, fill_timeout_seconds=0.0
            ),
        ),
        config=harness._config(margin=margin),
    )
    engine.enable_realtime_resolution_handling()
    return engine


@pytest.mark.parametrize("held", [1.0, -1.0])
def test_a_queued_exit_reaches_the_venue_even_when_the_next_decision_fails(
    held: float, in_memory_sends: None
) -> None:
    venue = harness._Venue()
    engine = _live_engine(
        _FailsOnStep(
            {
                0: [harness.Want(A, held, harness._QUANTITY)],
                1: [harness.Want(A, 0.0)],
            },
            fail_step=2,
        ),
        venue,
    )

    def step(index: int) -> None:
        venue.trade_to(A, 100)
        engine.process_step(harness._step({A: [(100, 100)] * 3}, index))

    step(0)
    step(1)
    with pytest.raises(RuntimeError, match="strategy failed"):
        step(2)

    # The exit is the size held, never more.
    assert venue.sent == [(A, Decimal(str(held))), (A, Decimal(str(-held)))]
    assert venue.held[A] == 0


@pytest.mark.parametrize(("held", "breach_close"), [(1.0, 90.0), (-1.0, 110.0)])
def test_a_standing_stop_reaches_the_venue_before_decision_and_never_oversizes(
    held: float, breach_close: float, in_memory_sends: None
) -> None:
    venue = harness._Venue()
    engine = _live_engine(
        _FailsOnStep(
            {
                0: [harness.Want(A, held, harness._QUANTITY)],
                1: [harness.Want(A, 0.0, protect=5.0)],
                2: [harness.Want(A, 0.0)],
            },
            fail_step=2,
        ),
        venue,
    )
    path = [(100.0, 100.0), (100.0, 100.0), (100.0, breach_close)]
    for index in range(2):
        venue.trade_to(A, path[index][1])
        engine.process_step(harness._step({A: path}, index))

    venue.trade_to(A, breach_close)
    with pytest.raises(RuntimeError, match="strategy failed"):
        engine.process_step(harness._step({A: path}, 2))

    # Protective stop fired before the failing decision with exact -held, never enlarged.
    assert venue.sent == [(A, Decimal(str(held))), (A, Decimal(str(-held)))]
    assert venue.held[A] == 0


@pytest.mark.parametrize(("held", "reduced"), [(10.0, 4.0), (-10.0, -4.0)])
def test_a_queued_reduction_reaches_the_venue_before_decision_and_is_not_repeated(
    held: float, reduced: float, in_memory_sends: None
) -> None:
    venue = harness._Venue()
    script = _RecordingScript(
        {
            0: [harness.Want(A, held, harness._QUANTITY)],
            1: [harness.Want(A, reduced, harness._QUANTITY)],
            2: [harness.Want(A, reduced, harness._QUANTITY)],
        }
    )
    engine = _live_engine(script, venue)
    path = [(100.0, 100.0)] * 4
    for index in range(4):
        venue.trade_to(A, 100.0)
        engine.process_step(harness._step({A: path}, index))

    expected_delta = Decimal(str(reduced)) - Decimal(str(held))
    assert venue.sent == [(A, Decimal(str(held))), (A, expected_delta)]
    assert venue.held[A] == Decimal(str(reduced))
    # Decision at step 2 already saw the reduced position, so re-emitting it sent nothing.
    assert script.seen_held[2] == Decimal(str(reduced))


@pytest.mark.parametrize(("held", "target"), [(5.0, 0.0), (-5.0, 0.0), (5.0, 2.0), (-5.0, -2.0)])
def test_bar_close_sizing_after_same_bar_fill_never_blocks_delays_or_enlarges_exit_or_reduction(
    held: float, target: float, in_memory_sends: None
) -> None:
    venue = harness._Venue()
    plan: harness.Plan = {
        0: [harness.Want(A, held, harness._QUANTITY), harness.Want(B, 10.0, harness._QUANTITY)],
        # On step 1 both fills settle at 100 while B closes at 150 (changing bar-close equity).
        1: [harness.Want(A, target, harness._QUANTITY)],
    }
    engine = _live_engine(harness._Script(plan), venue)
    paths = {
        A: [(100.0, 100.0), (100.0, 100.0), (100.0, 100.0)],
        B: [(100.0, 100.0), (100.0, 150.0), (150.0, 150.0)],
    }
    for index in range(3):
        venue.trade_to(A, paths[A][index][0])
        venue.trade_to(B, paths[B][index][0])
        engine.process_step(harness._step(paths, index))

    a_orders = [qty for inst, qty in venue.sent if inst == A]
    expected_delta = Decimal(str(target)) - Decimal(str(held))
    assert a_orders == [Decimal(str(held)), expected_delta]
    assert venue.held[A] == Decimal(str(target))


def test_live_buy_is_never_cut_by_simulated_cash_guard(in_memory_sends: None) -> None:
    venue = harness._Venue()
    engine = _live_engine(
        harness._Script({0: [harness.Want(A, 100.0, harness._QUANTITY)]}),
        venue,
        margin=False,
    )
    # Cash is 10,000; bar 0 closes at 100 (100 units fits cash), bar 1 opens at 150 (15,000).
    paths = {A: [(100.0, 100.0), (150.0, 150.0)]}
    venue.trade_to(A, 100.0)
    engine.process_step(harness._step(paths, 0))
    venue.trade_to(A, 150.0)
    engine.process_step(harness._step(paths, 1))

    # In live mode the venue decides; simulated cash-cutting never shrinks the order.
    assert venue.sent == [(A, Decimal("100.0"))]
    assert venue.held[A] == Decimal("100.0")


in_memory_sends = harness.in_memory_sends
