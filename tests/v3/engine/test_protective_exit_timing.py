"""A hard or trailing stop never trades inside a bar the strategy has already seen.

The stop that stood before a bar decides that bar. The bar's own extreme and the settings sent at
its close count from the next bar; a close through the new stop is an exit at the next open.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from types import MappingProxyType
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine import step_recording
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.risk.protective_exit import EntryBar, ProtectiveExitEvaluator
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine

D = Decimal
INST = "coinbase_spot:BTC-USD"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
NEVER = D(10**6)
TEN = D(10)
LEGACY = StopFillModel.LEGACY_STOP_LIMIT
WORST = StopFillModel.MARKET_WORST_OF_BAR
Ohlc = tuple[float, float, float, float]
FLAT: Ohlc = (100.0, 100.0, 100.0, 100.0)


def make_bar(step: int, ohlc: Ohlc, volume: float = 1e6, instrument: str = INST) -> Bar:
    open_, high, low, close = ohlc
    return Bar(
        instrument_id=instrument,
        timestamp=T0 + step * MINUTE,
        frequency=Frequency.M_1,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        trade_count=1,
        is_sealed=True,
    )


def mirrored(ohlc: Ohlc) -> Ohlc:
    """The same bar around 100 for a short."""
    open_, high, low, close = (200.0 - price for price in ohlc)
    return open_, low, high, close


def settings(
    *,
    trail: Decimal | int = NEVER,
    arm: Decimal | int = 0,
    hard: Decimal | int = NEVER,
    exit_on_arm: bool = False,
    min_hold: tuple[int, int] = (0, 0),
) -> ProtectiveExitParams:
    return ProtectiveExitParams(
        instrument_id=INST,
        trail_distance=D(trail),
        arm_distance=D(arm),
        hard_stop_distance=D(hard),
        exit_on_arm=exit_on_arm,
        min_hold_bars=min_hold[0],
        min_hold_seconds=min_hold[1],
    )


Rule = Callable[[int, MarketContext], ProtectiveExitParams | None]


@dataclass(frozen=True)
class Target:
    """A position the strategy asks for; a MARKET order unless it names a limit price."""

    quantity: int
    limit: float | None = None


class StopStrategy(StrategyBase):
    """Holds ``quantity`` (buying again when flat if ``reenter``, never buying if it is zero),
    sends ``rule``'s settings and asks for ``targets[n]`` at the close of bar n."""

    def __init__(
        self,
        rule: Rule,
        quantity: Decimal = TEN,
        reenter: bool = False,
        targets: Mapping[int, Target] = MappingProxyType({}),
        instrument: str = INST,
    ) -> None:
        self._rule = rule
        self._quantity = quantity
        self._reenter = reenter
        self._targets = targets
        self._instrument = instrument
        self._step = -1

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        signal = partial(
            Signal,
            strategy_id="stop-timing",
            instrument_id=self._instrument,
            timestamp=context.timestamp,
            confidence=1.0,
            signal_type=SignalType.TARGET_QUANTITY,
        )
        signals = []
        position = context.portfolio.get_position(self._instrument)
        flat = position is None or position.is_flat
        if self._quantity and flat and (self._step == 0 or self._reenter):
            signals.append(signal(signal_id=f"in-{self._step}", value=self._quantity))
        target = self._targets.get(self._step)
        if target is not None:
            signals.append(
                signal(
                    signal_id=f"target-{self._step}",
                    value=D(target.quantity),
                    order_type=SignalOrderType.MARKET
                    if target.limit is None
                    else SignalOrderType.LIMIT,
                    limit_price=None if target.limit is None else D(str(target.limit)),
                )
            )
        params = self._rule(self._step, context)
        if params is not None:
            signals.append(
                signal(
                    signal_id=f"stop-{self._step}",
                    value=D(0),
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
        return signals


def run_engine(
    strategy: StrategyBase,
    steps: Sequence[Bar | Sequence[Bar]],
    *,
    model: StopFillModel = LEGACY,
    slippage_bps: float = 0.0,
    paper: bool = False,
    **changes: object,
) -> TradingEngine:
    """``changes`` go into the config."""
    wall = [T0]
    settings: dict[str, Any] = changes
    config = replace(
        EngineConfig(
            initial_capital=D("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
            max_position_pct=None,
            max_historical_bars=50,
            stop_fill_model=model,
            limit_order_ttl_bars=4,
        ),
        **settings,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=slippage_bps,
            stop_fill_model=model,
        )
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=config,
        exchange=SimulationExchange.for_config(config, lambda: wall[0]) if paper else None,
    )
    for step in steps:
        bars = [step] if isinstance(step, Bar) else list(step)
        wall[0] = bars[0].end_ts + timedelta(seconds=1)
        engine.process_step(bars)
    return engine


def exits_of(engine: TradingEngine) -> list[tuple[int, Decimal]]:
    """(bar, price) of every fill after the entry."""
    return [(step_of(t), t.price) for t in engine.trades[1:]]


def step_of(trade: Trade) -> int:
    return round((trade.timestamp - T0) / MINUTE) - 1


def exits(
    sent: dict[int, ProtectiveExitParams],
    bars: Sequence[Ohlc],
    side: int = 1,
    model: StopFillModel = LEGACY,
) -> list[tuple[int, Decimal]]:
    """Enter at the open of bar 1, send ``sent[n]`` at the close of bar n. A short runs the
    mirrored bars and reports mirrored prices, so one expectation covers both sides."""
    shaped = [bar if side > 0 else mirrored(bar) for bar in bars]
    engine = run_engine(
        StopStrategy(lambda step, _: sent.get(step), D(10 * side)),
        [make_bar(n, bar) for n, bar in enumerate(shaped)],
        model=model,
    )
    assert engine.trades[0].quantity == 10 * side
    return [(n, p if side > 0 else 200 - p) for n, p in exits_of(engine)]


both_sides = pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
both_models = pytest.mark.parametrize("model", [LEGACY, WORST])


def limit(stop: Decimal, side: int) -> Decimal:
    """The limit of the default stop-limit: 10 bps past the stop (mirrored for a short). It fills
    there only when the bar opened past it and came back."""
    return stop * D("0.999") if side > 0 else 200 - (200 - stop) * D("1.001")


@both_sides
@both_models
@pytest.mark.parametrize("stop_kind", ["hard", "trail"])
def test_the_stop_that_stood_before_the_bar_decides_it(
    side: int, model: StopFillModel, stop_kind: str
) -> None:
    stop = settings(hard=5) if stop_kind == "hard" else settings(trail=5)
    sent = dict.fromkeys(range(1, 6), stop)
    through = (99.0, 99.0, 94.0, 98.0)

    result = exits(sent, [FLAT, FLAT, FLAT, through, FLAT], side, model)

    assert result == [(3, D(95) if model is LEGACY else D(94))]


@both_sides
@both_models
def test_a_low_under_only_the_level_its_own_high_raised_is_no_exit(
    side: int, model: StopFillModel
) -> None:
    sent = {n: settings(trail=5) for n in range(1, 6)}
    wide = (100.0, 110.0, 98.0, 109.0)  # stop 95 before it, 105 after it
    above, under = (109.0, 109.0, 105.5, 108.0), (108.0, 108.0, 104.0, 107.0)

    result = exits(sent, [FLAT, FLAT, wide, above, under], side, model)

    assert result == [(4, D(105) if model is LEGACY else D(104))]


@both_sides
@both_models
@pytest.mark.parametrize("next_open", [96.0, 103.0], ids=["still-through", "back-above"])
def test_a_close_through_the_new_stop_exits_once_at_the_next_open(
    side: int, model: StopFillModel, next_open: float
) -> None:
    sent = {n: settings(trail=5) for n in range(1, 6)}
    reversal = (100.0, 107.0, 99.0, 101.0)  # raises the stop to 102 and closes under it
    after = (next_open, 104.0, 95.5, 103.0)

    result = exits(sent, [FLAT, FLAT, reversal, after, FLAT, FLAT], side, model)

    assert result == [(3, D(str(next_open)))]


@both_sides
def test_a_stop_first_set_on_an_open_position_counts_from_the_next_bar(side: int) -> None:
    dip = (100.0, 100.0, 90.0, 99.0)

    assert exits({3: settings(hard=5)}, [FLAT, FLAT, FLAT, dip, FLAT, dip], side) == [(5, D(95))]


@both_sides
def test_settings_sent_on_the_opening_bar_protect_from_the_next_bar(side: int) -> None:
    dip = (100.0, 100.0, 90.0, 99.0)

    assert exits({1: settings(hard=5)}, [FLAT, dip, dip], side) == [(2, D(95))]


@both_sides
def test_an_opening_bar_that_closes_through_its_stop_exits_at_the_next_open(side: int) -> None:
    crash = (100.0, 100.0, 90.0, 91.0)

    assert exits({1: settings(hard=5)}, [FLAT, crash, (92.0, 93.0, 91.0, 92.0)], side) == [
        (2, D(92))
    ]


@both_sides
@pytest.mark.parametrize(
    ("gap", "model", "price"),
    [
        ((90.0, 93.0, 88.0, 92.0), WORST, 88),
        ((90.0, 96.0, 88.0, 95.5), LEGACY, 95),
    ],
    ids=["market", "stop-limit-reached-later"],
)
def test_a_bar_that_opens_past_the_stop_fills_at_a_price_it_offered(
    side: int, gap: Ohlc, model: StopFillModel, price: int
) -> None:
    sent = {n: settings(hard=5) for n in range(1, 6)}

    result = exits(sent, [FLAT, FLAT, FLAT, gap], side, model)

    assert result == [(3, D(price) if model is WORST else limit(D(price), side))]


@both_sides
def test_a_close_under_a_stop_limit_that_did_not_fill_exits_at_the_next_open(side: int) -> None:
    """Live has sold by then; a waiting limit would hold the position for as long as it falls."""
    gap, falling = (90.0, 93.0, 88.0, 92.0), (91.0, 91.5, 70.0, 71.0)

    assert exits({1: settings(hard=5)}, [FLAT, FLAT, gap, falling, FLAT], side) == [(3, D(91))]


@both_sides
def test_an_arm_exit_fills_at_the_close_or_the_next_open_if_the_bar_brought_the_rule(
    side: int,
) -> None:
    rule = settings(arm=5, exit_on_arm=True)
    rally, after = (100.0, 106.0, 100.0, 104.0), (103.0, 103.5, 101.0, 102.0)

    assert exits({1: rule}, [FLAT, FLAT, rally, after], side) == [(2, D(104))]
    assert exits({2: rule}, [FLAT, FLAT, rally, after], side) == [(3, D(103))]


@both_sides
@pytest.mark.parametrize(
    "sent",
    [settings(hard=-5), settings(trail=-5), settings(trail=5, arm=-1)],
    ids=["hard", "trail", "arm"],
)
def test_a_negative_distance_is_no_stop(side: int, sent: ProtectiveExitParams) -> None:
    crash = (100.0, 120.0, 20.0, 30.0)

    assert exits(dict.fromkeys(range(1, 6), sent), [FLAT, FLAT, crash, crash, crash], side) == []


@both_sides
def test_a_negative_trail_leaves_the_hard_stop_and_no_trace_on_a_later_trail(side: int) -> None:
    sent = {1: settings(trail=-20, hard=5), 2: settings(trail=10, hard=8)}
    dip = (100.0, 100.0, 91.0, 99.0)

    assert exits(sent, [FLAT, FLAT, FLAT, dip], side) == [(3, D(92))]


@both_sides
def test_the_opening_bars_best_price_sets_the_trail_for_the_next_bar(side: int) -> None:
    opening, dip = (100.0, 104.0, 99.0, 103.0), (103.0, 103.0, 101.5, 102.5)

    assert exits({1: settings(trail=2)}, [FLAT, opening, dip], side) == [(2, D(102))]


@both_sides
def test_a_trail_is_no_stop_until_its_minimum_hold_is_over(side: int) -> None:
    sent = {1: settings(trail=5, min_hold=(3, 0))}
    dip = (100.0, 100.0, 94.0, 99.0)

    assert exits(sent, [FLAT, FLAT, dip, dip, dip], side) == [(4, D(95))]


def test_a_trail_is_no_stop_until_its_minimum_hold_in_seconds_is_over() -> None:
    sent = {1: settings(trail=5, min_hold=(0, 180))}
    dip = (100.0, 100.0, 94.0, 99.0)

    assert exits(sent, [FLAT, FLAT, dip, dip, dip, dip]) == [(4, D(95))]


# --- orders and volume around a decided exit ---------------------------------------------------

# A 5-point trail moves from 95 to 102 and the bar closes under it: the exit is decided on bar 2.
DECIDES: Ohlc = (100.0, 107.0, 99.0, 101.0)
AFTER: Ohlc = (103.0, 104.0, 102.0, 103.0)


def fills(
    targets: dict[int, Target], after: Sequence[tuple[Ohlc, float]], deciding_volume: float = 1e6
) -> list[tuple[int, Decimal, Decimal]]:
    """(bar, quantity, price) of every fill after a long 10 was entered on bar 1."""
    engine = run_engine(
        StopStrategy(lambda step, _: settings(trail=5) if step == 1 else None, targets=targets),
        [
            make_bar(0, FLAT),
            make_bar(1, FLAT),
            make_bar(2, DECIDES, deciding_volume),
            *(make_bar(n, ohlc, volume) for n, (ohlc, volume) in enumerate(after, start=3)),
        ],
    )
    return [(step_of(t), t.quantity, t.price) for t in engine.trades[1:]]


@pytest.mark.parametrize("target", [-10, 0, 10, 15])
@pytest.mark.parametrize("order", ["market", "limit"])
@pytest.mark.parametrize("last_sent", [2, 4], ids=["once", "every-bar"])
def test_an_order_sent_on_the_deciding_bar_ends_at_its_target(
    target: int, order: str, last_sent: int
) -> None:
    limit_price = None if order == "market" else 102.5 if target < 0 else 103.5
    wanted = Target(target, limit_price)

    result = fills(dict.fromkeys(range(2, last_sent + 1), wanted), [(AFTER, 1e6)] * 4)

    assert result[0] == (3, D(-10), D(103))
    assert [quantity for _, quantity, _ in result[1:]] == ([D(target)] if target else [])


@pytest.mark.parametrize("target", [None, Target(-10)], ids=["exit-only", "flip"])
def test_a_decided_exit_sells_all_when_the_next_bars_are_thin(target: Target | None) -> None:
    thin = [(AFTER, 0.0), (AFTER, 4.0), (AFTER, 1e6), (AFTER, 1e6)]

    result = fills({} if target is None else {2: target}, thin)

    assert result[:2] == [(4, D(-4), D(103)), (5, D(-6), D(103))]
    assert sum(quantity for _, quantity, _ in result[2:]) == (0 if target is None else -10)


def test_an_older_unfilled_order_does_not_outlive_the_decision() -> None:
    """It was sized as an add to the position that the decided exit sells."""
    result = fills({1: Target(15)}, [(AFTER, 1e6)] * 3, deciding_volume=0.0)

    assert result == [(3, D(-10), D(103))]


def test_a_position_opened_right_after_a_decided_exit_can_be_closed_on_the_same_bar() -> None:
    result = fills({2: Target(-10), 3: Target(0)}, [(AFTER, 1e6)] * 3)

    assert [(step, quantity) for step, quantity, _ in result] == [(3, -10), (3, -10), (4, 10)]


def test_a_flat_target_withdraws_an_order_that_still_waits_for_the_exit() -> None:
    result = fills({2: Target(-10), 3: Target(0)}, [(AFTER, 4.0), (AFTER, 1e6), (AFTER, 1e6)])

    assert [(step, quantity) for step, quantity, _ in result] == [(3, -4), (4, -6)]


def test_a_flip_that_closes_through_its_own_stop_exits_at_the_next_open() -> None:
    engine = run_engine(
        StopStrategy(
            lambda step, _: settings(hard=5) if step == 2 else None, D(-10), targets={1: Target(10)}
        ),
        [
            make_bar(n, ohlc)
            for n, ohlc in enumerate(
                [FLAT, FLAT, (100.0, 100.0, 90.0, 91.0), (92.0, 93.0, 85.0, 86.0)]
            )
        ],
    )

    assert [(step_of(t), t.quantity, t.price) for t in engine.trades[1:]] == [
        (2, D(20), D(100)),
        (3, D(-10), D(92)),
    ]


class Together(StrategyBase):
    def __init__(self, *parts: StopStrategy) -> None:
        self._parts = parts

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [signal for part in self._parts for signal in part.generate_signals(context)]


def test_each_instrument_exits_at_its_own_next_open_and_leaves_the_other_alone() -> None:
    names = (INST, "coinbase_spot:ETH-USD", "coinbase_spot:SOL-USD")
    first, late, calm = names

    def trail_on(name: str) -> Rule:
        return lambda *_: replace(settings(trail=5), instrument_id=name)

    strategy = Together(
        *(
            StopStrategy(
                trail_on(name),
                targets={2: Target(15)} if name == calm else {},
                instrument=name,
            )
            for name in names
        )
    )
    shapes: list[dict[str, Ohlc]] = [
        dict.fromkeys(names, FLAT),
        dict.fromkeys(names, FLAT),
        {first: DECIDES, late: DECIDES, calm: FLAT},
        {first: AFTER, calm: FLAT},
        {first: AFTER, late: (98.0, 99.0, 97.0, 98.0), calm: FLAT},
    ]

    engine = run_engine(
        strategy,
        [
            [make_bar(n, ohlc, instrument=name) for name, ohlc in step.items()]
            for n, step in enumerate(shapes)
        ],
    )

    assert [(t.instrument_id, step_of(t), t.quantity, t.price) for t in engine.trades[3:]] == [
        (first, 3, D(-10), D(103)),
        (calm, 3, D(5), D(100)),
        (late, 4, D(-10), D(98)),
    ]


def test_the_money_a_decided_exit_frees_can_be_spent_on_the_deciding_bar() -> None:
    """The book may hold 10000 in all: 9000 in the second name only fits once the first is sold."""
    second = "coinbase_spot:ETH-USD"
    strategy = Together(
        StopStrategy(lambda step, _: settings(trail=5) if step == 1 else None, D(90)),
        StopStrategy(lambda *_: None, D(0), targets={2: Target(90)}, instrument=second),
    )
    shapes = [FLAT, FLAT, DECIDES, AFTER]

    engine = run_engine(
        strategy,
        [[make_bar(n, o), make_bar(n, FLAT, instrument=second)] for n, o in enumerate(shapes)],
    )

    assert {i: p.quantity for i, p in engine.portfolio.positions.items() if not p.is_flat} == {
        second: D(90)
    }


def test_the_decision_record_shows_the_position_that_is_still_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[tuple[Decimal, Decimal | None, Decimal]] = []
    monkeypatch.setattr(
        step_recording,
        "log_signal_generated",
        lambda signal, detail: (
            records.append(
                (
                    detail.current_position_quantity,
                    detail.effective_order_quantity,
                    detail.target_position_quantity,
                )
            )
            if signal.signal_id.startswith("target")
            else None
        ),
    )

    fills(dict.fromkeys((2, 3), Target(-10)), [(AFTER, 0.0)])

    assert records == [(D(10), D(-10), D(-10))] * 2


# --- random bars -----------------------------------------------------------------------------


@st.composite
def random_bar(draw: st.DrawFn) -> Ohlc:
    low, first, second, high = sorted(draw(st.integers(90, 110)) for _ in range(4))
    open_, close = (first, second) if draw(st.booleans()) else (second, first)
    return float(open_), float(high), float(low), float(close)


random_settings = st.builds(
    settings,
    trail=st.integers(0, 20),
    arm=st.integers(0, 6),
    hard=st.integers(4, 20),
)


@given(
    steps=st.lists(st.tuples(random_bar(), random_settings), min_size=3, max_size=7),
    other=random_settings,
    higher=st.integers(1, 20),
    case=st.tuples(st.sampled_from([1, -1]), st.sampled_from([LEGACY, WORST])),
)
def test_a_bars_own_extreme_and_settings_never_change_its_exit(
    steps: list[tuple[Ohlc, ProtectiveExitParams]],
    other: ProtectiveExitParams,
    higher: int,
    case: tuple[int, StopFillModel],
) -> None:
    """Give any bar other settings and a better extreme: what happens inside it stays."""
    side, model = case
    bars = [FLAT, *(bar for bar, _ in steps)]
    sent = {step: params for step, (_, params) in enumerate(steps, start=1)}
    for last in range(1, len(bars)):
        open_, high, low, close = bars[last]
        # A stop-limit may fill later in the bar, so a new high can legitimately reach its limit.
        raised = high if model is LEGACY else high + higher

        before = exits(sent, bars[: last + 1], side, model)
        after = exits(
            sent | {last: other}, [*bars[:last], (open_, raised, low, close)], side, model
        )

        assert after == before


# --- random walks ----------------------------------------------------------------------------


def random_walk(seed: int, bars: int) -> list[tuple[Bar, list[float]]]:
    """Driftless bars with the price path inside each."""
    rng, price, walk = random.Random(seed), 100.0, []
    for step in range(bars):
        path = [price]
        for _ in range(60):
            path.append(path[-1] * math.exp(rng.gauss(0, 0.001)))
        price = path[-1]
        walk.append((make_bar(step, (path[0], max(path), min(path), price)), path))
    return walk


def _hard_stop_at_the_last_high(_step: int, context: MarketContext) -> ProtectiveExitParams | None:
    position = context.portfolio.get_position(INST)
    if position is None or position.is_flat:
        return None
    high = context.get_bars(INST, 1, "1m")[-1].high
    return settings(arm=NEVER, hard=position.entry_price - D(str(high)))


def _trail_at_the_peak(_step: int, _context: MarketContext) -> ProtectiveExitParams | None:
    return settings(trail=0)


@pytest.mark.parametrize("rule", [_hard_stop_at_the_last_high, _trail_at_the_peak])
def test_asking_to_be_stopped_at_a_price_already_seen_does_not_beat_random_walks(
    rule: Rule,
) -> None:
    gained = held = 0.0
    for seed in (1, 2, 3):
        bars = [bar for bar, _ in random_walk(seed, 1000)]
        engine = run_engine(StopStrategy(rule, D(90), reenter=True), bars, slippage_bps=5.0)
        gained += float(engine.portfolio.total_equity) / 10_000 - 1
        held += float(bars[-1].close) / float(bars[0].open) - 1

    assert gained < held


@pytest.mark.parametrize("trail_bps", [20, 50, 100])
def test_an_honest_trailing_stop_never_beats_the_path_inside_the_bar(trail_bps: int) -> None:
    distance = D(trail_bps) / 100
    checked = 0
    for seed in (1, 2, 3):
        walk = random_walk(seed, 300)
        paths = [path for _, path in walk]
        engine = run_engine(
            StopStrategy(lambda *_: settings(trail=distance), D(90), reenter=True),
            [bar for bar, _ in walk],
        )
        for entry, sale in zip(engine.trades[::2], engine.trades[1::2], strict=False):
            opened, sold = step_of(entry), step_of(sale)
            peaks = [max(path) for path in paths[opened:sold]]
            stop = max(peaks) - float(distance)
            path, last = paths[sold], paths[sold - 1]
            # A stop the last bar already touched is a stop-limit still waiting for its price.
            waiting = len(peaks) > 1 and min(last) <= max(peaks[:-1]) - float(distance)
            if len(peaks) > 1 and last[-1] <= stop and not waiting:
                best = path[0]
            else:
                assert min(path) <= stop
                best = stop if path[0] > stop else max(path)
            assert float(sale.price) <= best + 1e-9
            checked += 1
    assert checked > 50


@given(prices=st.lists(st.integers(90, 110), min_size=2, max_size=15))
def test_one_price_at_a_time_exits_on_the_first_price_through_the_trail(prices: list[int]) -> None:
    bars = [FLAT, FLAT] + [(float(p),) * 4 for p in prices]

    result = exits(dict.fromkeys(range(20), settings(trail=4)), bars, model=WORST)

    peak, expected = 100, []
    for step, price in enumerate(prices, start=2):
        if price <= peak - 4:
            expected = [(step, D(price))]
            break
        peak = max(peak, price)
    assert result == expected


# --- restart ---------------------------------------------------------------------------------


def _held(quantity: int = 10) -> Portfolio:
    position = Position(
        instrument_id=INST, quantity=D(quantity), entry_price=D(100), current_price=D(100)
    )
    return Portfolio(timestamp=T0, cash=D(0), positions={INST: position})


def _restarted(evaluator: ProtectiveExitEvaluator) -> ProtectiveExitEvaluator:
    stored = json.loads(json.dumps(evaluator.export_checkpoint_state()))
    fresh = ProtectiveExitEvaluator()
    fresh.restore_checkpoint_state(stored)
    return fresh


def _step(
    evaluator: ProtectiveExitEvaluator,
    step: int,
    ohlc: Ohlc,
    sent: ProtectiveExitParams | None = None,
) -> Trade | None:
    bar = make_bar(step, ohlc)
    evaluator.tick()
    if sent is not None:
        evaluator.update_params(INST, sent)
    return evaluator.evaluate(
        INST, bar, bar.end_ts, SimulatedAdapter(SimulatedFillSettings(slippage_bps=0.0)), _held()
    )


def _entered() -> ProtectiveExitEvaluator:
    evaluator = ProtectiveExitEvaluator()
    evaluator.on_entry(INST, D(100), 1, EntryBar(0, T0 + MINUTE))
    return evaluator


def test_an_exit_decided_before_a_restart_still_fills_at_the_next_open() -> None:
    evaluator = _entered()
    assert _step(evaluator, 1, (100.0, 100.0, 93.0, 94.0), settings(hard=5)) is None

    trade = _step(_restarted(evaluator), 2, (99.0, 101.0, 98.0, 100.0))

    assert trade is not None
    assert trade.price == D(99)


def test_settings_sent_just_before_a_restart_are_in_force_after_it() -> None:
    evaluator = _entered()
    evaluator.update_params(INST, settings(hard=5))

    trade = _step(_restarted(evaluator), 1, (100.0, 100.0, 94.0, 99.0))

    assert trade is not None
    assert trade.price == D(95)


def test_a_checkpoint_from_before_the_decided_exit_is_still_readable() -> None:
    stored = json.dumps(_entered().export_checkpoint_state())

    assert "decided_exit" not in stored


def test_settings_sent_while_flat_do_not_guard_a_later_position() -> None:
    evaluator = ProtectiveExitEvaluator()
    evaluator.update_params(INST, settings(hard=5))
    evaluator.tick()
    evaluator.on_entry(INST, D(100), 1, EntryBar(0, T0 + MINUTE))

    assert _step(evaluator, 1, (100.0, 100.0, 80.0, 81.0)) is None
    assert _step(evaluator, 2, (81.0, 82.0, 80.0, 81.0)) is None


def test_a_filled_arm_exit_is_not_repeated_while_the_book_still_shows_the_position() -> None:
    evaluator = _entered()
    evaluator.update_params(INST, settings(arm=5, exit_on_arm=True))
    rally = (100.0, 106.0, 100.0, 104.0)

    assert _step(evaluator, 1, rally) is not None
    assert _step(evaluator, 2, rally) is None


@pytest.mark.parametrize(("distance", "warnings"), [(-1, 1), (0, 0)])
def test_only_a_negative_distance_is_reported_and_only_once(
    distance: int, warnings: int, caplog: pytest.LogCaptureFixture
) -> None:
    evaluator = _entered()
    for step in range(1, 4):
        _step(evaluator, step, FLAT, settings(arm=distance))
    _step(evaluator, 4, FLAT)

    logged = [r for r in caplog.records if r.msg == "protective_exit_negative_distance_is_no_stop"]
    assert len(logged) == warnings
