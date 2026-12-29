"""An exit decided at a close when the venue refuses orders under a minimum size."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.constraints_source import (
    StaticVenueConstraints,
    WholeShareEquityConstraints,
)
from rivus.core.trading.engine.venue.order_rules import (
    ResidualOutcome,
    SubMinimumExitDisposition,
    VenueOrderRules,
)
from tests.v3.engine.test_protective_exit_timing import (
    DECIDES,
    FLAT,
    INST,
    Ohlc,
    StopStrategy,
    Target,
    make_bar,
    mirrored,
    settings,
)

D = Decimal
FIVE, TWENTY = D(5), D(20)
FULL = 1e6
ALERT = SubMinimumExitDisposition.ALERT_ONLY
TOP_UP = SubMinimumExitDisposition.TOP_UP_AND_SELL
CLOSES_THROUGH: Ohlc = (96.0, 97.0, 95.5, 94.0)
ABOVE_102: Ohlc = (104.0, 105.0, 103.0, 104.0)
BELOW: Ohlc = (94.0, 94.5, 93.0, 94.0)

HARD_STOP_95 = settings(hard=5)

both_dispositions = pytest.mark.parametrize("disposition", [ALERT, TOP_UP])


def held_after(
    disposition: SubMinimumExitDisposition,
    bars: Sequence[tuple[Ohlc, float]],
    targets: dict[int, Target],
) -> list[Decimal]:
    return run(disposition, bars, targets)[0]


class _LiveLikeAdapter(SimulatedAdapter):
    @property
    def is_simulated(self) -> bool:
        return False


def _config(
    disposition: SubMinimumExitDisposition,
    remainder: PartialRemainderPolicy = PartialRemainderPolicy.DROP,
    limit_ttl_bars: int = 1,
) -> EngineConfig:
    return EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        max_position_pct=None,
        max_historical_bars=50,
        limit_order_ttl_bars=limit_ttl_bars,
        partial_remainder_policy=remainder,
        venue_order_rules=VenueOrderRules(
            min_order_size=FIVE,
            sub_minimum_exit=disposition,
            max_topup_cost_usd=D(10_000) if disposition is TOP_UP else None,
        ),
    )


def _step_all(
    engine: TradingEngine, bars: Sequence[tuple[Ohlc, float]]
) -> tuple[list[Decimal], TradingEngine]:
    held = []
    for step, (ohlc, volume) in enumerate(bars):
        engine.process_step([make_bar(step, ohlc, volume)])
        position = engine.portfolio.get_position(INST)
        held.append(D(0) if position is None else position.quantity)
    return held, engine


def run(
    disposition: SubMinimumExitDisposition,
    bars: Sequence[tuple[Ohlc, float]],
    targets: dict[int, Target],
    stop: ProtectiveExitParams = HARD_STOP_95,
    limit_ttl_bars: int = 1,
) -> tuple[list[Decimal], TradingEngine]:
    """The position at the end of every bar; long 20 is sent at bar 0."""
    engine = TradingEngine(
        strategy=StopStrategy(lambda *_: stop, TWENTY, targets=targets),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0),
            venue_constraints=StaticVenueConstraints(FIVE),
        ),
        config=_config(disposition, limit_ttl_bars=limit_ttl_bars),
    )
    return _step_all(engine, bars)


def _run_rest_entry(
    bars: Sequence[tuple[Ohlc, float]],
    *,
    quantity: Decimal = TWENTY,
    simulated: bool = True,
) -> tuple[list[Decimal], TradingEngine]:
    adapter_cls = SimulatedAdapter if simulated else _LiveLikeAdapter
    engine = TradingEngine(
        strategy=StopStrategy(lambda *_: HARD_STOP_95, quantity, targets={}),
        execution_adapter=adapter_cls(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0),
            venue_constraints=StaticVenueConstraints(FIVE),
        ),
        config=_config(TOP_UP, PartialRemainderPolicy.REST),
    )
    return _step_all(engine, bars)


@both_dispositions
@pytest.mark.parametrize("wants_twenty", [False, True], ids=["stops-only", "target-every-bar"])
def test_a_rest_under_the_minimum_does_not_block_the_instrument(
    disposition: SubMinimumExitDisposition, wants_twenty: bool
) -> None:
    """The decided exit sells 17 of 20 and the venue refuses the last 3."""
    targets = dict.fromkeys(range(1, 20), Target(20)) if wants_twenty else {}
    bars = [(FLAT, FULL), (FLAT, FULL), (CLOSES_THROUGH, FULL), (BELOW, 17.0)]
    after = [(FLAT, FULL)] * 6 if wants_twenty else [(BELOW, FULL)] * 6

    held = held_after(disposition, bars + after, targets)

    assert held[3] == 3
    assert held[-1] == (20 if wants_twenty else 3 if disposition is ALERT else 0)


@pytest.mark.parametrize("limit", [None, 100.5], ids=["market", "limit"])
def test_an_order_sized_for_the_whole_exit_goes_when_the_exit_ends_short(
    limit: float | None,
) -> None:
    """Filled on top of the rest it would make 23."""
    bars = [(FLAT, FULL), (FLAT, FULL), (CLOSES_THROUGH, FULL), (BELOW, 17.0)] + [(FLAT, FULL)] * 3

    held = held_after(ALERT, bars, {2: Target(20, limit)})

    assert held[3:] == [3] * 4


def test_a_rest_of_exactly_the_minimum_is_still_sold() -> None:
    bars = [(FLAT, FULL), (FLAT, FULL), (CLOSES_THROUGH, FULL), (BELOW, 15.0), (BELOW, FULL)]

    assert held_after(ALERT, bars, {})[2:] == [20, 5, 0]


@both_dispositions
def test_an_opening_too_small_to_sell_does_not_block_the_instrument(
    disposition: SubMinimumExitDisposition,
) -> None:
    bars = [(FLAT, FULL), ((100.0, 100.0, 93.0, 94.0), 3.0)] + [(FLAT, FULL)] * 5

    held = held_after(disposition, bars, dict.fromkeys(range(1, 20), Target(20)))

    assert held[1:3] == [3, 20]
    assert held[-1] == 20


def test_a_rest_is_not_topped_up_while_its_entry_still_fills() -> None:
    """3 of 20 are bought and close through the stop; the other 17 still wait."""
    bars = [(FLAT, FULL), ((100.0, 100.0, 93.0, 94.0), 3.0)] + [(FLAT, FULL)] * 5

    held, _ = _run_rest_entry(bars)

    assert held[1:] == [3] + [20] * 5


def test_a_short_rest_is_not_topped_up_while_its_entry_still_fills() -> None:
    """3 of -20 are sold and close through the short stop; the other -17 still wait."""
    bars = [(FLAT, FULL), (mirrored((100.0, 100.0, 93.0, 94.0)), 3.0)] + [(FLAT, FULL)] * 5

    held, _ = _run_rest_entry(bars, quantity=-TWENTY)

    assert held[1:] == [-3] + [-20] * 5


def test_a_live_rest_is_not_topped_up_while_its_entry_still_fills() -> None:
    """Non-simulated path: a declined stop on 3 held does not top up while +17 still rests."""
    bars = [
        (FLAT, FULL),
        (FLAT, 3.0),
        ((96.0, 97.0, 94.0, 94.0), 0.0),
        (FLAT, FULL),
        (FLAT, FULL),
    ]

    held, engine = _run_rest_entry(bars, simulated=False)

    assert held[1:] == [3, 3, 20, 20]
    assert engine.sub_minimum_residuals == {}


@pytest.mark.parametrize("closes_through", [4, 5, 6])
def test_a_top_up_and_a_decided_exit_never_sell_the_same_shares(closes_through: int) -> None:
    """An ordinary stop leaves 3; the engine buys 5 to make them sellable and sells all 8."""
    shapes = [FLAT] * 9
    shapes[3] = (100.0, 100.0, 94.0, 96.0)
    shapes[4] = (96.0, 97.0, 94.0, 96.0)
    shapes[closes_through] = (96.0, 97.0, 94.0, 94.0)
    volumes = [FULL] * 9
    volumes[3] = 17.0

    held, engine = run(TOP_UP, list(zip(shapes, volumes, strict=True)), {})

    assert held[3] == 3
    assert [t.quantity for t in engine.trades][-2:] == [5, -8]
    assert held[-1] == 0
    assert min(held) == 0


@both_dispositions
@pytest.mark.parametrize(
    "volumes",
    [(FULL, 3.0, FULL, FULL), (FULL, FULL, FULL, 17.0)],
    ids=["only-3-were-bought", "17-of-20-were-sold"],
)
def test_a_rest_that_closed_through_its_stop_gets_the_configured_rule_when_the_price_recovers(
    disposition: SubMinimumExitDisposition, volumes: tuple[float, ...]
) -> None:
    """The bars after the decision stay above the stop, so no later bar would apply the rule."""
    bars = (
        list(zip([FLAT, FLAT, DECIDES, ABOVE_102], volumes, strict=True)) + [(ABOVE_102, FULL)] * 4
    )

    held, engine = run(disposition, bars, {}, settings(trail=5))

    assert 3 in held
    if disposition is TOP_UP:
        assert (max(held[held.index(D(3)) :]), held[-1]) == (8, 0)
    else:
        assert held[-1] == 3
        assert engine.sub_minimum_residuals[INST].outcome is ResidualOutcome.UNRESOLVED_ALERTED


@both_dispositions
def test_a_flat_book_entry_limit_with_long_ttl_is_cancelled_when_decided_exit_ends_short(
    disposition: SubMinimumExitDisposition,
) -> None:
    """A flat-book entry LIMIT with TTL > 1 must be cancelled when a decided exit leaves dust."""
    bars = [(FLAT, FULL), (FLAT, FULL), (CLOSES_THROUGH, FULL), (BELOW, 17.0)] + [(FLAT, FULL)] * 4

    held, _ = run(disposition, bars, {2: Target(20, 100.5)}, limit_ttl_bars=4)

    if disposition is ALERT:
        assert held[3:] == [3, 3, 3, 3, 3]
    else:
        assert held[3] == 3
        assert held[-1] == 0


def test_a_whole_share_equity_fractional_residual_withdraws_decided_exit_without_deadlock() -> None:
    """A fractional residual on a whole-share equity venue must withdraw its decided exit
    without queuing a looping top-up or deadlocking subsequent strategy orders."""
    aapl = "us_equity:AAPL"
    session_start = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
    equity_stop = ProtectiveExitParams(
        instrument_id=aapl,
        trail_distance=D(3),
        arm_distance=D(0),
        hard_stop_distance=D(5),
    )

    def equity_bar(step: int, ohlc: Ohlc, split_factor: float = 1.0) -> Bar:
        o, h, low, c = ohlc
        return Bar(
            instrument_id=aapl,
            timestamp=session_start + step * timedelta(minutes=1),
            frequency=Frequency.M_1,
            open=o,
            high=h,
            low=low,
            close=c,
            volume=FULL,
            trade_count=1,
            is_sealed=True,
            split_factor=split_factor,
        )

    engine = TradingEngine(
        strategy=StopStrategy(
            lambda *_: equity_stop,
            D(10),
            targets={3: Target(10), 4: Target(10), 5: Target(10)},
            instrument=aapl,
        ),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0),
            venue_constraints=WholeShareEquityConstraints(),
        ),
        attachments=EngineAttachments(venue_constraints=WholeShareEquityConstraints()),
        config=EngineConfig(
            initial_capital=D("100000"),
            primary_frequency="1m",
            frequencies=["1m"],
            max_position_pct=None,
            max_historical_bars=50,
            venue_order_rules=VenueOrderRules(
                sub_minimum_exit=TOP_UP,
                max_topup_cost_usd=D(10_000),
            ),
        ),
    )
    engine.process_step([equity_bar(0, FLAT)])
    engine.process_step([equity_bar(1, FLAT)])
    assert engine._tracker.get_position_quantity(aapl) == D(10)

    # 1:20 reverse split leaves 0.50 shares; scaled trail_distance is 60 (standing stop 1940).
    # Bar 2 stays above 1940 intraday, ratchets trail to 2050 - 60 = 1990, and closes at 1960
    # to decide an exit purely at the close.
    engine.apply_split(aapl, D("0.05"))
    engine.process_step([equity_bar(2, (1950.0, 2050.0, 1950.0, 1960.0))])
    assert engine._tracker.get_position_quantity(aapl) == D("0.5")
    assert engine._protective_exit.decided_exits() == frozenset()
    assert engine._sub_minimum.top_ups_in_flight == {}
    blocked = {item.instrument_id: item for item in engine.protective_exits_not_submitted}
    assert aapl in blocked
    assert blocked[aapl].decline_reason is OrderDeclineReason.BELOW_VENUE_MINIMUM

    for step in (3, 4, 5):
        engine.process_step([equity_bar(step, (2010.0, 2020.0, 2000.0, 2010.0))])
    assert engine._tracker.get_position_quantity(aapl) == D("9.5")
