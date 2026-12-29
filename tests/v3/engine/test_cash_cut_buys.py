"""A simulated buy that costs more than the cash at its fill price is cut to the cash there is."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.strategies.pipeline.trading_intent import Side, TradingIntent
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.order_rules import VenueOrderRules

A, B, C = "us_equity:AAA", "us_equity:BBB", "us_equity:CCC"
_T0 = datetime(2026, 3, 2, 14, tzinfo=timezone.utc)
_CASH = Decimal(10000)
_FEE = Decimal("0.001")


class _Script:
    """``plan[step]`` lists (instrument, signed weight) in the order the strategy wants them."""

    def __init__(self, plan: Mapping[int, Sequence[tuple[str, float]]]) -> None:
        self._plan, self._step = plan, -1

    def required_warmup_bars(self) -> dict[str, int]:
        return {}

    def target_intents(self, ctx: object, portfolio: Portfolio) -> list[TradingIntent]:
        self._step += 1
        return [
            TradingIntent(
                instrument,
                Side.LONG if weight > 0 else Side.SHORT if weight < 0 else Side.FLAT,
                Decimal(str(weight)),
                "t",
            )
            for instrument, weight in self._plan.get(self._step, ())
        ]


def _run(
    plan: Mapping[int, Sequence[tuple[str, float]]],
    paths: Mapping[str, Sequence[float]],
    *,
    frequency: str = "1d",
    volume: float = 1_000_000.0,
    halted: Mapping[str, Sequence[int]] | None = None,
    **config: object,
) -> TradingEngine:
    settings: dict[str, Any] = {
        "initial_capital": _CASH,
        "primary_frequency": frequency,
        "frequencies": [frequency],
        "rebalance_band_pct": Decimal(0),
        "max_position_pct": None,
    } | config
    engine = TradingEngine(
        strategy=_Script(plan),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=10.0, fees_taker_bps=10.0, slippage_bps=0.0)
        ),
        config=EngineConfig(**settings),
    )
    step = {"1d": timedelta(days=1), "1h": timedelta(hours=1), "1m": timedelta(minutes=1)}
    for index in range(len(next(iter(paths.values())))):
        engine.process_step(
            [
                Bar(
                    instrument_id=instrument,
                    timestamp=_T0 + index * step[frequency],
                    frequency=Frequency(frequency),
                    open=prices[index],
                    high=prices[index],
                    low=prices[index],
                    close=prices[index],
                    volume=0.0 if index in (halted or {}).get(instrument, ()) else volume,
                    trade_count=1,
                    is_sealed=True,
                )
                for instrument, prices in paths.items()
            ]
        )
    return engine


def _held(engine: TradingEngine) -> dict[str, Decimal]:
    positions = engine.portfolio.positions
    return {i: p.quantity for i, p in positions.items() if not p.is_flat}


def _cash(engine: TradingEngine) -> Decimal:
    return engine.portfolio.cash


@pytest.mark.parametrize("frequency", ["1d", "1h", "1m"])
@pytest.mark.parametrize("instrument", [A, "okx_spot:BTC-USDT"])
def test_a_buy_above_the_cash_is_cut_to_it(instrument: str, frequency: str) -> None:
    engine = _run({0: [(instrument, 1)]}, {instrument: [100, 110, 110]}, frequency=frequency)

    bought = _held(engine)[instrument]
    assert float(bought) == pytest.approx(float(_CASH / (110 * (1 + _FEE))))
    assert Decimal(0) <= _cash(engine) < Decimal("0.01")
    (trade,) = engine.trades
    assert trade.ordered_quantity is not None
    # The size the strategy asked for, sized on the deciding close of 100.
    assert float(trade.ordered_quantity) == pytest.approx(float(_CASH / (100 * (1 + _FEE))))


@pytest.mark.parametrize(("first", "second"), [(A, B), (B, A)])
def test_shared_cash_goes_to_the_buys_in_the_order_the_strategy_lists_them(
    first: str, second: str
) -> None:
    engine = _run({0: [(first, 0.5), (second, 0.5)]}, {A: [100, 120, 120], B: [100, 120, 120]})

    held = _held(engine)
    assert held[first] == pytest.approx(Decimal(50))
    assert held[second] == pytest.approx((_CASH - 6000 * (1 + _FEE)) / (120 * (1 + _FEE)))


def test_a_sale_on_the_same_bar_frees_its_cash_before_a_buy_listed_first() -> None:
    engine = _run(
        {0: [(B, 0.5)], 2: [(A, 0.45), (B, 0)]},
        {A: [100, 100, 100, 130, 130], B: [100, 100, 100, 100, 100]},
    )

    assert _held(engine) == {A: Decimal("44.9775")}


@pytest.mark.parametrize("collateral", list(CollateralMode))
@pytest.mark.parametrize("held, asked", [(0.9, 0.9), (-0.9, -0.9), (0.9, -0.9), (-0.9, 0.9)])
def test_an_opening_takes_no_room_from_a_sale_that_has_not_filled(
    collateral: CollateralMode, held: float, asked: float
) -> None:
    # A has no volume on the two bars after the decision to leave it for B.
    engine = _run(
        {0: [(A, held)], 2: [(A, 0), (B, asked)]},
        {A: [100] * 5, B: [100] * 5},
        halted={A: (3, 4)},
        limits=replace(default_pre_trade_limits(), collateral=collateral),
    )

    positions = _held(engine)
    assert positions[A] == pytest.approx(Decimal(str(held)) * 100)
    assert sum(abs(q) * 100 for q in positions.values()) <= _CASH
    if collateral is CollateralMode.FULLY_COLLATERALIZED:
        assert _cash(engine) >= 0


def test_a_short_opening_listed_before_a_same_bar_exit_uses_its_freed_room() -> None:
    engine = _run(
        {0: [(B, 0.9)], 2: [(A, -0.9), (B, 0)]},
        {A: [100] * 5, B: [100] * 5},
        limits=replace(default_pre_trade_limits(), collateral=CollateralMode.MARGIN),
    )

    positions = _held(engine)
    assert B not in positions
    assert positions[A] == pytest.approx(Decimal("-89.919"))


def test_a_flip_from_short_opens_as_much_long_as_the_cash_covers() -> None:
    engine = _run({0: [(A, -1)], 2: [(A, 1)]}, {A: [100, 100, 100, 150, 150]})

    assert _held(engine)[A] > 0
    assert Decimal(0) <= _cash(engine) < Decimal("0.01")


def test_a_cover_is_never_cut() -> None:
    engine = _run({0: [(A, -1)], 2: [(A, 0)]}, {A: [100, 100, 100, 300, 300]})

    assert _held(engine) == {}
    assert _cash(engine) < 0


def test_a_volume_capped_buy_is_cut_to_the_cash_too() -> None:
    engine = _run(
        {0: [(A, 1)]},
        {A: [100, 130, 130]},
        volume=90.0,
        max_participation_rate=Decimal(1),
    )

    assert float(_held(engine)[A]) == pytest.approx(float(_CASH / (130 * (1 + _FEE))))


def test_a_cut_below_the_venue_minimum_is_refused() -> None:
    engine = _run(
        {0: [(A, 1)]},
        {A: [100, 110, 110]},
        venue_order_rules=VenueOrderRules(min_order_size=Decimal(95)),
    )

    assert _held(engine) == {}
    assert engine.get_result().order_lifecycle.refused_for_cash == 1


def test_a_cut_china_share_buy_is_whole_lots_of_100() -> None:
    share = "tushare:600000.SH"
    engine = _run(
        {0: [(share, 1)]},
        {share: [10, 10.5, 10.5]},
        market_rule_policy="a_share",
    )

    assert _held(engine)[share] == Decimal(900)


def test_a_binary_short_worst_case_refusal_is_counted_once() -> None:
    binary = "polymarket_sports:game-1-yes"
    # Sized at 0.90 (1 - p = 0.10 -> ~100k shares), then fills at 0.50 where worst-case cash
    # (initial cash + sale proceeds - short shares) is negative; refused once, not twice.
    engine = _run({0: [(binary, -1)]}, {binary: [0.9, 0.5, 0.5]})

    assert _held(engine) == {}
    result = engine.get_result()
    assert result.order_lifecycle.refused_for_cash == 1
    (warning,) = [a for a in result.constraint_adjustments if a.code == "ORDER_REFUSED_CASH"]
    assert warning.count == 1


def test_a_binary_long_to_short_flip_worst_case_refusal_closes_long_and_counts_once() -> None:
    binary = "polymarket_sports:game-1-yes"
    # Opens 50% long at 0.50 (10k shares), flips to -100% short sized at 0.90, fills at 0.50:
    # the closing leg fills to flat, and the over-levered opening short is refused once.
    engine = _run({0: [(binary, 0.5)], 2: [(binary, -1)]}, {binary: [0.5, 0.5, 0.9, 0.5, 0.5]})

    assert _held(engine) == {}
    result = engine.get_result()
    assert result.order_lifecycle.refused_for_cash == 1
    (warning,) = [a for a in result.constraint_adjustments if a.code == "ORDER_REFUSED_CASH"]
    assert warning.count == 1
