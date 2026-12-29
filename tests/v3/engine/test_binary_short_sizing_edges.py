"""Edges of money-per-share sizing, and the two fills that bypass the strategy."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import SignalOrderType, SignalType
from rivus.core.contracts.types import PositionBasis
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy
from rivus.core.strategies.risk.monitoring import RiskMonitor
from rivus.core.strategies.validation.removed_surface import removed_surface_uses
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.signal_processor import SignalProcessor
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine
from tests.v3.engine.test_binary_short_sizing import (
    _FREE,
    BINARY,
    EQUITY,
    TS,
    _bar,
    _ShortOnce,
    _signal,
    _target,
)

OTHER = "polymarket_sports:game-2-yes"


def _held_short() -> Portfolio:
    held = Position(BINARY, Decimal("-20000"), Decimal("0.9"), Decimal("0.9"))
    return Portfolio(timestamp=TS, cash=EQUITY + Decimal("18000"), positions={BINARY: held})


def test_a_flat_target_still_closes_a_binary_priced_at_one() -> None:
    assert _target(BINARY, "0", "1") == Decimal("0")


def test_weights_refuse_a_portfolio_without_equity() -> None:
    with pytest.raises(ValueError, match="positive total_equity"):
        Portfolio(timestamp=TS, cash=Decimal("-1"), positions={}).position_weights()


@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [
        (SignalType.TARGET_NOTIONAL, "-2000", Decimal("-20000")),
        (SignalType.PROBABILITY, "0.49", Decimal("-20000")),
        (SignalType.PROBABILITY, "0.59", Decimal("20000")),
    ],
)
def test_notional_and_probability_targets_commit_money(
    kind: SignalType, value: str, expected: Decimal
) -> None:
    signal = _signal(BINARY, Decimal(value), kind)

    assert SignalProcessor().target_quantity(signal, EQUITY, Decimal("0.9")) == expected


def test_the_min_notional_band_values_a_binary_short_at_what_it_commits() -> None:
    processor = SignalProcessor(min_trade_notional=Decimal("500"), rebalance_band_pct=Decimal("0"))
    held = Decimal("-20000")
    basis = PositionBasis(
        instrument_id=BINARY,
        settled_quantity=held,
        in_flight_quantity=Decimal("0"),
        committed_quantity=held,
        equity=EQUITY,
        as_of=TS,
    )

    # 1000 more shares cost 100 of money at 1 - p, though they print 900 at p.
    order = processor.compute_order_quantity(
        _signal(BINARY, Decimal("-0.021")), basis, Decimal("0.9")
    )

    assert order is None


def test_concentration_values_a_binary_short_at_what_it_commits() -> None:
    monitor = RiskMonitor(concentration_threshold=Decimal("0.1"))

    assert monitor._check_concentration(_held_short()) is None


class _Scores:
    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]:
        return {OTHER: {"s": 1.0}, BINARY: {"s": -1.0}}


def test_a_constructed_book_reads_a_held_binary_short_at_what_it_commits() -> None:
    strategy = ConstructedBookStrategy(
        _Scores(),
        "s",
        bar_frequency="1m",
        n_long=1,
        n_short=1,
        gross_exposure=Decimal("0.04"),
        turnover_cap=Decimal("0.5"),
    )
    ctx = SimpleNamespace(
        timestamp=TS, bar_grid=SimpleNamespace(market_calendar=MarketCalendar.CONTINUOUS)
    )

    intents = strategy.target_intents(cast(DataContext, ctx), _held_short())

    assert {i.instrument_id: i.target_weight for i in intents} == {
        BINARY: Decimal("-0.02"),
        OTHER: Decimal("0.02"),
    }


def test_importing_the_removed_enum_is_found() -> None:
    assert removed_surface_uses("from rivus_sdk import WeightBasis\n")


@pytest.mark.parametrize("path", ["protective_exit", "held_settlement"])
def test_a_fill_outside_the_strategy_retracts_only_market_targets(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = TradingEngine(
        strategy=_ShortOnce(),
        execution_adapter=SimulatedAdapter(_FREE),
        config=EngineConfig(
            initial_capital=EQUITY,
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=200,
        ),
    )
    engine.process_bar(_bar(0))
    exchange = engine._exchange
    assert isinstance(exchange, SimulationExchange)
    [market] = exchange.open_orders()
    strategy_limit = replace(
        market,
        order_id="strategy-limit",
        ttl_bars=None,
        expires_at=None,
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("0.95"),
        signal=replace(
            market.signal, order_type=SignalOrderType.LIMIT, limit_price=Decimal("0.95")
        ),
    )
    exchange._queue.add(strategy_limit)
    fill = Trade(
        trade_id="outside",
        instrument_id=BINARY,
        timestamp=_bar(1).timestamp,
        quantity=Decimal("500"),
        price=Decimal("0.9"),
        fill_type="stop",
    )
    if path == "held_settlement":
        fills = [fill]
        monkeypatch.setattr(exchange, "settle_held", lambda: [fills.pop()] if fills else [])
        filled = [fill.quantity]
        minute = 1
    else:
        # The engine's stop is not tested on the bar of its entry.
        engine.process_bar(_bar(1))

        # A market order fills at the open, before a stop, so one is added at the stop's turn.
        def stop_out(**_: object) -> Trade:
            exchange._queue.add(replace(market, order_id="still-waiting"))
            return fill

        monkeypatch.setattr(engine, "_protectively_guarded_instruments", lambda: [BINARY])
        monkeypatch.setattr(engine._protective_exit, "test_standing_stop", stop_out)
        monkeypatch.setattr(engine._protective_exit, "take_decline", lambda _: None)
        filled = [market.quantity, fill.quantity]
        minute = 2

    engine.process_bar(_bar(minute))

    assert [order.order_id for order in exchange.open_orders()] == ["strategy-limit"]
    assert [trade.quantity for trade in engine.trades] == filled
