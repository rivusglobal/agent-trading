"""A weight is money at risk: a SHORT on a 0/1 binary contract commits ``1 - price`` per share.

Shorting a binary is buying the other outcome, so ``|w| * equity`` buys ``|w| * equity / (1 - p)``
shares. Longs, share-exact targets and every non-binary instrument keep ``|w| * equity / p``.
Backtest, paper and live size in the one ``TradingEngine``; only the execution adapter differs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import PositionBasis
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.portfolio_constructor import TopNConstructor
from rivus.core.strategies.pipeline.return_forecast import ReturnForecast
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.signal_processor import SignalProcessor
from rivus.core.trading.engine.trading_engine import TradingEngine
from tests.v3.engine.test_protective_exit_timing import StopStrategy, make_bar, run_engine

EQUITY = Decimal("100000")
BINARIES = ("polymarket_sports:game-1-yes", "polymarket_us:game-1-yes", "kalshi:KXNBA-1")
BINARY = BINARIES[0]
NON_BINARIES = ("okx_perp:BTC-USDT-SWAP", "binance:BTCUSDT", "us_equity:AAPL")
TS = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _signal(
    instrument_id: str, value: Decimal, kind: SignalType = SignalType.TARGET_WEIGHT
) -> Signal:
    return Signal(
        signal_id="s",
        strategy_id="t",
        instrument_id=instrument_id,
        timestamp=TS,
        signal_type=kind,
        value=value,
        confidence=1.0,
        order_type=SignalOrderType.MARKET,
    )


def _target(instrument_id: str, weight: str, price: str) -> Decimal | None:
    return SignalProcessor().target_quantity(
        _signal(instrument_id, Decimal(weight)), EQUITY, Decimal(price)
    )


@pytest.mark.parametrize("instrument_id", BINARIES)
def test_a_two_percent_binary_short_at_point_nine_risks_two_percent(instrument_id: str) -> None:
    qty = _target(instrument_id, "-0.02", "0.9")

    assert qty == Decimal("-20000")
    assert -qty * (Decimal("1") - Decimal("0.9")) == Decimal("2000")


@given(
    weight=st.decimals(min_value=Decimal("-1"), max_value=Decimal("-0.0001"), places=4),
    price=st.decimals(min_value=Decimal("0.001"), max_value=Decimal("0.999"), places=3),
)
def test_a_binary_short_costs_its_weight_like_buying_the_other_outcome(
    weight: Decimal, price: Decimal
) -> None:
    qty = _target(BINARY, str(weight), str(price))
    other_outcome = _target(BINARY, str(-weight), str(Decimal("1") - price))

    assert qty is not None and other_outcome is not None
    assert round(-qty * (Decimal("1") - price), 6) == round(abs(weight) * EQUITY, 6)
    assert qty == -other_outcome


@pytest.mark.parametrize(
    ("instrument_id", "weight", "expected"),
    [
        (BINARY, "0.02", Decimal("2000") / Decimal("0.4")),
        *[(i, "-0.02", Decimal("-2000") / Decimal("0.4")) for i in NON_BINARIES],
        *[(i, "0.02", Decimal("2000") / Decimal("0.4")) for i in NON_BINARIES],
    ],
)
def test_longs_and_non_binary_shorts_size_by_price(
    instrument_id: str, weight: str, expected: Decimal
) -> None:
    assert _target(instrument_id, weight, "0.4") == expected


def test_a_share_exact_short_is_taken_as_given() -> None:
    signal = _signal(BINARY, Decimal("-500"), SignalType.TARGET_QUANTITY)

    assert SignalProcessor().target_quantity(signal, EQUITY, Decimal("0.9")) == Decimal("-500")


def test_a_negative_alpha_score_on_a_binary_sizes_by_one_minus_price() -> None:
    signal = _signal(BINARY, Decimal("-0.5"), SignalType.ALPHA_SCORE)
    processor = SignalProcessor(max_position_pct=Decimal("0.04"))

    assert processor.target_quantity(signal, EQUITY, Decimal("0.8")) == Decimal("-10000")


@pytest.mark.parametrize("price", ["1", "1.01"])
def test_a_binary_short_priced_at_or_above_one_is_not_sized(price: str) -> None:
    assert _target(BINARY, "-0.02", price) is None


@pytest.mark.parametrize("committed", [Decimal("-20000"), Decimal("-2222")])
def test_a_close_and_a_reduction_size_from_the_held_shares(committed: Decimal) -> None:
    processor = SignalProcessor(min_trade_notional=Decimal("0"), rebalance_band_pct=Decimal("0"))

    def basis(held: Decimal) -> PositionBasis:
        return PositionBasis(
            instrument_id=BINARY,
            settled_quantity=held,
            in_flight_quantity=Decimal("0"),
            committed_quantity=held,
            equity=EQUITY,
            as_of=TS,
        )

    close = processor.compute_order_quantity(
        _signal(BINARY, Decimal("0")), basis(committed), Decimal("0.9")
    )
    smaller = processor.compute_order_quantity(
        _signal(BINARY, Decimal("-0.001")), basis(Decimal("-20000")), Decimal("0.9")
    )

    assert close == -committed
    assert smaller == Decimal("19000")


class _ShortOnce:
    def __init__(self) -> None:
        self._step = -1

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self._step += 1
        if self._step != 0:
            return []
        return [
            TradingIntent(
                instrument_id=BINARY, side=Side.SHORT, target_weight=Decimal("-0.02"), reason="s"
            )
        ]


class _VenueAdapter(SimulatedAdapter):
    """A real-venue adapter as the engine sees it: not simulated, and it records what it is
    asked to send."""

    def __init__(self) -> None:
        super().__init__(_FREE)
        self.sent: list[Decimal] = []

    @property
    def is_simulated(self) -> bool:
        return False

    def try_fill_market_order(
        self, request: MarketFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        self.sent.append(request.quantity)
        return super().try_fill_market_order(request, bar, timestamp)


_FREE = SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
_ADAPTERS: dict[str, Callable[[], SimulatedAdapter]] = {
    "backtest": lambda: SimulatedAdapter(_FREE),
    "paper": lambda: SimulatedAdapter(_FREE),
    "live": _VenueAdapter,
}


def _bar(minute: int) -> Bar:
    return Bar(
        instrument_id=BINARY,
        frequency=Frequency.M_1,
        timestamp=TS + timedelta(minutes=minute),
        open=0.9,
        high=0.9,
        low=0.9,
        close=0.9,
        volume=1_000_000.0,
        trade_count=5,
        vwap=0.9,
        is_sealed=True,
    )


@pytest.mark.parametrize("mode", sorted(_ADAPTERS))
def test_every_mode_sizes_a_binary_short_identically(mode: str) -> None:
    adapter = _ADAPTERS[mode]()
    engine = TradingEngine(
        strategy=_ShortOnce(),
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=EQUITY,
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=200,
        ),
    )

    for minute in range(3):
        engine.process_bar(_bar(minute))

    assert [(t.quantity, t.price) for t in engine.trades] == [(Decimal("-20000"), Decimal("0.9"))]
    if isinstance(adapter, _VenueAdapter):
        assert adapter.sent == [Decimal("-20000")]


def test_a_held_binary_short_weighs_what_it_commits() -> None:
    held = Position(BINARY, Decimal("-20000"), Decimal("0.9"), Decimal("0.9"))
    portfolio = Portfolio(timestamp=TS, cash=EQUITY + Decimal("18000"), positions={BINARY: held})

    assert portfolio.total_equity == EQUITY
    assert portfolio.position_weights() == {BINARY: Decimal("-0.02")}


class _CappedShortBook:
    """A one-leg short book under a tight turnover cap, rebuilt from the held portfolio each bar."""

    def __init__(self) -> None:
        self._book = TopNConstructor(
            n_long=0, n_short=1, gross_exposure=Decimal("0.02"), turnover_cap=Decimal("0.5")
        )

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return self._book.build(
            ReturnForecast(horizon=1, expected_returns={BINARY: -1.0}), portfolio
        )


def test_a_held_short_under_a_turnover_cap_keeps_its_share_count() -> None:
    engine = TradingEngine(
        strategy=_CappedShortBook(),
        execution_adapter=SimulatedAdapter(_FREE),
        config=EngineConfig(
            initial_capital=EQUITY,
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=200,
        ),
    )

    for minute in range(8):
        engine.process_bar(_bar(minute))

    # The cap moves half the gap per bar toward -0.02, then the held short is left alone.
    assert [t.quantity for t in engine.trades] == [Decimal("-10000"), Decimal("-10000")]


@pytest.mark.parametrize("paper", [False, True], ids=["backtest", "paper"])
@pytest.mark.parametrize(
    ("price", "cash", "target", "sold"),
    [(0.005, 100, -400, "100.4021"), (0.02, 40, -60, "40.78")],
)
def test_a_binary_short_cut_to_the_cash_is_measured_by_the_money_it_binds(
    price: float, cash: int, target: int, sold: str, paper: bool
) -> None:
    """At a low price the shares are worth less than a dollar and bind almost a dollar each."""
    bars = [make_bar(step, (price,) * 4, instrument=BINARY) for step in range(3)]

    engine = run_engine(
        StopStrategy(lambda *_: None, Decimal(target), instrument=BINARY),
        bars,
        paper=paper,
        initial_capital=Decimal(cash),
    )

    (trade,) = engine.trades
    assert float(-trade.quantity) == pytest.approx(float(sold), abs=0.005)
