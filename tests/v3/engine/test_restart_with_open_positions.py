"""A live engine that restarts with open positions and nothing realised keeps its account value.

It then sends no order. The restarted engine has an empty book and only the venue's positions.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.okx.market_data.exchange import OkxConnection, OKXExchangeAdapter
from rivus.adapters.polymarket.trading.exchange_adapter import PolymarketExchangeAdapter
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.reconciliation import reconcile_perp_positions
from rivus.core.trading.live.execution_engine import VenuePosition

D = Decimal
CAPITAL = D("10000")
BTC = "okx_perp:BTC-USDT-SWAP"
ETH = "okx_perp:ETH-USDT-SWAP"
BINARY = "polymarket:restart"
PRICES = {BTC: D("100"), ETH: D("50"), BINARY: D("0.6")}
TS = datetime(2026, 12, 1, tzinfo=timezone.utc)
POLYMARKET = "rivus.adapters.polymarket.trading.exchange_adapter"


class _HoldWeights:
    """Asks for the same weights on every bar, as a rebalancing strategy does."""

    def __init__(self, weights: Mapping[str, Decimal]) -> None:
        self._weights = weights

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return [
            TradingIntent(
                instrument_id=instrument_id,
                side=Side.LONG if weight > 0 else Side.SHORT,
                target_weight=weight,
                reason="hold",
            )
            for instrument_id, weight in self._weights.items()
        ]


def _engine(weights: Mapping[str, Decimal], capital: Decimal = CAPITAL) -> TradingEngine:
    return TradingEngine(
        strategy=_HoldWeights(weights),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=capital,
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=200,
        ),
    )


def _bar(instrument_id: str, minute: int) -> Bar:
    price = float(PRICES[instrument_id])
    return Bar(
        instrument_id=instrument_id,
        frequency=Frequency.M_1,
        timestamp=TS + timedelta(minutes=minute),
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1e9,
        trade_count=5,
        vwap=price,
        is_sealed=True,
    )


def _step(engine: TradingEngine, minutes: range, instruments: Mapping[str, Decimal]) -> None:
    for minute in minutes:
        engine.process_step([_bar(instrument_id, minute) for instrument_id in instruments])


def _quantities(engine: TradingEngine) -> dict[str, Decimal]:
    return {i: p.quantity for i, p in engine.portfolio.positions.items()}


@pytest.mark.parametrize(
    "weights",
    [
        {BTC: D("0.4")},
        {BTC: D("-0.4")},
        {BTC: D("-0.6")},
        {},
        {BTC: D("-0.4"), ETH: D("0.3")},
    ],
    ids=["long", "short", "large-short", "flat", "short-and-long"],
)
def test_a_restart_keeps_equity_and_sends_no_order(weights: dict[str, Decimal]) -> None:
    bars = weights or {BTC: D("0")}
    running = _engine(weights)
    _step(running, range(3), bars)
    held = _quantities(running)
    assert held.keys() == weights.keys()
    assert all(held[i] * weights[i] > 0 for i in weights)

    restarted = _engine(weights)
    reconcile_perp_positions(
        restarted,
        {
            i: VenuePosition(i, p.quantity, p.entry_price, p.current_price)
            for i, p in running.portfolio.positions.items()
        },
        dust=lambda instrument_id: D("0"),
    )

    assert restarted.portfolio.total_equity == running.portfolio.total_equity == CAPITAL
    assert restarted.portfolio.cash == running.portfolio.cash
    found = list(restarted.trades)
    _step(restarted, range(3, 6), bars)
    assert restarted.trades == found
    assert _quantities(restarted) == held


_amounts = st.decimals(min_value=D("0.0001"), max_value=D("100000"), places=4)
_books = st.dictionaries(
    st.sampled_from([BTC, ETH, "alpaca_equity:AAPL"]),
    st.tuples(_amounts, st.booleans(), _amounts, _amounts),
)


@given(book=_books)
def test_seeding_a_position_equals_trading_into_it_without_fees(
    book: dict[str, tuple[Decimal, bool, Decimal, Decimal]],
) -> None:
    seeded, traded = PortfolioTracker(CAPITAL), PortfolioTracker(CAPITAL)
    assert seeded.equity == traded.equity == CAPITAL
    for instrument_id, (size, short, entry, mark) in book.items():
        quantity = -size if short else size
        seeded.seed_position(instrument_id, quantity, entry, mark)
        traded.apply_trade(Trade("t", instrument_id, TS, quantity, entry))
    traded.mark_to_market({i: mark for i, (_, _, _, mark) in book.items()}, TS)

    assert seeded.cash == traded.cash
    assert seeded.equity == traded.equity
    assert seeded.portfolio.positions == traded.portfolio.positions


@pytest.mark.parametrize(
    ("pos", "pos_side"), [("-10", "net"), ("10", "short")], ids=["net-mode", "long-short-mode"]
)
def test_an_okx_short_in_contracts_with_leverage_seeds_its_base_unit_notional(
    pos: str, pos_side: str
) -> None:
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection("https://okx.invalid", 1000),
        http_client=MagicMock(),
    )
    adapter._instrument_info_cache["BTC-USDT-SWAP"] = {
        "lotSz": D("1"),
        "minSz": D("1"),
        "tickSz": D("0.1"),
        "ctVal": D("0.01"),
    }
    short = {
        "instId": "BTC-USDT-SWAP",
        "pos": pos,
        "posSide": pos_side,
        "lever": "20",
        "avgPx": "50000",
        "last": "49000",
    }

    def answer(path: str, params: Mapping[str, str] | None = None) -> MagicMock:
        if params == {"instType": "SWAP"}:
            data: list[dict[str, Any]] = [short]
        elif params is None:
            data = [{"details": []}]
        else:
            data = []
        return MagicMock(json=lambda: {"code": "0", "msg": "", "data": data})

    engine = _engine({})
    with patch.object(adapter, "_get", side_effect=answer):
        reconcile_perp_positions(engine, adapter.get_positions(), dust=adapter.unplaceable_below)

    # 10 contracts x 0.01 BTC, sold at 50,000 and now at 49,000.
    assert engine.portfolio.cash == CAPITAL + D("5000")
    assert engine.portfolio.total_equity == CAPITAL + D("100")


@pytest.fixture
def polymarket_no_holder(monkeypatch: pytest.MonkeyPatch) -> Iterator[PolymarketExchangeAdapter]:
    """A venue account holding 500 NO bought at 0.40."""
    monkeypatch.setattr(f"{POLYMARKET}.require_deployed_env_for", lambda what: None)
    monkeypatch.setattr(
        f"{POLYMARKET}.polymarket_positions.fetch_open_positions",
        lambda *args, **kwargs: [{"asset": "no-token", "size": "500", "avgPrice": "0.40"}],
    )
    spec = MagicMock(yes_token_id="yes-token", no_token_id="no-token")
    with patch(f"{POLYMARKET}.build_clob_client", return_value=MagicMock()):
        adapter = PolymarketExchangeAdapter(
            contract_specs=lambda: {BINARY: spec},
            fee_rates=cast(Any, MagicMock()),
            unpriced_instruments=lambda: frozenset(),
        )
    adapter._min_order_size_by_token["yes-token"] = D("5")
    cast(MagicMock, adapter._client).get_open_orders.return_value = []
    yield adapter
    adapter.close()


def test_a_polymarket_no_holding_refuses_first_start_and_seeds_at_its_cost(
    polymarket_no_holder: PolymarketExchangeAdapter,
) -> None:
    from rivus.core.trading.engine.account_comparison import FirstStartHoldingError

    # 500 NO at 0.40 commit 200, a fifth of the 1,000 capital.
    fresh_engine = _engine({BINARY: D("-0.2")}, capital=D("1000"))
    with pytest.raises(FirstStartHoldingError, match="500"):
        polymarket_no_holder.reconcile_at_startup(fresh_engine)

    engine = _engine({BINARY: D("-0.2")}, capital=D("1000"))
    specs = polymarket_no_holder._contract_specs()
    reconcile_perp_positions(
        engine,
        polymarket_no_holder.reconcile_holdings(specs, engine._tracker.get_position_quantity, 15.0),
        dust=polymarket_no_holder.unplaceable_below,
    )

    assert _quantities(engine) == {BINARY: D("-500")}
    assert engine.portfolio.total_equity == D("1000")
    found = list(engine.trades)
    _step(engine, range(3), {BINARY: D("-0.2")})
    assert engine.trades == found

    marked = engine._tracker.mark_to_market({BINARY: D("0.5")}, TS + timedelta(minutes=9))
    assert marked.total_equity == D("1050")
