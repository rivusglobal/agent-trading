"""Paper and live size an order from equity at the bar close, also on the bar of a fill.

A backtest does so only under ``OrderSizingMark.BAR_CLOSE``. Its default still sizes from the fill
price, so it serves as the previous behaviour wherever a test says an order must not have changed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import pairwise

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.infra.process import deployed_env
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest
from rivus.core.trading.engine.orders.types import OrderSizingMark
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.live.state_records import deserialize_trade, serialize_trade
from rivus.core.trading.recording.timeline_spill_codec import (
    TRADE_STRUCT,
    _decode_trades,
    _encode_trade,
)

A = "okx_perp:BTC-USDT-SWAP"
B = "okx_perp:ETH-USDT-SWAP"
_T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
_CAPITAL = Decimal(10000)
_MARGIN = replace(
    default_pre_trade_limits(), max_gross_leverage=Decimal(5), collateral=CollateralMode.MARGIN
)
_WEIGHT = SignalType.TARGET_WEIGHT
_QUANTITY = SignalType.TARGET_QUANTITY


@dataclass(frozen=True)
class Want:
    instrument_id: str
    value: float
    signal_type: SignalType = _WEIGHT
    limit: float | None = None
    stop: float | None = None
    # The engine's own protective stop, as a share of the entry price.
    protect: float | None = None

    @property
    def order_type(self) -> SignalOrderType:
        if self.protect is not None:
            return SignalOrderType.TRAIL
        if self.stop is not None:
            return SignalOrderType.STOP
        return SignalOrderType.MARKET if self.limit is None else SignalOrderType.LIMIT


Plan = Mapping[int, Sequence[Want]]
# One instrument's bars: (open, close), or (open, close, volume).
Path = Sequence[tuple[float, ...]]


class _Script(StrategyBase):
    def __init__(self, plan: Plan) -> None:
        self._plan = plan
        self._step = -1

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        return [
            Signal(
                signal_id=f"{self._step}-{n}",
                strategy_id="t",
                instrument_id=want.instrument_id,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=want.signal_type,
                value=Decimal(str(want.value)),
                order_type=want.order_type,
                limit_price=None if want.limit is None else Decimal(str(want.limit)),
                stop_price=None if want.stop is None else Decimal(str(want.stop)),
                hard_stop_distance=None if want.protect is None else Decimal(str(want.protect)),
                trail_distance=None if want.protect is None else Decimal(50),
                arm_distance=None if want.protect is None else Decimal(50),
                min_hold_bars=0,
                min_hold_seconds=0,
            )
            for n, want in enumerate(self._plan.get(self._step, ()))
        ]


class _Venue:
    """In-memory venue: a market order fills at the last price, a limit rests until crossed."""

    execution_venue = EXCHANGE_ADAPTER

    def __init__(self) -> None:
        self.price: dict[str, Decimal] = {}
        self.held: dict[str, Decimal] = {}
        self.cash = _CAPITAL
        self.sent: list[tuple[str, Decimal]] = []
        self._orders: dict[str, tuple[Order, list[Fill]]] = {}

    @property
    def equity(self) -> Decimal:
        return self.cash + sum(q * self.price[i] for i, q in self.held.items())

    def trade_to(self, instrument_id: str, price: float) -> None:
        now = self.price[instrument_id] = Decimal(str(price))
        for order, fills in self._orders.values():
            limit = order.limit_price
            if fills or limit is None or order.instrument_id != instrument_id:
                continue
            if now <= limit if order.side == "buy" else now >= limit:
                self._fill(order, limit)

    def _fill(self, order: Order, price: Decimal) -> None:
        signed = order.quantity if order.side == "buy" else -order.quantity
        self.held[order.instrument_id] = self.held.get(order.instrument_id, Decimal(0)) + signed
        self.cash -= signed * price
        self._orders[order.order_id][1].append(
            Fill(
                fill_id=order.order_id,
                order_id=order.order_id,
                instrument_id=order.instrument_id,
                quantity=order.quantity,
                price=price,
                timestamp=datetime.now(timezone.utc),
                fees=Decimal(0),
            )
        )

    def submit_order(self, order: Order) -> OrderSubmission:
        signed = order.quantity if order.side == "buy" else -order.quantity
        self.sent.append((order.instrument_id, signed))
        self._orders[order.order_id] = (order, [])
        if order.limit_price is None:
            self._fill(order, self.price[order.instrument_id])
        return OrderSubmission(
            order_id=order.order_id, success=True, exchange_order_id=order.order_id
        )

    def cancel_order(self, order_id: str) -> bool:
        self._orders.pop(order_id, None)
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        if order_id not in self._orders:
            return None
        order, fills = self._orders[order_id]
        if not fills:
            return OrderStatusUpdate(order_id, order_id, OrderStatus.OPEN, Decimal(0), None)
        return OrderStatusUpdate(
            order_id, order_id, OrderStatus.FILLED, order.quantity, fills[0].price
        )

    def get_positions(self) -> dict[str, VenuePosition]:
        return {i: VenuePosition(i, q, None, None) for i, q in self.held.items() if q}

    def get_fills(self, order_id: str) -> list[Fill]:
        return self._orders[order_id][1] if order_id in self._orders else []

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal(0)

    position_quantum = unplaceable_below = position_visibility_threshold

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


class _AdmitAll:
    def admit(self, request: OrderAdmissionRequest) -> None:
        return None


@pytest.fixture
def in_memory_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the live order path run against ``_Venue``; the refusal has its own tests."""
    monkeypatch.setattr(
        deployed_env,
        "OUTBOUND_DELIVERY_ENVS",
        deployed_env.OUTBOUND_DELIVERY_ENVS | {deployed_env.get_rivus_env()},
    )


def _config(
    margin: bool, sizing_mark: OrderSizingMark = OrderSizingMark.FILL_PRICE
) -> EngineConfig:
    return EngineConfig(
        initial_capital=_CAPITAL,
        primary_frequency="1d",
        frequencies=["1d"],
        limit_order_ttl_bars=5,
        rebalance_band_pct=Decimal(0),
        min_trade_notional=Decimal(0),
        fees_bps=0.0,
        slippage_bps=0.0,
        order_sizing_mark=sizing_mark,
        limits=_MARGIN if margin else default_pre_trade_limits(),
    )


def _step(paths: Mapping[str, Path], step: int) -> list[Bar]:
    return [
        Bar(
            instrument_id=instrument_id,
            timestamp=_T0 + timedelta(days=step),
            frequency=Frequency.D_1,
            open=path[step][0],
            high=max(path[step][:2]),
            low=min(path[step][:2]),
            close=path[step][1],
            volume=path[step][2] if len(path[step]) > 2 else 1e12,
            trade_count=1,
            is_sealed=True,
        )
        for instrument_id, path in paths.items()
    ]


def _simulate(
    plan: Plan,
    paths: Mapping[str, Path],
    *,
    paper: bool,
    margin: bool = True,
    sizing_mark: OrderSizingMark = OrderSizingMark.FILL_PRICE,
) -> TradingEngine:
    engine = TradingEngine(
        strategy=_Script(plan),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=_config(margin, sizing_mark),
    )
    if paper:
        engine.enable_realtime_resolution_handling()
    for step in range(len(next(iter(paths.values())))):
        engine.process_step(_step(paths, step))
    return engine


def _live(plan: Plan, paths: Mapping[str, Path], *, realtime: bool = True) -> _Venue:
    venue = _Venue()
    engine = TradingEngine(
        strategy=_Script(plan),
        execution_adapter=LiveAdapter(
            ExecutionEngine(venue),
            order_admission=_AdmitAll(),
            pacing=LiveAdapterPacing(
                sleeper=lambda _seconds: None, clock=lambda: 0.0, fill_timeout_seconds=0.0
            ),
        ),
        config=_config(margin=True),
    )
    if realtime:
        engine.enable_realtime_resolution_handling()
    for step in range(len(next(iter(paths.values())))):
        for instrument_id, path in paths.items():
            for price in path[step][:2]:
                venue.trade_to(instrument_id, price)
        engine.process_step(_step(paths, step))
    return venue


def _exposure(engine: TradingEngine, instrument_id: str = A) -> float:
    portfolio = engine.portfolio
    position = portfolio.get_position(instrument_id)
    if position is None:
        return 0.0
    return float(position.quantity * position.current_price / portfolio.total_equity)


def _orders(engine: TradingEngine) -> list[tuple[str, Decimal, Decimal]]:
    return [(t.instrument_id, t.quantity, t.price) for t in engine.trades]


_weights = st.floats(-1.0, 1.0).map(lambda w: round(w, 3))


@settings(max_examples=60, deadline=None)
@given(
    margin=st.booleans(),
    first=_weights,
    targets=st.lists(_weights, min_size=1, max_size=4),
    closes=st.data(),
)
def test_back_to_back_targets_never_end_above_target(
    margin: bool, first: float, targets: list[float], closes: st.DataObject
) -> None:
    """Every bar fills the last target and sets the next one: long, short, adds, trims, flips.
    The default limits may refuse the opening leg of a flip, which leaves less than the target."""
    path: list[tuple[float, float]] = [(100.0, 100.0)]
    for _ in targets:
        move = closes.draw(st.floats(0.6, 1.6))
        path.append((path[-1][1], round(path[-1][1] * move, 2)))
    path.append((path[-1][1], path[-1][1]))
    engine = _simulate(
        {step: [Want(A, w)] for step, w in enumerate([first, *targets])},
        {A: path},
        paper=True,
        margin=margin,
    )
    assert abs(_exposure(engine)) <= abs(targets[-1]) + 1e-6
    if margin:
        assert _exposure(engine) == pytest.approx(targets[-1], abs=1e-6)


@pytest.mark.parametrize(
    ("first", "close", "second"),
    [
        (-1, 150, 1),
        (1, 80, -1),
        (0.5, 50, 0.5),
        (0.5, 150, 0.5),
        (-0.5, 150, -0.5),
        (-0.5, 60, -0.5),
    ],
)
def test_target_restated_on_the_fill_bar_is_met(first: float, close: float, second: float) -> None:
    paths = {A: [(100, 100), (100, close), (close, close)]}
    plan = {0: [Want(A, first)], 1: [Want(A, second)]}
    assert _exposure(_simulate(plan, paths, paper=True)) == pytest.approx(second)


@pytest.mark.usefixtures("in_memory_sends")
@pytest.mark.parametrize(
    ("weight", "limit", "close"),
    [(0.5, 90, 60), (0.5, 90, 130), (-0.5, 110, 150), (-0.5, 110, 70)],
    ids=[
        "long-was-oversized",
        "long-was-undersized",
        "short-was-oversized",
        "short-was-undersized",
    ],
)
def test_live_sizes_the_next_order_from_the_accounts_equity_after_a_resting_limit_fills(
    weight: float, limit: float, close: float
) -> None:
    paths: dict[str, Path] = {
        A: [(100, 100), (100, 100), (limit, close), (close, close)],
        B: [(100, 100)] * 4,
    }
    plan = {0: [Want(A, weight, limit=limit)], 2: [Want(B, 0.4)]}
    venue = _live(plan, paths)
    assert venue.held[A] != 0
    [sized] = [quantity for instrument_id, quantity in venue.sent if instrument_id == B]
    assert float(sized) == pytest.approx(0.4 * float(venue.equity) / 100)


def _quiet_case() -> tuple[Plan, dict[str, Path]]:
    """Targets set on bars without a fill, over moving prices."""
    closes = [100.0, 103.0, 97.0, 104.0, 99.0, 95.0, 101.0, 98.0]
    path = [(100.0, 100.0), *pairwise(closes)]
    plan = {
        0: [Want(A, 0.6), Want(B, -0.4)],
        2: [Want(A, -0.3), Want(B, 0.5)],
        4: [Want(A, 0.2), Want(B, 0.0)],
        6: [Want(A, 0.0), Want(B, 0.7)],
    }
    return plan, {A: path, B: [(o * 2, c * 2) for o, c in path]}


@pytest.mark.usefixtures("in_memory_sends")
def test_a_bar_that_sizes_without_a_fill_sends_the_same_orders_as_before() -> None:
    plan, paths = _quiet_case()
    before = _simulate(plan, paths, paper=False)
    assert len(before.trades) >= 6
    assert _orders(_simulate(plan, paths, paper=True)) == _orders(before)
    live_before = _live(plan, paths, realtime=False).sent
    assert len(live_before) >= 6
    assert _live(plan, paths).sent == live_before


@pytest.mark.parametrize("close", [60.0, 150.0])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(
    "reduce",
    [
        Want(A, 0.0),
        Want(A, 0.0, stop=1.0),
        Want(A, 0.0, _QUANTITY),
        Want(A, 20.0, _QUANTITY),
    ],
    ids=["exit", "stop", "quantity-exit", "quantity-reduce"],
)
def test_an_exit_or_a_quantity_reduce_is_the_same_order_as_before(
    reduce: Want, side: int, close: float
) -> None:
    order = replace(reduce, value=reduce.value * side)
    if reduce.stop is not None:
        order = replace(order, stop=close * (1 - 0.01 * side))
    beyond_stop = close * (1 - 0.05 * side)
    paths = {A: [(100, 100), (100, close), (close, beyond_stop), (beyond_stop, beyond_stop)]}
    plan = {0: [Want(A, 0.5 * side)], 1: [order]}
    before, after = (_simulate(plan, paths, paper=paper) for paper in (False, True))
    assert len(before.trades) == 2
    assert _orders(after) == _orders(before)
    assert after.portfolio.get_position(A) == before.portfolio.get_position(A)


@pytest.mark.parametrize("close", [60.0, 150.0])
@pytest.mark.parametrize("side", [1, -1])
def test_a_trim_to_a_smaller_weight_lands_on_that_weight(side: int, close: float) -> None:
    paths = {A: [(100, 100), (100, close), (close, close)]}
    plan = {0: [Want(A, 0.8 * side)], 1: [Want(A, 0.3 * side)]}
    engine = _simulate(plan, paths, paper=True)
    assert engine.trades[1].quantity * side < 0
    assert _exposure(engine) == pytest.approx(0.3 * side)


@pytest.mark.parametrize("close", [50.0, 150.0])
@pytest.mark.parametrize("side", [1, -1])
def test_an_order_cut_by_bar_volume_is_topped_up_to_target(side: int, close: float) -> None:
    paths = {A: [(100, 100), (100, close, 30.0), (close, close)]}
    plan = {0: [Want(A, 0.5 * side)], 1: [Want(A, 0.5 * side)]}
    engine = _simulate(plan, paths, paper=True)
    assert engine.trades[0].quantity == 30 * side
    assert _exposure(engine) == pytest.approx(0.5 * side)


@pytest.mark.parametrize("protective", [False, True], ids=["stop-order", "protective-stop"])
@pytest.mark.parametrize("side", [1, -1])
def test_a_stop_cut_by_bar_volume_leaves_the_next_entry_on_target(
    side: int, protective: bool
) -> None:
    close = 100 - 40 * side
    stop = Want(A, 0, protect=0.1) if protective else Want(A, 0, stop=100 - 10 * side)
    paths: dict[str, Path] = {
        A: [(100, 100), (100, 100), (100, close, 20.0), (close, close)],
        B: [(100, 100)] * 4,
    }
    plan = {0: [Want(A, 0.5 * side)], 1: [stop], 2: [stop, Want(B, 0.3)]}
    engine = _simulate(plan, paths, paper=True)
    entry = next(t for t in engine.trades if t.instrument_id == B)
    cut = next(t for t in engine.trades if t.instrument_id == A and t.quantity * side < 0)
    assert abs(cut.quantity) == 20
    assert cut.ordered_quantity == -50 * side
    left = 50 * side + cut.quantity
    equity = _CAPITAL + cut.quantity * (100 - cut.price) + left * (close - 100)
    assert float(entry.quantity) == pytest.approx(0.3 * float(equity) / 100)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("close", [50.0, 150.0])
def test_a_backtest_sizes_like_paper_only_under_bar_close(side: int, close: float) -> None:
    paths: dict[str, Path] = {A: [(100, 100), (100, close), (close, close)]}
    plan = {0: [Want(A, 0.5 * side)], 1: [Want(A, 0.5 * side)]}
    default, at_close = (
        _simulate(plan, paths, paper=False, sizing_mark=mark) for mark in OrderSizingMark
    )
    assert _orders(at_close) == _orders(_simulate(plan, paths, paper=True))
    # Recorded sizing: 50% of the 10,000 the account had at the fill price of 100.
    held = 5000 * side / close
    equity = 10000 + 50 * side * (close - 100)
    assert _exposure(default) == pytest.approx(held * close / equity)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("limit", [None, 100.0], ids=["market", "limit"])
def test_a_cut_fill_says_what_was_ordered(side: int, limit: float | None) -> None:
    paths: dict[str, Path] = {A: [(100, 100), (100, 100 - side, 30.0)]}
    entry = Want(A, 50.0 * side, _QUANTITY, limit=limit)
    [cut] = _simulate({0: [entry]}, paths, paper=False).trades
    assert (cut.quantity, cut.ordered_quantity) == (30 * side, 50 * side)
    paths = {A: [(100, 100), (100, 100 - side)]}
    [whole] = _simulate({0: [entry]}, paths, paper=False).trades
    assert (whole.quantity, whole.ordered_quantity) == (50 * side, None)


@pytest.mark.parametrize("ordered", [None, Decimal("-50.25")])
def test_the_ordered_quantity_survives_every_trade_store(ordered: Decimal | None) -> None:
    trade = Trade(
        trade_id="t1",
        instrument_id=A,
        timestamp=_T0,
        quantity=Decimal("-30"),
        price=Decimal("100"),
        ordered_quantity=ordered,
    )
    assert deserialize_trade(serialize_trade(trade)) == trade
    column = pa.array([_encode_trade(trade)], type=TRADE_STRUCT)
    assert _decode_trades(column) == [trade]
    before_the_field = {k: v for k, v in serialize_trade(trade).items() if k != "ordered_quantity"}
    assert deserialize_trade(before_the_field).ordered_quantity is None
