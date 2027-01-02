"""Unit and queue-level tests for post-order market fills using sub-bar trades."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.fill.types import FillVolumeBasis
from rivus.core.trading.engine.market.exchange_event import ExchangeEventKind
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.types import (
    BarTrade,
    BarTurn,
    MarketFillRequest,
    PartialRemainderPolicy,
    SubmitOrder,
    TurnOffer,
)
from rivus.core.trading.engine.simulation_exchange import SimulationExchange

_INST = "venue_a:SYNTH-YES"
_T0 = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
_ZERO_SETTINGS = SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)


def _signal(signal_id: str, ts: datetime, qty: Decimal) -> Signal:
    return Signal(
        signal_id=signal_id,
        strategy_id="test-strat",
        instrument_id=_INST,
        timestamp=ts,
        confidence=1.0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=qty,
        order_type=SignalOrderType.MARKET,
    )


def _market_order(
    order_id: str,
    created_at: datetime,
    qty: Decimal,
    *,
    ttl_bars: int | None = 1,
) -> PendingOrder:
    return PendingOrder(
        order_id=order_id,
        signal=_signal(order_id, created_at, qty),
        instrument_id=_INST,
        quantity=qty,
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=created_at,
        ttl_bars=ttl_bars,
    )


def _queue_with_trades(
    trades: tuple[BarTrade, ...],
    policy: PartialRemainderPolicy = PartialRemainderPolicy.DROP,
) -> PendingOrderQueue:
    queue = PendingOrderQueue(partial_remainder=policy)
    queue.bar_trades_source = lambda _bar: trades
    return queue


def _portfolio(qty: Decimal = Decimal("0"), cash: Decimal = Decimal("10000")) -> Portfolio:
    positions: dict[str, Position] = {}
    if qty != 0:
        positions[_INST] = Position(
            instrument_id=_INST,
            quantity=qty,
            entry_price=Decimal("0.55"),
            current_price=Decimal("0.55"),
        )
    return Portfolio(timestamp=_T0, cash=cash, positions=positions)


def _bar(start: datetime, frequency: Frequency, trades: tuple[BarTrade, ...]) -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=start,
        frequency=frequency,
        open=float(trades[0].price),
        high=float(max(t.price for t in trades)),
        low=float(min(t.price for t in trades)),
        close=float(trades[-1].price),
        volume=float(sum((t.size for t in trades), Decimal("0"))),
        trade_count=len(trades),
        is_sealed=True,
    )


def test_mid_bar_market_order_uses_first_post_order_trade_and_volume() -> None:
    bar_start = _T0 + timedelta(minutes=53)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("200")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
        BarTrade(bar_start + timedelta(seconds=40), Decimal("0.64"), Decimal("30")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = _queue_with_trades(trades)
    queue.add(_market_order("m1", bar_start, Decimal("40")), placed_at=placed_at)

    disposition = queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert len(disposition.filled) == 1
    fill = disposition.filled[0]
    assert fill.price == Decimal("0.61")
    assert fill.requested_price == Decimal("0.61")
    assert fill.quantity == Decimal("40")
    assert disposition.retained == []


def test_hourly_order_placed_five_seconds_past_hour_fills_in_same_bar() -> None:
    placed_at = _T0 + timedelta(seconds=5)
    trades = (
        BarTrade(_T0 + timedelta(seconds=2), Decimal("0.50"), Decimal("500")),
        BarTrade(_T0 + timedelta(seconds=8), Decimal("0.52"), Decimal("40")),
        BarTrade(_T0 + timedelta(minutes=15), Decimal("0.55"), Decimal("60")),
    )
    hourly_bar = _bar(_T0, Frequency.H_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = _queue_with_trades(trades)
    queue.add(_market_order("h1", _T0, Decimal("80")), placed_at=placed_at)

    disposition = queue.try_fill_all(hourly_bar, hourly_bar.end_ts, adapter, _portfolio())
    assert len(disposition.filled) == 1
    fill = disposition.filled[0]
    assert fill.timestamp == _T0 + timedelta(hours=1)
    assert fill.price == Decimal("0.52")
    assert fill.quantity == Decimal("80")
    assert disposition.retained == []


def test_order_after_all_trades_stays_pending_until_post_order_trade_or_ttl() -> None:
    bar1_start = _T0 + timedelta(minutes=53)
    placed_at = bar1_start + timedelta(seconds=30)
    bar1_trades = (BarTrade(bar1_start + timedelta(seconds=4), Decimal("0.56"), Decimal("100")),)
    bar1 = _bar(bar1_start, Frequency.M_1, bar1_trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    bar2_start = bar1.end_ts
    bar2_trades = (BarTrade(bar2_start + timedelta(seconds=2), Decimal("0.62"), Decimal("25")),)
    bar2 = _bar(bar2_start, Frequency.M_1, bar2_trades)
    trades_by_start = {bar1_start: bar1_trades, bar2_start: bar2_trades}

    queue_wait = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue_wait.bar_trades_source = lambda b: trades_by_start[b.timestamp]
    queue_wait.add(_market_order("m-wait", bar1_start, Decimal("10"), ttl_bars=2), placed_at)
    first = queue_wait.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio())
    assert first.filled == []
    assert [o.order_id for o in first.retained] == ["m-wait"]
    assert queue_wait.tick(_INST, at=bar1.end_ts).released == []

    second = queue_wait.try_fill_all(bar2, bar2.end_ts, adapter, _portfolio())
    assert len(second.filled) == 1
    assert second.filled[0].price == Decimal("0.62")
    assert second.filled[0].quantity == Decimal("10")

    queue_exp = _queue_with_trades(bar1_trades)
    queue_exp.add(_market_order("m-exp", bar1_start, Decimal("10"), ttl_bars=1), placed_at)
    unfilled = queue_exp.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio())
    assert unfilled.filled == []
    assert queue_exp.tick(_INST, at=bar1.end_ts).released == []
    assert queue_exp.orders[0].bars_elapsed == 0

    bar2_quiet = Bar(
        instrument_id=_INST,
        timestamp=bar2_start,
        frequency=Frequency.M_1,
        open=0.62,
        high=0.62,
        low=0.62,
        close=0.62,
        volume=0.0,
        trade_count=0,
        is_sealed=True,
    )
    queue_exp.bar_trades_source = lambda _b: ()
    assert queue_exp.try_fill_all(bar2_quiet, bar2_quiet.end_ts, adapter, _portfolio()).filled == []
    expired = queue_exp.tick(_INST, at=bar2_quiet.end_ts)
    assert [o.order_id for o in expired.released] == ["m-exp"]
    assert expired.released[0].bars_elapsed == 1


def test_order_placed_at_exact_trade_timestamp_is_eligible() -> None:
    bar_start = _T0 + timedelta(minutes=53)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("100")),
        BarTrade(placed_at, Decimal("0.61"), Decimal("25")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = _queue_with_trades(trades)
    queue.add(_market_order("m-eq", bar_start, Decimal("30")), placed_at=placed_at)

    disposition = queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert len(disposition.filled) == 1
    assert disposition.filled[0].price == Decimal("0.61")
    assert disposition.filled[0].quantity == Decimal("25")
    assert disposition.dropped_remainders == {"m-eq": Decimal("5")}


@pytest.mark.parametrize("policy", [PartialRemainderPolicy.DROP, PartialRemainderPolicy.REST])
def test_volume_cap_counts_only_post_order_volume(policy: PartialRemainderPolicy) -> None:
    bar_start = _T0 + timedelta(minutes=10)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("200")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
        BarTrade(bar_start + timedelta(seconds=40), Decimal("0.64"), Decimal("30")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            max_participation_rate=Decimal("0.5"),
        )
    )
    queue = _queue_with_trades(trades, policy=policy)
    queue.add(_market_order("m-cap", bar_start, Decimal("100"), ttl_bars=2), placed_at)

    disposition = queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert len(disposition.filled) == 1
    fill = disposition.filled[0]
    assert fill.price == Decimal("0.61")
    assert fill.quantity == Decimal("25")
    assert fill.ordered_quantity == Decimal("100")
    if policy is PartialRemainderPolicy.DROP:
        assert disposition.dropped_remainders == {"m-cap": Decimal("75")}
        assert disposition.retained == []
    else:
        assert disposition.dropped_remainders == {}
        assert [(o.order_id, o.quantity) for o in disposition.retained] == [
            ("m-cap", Decimal("75"))
        ]


def test_buy_and_sell_slippage_and_out_of_order_and_future_trade_exclusion() -> None:
    bar_start = _T0 + timedelta(minutes=20)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=40), Decimal("0.64"), Decimal("30")),
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("200")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.60"), Decimal("20")),
        # Belongs to the next bar [bar.end_ts, ...) and must be excluded.
        BarTrade(bar_start + timedelta(minutes=1), Decimal("0.90"), Decimal("500")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades[:3])
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=100.0)
    )

    buy_res = adapter.try_fill_market_order(
        MarketFillRequest(
            instrument_id=_INST,
            order_id="b1",
            quantity=Decimal("100"),
            reduce_only=False,
            placed_at=placed_at,
            bar_trades=trades,
        ),
        bar,
        bar.end_ts,
    )
    assert buy_res.filled and buy_res.partial and buy_res.trade is not None
    assert buy_res.trade.requested_price == Decimal("0.60")
    assert buy_res.trade.price == Decimal("0.606")
    assert buy_res.trade.quantity == Decimal("50")
    assert buy_res.remaining_quantity == Decimal("50")

    sell_res = adapter.try_fill_market_order(
        MarketFillRequest(
            instrument_id=_INST,
            order_id="s1",
            quantity=Decimal("-100"),
            reduce_only=True,
            placed_at=placed_at,
            bar_trades=trades,
        ),
        bar,
        bar.end_ts,
    )
    assert sell_res.filled and sell_res.partial and sell_res.trade is not None
    assert sell_res.trade.requested_price == Decimal("0.60")
    assert sell_res.trade.price == Decimal("0.594")
    assert sell_res.trade.quantity == Decimal("-50")
    assert sell_res.remaining_quantity == Decimal("-50")


def test_limit_stop_closed_bar_and_backtest_boundary_regressions() -> None:
    bar_start = _T0 + timedelta(minutes=30)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("100")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    # Backtest (placed_at=None) keeps exact bar-open semantics and full bar volume.
    bt_queue = _queue_with_trades(trades)
    bt_queue.add(_market_order("bt-m", _T0, Decimal("100")))
    bt = bt_queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert len(bt.filled) == 1
    assert bt.filled[0].price == Decimal("0.56")
    assert bt.filled[0].quantity == Decimal("100")

    # Closed bar (bar.end_ts <= placed_at) is skipped.
    closed_queue = _queue_with_trades(trades)
    closed_queue.add(_market_order("cl-m", _T0, Decimal("10")), placed_at=bar.end_ts)
    closed = closed_queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert closed.filled == []
    assert [o.order_id for o in closed.retained] == ["cl-m"]

    # Resting limit order fills at limit price against OHLC.
    lim_sig = Signal(
        signal_id="lim-1",
        strategy_id="test-strat",
        instrument_id=_INST,
        timestamp=bar_start,
        confidence=1.0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("10"),
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("0.58"),
    )
    lim_queue = _queue_with_trades(trades)
    lim_queue.add(
        PendingOrder(
            order_id="lim-1",
            signal=lim_sig,
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.LIMIT,
            trigger_price=None,
            limit_price=Decimal("0.58"),
            created_bar_timestamp=bar_start,
            ttl_bars=1,
        ),
        placed_at=placed_at,
    )
    lim = lim_queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio())
    assert len(lim.filled) == 1
    assert lim.filled[0].price == Decimal("0.58")

    # Resting stop order triggers against bar low as before.
    stp_sig = Signal(
        signal_id="stp-1",
        strategy_id="test-strat",
        instrument_id=_INST,
        timestamp=bar_start,
        confidence=1.0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("-10"),
        order_type=SignalOrderType.STOP,
        stop_price=Decimal("0.57"),
    )
    stop_queue = _queue_with_trades(trades)
    stop_queue.add(
        PendingOrder(
            order_id="stp-1",
            signal=stp_sig,
            instrument_id=_INST,
            quantity=Decimal("-10"),
            order_type=SignalOrderType.STOP,
            trigger_price=Decimal("0.57"),
            limit_price=None,
            created_bar_timestamp=bar_start,
            ttl_bars=1,
            reduce_only=True,
        ),
        placed_at=placed_at,
    )
    stp = stop_queue.try_fill_all(bar, bar.end_ts, adapter, _portfolio(Decimal("10")))
    assert len(stp.filled) == 1
    assert stp.filled[0].quantity == Decimal("-10")


def test_simulation_exchange_and_competing_post_order_fills_respect_budget() -> None:
    bar_start = _T0 + timedelta(minutes=15)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("200")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
        BarTrade(bar_start + timedelta(seconds=40), Decimal("0.64"), Decimal("30")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: placed_at,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio())
    calls = 0

    def _source(_bar: Bar) -> tuple[BarTrade, ...]:
        nonlocal calls
        calls += 1
        return trades

    exchange.set_bar_trades_source(_source)
    for oid, qty in (("c1", Decimal("35")), ("c2", Decimal("35"))):
        exchange.submit(
            SubmitOrder(
                order_id=oid,
                signal=_signal(oid, bar_start, qty),
                instrument_id=_INST,
                quantity=qty,
                order_type=SignalOrderType.MARKET,
                stop_price=None,
                limit_price=None,
                created_bar_end=bar_start,
                ttl_bars=1,
            )
        )

    events = exchange.on_bar(bar, bar.end_ts)
    fills = [
        e.trade
        for e in events
        if e.kind in (ExchangeEventKind.FILL, ExchangeEventKind.PARTIAL_FILL)
        and e.trade is not None
    ]
    assert calls == 1
    assert [(f.price, f.quantity) for f in fills] == [
        (Decimal("0.61"), Decimal("35")),
        (Decimal("0.61"), Decimal("15")),
    ]


def test_turn_offer_carries_bar_trades_for_post_order_market_fill() -> None:
    bar_start = _T0 + timedelta(minutes=25)
    placed_at = bar_start + timedelta(seconds=30)
    trades = (
        BarTrade(bar_start + timedelta(seconds=4), Decimal("0.56"), Decimal("100")),
        BarTrade(bar_start + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
    )
    bar = _bar(bar_start, Frequency.M_1, trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue.add(_market_order("t1", bar_start, Decimal("10")), placed_at=placed_at)

    offer = TurnOffer(BarTurn.AT_THE_OPEN, bar, bar.end_ts, bar_trades=trades)
    disposition = queue.fill_turn(offer, adapter, _portfolio())
    assert [(f.price, f.quantity) for f in disposition.filled] == [(Decimal("0.61"), Decimal("10"))]


def test_superseded_order_uses_its_own_placed_at_with_bar_trades() -> None:
    wall = [_T0 + timedelta(seconds=30)]
    old_trades = (
        BarTrade(_T0 + timedelta(seconds=4), Decimal("0.56"), Decimal("100")),
        BarTrade(_T0 + timedelta(seconds=35), Decimal("0.61"), Decimal("20")),
    )
    old_bar = _bar(_T0, Frequency.M_1, old_trades)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: wall[0],
    )
    exchange.bind(lambda: adapter, lambda: _portfolio())
    exchange.set_bar_trades_source(lambda _bar: old_trades)
    exchange.submit(
        SubmitOrder(
            order_id="old-1",
            signal=_signal("old-1", _T0 - timedelta(minutes=1), Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0 - timedelta(minutes=1),
            ttl_bars=2,
        )
    )
    wall[0] = _T0 + timedelta(minutes=5)
    exchange.cancel_matching(_INST)
    exchange.submit(
        replace(
            SubmitOrder(
                order_id="new-1",
                signal=_signal("new-1", _T0 + timedelta(minutes=4), Decimal("10")),
                instrument_id=_INST,
                quantity=Decimal("10"),
                order_type=SignalOrderType.MARKET,
                stop_price=None,
                limit_price=None,
                created_bar_end=_T0 + timedelta(minutes=4),
                ttl_bars=2,
            ),
            supersedes_order_id="old-1",
        )
    )
    events = exchange.on_bar(old_bar, old_bar.end_ts)
    fills = [e.trade for e in events if e.kind is ExchangeEventKind.FILL and e.trade is not None]
    assert [(f.price, f.quantity) for f in fills] == [(Decimal("0.61"), Decimal("10"))]


def test_bar_trades_validation_and_side_volume_refusal_and_empty_tape() -> None:
    placed_at = _T0 + timedelta(seconds=30)
    pre_trade = BarTrade(_T0 + timedelta(seconds=4), Decimal("0.56"), Decimal("10"))
    bar = _bar(_T0, Frequency.M_1, (pre_trade,))
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    empty_res = adapter.try_fill_market_order(
        MarketFillRequest(
            instrument_id=_INST,
            order_id="e1",
            quantity=Decimal("5"),
            reduce_only=False,
            placed_at=placed_at,
            bar_trades=(),
        ),
        bar,
        bar.end_ts,
    )
    assert not empty_res.filled and empty_res.declined is None

    side_adapter = SimulatedAdapter(
        SimulatedFillSettings(fill_volume_basis=FillVolumeBasis.SAME_SIDE_TAKER)
    )
    with pytest.raises(ValueError, match="fill_volume_basis"):
        side_adapter.try_fill_market_order(
            MarketFillRequest(
                instrument_id=_INST,
                order_id="side1",
                quantity=Decimal("5"),
                reduce_only=False,
                placed_at=placed_at,
                bar_trades=(BarTrade(placed_at, Decimal("0.61"), Decimal("10")),),
            ),
            bar,
            bar.end_ts,
        )

    with pytest.raises(ValueError, match="timezone-aware"):
        BarTrade(datetime(2026, 5, 1, 0, 0), Decimal("0.61"), Decimal("10"))
    with pytest.raises(ValueError, match="finite and positive"):
        BarTrade(placed_at, Decimal("0"), Decimal("10"))
    with pytest.raises(ValueError, match="finite and positive"):
        BarTrade(placed_at, Decimal("0.61"), Decimal("-1"))
    with pytest.raises(ValueError, match="timezone-aware"):
        MarketFillRequest(
            instrument_id=_INST,
            order_id="n1",
            quantity=Decimal("5"),
            reduce_only=False,
            placed_at=datetime(2026, 5, 1, 0, 0),
        )

    class _NullOffsetTz(tzinfo):
        def utcoffset(self, dt: datetime | None) -> timedelta | None:
            return None

        def dst(self, dt: datetime | None) -> timedelta | None:
            return None

        def tzname(self, dt: datetime | None) -> str | None:
            return None

    null_offset_ts = datetime(2026, 5, 1, 0, 0, tzinfo=_NullOffsetTz())
    with pytest.raises(ValueError, match="timezone-aware"):
        BarTrade(null_offset_ts, Decimal("0.61"), Decimal("10"))
    with pytest.raises(ValueError, match="timezone-aware"):
        MarketFillRequest(
            instrument_id=_INST,
            order_id="n2",
            quantity=Decimal("5"),
            reduce_only=False,
            placed_at=null_offset_ts,
        )
    assert OrderDeclineReason.BAR_VOLUME_TAKEN is not None


def test_pre_bar_stray_trade_excluded_when_placed_before_bar_start() -> None:
    placed_at = _T0
    bar_start = _T0 + timedelta(minutes=1)
    stray_pre_bar = BarTrade(_T0 + timedelta(seconds=30), Decimal("0.40"), Decimal("500"))
    in_bar_first = BarTrade(bar_start, Decimal("0.70"), Decimal("30"))
    in_bar_second = BarTrade(bar_start + timedelta(seconds=20), Decimal("0.72"), Decimal("20"))
    bar = _bar(bar_start, Frequency.M_1, (in_bar_first, in_bar_second))
    mixed_trades = (stray_pre_bar, in_bar_first, in_bar_second)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    direct = adapter.try_fill_market_order(
        MarketFillRequest(
            instrument_id=_INST,
            order_id="d1",
            quantity=Decimal("100"),
            reduce_only=False,
            placed_at=placed_at,
            bar_trades=mixed_trades,
        ),
        bar,
        bar.end_ts,
    )
    assert direct.filled and direct.partial and direct.trade is not None
    assert direct.trade.requested_price == Decimal("0.70")
    assert direct.trade.price == Decimal("0.70")
    assert direct.trade.quantity == Decimal("50")
    assert direct.remaining_quantity == Decimal("50")

    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: placed_at,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio())
    exchange.set_bar_trades_source(lambda _bar: mixed_trades)
    exchange.submit(
        SubmitOrder(
            order_id="e-prebar",
            signal=_signal("e-prebar", _T0, Decimal("100")),
            instrument_id=_INST,
            quantity=Decimal("100"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
        )
    )
    events = exchange.on_bar(bar, bar.end_ts)
    fills = [
        e.trade
        for e in events
        if e.kind in (ExchangeEventKind.FILL, ExchangeEventKind.PARTIAL_FILL)
        and e.trade is not None
    ]
    assert [(f.price, f.quantity) for f in fills] == [(Decimal("0.70"), Decimal("50"))]


def _quiet_bar(start: datetime, frequency: Frequency, price: float = 0.60) -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=start,
        frequency=frequency,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=0.0,
        trade_count=0,
        is_sealed=True,
    )


def _exchange_with_clock(
    placed_at: datetime,
    bar_delta: timedelta,
    trades_by_start: dict[datetime, tuple[BarTrade, ...]] | None = None,
) -> SimulationExchange:
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: placed_at,
    )
    exchange._queue.primary_bar_delta = bar_delta
    exchange.bind(lambda: adapter, lambda: _portfolio())
    if trades_by_start is not None:
        exchange.set_bar_trades_source(lambda b: trades_by_start.get(b.timestamp, ()))
    return exchange


def test_mid_bar_1m_quiet_remainder_fills_in_next_full_minute(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bar1_start = _T0
    placed_at = _T0 + timedelta(seconds=30)
    bar2_start = _T0 + timedelta(minutes=1)
    bar1 = _quiet_bar(bar1_start, Frequency.M_1)
    bar2_trades = (BarTrade(bar2_start + timedelta(seconds=12), Decimal("0.63"), Decimal("25")),)
    bar2 = _bar(bar2_start, Frequency.M_1, bar2_trades)

    exchange = _exchange_with_clock(
        placed_at, timedelta(minutes=1), {bar1_start: (), bar2_start: bar2_trades}
    )
    exchange.submit(
        SubmitOrder(
            order_id="mid-fill",
            signal=_signal("mid-fill", bar1_start, Decimal("15")),
            instrument_id=_INST,
            quantity=Decimal("15"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=bar1_start,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    assert exchange.open_orders()[0].expires_at == _T0 + timedelta(minutes=2)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert exchange.expire_due(bar1.end_ts) == []
        assert exchange.on_bar(bar1, bar1.end_ts) == []
        assert exchange.tick(_INST, bar1.end_ts) == []
    assert len(exchange.open_orders()) == 1
    assert exchange.open_orders()[0].bars_elapsed == 0
    assert any(r.getMessage() == "market_order_unfilled_kept_for_retry" for r in caplog.records)

    assert exchange.expire_due(bar2.end_ts) == []
    events = exchange.on_bar(bar2, bar2.end_ts)
    fills = [e.trade for e in events if e.kind is ExchangeEventKind.FILL and e.trade is not None]
    assert [(f.price, f.quantity) for f in fills] == [(Decimal("0.63"), Decimal("15"))]
    assert exchange.open_orders() == ()


def test_mid_bar_1m_quiet_remainder_and_next_bar_lapse_honestly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bar1_start = _T0
    placed_at = _T0 + timedelta(seconds=30)
    bar2_start = _T0 + timedelta(minutes=1)
    bar1 = _quiet_bar(bar1_start, Frequency.M_1)
    bar2 = _quiet_bar(bar2_start, Frequency.M_1)

    exchange = _exchange_with_clock(
        placed_at, timedelta(minutes=1), {bar1_start: (), bar2_start: ()}
    )
    exchange.submit(
        SubmitOrder(
            order_id="mid-lapse",
            signal=_signal("mid-lapse", bar1_start, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=bar1_start,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    assert exchange.open_orders()[0].expires_at == _T0 + timedelta(minutes=2)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert exchange.expire_due(bar1.end_ts) == []
        assert exchange.on_bar(bar1, bar1.end_ts) == []
        assert exchange.tick(_INST, bar1.end_ts) == []
    retry_logs = [r for r in caplog.records if "kept_for_retry" in r.getMessage()]
    assert len(retry_logs) == 1
    assert retry_logs[0].getMessage() == "market_order_unfilled_kept_for_retry"
    assert exchange.open_orders()[0].bars_elapsed == 0

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert exchange.expire_due(bar2.end_ts) == []
        assert exchange.on_bar(bar2, bar2.end_ts) == []
        expired = exchange.tick(_INST, bar2.end_ts)
    assert [(e.kind, e.order_id, e.order.bars_elapsed) for e in expired] == [
        (ExchangeEventKind.EXPIRED, "mid-lapse", 1)
    ]
    assert exchange.order_lifecycle.expired == 1
    assert not any("kept_for_retry" in r.getMessage() for r in caplog.records)
    expiry_logs = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage() == "pending_order_expired"
    ]
    assert len(expiry_logs) == 1
    fields = vars(expiry_logs[0])
    assert fields["order_id"] == "mid-lapse"
    assert fields["bars_elapsed"] == 1
    assert fields["ttl_bars"] == 1
    assert fields["reason"] == "ttl_exhausted"


def test_bar_open_placement_keeps_exact_one_bar_ttl_and_logs_expiry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    exchange = _exchange_with_clock(_T0, timedelta(minutes=1), {_T0: ()})
    exchange.submit(
        SubmitOrder(
            order_id="open-1",
            signal=_signal("open-1", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    assert exchange.open_orders()[0].expires_at == _T0 + timedelta(minutes=1)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert exchange.expire_due(bar1.end_ts) == []
        assert exchange.on_bar(bar1, bar1.end_ts) == []
        expired = exchange.tick(_INST, bar1.end_ts)
    assert [(e.kind, e.order_id, e.order.bars_elapsed) for e in expired] == [
        (ExchangeEventKind.EXPIRED, "open-1", 1)
    ]
    assert not any("kept_for_retry" in r.getMessage() for r in caplog.records)
    assert any(
        r.levelno == logging.WARNING and r.getMessage() == "pending_order_expired"
        for r in caplog.records
    )


def test_mid_bar_multi_bar_ttl_gets_remainder_plus_two_full_bars(
    caplog: pytest.LogCaptureFixture,
) -> None:
    placed_at = _T0 + timedelta(seconds=30)
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    bar2 = _quiet_bar(_T0 + timedelta(minutes=1), Frequency.M_1)
    bar3 = _quiet_bar(_T0 + timedelta(minutes=2), Frequency.M_1)
    exchange = _exchange_with_clock(
        placed_at,
        timedelta(minutes=1),
        {bar1.timestamp: (), bar2.timestamp: (), bar3.timestamp: ()},
    )
    exchange.submit(
        SubmitOrder(
            order_id="mid-ttl2",
            signal=_signal("mid-ttl2", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=2,
            fill_timeout_duration=timedelta(minutes=2),
        )
    )
    assert exchange.open_orders()[0].expires_at == _T0 + timedelta(minutes=3)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        exchange.on_bar(bar1, bar1.end_ts)
        assert exchange.tick(_INST, bar1.end_ts) == []
        assert exchange.open_orders()[0].bars_elapsed == 0
        assert exchange.on_bar(bar2, bar2.end_ts) == []
        assert exchange.tick(_INST, bar2.end_ts) == []
        assert exchange.open_orders()[0].bars_elapsed == 1
    assert (
        sum(1 for r in caplog.records if r.getMessage() == "market_order_unfilled_kept_for_retry")
        == 2
    )

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert exchange.expire_due(bar3.end_ts) == []
        assert exchange.on_bar(bar3, bar3.end_ts) == []
        expired = exchange.tick(_INST, bar3.end_ts)
    assert [(e.kind, e.order_id, e.order.bars_elapsed) for e in expired] == [
        (ExchangeEventKind.EXPIRED, "mid-ttl2", 2)
    ]
    assert not any("kept_for_retry" in r.getMessage() for r in caplog.records)


def test_hourly_mid_bar_placement_fills_same_hour_or_gets_full_next_hour() -> None:
    placed_at = _T0 + timedelta(seconds=5)
    h1_trades = (
        BarTrade(_T0 + timedelta(seconds=2), Decimal("0.50"), Decimal("50")),
        BarTrade(_T0 + timedelta(seconds=10), Decimal("0.54"), Decimal("20")),
    )
    h1_fill_bar = _bar(_T0, Frequency.H_1, h1_trades)
    ex_fill = _exchange_with_clock(placed_at, timedelta(hours=1), {_T0: h1_trades})
    ex_fill.submit(
        SubmitOrder(
            order_id="h-fill",
            signal=_signal("h-fill", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(hours=1),
        )
    )
    assert ex_fill.open_orders()[0].expires_at == _T0 + timedelta(hours=2)
    events = ex_fill.on_bar(h1_fill_bar, h1_fill_bar.end_ts)
    fills = [e.trade for e in events if e.kind is ExchangeEventKind.FILL and e.trade is not None]
    assert [(f.price, f.quantity) for f in fills] == [(Decimal("0.54"), Decimal("10"))]

    h1_quiet = _quiet_bar(_T0, Frequency.H_1)
    h2_start = _T0 + timedelta(hours=1)
    h2_trades = (BarTrade(h2_start + timedelta(minutes=5), Decimal("0.58"), Decimal("20")),)
    h2_bar = _bar(h2_start, Frequency.H_1, h2_trades)
    ex_wait = _exchange_with_clock(placed_at, timedelta(hours=1), {_T0: (), h2_start: h2_trades})
    ex_wait.submit(
        SubmitOrder(
            order_id="h-wait",
            signal=_signal("h-wait", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(hours=1),
        )
    )
    assert ex_wait.open_orders()[0].expires_at == _T0 + timedelta(hours=2)
    assert ex_wait.on_bar(h1_quiet, h1_quiet.end_ts) == []
    assert ex_wait.tick(_INST, h1_quiet.end_ts) == []
    assert ex_wait.open_orders()[0].bars_elapsed == 0
    assert ex_wait.expire_due(h2_bar.end_ts) == []
    events2 = ex_wait.on_bar(h2_bar, h2_bar.end_ts)
    fills2 = [e.trade for e in events2 if e.kind is ExchangeEventKind.FILL and e.trade is not None]
    assert [(f.price, f.quantity) for f in fills2] == [(Decimal("0.58"), Decimal("10"))]


def test_ohlcv_only_backtest_valid_for_and_limit_stop_regressions() -> None:
    placed_at = _T0 + timedelta(seconds=30)
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    bar2 = _bar(
        _T0 + timedelta(minutes=1),
        Frequency.M_1,
        (BarTrade(_T0 + timedelta(minutes=1, seconds=5), Decimal("0.60"), Decimal("20")),),
    )

    # OHLCV-only mid-bar quiet remainder stays alive for next full bar.
    ex_ohlcv = _exchange_with_clock(placed_at, timedelta(minutes=1), trades_by_start=None)
    ex_ohlcv.submit(
        SubmitOrder(
            order_id="ohlcv-mid",
            signal=_signal("ohlcv-mid", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    assert ex_ohlcv.on_bar(bar1, bar1.end_ts) == []
    assert ex_ohlcv.tick(_INST, bar1.end_ts) == []
    assert ex_ohlcv.open_orders()[0].bars_elapsed == 0
    fills = [e.trade for e in ex_ohlcv.on_bar(bar2, bar2.end_ts) if e.trade is not None]
    assert [(f.price, f.quantity) for f in fills] == [(Decimal("0.60"), Decimal("10"))]

    # Backtest (placed_at=None) keeps exact 1-bar TTL without an extra bar.
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    bt_ex = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    bt_ex._queue.primary_bar_delta = timedelta(minutes=1)
    bt_ex.bind(lambda: adapter, lambda: _portfolio())
    bt_ex.submit(
        SubmitOrder(
            order_id="bt-exact",
            signal=_signal("bt-exact", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    assert bt_ex.open_orders()[0].expires_at == _T0 + timedelta(minutes=1)
    assert bt_ex.on_bar(bar1, bar1.end_ts) == []
    assert [e.order_id for e in bt_ex.tick(_INST, bar1.end_ts)] == ["bt-exact"]

    # Explicit valid_for: shorter wins, longer is capped by partial-bar-adjusted fill timeout.
    ex_vf = _exchange_with_clock(placed_at, timedelta(minutes=1), trades_by_start=None)
    ex_vf.submit(
        SubmitOrder(
            order_id="vf-short",
            signal=_signal("vf-short", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            expires_at=_T0 + timedelta(seconds=45),
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    ex_vf.submit(
        SubmitOrder(
            order_id="vf-long",
            signal=_signal("vf-long", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            expires_at=_T0 + timedelta(minutes=5),
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    by_id = {o.order_id: o for o in ex_vf.open_orders()}
    assert by_id["vf-short"].expires_at == _T0 + timedelta(seconds=45)
    assert by_id["vf-long"].expires_at == _T0 + timedelta(minutes=2)

    # LIMIT and STOP orders still age on the partial bar (untouched).
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    lim_sig = replace(
        _signal("lim-ttl", _T0, Decimal("10")),
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("0.40"),
    )
    stp_sig = replace(
        _signal("stp-ttl", _T0, Decimal("-10")),
        order_type=SignalOrderType.STOP,
        stop_price=Decimal("0.40"),
    )
    queue.add(
        PendingOrder(
            order_id="lim-ttl",
            signal=lim_sig,
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.LIMIT,
            trigger_price=None,
            limit_price=Decimal("0.40"),
            created_bar_timestamp=_T0,
            ttl_bars=1,
        ),
        placed_at=placed_at,
    )
    queue.add(
        PendingOrder(
            order_id="stp-ttl",
            signal=stp_sig,
            instrument_id=_INST,
            quantity=Decimal("-10"),
            order_type=SignalOrderType.STOP,
            trigger_price=Decimal("0.40"),
            limit_price=None,
            created_bar_timestamp=_T0,
            ttl_bars=1,
            reduce_only=True,
        ),
        placed_at=placed_at,
    )
    queue.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio(Decimal("10")))
    expired_ls = queue.tick(_INST, at=bar1.end_ts)
    assert {o.order_id for o in expired_ls.released} == {"lim-ttl", "stp-ttl"}


def test_gated_and_given_up_market_orders_log_honest_expiry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bar1 = _bar(
        _T0, Frequency.M_1, (BarTrade(_T0 + timedelta(seconds=1), Decimal("0.60"), Decimal("20")),)
    )
    bar2 = _bar(
        _T0 + timedelta(minutes=1),
        Frequency.M_1,
        (BarTrade(_T0 + timedelta(minutes=1, seconds=1), Decimal("0.60"), Decimal("20")),),
    )
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    # Gate on ttl_bars=2: bar1 logs kept_for_retry; bar2 does not, and tick logs expiry.
    gated_q = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    gated_q.market_fill_gate = lambda _o, _b: "limit_locked"
    gated_q.add(_market_order("g1", _T0, Decimal("10"), ttl_bars=2))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gated_q.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio())
        assert gated_q.tick(_INST, at=bar1.end_ts).released == []
    assert any(r.getMessage() == "market_order_gated_kept_for_retry" for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gated_q.try_fill_all(bar2, bar2.end_ts, adapter, _portfolio())
        expired = gated_q.tick(_INST, at=bar2.end_ts)
    assert [o.order_id for o in expired.released] == ["g1"]
    assert not any("kept_for_retry" in r.getMessage() for r in caplog.records)
    assert any(
        r.levelno == logging.WARNING and r.getMessage() == "pending_order_expired"
        for r in caplog.records
    )

    # Exhausted chase logs pending_order_expired directly in try_fill_all.
    class _ExhaustedAdapter(SimulatedAdapter):
        def try_fill_market_order(
            self, request: MarketFillRequest, bar: Bar, timestamp: datetime
        ) -> FillResult:
            return FillResult(
                filled=False,
                declined=OrderDeclineReason.EXECUTION_POLICY_CHASE_EXHAUSTED,
            )

    ex_q = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    ex_q.add(_market_order("ex1", _T0, Decimal("10"), ttl_bars=2))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        disp = ex_q.try_fill_all(bar1, bar1.end_ts, _ExhaustedAdapter(_ZERO_SETTINGS), _portfolio())
    assert disp.expired_ids == frozenset({"ex1"})
    assert not any("kept_for_retry" in r.getMessage() for r in caplog.records)
    exp_logs = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage() == "pending_order_expired"
    ]
    assert len(exp_logs) == 1
    assert vars(exp_logs[0])["reason"] == OrderDeclineReason.EXECUTION_POLICY_CHASE_EXHAUSTED.value


def test_dst_fallback_fold1_timeout_uses_utc_instants() -> None:
    eastern = ZoneInfo("America/New_York")
    for sec, expected_utc in (
        (0, datetime(2026, 11, 1, 6, 31, 0, tzinfo=timezone.utc)),
        (30, datetime(2026, 11, 1, 6, 32, 0, tzinfo=timezone.utc)),
    ):
        placed_at = datetime(2026, 11, 1, 1, 30, sec, tzinfo=eastern, fold=1)
        placed_utc = placed_at.astimezone(timezone.utc)
        submit = SubmitOrder(
            order_id=f"dst-{sec}",
            signal=_signal(f"dst-{sec}", placed_at, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=datetime(2026, 11, 1, 1, 0, 0, tzinfo=eastern, fold=0),
            ttl_bars=1,
            expires_at=placed_utc + timedelta(minutes=10),
            fill_timeout_duration=timedelta(minutes=1),
        )
        pending = submit.to_pending(placed_at=placed_at, bar_delta=timedelta(minutes=1))
        assert pending.expires_at == expected_utc

        submit_no_vf = replace(submit, expires_at=None)
        pending_no_vf = submit_no_vf.to_pending(placed_at=placed_at, bar_delta=timedelta(minutes=1))
        assert pending_no_vf.expires_at == expected_utc


def test_daily_session_open_and_weekly_monday_grid_alignment() -> None:
    eastern = ZoneInfo("America/New_York")
    # 1d session open at 09:30 ET (2026-11-02 14:30 UTC): exact open gets no extra bar.
    day_open = datetime(2026, 11, 2, 9, 30, 0, tzinfo=eastern)
    day_open_utc = datetime(2026, 11, 2, 14, 30, 0, tzinfo=timezone.utc)
    day_exact = SubmitOrder(
        order_id="d-exact",
        signal=_signal("d-exact", day_open_utc, Decimal("10")),
        instrument_id=_INST,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=day_open,
        ttl_bars=1,
        fill_timeout_duration=timedelta(days=1),
    ).to_pending(placed_at=day_open_utc, bar_delta=timedelta(days=1))
    assert day_exact.expires_at == day_open_utc + timedelta(days=1)

    day_mid = SubmitOrder(
        order_id="d-mid",
        signal=_signal("d-mid", day_open_utc, Decimal("10")),
        instrument_id=_INST,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=day_open,
        ttl_bars=1,
        fill_timeout_duration=timedelta(days=1),
    ).to_pending(placed_at=day_open_utc + timedelta(hours=2), bar_delta=timedelta(days=1))
    assert day_mid.expires_at == day_open_utc + timedelta(days=2)

    # 1w Monday open (2027-01-04 00:00 UTC): exact open gets no extra week.
    mon_open = datetime(2027, 1, 4, 0, 0, 0, tzinfo=timezone.utc)
    week_exact = SubmitOrder(
        order_id="w-exact",
        signal=_signal("w-exact", mon_open, Decimal("10")),
        instrument_id=_INST,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=mon_open,
        ttl_bars=1,
        fill_timeout_duration=timedelta(days=7),
    ).to_pending(placed_at=mon_open, bar_delta=timedelta(days=7))
    assert week_exact.expires_at == mon_open + timedelta(days=7)

    week_mid = SubmitOrder(
        order_id="w-mid",
        signal=_signal("w-mid", mon_open, Decimal("10")),
        instrument_id=_INST,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=mon_open,
        ttl_bars=1,
        fill_timeout_duration=timedelta(days=7),
    ).to_pending(placed_at=mon_open + timedelta(days=2, hours=12), bar_delta=timedelta(days=7))
    assert week_mid.expires_at == mon_open + timedelta(days=14)


def test_cancel_and_reuse_order_id_with_placed_at_none_expires_in_one_bar() -> None:
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue.add(
        _market_order("reuse-1", _T0, Decimal("10"), ttl_bars=1),
        placed_at=_T0 + timedelta(seconds=30),
    )
    assert queue.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio()).filled == []
    assert queue.cancel_for_instrument(_INST).released[0].order_id == "reuse-1"

    queue.add(_market_order("reuse-1", _T0, Decimal("10"), ttl_bars=1), placed_at=None)
    assert queue.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio()).filled == []
    expired = queue.tick(_INST, at=bar1.end_ts)
    assert [o.order_id for o in expired.released] == ["reuse-1"]


def test_double_tick_at_same_partial_bar_end_stays_queued() -> None:
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    assert queue.primary_bar_delta is None
    queue.add(
        _market_order("dbl-tick", _T0, Decimal("10"), ttl_bars=1),
        placed_at=_T0 + timedelta(seconds=30),
    )
    assert queue.try_fill_all(bar1, bar1.end_ts, adapter, _portfolio()).filled == []
    r1 = queue.tick(_INST, at=bar1.end_ts)
    r2 = queue.tick(_INST, at=bar1.end_ts)
    assert r1.released == []
    assert r2.released == []
    assert queue.orders[0].bars_elapsed == 0


def test_partial_bar_fallback_normalizes_dst_fallback_tick_to_utc() -> None:
    eastern = ZoneInfo("America/New_York")
    tick_0200_est = datetime(2026, 11, 1, 2, 0, 0, tzinfo=eastern)  # 07:00 UTC
    tick_0201_est = datetime(2026, 11, 1, 2, 1, 0, tzinfo=eastern)  # 07:01 UTC

    # 60.5m-old ET fold=0 (05:59:30 UTC) and 30m-old UTC (06:30:00 UTC) must expire at 02:00 EST.
    for order_id, placed_at in (
        ("old-et", datetime(2026, 11, 1, 1, 59, 30, tzinfo=eastern, fold=0)),
        ("old-utc", datetime(2026, 11, 1, 6, 30, 0, tzinfo=timezone.utc)),
    ):
        queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
        queue.primary_bar_delta = timedelta(minutes=1)
        created = placed_at.astimezone(timezone.utc)
        queue.add(_market_order(order_id, created, Decimal("10"), ttl_bars=1), placed_at=placed_at)
        expired = queue.tick(_INST, at=tick_0200_est)
        assert [o.order_id for o in expired.released] == [order_id]

    # 01:59:30 EST fold=1 (06:59:30 UTC) is mid-bar inside [06:59Z, 07:00Z): queued then expires.
    placed_mid = datetime(2026, 11, 1, 1, 59, 30, tzinfo=eastern, fold=1)
    queue_mid = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue_mid.primary_bar_delta = timedelta(minutes=1)
    queue_mid.add(
        _market_order("mid-est", placed_mid.astimezone(timezone.utc), Decimal("10"), ttl_bars=1),
        placed_at=placed_mid,
    )
    assert queue_mid.tick(_INST, at=tick_0200_est).released == []
    expired_next = queue_mid.tick(_INST, at=tick_0201_est)
    assert [o.order_id for o in expired_next.released] == ["mid-est"]


def test_pending_order_rejects_null_offset_expires_at() -> None:
    class _NullOffsetTz(tzinfo):
        def utcoffset(self, dt: datetime | None) -> timedelta | None:
            return None

        def dst(self, dt: datetime | None) -> timedelta | None:
            return None

        def tzname(self, dt: datetime | None) -> str | None:
            return None

    null_ts = datetime(2026, 11, 1, 2, 0, 0, tzinfo=_NullOffsetTz())
    with pytest.raises(ValueError, match="timezone-aware"):
        PendingOrder(
            order_id="null-exp",
            signal=_signal("null-exp", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=_T0,
            ttl_bars=1,
            expires_at=null_ts,
        )


def test_wired_bar_trades_source_none_skips_partial_bar_grace_while_empty_tape_keeps_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    placed_at = _T0 + timedelta(seconds=30)
    bar1 = _quiet_bar(_T0, Frequency.M_1)
    adapter = SimulatedAdapter(_ZERO_SETTINGS)

    ex_fallback = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: placed_at,
    )
    ex_fallback._queue.primary_bar_delta = timedelta(minutes=1)
    ex_fallback.bind(lambda: adapter, lambda: _portfolio())
    ex_fallback.set_bar_trades_source(lambda _bar: None)
    ex_fallback.submit(
        SubmitOrder(
            order_id="ohlcv-fallback-no-grace",
            signal=_signal("ohlcv-fallback-no-grace", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert ex_fallback.on_bar(bar1, bar1.end_ts) == []
        expired = ex_fallback.tick(_INST, bar1.end_ts)
    assert [(e.kind, e.order_id, e.order.bars_elapsed) for e in expired] == [
        (ExchangeEventKind.EXPIRED, "ohlcv-fallback-no-grace", 1)
    ]
    assert any(r.getMessage() == "market_order_unfilled_at_ttl_limit" for r in caplog.records)
    assert not any(r.getMessage() == "market_order_unfilled_kept_for_retry" for r in caplog.records)
    expiry_logs = [r for r in caplog.records if r.getMessage() == "pending_order_expired"]
    assert len(expiry_logs) == 1
    fields = vars(expiry_logs[0])
    assert fields["order_id"] == "ohlcv-fallback-no-grace"
    assert fields["instrument_id"] == _INST
    assert fields["order_type"] == SignalOrderType.MARKET.value
    assert fields["quantity"] == "10"
    assert fields["limit_price"] is None
    assert fields["ttl_bars"] == 1
    assert fields["bars_elapsed"] == 1
    assert fields["reason"] == "ttl_exhausted"
    assert "expires_at" not in fields

    ex_empty = _exchange_with_clock(placed_at, timedelta(minutes=1), {_T0: ()})
    ex_empty.submit(
        SubmitOrder(
            order_id="empty-tape-grace",
            signal=_signal("empty-tape-grace", _T0, Decimal("10")),
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_T0,
            ttl_bars=1,
            fill_timeout_duration=timedelta(minutes=1),
        )
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert ex_empty.on_bar(bar1, bar1.end_ts) == []
        assert ex_empty.tick(_INST, bar1.end_ts) == []
    assert any(r.getMessage() == "market_order_unfilled_kept_for_retry" for r in caplog.records)
    assert ex_empty.open_orders()[0].bars_elapsed == 0
