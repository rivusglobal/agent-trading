"""China A-share T+1 exit rules across daily and 30-minute bars, backtest and paper.

Covers:
- End-of-day pre-trade check advancing to the next Shanghai session (15:00+ CST).
- Fill-time T+1 holdback for MARKET, LIMIT, and STOP sells (selling settled shares and
  keeping the remainder for the next session).
- Whole-position STOP protecting already-sellable shares when more shares were bought
  today or are still in flight (pending MARKET buy).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine

D = Decimal
CN = ZoneInfo("Asia/Shanghai")
UTC = timezone.utc
SHARE = "ashare_equity:600010.SH"
MARKET, LIMIT, STOP = SignalOrderType.MARKET, SignalOrderType.LIMIT, SignalOrderType.STOP
SLOTS = ((9, 30), (10, 0), (10, 30), (11, 0), (13, 0), (13, 30), (14, 0), (14, 30))
Ohlc = tuple[float, float, float, float]
FLAT: Ohlc = (10.0, 10.0, 10.0, 10.0)


@dataclass(frozen=True)
class _Order:
    target: int
    order_type: SignalOrderType = MARKET
    price: str | None = None


class _Plan(StrategyBase):
    def __init__(self, plan: Mapping[int, Sequence[_Order]]) -> None:
        self._plan = plan
        self._step = -1

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        signals: list[Signal] = []
        for idx, order in enumerate(self._plan.get(self._step, ())):
            price = None if order.price is None else D(order.price)
            signals.append(
                Signal(
                    signal_id=f"{SHARE}-{self._step}-{idx}",
                    strategy_id="china-t1",
                    instrument_id=SHARE,
                    timestamp=context.timestamp,
                    confidence=1.0,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=D(order.target),
                    order_type=order.order_type,
                    limit_price=price if order.order_type is LIMIT else None,
                    stop_price=price if order.order_type is STOP else None,
                )
            )
        return signals


def _bar(ts: datetime, freq: str, ohlc: Ohlc) -> Bar:
    open_, high, low, close = ohlc
    return Bar(
        instrument_id=SHARE,
        timestamp=ts,
        frequency=Frequency(freq),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=1e7,
        trade_count=10,
        is_sealed=True,
    )


def _daily_bars(shapes: Sequence[Ohlc]) -> list[Bar]:
    monday = datetime(2026, 12, 7, tzinfo=UTC)
    return [_bar(monday + timedelta(days=n), "1d", ohlc) for n, ohlc in enumerate(shapes)]


def _bars_30m(
    shapes: Mapping[tuple[int, int], Ohlc],
    *,
    days: int = 4,
    end_stamped: bool = False,
) -> list[Bar]:
    shift = timedelta(minutes=30) if end_stamped else timedelta(0)
    bars: list[Bar] = []
    for day in range(days):
        for slot, (hour, minute) in enumerate(SLOTS):
            ts = datetime(2026, 12, 7 + day, hour, minute, tzinfo=CN).astimezone(UTC) + shift
            bars.append(_bar(ts, "30m", shapes.get((day, slot), FLAT)))
    return bars


def _run(
    bars: Sequence[Bar],
    plan: Mapping[int, Sequence[_Order]],
    freq: str,
    *,
    paper: bool,
    quote_at: tuple[int, StopQuote] | None = None,
) -> TradingEngine:
    wall = [bars[0].timestamp]
    config = EngineConfig(
        initial_capital=D("1000000"),
        primary_frequency=freq,
        frequencies=[freq],
        max_position_pct=None,
        max_historical_bars=50,
        limit_order_ttl_bars=2,
        market_rule_policy="a_share",
    )
    exchange = (
        SimulationExchange.for_config(config, lambda: wall[0])
        if paper
        else SimulationExchange.for_config(config)
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    engine = TradingEngine(
        strategy=_Plan(plan),
        execution_adapter=adapter,
        config=config,
        exchange=exchange,
    )
    for idx, bar in enumerate(bars):
        if quote_at is not None and idx == quote_at[0]:
            engine.trigger_stops_on_quote(
                SHARE,
                quote=quote_at[1],
                timestamp=bar.timestamp + timedelta(minutes=5),
            )
        wall[0] = bar.end_ts + timedelta(seconds=1)
        engine.process_step([bar])
    return engine


def _trade_summary(engine: TradingEngine, freq: str) -> list[tuple[str, Decimal, Decimal]]:
    span = timedelta(days=1) if freq == "1d" else timedelta(minutes=30)
    fmt = "%a" if freq == "1d" else "%a %H:%M"
    tz = UTC if freq == "1d" else CN
    return [
        ((t.timestamp - span).astimezone(tz).strftime(fmt), t.quantity, t.price)
        for t in engine.trades
    ]


both_books = pytest.mark.parametrize("paper", [False, True], ids=["backtest", "paper"])


@both_books
@pytest.mark.parametrize(
    ("order", "expected_price"),
    [
        (_Order(0, MARKET), D("10.2")),
        (_Order(0, LIMIT, "10.3"), D("10.3")),
        (_Order(0, STOP, "9.8"), D("9.8")),
    ],
    ids=["market", "limit", "stop"],
)
def test_last_30m_bar_exit_is_not_refused_and_fills_next_morning(
    paper: bool, order: _Order, expected_price: Decimal
) -> None:
    """An exit sent on Tuesday's 14:30-15:00 bar trades on Wednesday, so T+1 allows it."""
    bars = _bars_30m({(2, 0): (10.2, 10.4, 9.4, 9.6)}, days=3)
    # Tue 09:30 buys 1000 (fills Tue 10:00); Tue 14:30 (slot 7 -> index 15) sends exit.
    engine = _run(bars, {8: [_Order(1000)], 15: [order]}, "30m", paper=paper)

    assert _trade_summary(engine, "30m") == [
        ("Tue 10:00", D("1000"), D("10")),
        ("Wed 09:30", D("-1000"), expected_price),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_midday_30m_market_sell_of_same_day_shares_stays_refused(paper: bool) -> None:
    """A MARKET sell sent at Tue 13:30 (before 15:00) for Tue buys is still rejected."""
    bars = _bars_30m({(2, 0): (10.2, 10.4, 9.4, 9.6)}, days=3)
    engine = _run(bars, {8: [_Order(1000)], 13: [_Order(0)]}, "30m", paper=paper)

    assert _trade_summary(engine, "30m") == [("Tue 10:00", D("1000"), D("10"))]
    assert engine._tracker.get_position_quantity(SHARE) == D("1000")


@both_books
@pytest.mark.parametrize(
    ("order", "expected_price"),
    [
        (_Order(0, MARKET), D("10.2")),
        (_Order(0, LIMIT, "10.3"), D("10.3")),
    ],
    ids=["market", "limit"],
)
def test_end_stamped_30m_sale_holds_back_same_day_shares_until_next_day(
    paper: bool, order: _Order, expected_price: Decimal
) -> None:
    """On end-stamped bars (10:00..15:00), a sale sent at 14:30 must not fill on Tue 15:00."""
    bars = _bars_30m(
        {(1, 7): (10.0, 10.5, 10.0, 10.0), (2, 0): (10.2, 10.4, 9.4, 9.6)},
        days=3,
        end_stamped=True,
    )
    # Tue slot 0 (stamped 10:00) buys 1000 (fills Tue 10:30); Tue slot 6 (stamped 14:30) exits.
    engine = _run(bars, {8: [_Order(1000)], 14: [order]}, "30m", paper=paper)

    assert _trade_summary(engine, "30m") == [
        ("Tue 10:30", D("1000"), D("10")),
        ("Wed 10:00", D("-1000"), expected_price),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
@pytest.mark.parametrize(
    ("order", "tue_price", "wed_price"),
    [
        (_Order(0, MARKET), D("10"), D("10.2")),
        (_Order(0, LIMIT, "10.3"), D("10.3"), D("10.3")),
    ],
    ids=["market", "limit"],
)
def test_end_stamped_30m_sale_fills_settled_part_and_keeps_same_day_rest(
    paper: bool, order: _Order, tue_price: Decimal, wed_price: Decimal
) -> None:
    """Holding 500 settled (Mon) + 300 bought Tue, a fill on Tue 15:00 sells 500 and keeps 300."""
    bars = _bars_30m(
        {(1, 7): (10.0, 10.5, 10.0, 10.0), (2, 0): (10.2, 10.4, 9.4, 9.6)},
        days=3,
        end_stamped=True,
    )
    # Mon slot 0 buys 500 (fills Mon 10:30); Tue slot 0 buys +300 (fills Tue 10:30);
    # Tue slot 6 (stamped 14:30) sends exit to flat.
    engine = _run(bars, {0: [_Order(500)], 8: [_Order(800)], 14: [order]}, "30m", paper=paper)

    assert _trade_summary(engine, "30m") == [
        ("Mon 10:30", D("500"), D("10")),
        ("Tue 10:30", D("300"), D("10")),
        ("Tue 15:00", D("-500"), tue_price),
        ("Wed 10:00", D("-300"), wed_price),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_midday_30m_whole_position_stop_protects_settled_shares_and_keeps_rest(
    paper: bool,
) -> None:
    """Holding 500 settled + 300 bought today, a mid-day stop to flat sells 500 today, 300 next."""
    fall: Ohlc = (10.0, 10.0, 9.2, 9.4)
    bars = _bars_30m({(1, 3): fall, (2, 0): fall}, days=3)
    # Mon 09:30 buys 500 (fills Mon 10:00).
    # Tue 09:30 buys +300 (fills Tue 10:00).
    # Tue 10:30 (index 10, mid-day) sends STOP to flat @ 9.5; Tue 11:00 (slot 3) crashes.
    engine = _run(
        bars,
        {0: [_Order(500)], 8: [_Order(800)], 10: [_Order(0, STOP, "9.5")]},
        "30m",
        paper=paper,
    )

    assert _trade_summary(engine, "30m") == [
        ("Mon 10:00", D("500"), D("10")),
        ("Tue 10:00", D("300"), D("10")),
        ("Tue 11:00", D("-500"), D("9.5")),
        ("Wed 09:30", D("-300"), D("9.5")),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


def test_paper_quoted_whole_position_stop_protects_settled_shares_midday() -> None:
    """A paper quote-triggered stop sells settled shares today and keeps today's buys for next."""
    fall: Ohlc = (10.0, 10.0, 9.2, 9.4)
    bars = _bars_30m({(1, 3): FLAT, (2, 0): fall}, days=3)
    engine = _run(
        bars,
        {0: [_Order(500)], 8: [_Order(800)], 10: [_Order(0, STOP, "9.5")]},
        "30m",
        paper=True,
        quote_at=(11, StopQuote(D("9.4"), D("9.4"))),
    )

    sells = [(t.quantity, t.price) for t in engine.trades if t.quantity < 0]
    assert sells == [(D("-500"), D("9.4")), (D("-300"), D("9.5"))]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_daily_stop_for_all_shares_while_300_more_are_being_bought(paper: bool) -> None:
    """Daily bars: hold 500 settled, buy +300 MARKET + STOP to flat together."""
    crash: Ohlc = (10.1, 10.2, 9.4, 10.1)
    bars = _daily_bars([FLAT, FLAT, FLAT, crash, crash])
    # Mon: buy 500 -> fills Tue open (settled by Thu).
    # Wed: buy +300 MARKET (to 800) AND STOP to flat @ 9.5.
    # Thu: +300 fills at 10.1 open (bought Thu), STOP sells 500 @ 9.5, keeps 300 for Fri.
    # Fri: resting STOP sells remaining 300 @ 9.5.
    engine = _run(
        bars,
        {0: [_Order(500)], 2: [_Order(800, MARKET), _Order(0, STOP, "9.5")]},
        "1d",
        paper=paper,
    )

    assert _trade_summary(engine, "1d") == [
        ("Tue", D("500"), D("10")),
        ("Thu", D("300"), D("10.1")),
        ("Thu", D("-500"), D("9.5")),
        ("Fri", D("-300"), D("9.5")),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_30m_stop_for_all_shares_while_300_more_are_being_bought(paper: bool) -> None:
    """30m bars: hold 500 settled, mid-day buy +300 MARKET + STOP to flat together."""
    crash: Ohlc = (10.1, 10.2, 9.4, 10.1)
    bars = _bars_30m({(1, 2): crash, (2, 0): crash}, days=3)
    # Mon 09:30: buy 500 -> fills Mon 10:00 (settled on Tue).
    # Tue 10:00 (index 9): buy +300 MARKET (to 800) AND STOP to flat @ 9.5.
    # Tue 10:30 (slot 2): +300 fills at 10.1 open, STOP sells 500 @ 9.5, keeps 300 for Wed.
    # Wed 09:30: resting STOP sells remaining 300 @ 9.5.
    engine = _run(
        bars,
        {0: [_Order(500)], 9: [_Order(800, MARKET), _Order(0, STOP, "9.5")]},
        "30m",
        paper=paper,
    )

    assert _trade_summary(engine, "30m") == [
        ("Mon 10:00", D("500"), D("10")),
        ("Tue 10:30", D("300"), D("10.1")),
        ("Tue 10:30", D("-500"), D("9.5")),
        ("Wed 09:30", D("-300"), D("9.5")),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_short_stop_without_pending_buy_stays_refused(paper: bool) -> None:
    """A STOP trying to sell beyond committed shares (no pending buy) is still refused."""
    crash: Ohlc = (10.0, 10.0, 9.0, 9.2)
    bars = _daily_bars([FLAT, FLAT, crash])
    engine = _run(bars, {0: [_Order(500)], 1: [_Order(-300, STOP, "9.5")]}, "1d", paper=paper)

    assert _trade_summary(engine, "1d") == [("Tue", D("500"), D("10"))]
    assert engine._tracker.get_position_quantity(SHARE) == D("500")


FALL: Ohlc = (10.0, 10.0, 9.4, 9.4)


@both_books
@pytest.mark.parametrize("dips_first", [False, True], ids=["same-bar", "earlier-bar"])
def test_a_stop_to_flat_covers_a_waiting_buy_limit_from_the_next_day(
    paper: bool, dips_first: bool
) -> None:
    """500 settled, a buy limit for 300 that fills the same day, and a stop to flat beside it."""
    dip: Ohlc = (10.0, 10.0, 9.7, 9.8) if dips_first else FALL
    bars = _bars_30m({(1, 2): dip, (1, 3): FALL, (2, 0): FALL}, days=3)
    sends = [_Order(800, LIMIT, "9.8"), _Order(0, STOP, "9.5")]

    plan = {0: [_Order(500)], 9: sends}
    if dips_first:  # a stop that was not reached lives one bar
        plan[10] = [_Order(0, STOP, "9.5")]

    engine = _run(bars, plan, "30m", paper=paper)

    stopped = "Tue 11:00" if dips_first else "Tue 10:30"
    assert _trade_summary(engine, "30m") == [
        ("Mon 10:00", D("500"), D("10")),
        ("Tue 10:30", D("300"), D("9.8")),
        (stopped, D("-500"), D("9.5")),
        ("Wed 09:30", D("-300"), D("9.5")),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")


@both_books
def test_a_stop_to_flat_beside_a_buy_limit_that_never_fills_sells_what_is_held(
    paper: bool,
) -> None:
    bars = _bars_30m({(1, 2): FALL, (2, 0): FALL}, days=3)
    sends = [_Order(800, LIMIT, "9.0"), _Order(0, STOP, "9.5")]

    engine = _run(bars, {0: [_Order(500)], 9: sends}, "30m", paper=paper)

    assert _trade_summary(engine, "30m") == [
        ("Mon 10:00", D("500"), D("10")),
        ("Tue 10:30", D("-500"), D("9.5")),
    ]
    assert engine._tracker.get_position_quantity(SHARE) == D("0")
