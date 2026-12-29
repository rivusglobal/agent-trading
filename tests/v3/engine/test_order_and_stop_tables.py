"""The two published tables that show what a run's trades alone cannot: its open orders and the
engine's own stops."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from rivus.core.backtesting.bar_snapshot import (
    BarSnapshot,
    PendingOrderSnapshot,
    ProtectiveStopSnapshot,
)
from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.recording.timeline_encoder import build_orders_table
from rivus.core.trading.recording.timeline_promoter import promote_timeline
from rivus.core.trading.recording.timeline_spill_codec import TimelineSpillCodec
from tests.v3.engine.test_protective_exit_timing import (
    FLAT,
    INST,
    T0,
    StopStrategy,
    Target,
    both_sides,
    exits_of,
    make_bar,
    mirrored,
    settings,
)

D = Decimal
RISE = (100.0, 110.0, 99.0, 109.0)
FALL = (109.0, 109.0, 104.0, 108.0)


def run_engine(
    strategy: StopStrategy, bars: list[Bar], *, timeline: bool = True, order_tables: bool = True
) -> TradingEngine:
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=D("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
            max_position_pct=None,
            max_historical_bars=50,
            limit_order_ttl_bars=4,
            record_timeline=timeline,
            record_order_tables=order_tables,
        ),
    )
    for bar in bars:
        engine.process_step([bar])
    return engine


def guarded_run(side: int, *, timeline: bool = True, order_tables: bool = True) -> TradingEngine:
    shapes = [FLAT, FLAT, RISE, FALL, FLAT]
    return run_engine(
        StopStrategy(lambda *_: settings(hard=5, arm=2, trail=3), D(10 * side)),
        [make_bar(n, s if side > 0 else mirrored(s)) for n, s in enumerate(shapes)],
        timeline=timeline,
        order_tables=order_tables,
    )


def published(engine: TradingEngine, directory: Path, name: str) -> list[dict[str, object]]:
    timeline = engine.get_result().timeline
    assert timeline is not None
    promote_timeline(timeline, directory, chunk_rows=2, order_tables=True)
    return pq.read_table(directory / name).to_pylist()


def rows_of(engine: TradingEngine) -> list[BarSnapshot]:
    timeline = engine.get_result().timeline
    assert timeline is not None
    return list(timeline)


def test_an_order_is_listed_with_its_price_on_every_bar_it_is_open(tmp_path: Path) -> None:
    strategy = StopStrategy(lambda *_: None, D(0), targets={1: Target(10, limit=80.0)})
    engine = run_engine(strategy, [make_bar(n, FLAT) for n in range(8)])

    rows = [r for r in published(engine, tmp_path, "orders.parquet") if r["kind"] == "open_order"]

    assert len({row["id"] for row in rows}) == 1
    assert [(r["bar_index"], r["bars_elapsed"], r["expires_next_bar"]) for r in rows] == [
        (1, 0, False),
        (2, 1, False),
        (3, 2, False),
        (4, 3, True),
    ]
    assert {
        (r["instrument_id"], r["order_type"], r["quantity"], r["limit_price"], r["stop_price"])
        for r in rows
    } == {(INST, "limit", D(10), D(80), None)}


def test_every_signal_is_listed_as_the_strategy_sent_it(tmp_path: Path) -> None:
    sent = replace(
        settings(hard=5, arm=2, trail=3),
        stop_limit_slip_bps=7,
        exit_on_arm=True,
        min_hold_bars=4,
        min_hold_seconds=60,
    )
    strategy = StopStrategy(lambda *_: sent, D(0), targets={1: Target(10, limit=80.0)})
    engine = run_engine(strategy, [make_bar(n, FLAT) for n in range(3)])

    rows = [r for r in published(engine, tmp_path, "orders.parquet") if r["kind"] == "signal"]

    by_id = {row["id"]: row for row in rows}
    assert len(by_id) == len(rows)
    assert {name: row["bar_index"] for name, row in by_id.items()} == {
        "stop-0": 0,
        "target-1": 1,
        "stop-1": 1,
        "stop-2": 2,
    }
    assert (by_id["target-1"]["limit_price"], by_id["target-1"]["hard_stop_distance"]) == (
        D(80),
        None,
    )
    stop = by_id["stop-1"]
    assert {name: stop[name] for name in vars(sent) if name != "instrument_id"} == {
        name: value for name, value in vars(sent).items() if name != "instrument_id"
    }


def test_a_signal_the_engine_held_back_is_listed_too_and_keeps_post_only() -> None:
    signal = Signal(
        signal_id="held",
        strategy_id="s",
        instrument_id=INST,
        timestamp=T0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=D(1),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=D(80),
        post_only=True,
    )
    row = replace(
        rows_of(guarded_run(1))[0],
        signals_generated=[],
        signals_suppressed=[signal],
        suppression_reasons=["why"],
        pending_orders=[],
    )
    codec = TimelineSpillCodec()

    (listed,) = build_orders_table(codec.decode(codec.encode([row]))).to_pylist()

    assert (listed["kind"], listed["id"], listed["post_only"]) == ("signal", "held", True)


@both_sides
def test_the_listed_stop_is_the_one_that_decides_the_next_bar(side: int, tmp_path: Path) -> None:
    engine = guarded_run(side)

    rows = published(engine, tmp_path, "protective_stops.parquet")

    def shown(price: object) -> Decimal:
        value = D(str(price))
        return value if side > 0 else 200 - value

    assert [
        (r["bar_index"], shown(r["stop_price"]), shown(r["trail_stop"]), r["trail_active"])
        for r in rows
    ] == [(1, D(95), D(97), False), (2, D(107), D(107), True)]
    assert {
        (r["position_side"], r["entry_price"], r["hard_stop_distance"], r["arm_distance"])
        for r in rows
    } == {(side, D(100), D(5), D(2))}
    assert exits_of(engine) == [(3, rows[-1]["stop_price"])]


@both_sides
def test_recording_changes_no_trade(side: int) -> None:
    def fills(engine: TradingEngine) -> list[tuple[object, ...]]:
        return [(t.timestamp, t.quantity, t.price, t.fees, t.reason) for t in engine.trades]

    recorded = fills(guarded_run(side))

    assert recorded == fills(guarded_run(side, order_tables=False))
    assert recorded == fills(guarded_run(side, timeline=False, order_tables=False))


def test_a_normal_run_collects_no_stops_and_writes_neither_table(tmp_path: Path) -> None:
    timeline = guarded_run(1, order_tables=False).get_result().timeline
    assert timeline is not None

    promote_timeline(timeline, tmp_path, chunk_rows=2)

    assert not any(row.protective_stops for row in timeline)
    assert {path.name for path in tmp_path.iterdir()} == {
        "equity_curve.parquet",
        "signals.parquet",
        "trades.parquet",
        "portfolio_snapshots.parquet",
    }


def test_the_spill_and_a_checkpoint_keep_the_stops() -> None:
    rows = rows_of(guarded_run(1))
    held = next(row for row in rows if row.protective_stops)
    codec = TimelineSpillCodec()

    spilled = codec.decode(codec.encode(rows))

    assert [r.protective_stops for r in spilled] == [r.protective_stops for r in rows]
    assert decode_checkpoint_value(encode_checkpoint_value(held)) == held


def test_a_checkpoint_from_before_the_stops_were_recorded_still_opens() -> None:
    row = replace(rows_of(guarded_run(1))[0], protective_stops=[])
    stored = encode_checkpoint_value(row)

    assert isinstance(stored, dict)
    assert "protective_stops" not in stored["fields"]
    assert decode_checkpoint_value(stored) == row


def test_a_stop_order_is_listed_with_its_trigger_and_its_cap() -> None:
    order = PendingOrderSnapshot("s1", INST, "stop", D(-4), D("94.5"), D(95), T0, None, 7)
    row = replace(
        rows_of(guarded_run(1))[0],
        signals_generated=[],
        signals_suppressed=[],
        pending_orders=[order],
        orders_expired=[],
    )

    (listed,) = build_orders_table([row]).to_pylist()

    assert (listed["stop_price"], listed["limit_price"]) == (D(95), D("94.5"))
    assert (listed["quantity"], listed["ttl_bars"], listed["expires_next_bar"]) == (
        D(-4),
        None,
        False,
    )


@pytest.mark.parametrize(("hard", "arm", "trail"), [(-1, 2, 3), (5, -1, 3), (5, 2, -1)])
def test_no_stop_price_is_claimed_for_a_negative_distance(hard: int, arm: int, trail: int) -> None:
    stop = ProtectiveStopSnapshot(INST, 1, D(100), D(5), D(2), D(3), D(97), True)
    negative = replace(
        stop, hard_stop_distance=D(hard), arm_distance=D(arm), trail_distance=D(trail)
    )

    assert stop.stop_price == D(97)
    assert negative.stop_price is None


def test_the_setting_is_stored_only_when_it_is_on() -> None:
    assert "record_order_tables" not in RivusConfig(mode="backtest").to_dict()
    assert RivusConfig(mode="backtest", record_order_tables=True).to_dict()["record_order_tables"]
