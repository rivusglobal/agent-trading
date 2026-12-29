"""After a restart an engine knows its real book from its trade log and the venue alone."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.portfolio import apply_split as _apply_split
from rivus.core.contracts.portfolio import apply_trade as _apply_trade
from rivus.core.market_data.closure.engine_held_instruments import engine_held_instruments
from rivus.core.market_data.paths import engine_state_dir
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.reconciliation import reconcile_perp_positions
from rivus.core.trading.live.execution_engine import VenuePosition
from rivus.core.trading.live.io import LiveIo, set_live_io
from rivus.core.trading.live.state_records import WalSplitEvent, deserialize_wal_event
from rivus.core.trading.realtime import constant as realtime_constant
from rivus.core.trading.realtime.live_state_dir import LiveStateNotMovedError, live_state_dir

D = Decimal
CAPITAL = D("100000")
BTC = "okx_perp:BTC-USDT-SWAP"
TS = datetime(2026, 12, 1, tzinfo=timezone.utc)


class _Idle:
    def target_intents(self, ctx: object, portfolio: Portfolio) -> list[object]:
        return []


def _fill(number: int, quantity: str, price: str, at: datetime = TS) -> Trade:
    return Trade(f"t{number}", BTC, at, D(quantity), D(price), fill_type="market")


def _replayed(state_dir: Path) -> PortfolioTracker:
    tracker = PortfolioTracker(CAPITAL)
    with StateManager(state_dir, min_disk_space_mb=0) as state:
        _, trades = state.recover()
    for trade in trades:
        tracker.apply_trade(trade)
    return tracker


def _started_over(state_dir: Path, venue: VenuePosition) -> tuple[TradingEngine, StateManager]:
    """An engine with an empty book and an empty log, brought to what the venue holds."""
    state = StateManager(state_dir, min_disk_space_mb=0)
    engine = TradingEngine(
        strategy=_Idle(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(initial_capital=CAPITAL, primary_frequency="1m"),
        attachments=EngineAttachments(state_persistence=state),
    )
    reconcile_perp_positions(
        engine, {venue.instrument_id: venue}, dust=lambda instrument_id: D("0.0001")
    )
    return engine, state


@pytest.mark.parametrize("quantity", ["1.0", "-1.0"], ids=["long", "short"])
def test_a_position_found_at_the_venue_survives_a_kill_at_its_entry_price(
    tmp_path: Path, quantity: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        engine, state = _started_over(
            tmp_path, VenuePosition(BTC, D(quantity), D("50000"), D("51000"))
        )
    assert engine.portfolio.total_equity == CAPITAL + D(quantity) * D("1000")
    assert not [r for r in caplog.records if r.levelno >= logging.CRITICAL]
    reduce = _fill(1, str(D("-0.4") * D(quantity)), "52000")
    engine._record_trade(reduce)
    state.close()

    replayed = _replayed(tmp_path)
    assert replayed.get_position_quantity(BTC) == D("0.6") * D(quantity)
    assert replayed.get_entry_price(BTC) == D("50000")
    assert replayed.cash == engine.portfolio.cash
    assert engine_held_instruments(tmp_path) == {BTC}


def test_an_old_book_file_neither_drops_nor_doubles_a_fill(tmp_path: Path) -> None:
    """The file was saved at a bar's close; a fill of the same run is stamped before or after it."""
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(_fill(1, "0.5", "50000", TS + timedelta(seconds=3)))
        state.save_trade(_fill(2, "0.5", "50000", TS - timedelta(seconds=3)))
        book = Portfolio(timestamp=TS, cash=D("50000"))
        state.save_portfolio_snapshot(book)

    replayed = _replayed(tmp_path)
    assert (replayed.get_position_quantity(BTC), replayed.cash) == (D("1.0"), D("50000"))


def test_an_unreadable_old_book_file_does_not_stop_the_start(tmp_path: Path) -> None:
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(_fill(1, "0.5", "50000"))
    (tmp_path / "latest_snapshot.json").write_text("{not json")
    assert _replayed(tmp_path).get_position_quantity(BTC) == D("0.5")


def test_fills_replay_in_the_order_the_book_took_them(tmp_path: Path) -> None:
    """A late fill keeps its place: sorted by venue time it would move the entry price."""
    fills = [
        _fill(1, "1", "100", TS),
        _fill(2, "-1", "110", TS + timedelta(minutes=2)),
        _fill(3, "1", "120", TS + timedelta(minutes=1)),
    ]
    live = PortfolioTracker(CAPITAL)
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        for fill in fills:
            live.apply_trade(fill)
            state.save_trade(fill)
    replayed = _replayed(tmp_path)
    assert replayed.get_entry_price(BTC) == live.get_entry_price(BTC) == D("120")
    assert replayed.cash == live.cash


def test_held_instruments_are_the_log_even_beside_an_old_book_file(tmp_path: Path) -> None:
    set_live_io(
        LiveIo(
            sleeper=lambda seconds: None,
            monotonic=lambda: 0.0,
            open_state_store=lambda path: StateManager(path, min_disk_space_mb=0),
        )
    )
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(_fill(1, "0.5", "50000", TS - timedelta(minutes=1)))
        state.save_trade(_fill(2, "-0.5", "50000", TS + timedelta(seconds=3)))
        state.save_portfolio_snapshot(Portfolio(timestamp=TS, cash=CAPITAL))
    assert engine_held_instruments(tmp_path) == frozenset()


def test_a_dispatched_live_engine_keeps_its_log_under_its_own_id_and_never_forgets_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime_constant, "LIVE_STATE_DIR", str(tmp_path / "by_strategy"))
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("RIVUS_ENGINE_ID", raising=False)
    by_hand = live_state_dir("momentum")
    assert by_hand == tmp_path / "by_strategy" / "momentum"

    monkeypatch.setenv("RIVUS_ENGINE_ID", "e1")
    own = engine_state_dir("e1")
    assert live_state_dir("momentum") == own
    with StateManager(by_hand, min_disk_space_mb=0) as state:
        state.save_trade(_fill(1, "0.5", "50000"))
    with pytest.raises(LiveStateNotMovedError, match="momentum"):
        live_state_dir("momentum")
    own.parent.mkdir(parents=True)
    by_hand.rename(own)
    assert _replayed(live_state_dir("momentum")).get_position_quantity(BTC) == D("0.5")


def test_splits_persist_chronologically_with_post_split_trades(tmp_path: Path) -> None:
    sym = "us_equity:AAPL"
    set_live_io(
        LiveIo(
            sleeper=lambda seconds: None,
            monotonic=lambda: 0.0,
            open_state_store=lambda path: StateManager(path, min_disk_space_mb=0),
        )
    )
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine = TradingEngine(
            strategy=_Idle(),
            execution_adapter=SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config=EngineConfig(initial_capital=CAPITAL, primary_frequency="1m"),
            attachments=EngineAttachments(state_persistence=state),
        )
        engine._record_trade(Trade("t1", sym, TS, D("10"), D("100"), fill_type="market"))
        engine.apply_split(sym, D("4"), snapshot_before=TS + timedelta(minutes=1))
        engine._record_trade(
            Trade("t2", sym, TS + timedelta(minutes=2), D("-25"), D("25"), fill_type="market")
        )
        engine.apply_split(sym, D("0.1"), snapshot_before=TS + timedelta(minutes=3))

    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        recovered_portfolio, raw_trades = state.recover()
        assert recovered_portfolio is None
        assert [t.quantity for t in raw_trades] == [D("10"), D("-25")]
        events = state.recover_wal_events()
        assert [type(e) for e in events] == [Trade, WalSplitEvent, Trade, WalSplitEvent]
        book = Portfolio(timestamp=TS, cash=CAPITAL)
        for event in events:
            if isinstance(event, Trade):
                book = _apply_trade(book, event, event.timestamp)
            else:
                book = _apply_split(book, event.instrument_id, event.ratio)
        pos = book.positions[sym]
        assert (pos.quantity, pos.entry_price) == (D("1.5"), D("250"))
    assert engine_held_instruments(tmp_path) == {sym}

    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade("t3", sym, TS + timedelta(minutes=4), D("-1.5"), D("250"), fill_type="market")
        )
    assert engine_held_instruments(tmp_path) == frozenset()


def test_corrupt_wal_split_lines_are_skipped_without_dropping_valid_events(
    tmp_path: Path,
) -> None:
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(_fill(1, "10", "100"))
        state.save_split(BTC, D("4"), TS + timedelta(minutes=1))
    with open(tmp_path / "trades.wal", "a") as f:
        f.write('{"event_type": "split", "instrument_id": "", "ratio": "2", "timestamp": "x"}\n')
        f.write('{"event_type": "split", "instrument_id": "x", "ratio": "-1", "timestamp": "x"}\n')
        f.write('{"event_type": "unknown", "instrument_id": "x"}\n')
        f.write("[1, 2, 3]\n")
        f.write('"not-a-mapping"\n')
        f.write("42\n")
    with StateManager(tmp_path, min_disk_space_mb=0, max_wal_corruption_ratio=0.8) as state:
        events = state.recover_wal_events()
        assert state.corrupted_wal_line_count == 6
        assert len(events) == 2
        assert isinstance(events[1], WalSplitEvent) and events[1].ratio == D("4")

    with StateManager(tmp_path, min_disk_space_mb=0, max_wal_corruption_ratio=0.8) as state:
        recovered_portfolio, raw_trades = state.recover()
        assert recovered_portfolio is None
        assert state.corrupted_wal_line_count == 6
        assert len(raw_trades) == 1
        assert raw_trades[0].trade_id == "t1"


@pytest.mark.parametrize("payload", [[1, 2, 3], "split", 42, None])
def test_deserialize_wal_event_rejects_non_mapping_with_type_error(payload: object) -> None:
    with pytest.raises(TypeError, match="WAL event must be a mapping"):
        deserialize_wal_event(cast(Mapping[str, object], payload))
