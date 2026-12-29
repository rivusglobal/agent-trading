"""Outcome contracts of the CLOB capture recorder and store: what lands in the parquet files."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.clob_capture.store import ClobCaptureStore
from rivus.core.contracts.market_event import EventHeader, MarketEvent
from rivus.core.prediction_markets.clob_capture.health import (
    FEED_STALE_MS,
    PROCESS_STALE_MS,
    CaptureProblem,
    evaluate_health,
)
from rivus.core.prediction_markets.clob_capture.recorder import (
    PART_INTERVAL_MS,
    SEAL_GRACE_MS,
    CaptureTarget,
    ClobCaptureRecorder,
)
from rivus.core.prediction_markets.clob_capture.records import (
    CaptureKind,
    CaptureStatus,
    Outcome,
    WindowKey,
)

_START = 1_797_100_800
_WINDOW = WindowKey("btc", _START)
_UP = CaptureTarget(_WINDOW, Outcome.UP, "tok-up")
_DOWN = CaptureTarget(_WINDOW, Outcome.DOWN, "tok-down")
_END_MS = (_START + 300) * 1000


def _at(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def _header(target: CaptureTarget, ms: int) -> EventHeader:
    return EventHeader(
        f"polymarket:{target.token_id}", _at(ms), 0, "polymarket", arrival_timestamp=_at(ms + 5)
    )


def _book(target: CaptureTarget, ms: int, bids: list, asks: list) -> MarketEvent:
    return MarketEvent.create_book_l2_event(_header(target, ms), bids=bids, asks=asks)


def _trade(target: CaptureTarget, ms: int, price: float, size: float, side: str) -> MarketEvent:
    return MarketEvent.create_trade_event(_header(target, ms), price, size, side, f"t{ms}")


def _recorder(tmp_path: Path) -> tuple[ClobCaptureRecorder, ClobCaptureStore]:
    store = ClobCaptureStore(LocalStorageBackend(tmp_path))
    recorder = ClobCaptureRecorder(store, started_ms=_START * 1000)
    recorder.track(_WINDOW, _START * 1000)
    return recorder, store


def test_l1_rows_are_the_deduped_top_of_book_per_token(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    t0 = _START * 1000 + 1000
    deep = [[0.50, 10.0], [0.49, 99.0]]
    recorder.record(_book(_UP, t0, deep, [[0.52, 7.0], [0.53, 1.0]]), _UP)
    # Only a level behind the top changed: no new L1 row.
    recorder.record(_book(_UP, t0 + 10, deep, [[0.52, 7.0], [0.53, 2.0]]), _UP)
    # Top size changed.
    recorder.record(_book(_UP, t0 + 20, [[0.50, 4.0], [0.49, 99.0]], [[0.52, 7.0]]), _UP)
    # The other token with the same numbers is its own row.
    recorder.record(_book(_DOWN, t0 + 30, deep, [[0.52, 7.0]]), _DOWN)
    recorder.maintain(_END_MS + SEAL_GRACE_MS)

    l1 = store.read_window(CaptureKind.L1, _WINDOW)
    assert l1[["token_id", "outcome", "bid", "bid_sz", "ask", "ask_sz"]].values.tolist() == [
        ["tok-up", "up", 0.50, 10.0, 0.52, 7.0],
        ["tok-up", "up", 0.50, 4.0, 0.52, 7.0],
        ["tok-down", "down", 0.50, 10.0, 0.52, 7.0],
    ]
    assert l1["ts_ms"].tolist() == [t0, t0 + 20, t0 + 30]
    assert l1["recv_ms"].tolist() == [t0 + 5, t0 + 25, t0 + 35]


def test_empty_book_side_is_recorded_as_zero_bid_or_one_ask(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    recorder.record(_book(_UP, _START * 1000 + 1, [], [[0.9, 3.0]]), _UP)
    recorder.record(_book(_UP, _START * 1000 + 2, [[0.1, 3.0]], []), _UP)
    recorder.maintain(_END_MS + SEAL_GRACE_MS)

    l1 = store.read_window(CaptureKind.L1, _WINDOW)
    assert l1[["bid", "bid_sz", "ask", "ask_sz"]].values.tolist() == [
        [0.0, 0.0, 0.9, 3.0],
        [0.1, 3.0, 1.0, 0.0],
    ]


def test_trades_keep_token_outcome_and_taker_side(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    recorder.record(_trade(_UP, _START * 1000 + 5, 0.55, 12.5, "buy"), _UP)
    recorder.record(_trade(_DOWN, _START * 1000 + 9, 0.44, 3.0, "sell"), _DOWN)
    recorder.maintain(_END_MS + SEAL_GRACE_MS)

    trades = store.read_window(CaptureKind.TRADE, _WINDOW)
    assert trades[["token_id", "outcome", "price", "size", "side"]].values.tolist() == [
        ["tok-up", "up", 0.55, 12.5, "buy"],
        ["tok-down", "down", 0.44, 3.0, "sell"],
    ]


def test_gap_marks_open_windows_and_forces_the_next_book_to_be_recorded(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    book = [[0.5, 1.0]], [[0.6, 1.0]]
    recorder.record(_book(_UP, _START * 1000 + 1, *book), _UP)
    recorder.record_gap(_START * 1000 + 2, _START * 1000 + 50, "transport")
    recorder.record(_book(_UP, _START * 1000 + 60, *book), _UP)
    recorder.maintain(_END_MS + SEAL_GRACE_MS)

    assert len(store.read_window(CaptureKind.L1, _WINDOW)) == 2
    gaps = store.read_window(CaptureKind.GAP, _WINDOW)
    assert gaps[["start_ms", "end_ms", "reason"]].values.tolist() == [
        [_START * 1000 + 2, _START * 1000 + 50, "transport"]
    ]


def test_sealed_window_is_written_once_and_later_rows_are_counted_not_written(
    tmp_path: Path,
) -> None:
    recorder, store = _recorder(tmp_path)
    recorder.record(_trade(_UP, _START * 1000 + 5, 0.5, 1.0, "buy"), _UP)

    assert recorder.maintain(_START * 1000 + PART_INTERVAL_MS - 1) == []
    assert store.read_window(CaptureKind.TRADE, _WINDOW).empty
    assert recorder.maintain(_END_MS + SEAL_GRACE_MS - 1) == []
    assert recorder.maintain(_END_MS + SEAL_GRACE_MS) == [_WINDOW]
    recorder.record(_trade(_UP, _END_MS + SEAL_GRACE_MS + 1, 0.5, 2.0, "sell"), _UP)

    assert recorder.late_dropped == 1
    assert store.read_window(CaptureKind.TRADE, _WINDOW)["size"].tolist() == [1.0]


def test_shutdown_flush_and_restart_parts_read_back_as_one_ordered_window(tmp_path: Path) -> None:
    first, store = _recorder(tmp_path)
    first.record(_trade(_UP, _START * 1000 + 40, 0.5, 1.0, "buy"), _UP)
    first.flush_all(_START * 1000 + 100)

    second = ClobCaptureRecorder(store, started_ms=_START * 1000 + 200)
    second.track(_WINDOW, _START * 1000 + 200)
    second.record(_trade(_UP, _START * 1000 + 30, 0.4, 2.0, "sell"), _UP)
    second.record(_trade(_UP, _START * 1000 + 90, 0.6, 3.0, "buy"), _UP)
    second.maintain(_END_MS + SEAL_GRACE_MS)

    assert store.read_window(CaptureKind.TRADE, _WINDOW)["size"].tolist() == [2.0, 1.0, 3.0]
    assert store.window_starts(CaptureKind.TRADE, "btc", "2026-12-12") == [_START]
    assert store.window_starts(CaptureKind.TRADE, "eth", "2026-12-12") == []


def test_status_reports_counts_and_is_absent_before_the_first_write(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    assert store.read_status() is None

    recorder.record(_trade(_UP, _START * 1000 + 5, 0.5, 1.0, "buy"), _UP)
    recorder.record(_book(_UP, _START * 1000 + 6, [[0.5, 1.0]], [[0.6, 1.0]]), _UP)
    recorder.record_gap(1, 2, "transport")
    recorder.note_reconnect()
    recorder.publish_status(_START * 1000 + 10)

    status = store.read_status()
    assert status is not None
    assert (status.trade_rows, status.l1_rows, status.gaps, status.reconnects) == (1, 1, 1, 1)
    assert status.last_frame_ms == _START * 1000 + 11
    assert status.open_windows == 1


def test_health_names_the_failing_layer_from_the_published_status() -> None:
    now = 10_000_000

    def status(written_ago: int, frame_ago: int | None) -> CaptureStatus:
        frame = None if frame_ago is None else now - frame_ago
        return CaptureStatus(now - written_ago, 0, frame, 0, 0, 0, 0, 0)

    assert evaluate_health(None, now).problems == (CaptureProblem.NO_STATUS,)
    assert evaluate_health(status(PROCESS_STALE_MS + 1, 1), now).problems == (
        CaptureProblem.PROCESS_STALE,
    )
    assert evaluate_health(status(1, None), now).problems == (CaptureProblem.NO_FRAME_YET,)
    assert evaluate_health(status(1, FEED_STALE_MS + 1), now).problems == (
        CaptureProblem.FEED_STALE,
    )
    assert evaluate_health(status(PROCESS_STALE_MS, FEED_STALE_MS), now).healthy


def test_open_window_flushes_periodic_partial_parts_at_part_interval(tmp_path: Path) -> None:
    recorder, store = _recorder(tmp_path)
    t0 = _START * 1000
    recorder.record(_trade(_UP, t0 + 5, 0.50, 1.0, "buy"), _UP)

    assert recorder.maintain(t0 + PART_INTERVAL_MS - 1) == []
    assert store.read_window(CaptureKind.TRADE, _WINDOW).empty

    assert recorder.maintain(t0 + PART_INTERVAL_MS) == []
    assert store.read_window(CaptureKind.TRADE, _WINDOW)["size"].tolist() == [1.0]

    recorder.record(_trade(_UP, t0 + PART_INTERVAL_MS + 10, 0.55, 2.0, "sell"), _UP)
    assert recorder.maintain(t0 + 2 * PART_INTERVAL_MS - 1) == []
    assert store.read_window(CaptureKind.TRADE, _WINDOW)["size"].tolist() == [1.0]

    assert recorder.maintain(t0 + 2 * PART_INTERVAL_MS) == []
    assert store.read_window(CaptureKind.TRADE, _WINDOW)["size"].tolist() == [1.0, 2.0]


def test_sealing_window_evicts_its_tokens_from_last_top_without_touching_open_windows(
    tmp_path: Path,
) -> None:
    recorder, _ = _recorder(tmp_path)
    next_window = WindowKey("btc", _START + 300)
    next_up = CaptureTarget(next_window, Outcome.UP, "tok-next-up")
    recorder.track(next_window, _START * 1000)

    recorder.record(_book(_UP, _START * 1000 + 1, [[0.5, 1.0]], [[0.6, 1.0]]), _UP)
    recorder.record(_book(_DOWN, _START * 1000 + 2, [[0.4, 1.0]], [[0.5, 1.0]]), _DOWN)
    recorder.record(_book(next_up, _START * 1000 + 3, [[0.5, 2.0]], [[0.6, 2.0]]), next_up)

    assert recorder.maintain(_END_MS + SEAL_GRACE_MS) == [_WINDOW]
    assert set(recorder._last_top) == {"tok-next-up"}


@pytest.mark.parametrize(
    ("asset", "day"),
    [
        ("BTC", "2026-12-12"),
        ("../btc", "2026-12-12"),
        ("", "2026-12-12"),
        ("btc", "20261212"),
        ("btc", "2026-13-01"),
        ("btc", "2026-02-30"),
        ("btc", "../2026-12-12"),
    ],
)
def test_window_starts_rejects_invalid_asset_or_day(tmp_path: Path, asset: str, day: str) -> None:
    store = ClobCaptureStore(LocalStorageBackend(tmp_path))
    with pytest.raises(ValueError):
        store.window_starts(CaptureKind.L1, asset, day)
