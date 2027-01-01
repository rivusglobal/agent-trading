"""Standalone OKX live feed delivers events after reconnect or mid-hour startup."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone, tzinfo
from typing import cast

import pytest
import websocket

from rivus.adapters.okx import client as okx_client_module
from rivus.adapters.okx.client import OKXClient
from rivus.core.contracts.types import DataSyncState


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, payload: str) -> None:
        self.sent.append(payload)

    def close(self) -> None:
        return None


def _trade_frame(ts_ms: int, price: str = "50000.5", size: str = "0.25") -> str:
    return json.dumps(
        {
            "arg": {"channel": "trades", "instId": "BTC-USDT"},
            "data": [
                {
                    "instId": "BTC-USDT",
                    "tradeId": str(ts_ms),
                    "px": price,
                    "sz": size,
                    "side": "buy",
                    "ts": str(ts_ms),
                }
            ],
        }
    )


def _wire_client(
    client: OKXClient,
    monkeypatch: pytest.MonkeyPatch,
    *,
    frequencies: list[str] | None = None,
) -> _FakeSocket:
    ws = _FakeSocket()
    client._ws = cast(websocket.WebSocketApp, ws)
    client._instruments = ["okx_spot:BTC-USDT"]
    client._inst_ids = ["BTC-USDT"]
    client._instruments_by_type = {"SPOT": ["BTC-USDT"]}
    client._bar_frequencies = list(frequencies or [])
    client._normalizer.update_prefix_map({"BTC-USDT": "okx_spot"})
    monkeypatch.setattr(client, "_ping_loop", lambda: None)
    monkeypatch.setattr(client, "_open_connection", lambda: None)
    monkeypatch.setattr(okx_client_module.time, "sleep", lambda _seconds: None)
    return ws


def _freeze_utc(monkeypatch: pytest.MonkeyPatch, fixed_now: datetime) -> None:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> _FixedDateTime:
            return cls(
                fixed_now.year,
                fixed_now.month,
                fixed_now.day,
                fixed_now.hour,
                fixed_now.minute,
                fixed_now.second,
                fixed_now.microsecond,
                tzinfo=None if tz is None else fixed_now.tzinfo,
            )

    monkeypatch.setattr(okx_client_module, "datetime", _FixedDateTime)


def test_standalone_reconnect_delivers_events_and_logs_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = OKXClient()
    ws = _wire_client(client, monkeypatch)

    client._on_open(ws)
    caplog.clear()
    caplog.set_level(logging.WARNING)

    client._on_error(ws, RuntimeError("socket reset"))
    client._on_close(ws, 1006, "abnormal closure")
    assert client._reconnect_count == 1

    client._on_open(ws)

    assert client.is_connected is True
    assert client.is_paused() is False
    assert client.data_sync_state is DataSyncState.NORMAL
    assert any(
        rec.levelno == logging.WARNING and "no gap-recovery callback" in rec.getMessage()
        for rec in caplog.records
    )

    trade_ts = datetime(2026, 12, 1, 12, 30, 0, tzinfo=timezone.utc)
    client._on_message(ws, _trade_frame(int(trade_ts.timestamp() * 1000)))
    event = client.next_event(0.2)

    assert event is not None
    assert event.instrument_id == "okx_spot:BTC-USDT"
    assert event.payload["price"] == 50000.5
    assert event.payload["size"] == 0.25


def test_standalone_mid_hour_startup_delivers_events_and_logs_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _freeze_utc(monkeypatch, datetime(2026, 12, 1, 12, 15, 30, tzinfo=timezone.utc))
    client = OKXClient()
    ws = _wire_client(client, monkeypatch, frequencies=["1h"])
    caplog.set_level(logging.WARNING)

    client._on_open(ws)

    assert client.is_connected is True
    assert client.is_paused() is False
    assert client.data_sync_state is DataSyncState.NORMAL
    assert any(
        rec.levelno == logging.WARNING and "no gap-recovery callback" in rec.getMessage()
        for rec in caplog.records
    )

    trade_ts = datetime(2026, 12, 1, 12, 16, 0, tzinfo=timezone.utc)
    client._on_message(ws, _trade_frame(int(trade_ts.timestamp() * 1000), price="51234.0"))
    event = client.next_event(0.2)

    assert event is not None
    assert event.instrument_id == "okx_spot:BTC-USDT"
    assert event.payload["price"] == 51234.0


@pytest.mark.parametrize("mode", ["on_gap_only", "on_reconnect_only", "configure_gap_recovery"])
def test_configured_gap_recovery_pauses_mid_hour_and_reconnect_until_complete(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mid_hour = datetime(2026, 12, 1, 12, 15, 30, tzinfo=timezone.utc)
    _freeze_utc(monkeypatch, mid_hour)
    gap_calls: list[str] = []
    reconnect_called = threading.Event()

    if mode == "on_gap_only":
        client = OKXClient(on_gap=lambda: gap_calls.append("gap"))
    elif mode == "on_reconnect_only":
        client = OKXClient(on_reconnect=reconnect_called.set)
    else:
        client = OKXClient()
        client.configure_gap_recovery(
            on_gap=lambda: gap_calls.append("gap"),
            on_transport_restored=lambda _cutoff: reconnect_called.set(),
        )

    ws = _wire_client(client, monkeypatch, frequencies=["1h"])

    client._on_open(ws)

    assert client.is_paused() is True
    assert client.data_sync_state is DataSyncState.PAUSED
    if mode != "on_gap_only":
        assert reconnect_called.wait(timeout=1.0)
    if mode != "on_reconnect_only":
        assert len(gap_calls) == 1

    trade_after_start = datetime(2026, 12, 1, 12, 16, 0, tzinfo=timezone.utc)
    client._on_message(ws, _trade_frame(int(trade_after_start.timestamp() * 1000), price="49000.0"))
    assert client.next_event(0.05) is None

    client.complete_gap_recovery(mid_hour)
    delivered = client.next_event(0.2)
    assert delivered is not None
    assert delivered.payload["price"] == 49000.0

    reconnect_called.clear()
    client._on_close(ws, 1006, "dropped")
    assert client.data_sync_state is DataSyncState.PAUSED
    client._on_open(ws)

    assert client.is_paused() is True
    assert client.data_sync_state is DataSyncState.PAUSED
    if mode != "on_gap_only":
        assert reconnect_called.wait(timeout=1.0)

    trade_after_reconnect = datetime(2026, 12, 1, 12, 17, 0, tzinfo=timezone.utc)
    client._on_message(
        ws, _trade_frame(int(trade_after_reconnect.timestamp() * 1000), price="49500.0")
    )
    assert client.next_event(0.05) is None

    client.complete_gap_recovery(trade_after_start)
    reconnected_event = client.next_event(0.2)
    assert reconnected_event is not None
    assert reconnected_event.payload["price"] == 49500.0


@pytest.mark.parametrize(
    ("frequencies", "startup_utc"),
    [
        (["1h"], datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)),
        (["6h"], datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)),
        (["6h"], datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)),
        (["1d"], datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)),
        (["1h", "6h", "1d"], datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)),
    ],
)
def test_exact_bar_boundary_startup_does_not_pause(
    frequencies: list[str],
    startup_utc: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze_utc(monkeypatch, startup_utc)
    gap_calls: list[str] = []
    reconnect_cutoffs: list[datetime] = []

    client = OKXClient()
    client.configure_gap_recovery(
        on_gap=lambda: gap_calls.append("gap"),
        on_transport_restored=reconnect_cutoffs.append,
    )
    ws = _wire_client(client, monkeypatch, frequencies=frequencies)

    client._on_open(ws)

    assert client.is_paused() is False
    assert client.data_sync_state is DataSyncState.NORMAL
    assert gap_calls == []
    assert reconnect_cutoffs == []

    client._on_message(ws, _trade_frame(int(startup_utc.timestamp() * 1000), price="52000.0"))
    delivered = client.next_event(0.2)
    assert delivered is not None
    assert delivered.payload["price"] == 52000.0


@pytest.mark.parametrize(
    ("frequencies", "startup_utc", "expected_bucket_start"),
    [
        (
            ["6h"],
            datetime(2026, 12, 1, 1, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1d"],
            datetime(2026, 12, 1, 1, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1h"],
            datetime(2026, 12, 1, 0, 10, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["6h"],
            datetime(2026, 12, 1, 0, 10, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1d"],
            datetime(2026, 12, 1, 0, 10, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1h"],
            datetime(2026, 12, 1, 0, 0, 0, 1, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1d"],
            datetime(2026, 12, 1, 0, 0, 0, 500000, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        (
            ["1h", "1d"],
            datetime(2026, 12, 1, 1, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
    ],
)
def test_mid_bar_startup_pauses_across_frequencies(
    frequencies: list[str],
    startup_utc: datetime,
    expected_bucket_start: datetime,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _freeze_utc(monkeypatch, startup_utc)
    gap_calls: list[str] = []
    reconnect_cutoffs: list[datetime] = []
    reconnect_called = threading.Event()

    def _on_restored(cutoff: datetime) -> None:
        reconnect_cutoffs.append(cutoff)
        reconnect_called.set()

    client = OKXClient()
    client.configure_gap_recovery(
        on_gap=lambda: gap_calls.append("gap"),
        on_transport_restored=_on_restored,
    )
    ws = _wire_client(client, monkeypatch, frequencies=frequencies)
    caplog.set_level(logging.WARNING)

    client._on_open(ws)

    assert client.is_paused() is True
    assert client.data_sync_state is DataSyncState.PAUSED
    assert gap_calls == ["gap"]
    assert reconnect_called.wait(timeout=1.0)
    assert reconnect_cutoffs == [startup_utc]
    assert any(
        rec.levelno == logging.WARNING
        and f"from {expected_bucket_start.isoformat()}" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.parametrize("frequencies", [[], ["1w"]])
def test_mid_bar_startup_skips_when_frequencies_empty_or_unrecognized(
    frequencies: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze_utc(monkeypatch, datetime(2026, 12, 1, 0, 10, 20, tzinfo=timezone.utc))
    gap_calls: list[str] = []
    reconnect_cutoffs: list[datetime] = []

    client = OKXClient()
    client.configure_gap_recovery(
        on_gap=lambda: gap_calls.append("gap"),
        on_transport_restored=reconnect_cutoffs.append,
    )
    _wire_client(client, monkeypatch, frequencies=frequencies)

    client._handle_mid_hour_startup()

    assert client.is_paused() is False
    assert client.data_sync_state is DataSyncState.NORMAL
    assert gap_calls == []
    assert reconnect_cutoffs == []
