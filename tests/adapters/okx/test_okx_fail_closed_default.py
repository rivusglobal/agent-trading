"""OKXClient defaults to fail-closed on error events and exhausted reconnects."""

from __future__ import annotations

import json
from typing import cast

import pytest
import websocket

from rivus.adapters.okx import client as okx_client_module
from rivus.adapters.okx.client import OKXClient
from rivus.adapters.okx.errors import OkxErrorEventError
from rivus.adapters.okx.types import OkxConnectionSettings, ReconnectPolicy


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, payload: str) -> None:
        self.sent.append(payload)

    def close(self) -> None:
        return None


def _wire_open_client(
    client: OKXClient,
    monkeypatch: pytest.MonkeyPatch,
) -> _FakeSocket:
    ws = _FakeSocket()
    client._ws = cast(websocket.WebSocketApp, ws)
    client._instruments = ["okx_spot:BTC-USDT"]
    client._inst_ids = ["BTC-USDT"]
    client._instruments_by_type = {"SPOT": ["BTC-USDT"]}
    client._normalizer.update_prefix_map({"BTC-USDT": "okx_spot"})
    monkeypatch.setattr(client, "_ping_loop", lambda: None)
    monkeypatch.setattr(client, "_open_connection", lambda: None)
    monkeypatch.setattr(okx_client_module.time, "sleep", lambda _seconds: None)
    client._on_open(ws)
    return ws


def test_default_client_fails_closed_on_rejected_subscribe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OKXClient()
    ws = _wire_open_client(client, monkeypatch)

    rejection = json.dumps({"event": "error", "code": "60018", "msg": "instId does not exist"})
    client._on_message(ws, rejection)

    with pytest.raises(ConnectionError) as raised:
        client.next_event(0.05)

    assert isinstance(raised.value.__cause__, OkxErrorEventError)
    assert raised.value.__cause__.code == "60018"


def test_default_client_fails_closed_when_reconnects_are_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OKXClient(
        settings=OkxConnectionSettings(
            reconnect=ReconnectPolicy(delay_seconds=0.01, max_reconnects=2)
        )
    )
    ws = _wire_open_client(client, monkeypatch)
    client._reconnect_count = 2

    client._on_close(ws, 1006, "dropped")

    with pytest.raises(ConnectionError, match="connection lost"):
        client.next_event(0.05)


def test_configure_connection_hooks_can_opt_out_of_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames: list[object] = []
    closed: list[bool] = []
    client = OKXClient(
        settings=OkxConnectionSettings(
            reconnect=ReconnectPolicy(delay_seconds=0.01, max_reconnects=1)
        )
    )
    client.configure_connection_hooks(
        on_frame=frames.append,
        on_closed=lambda: closed.append(True),
        fail_closed=False,
    )
    ws = _wire_open_client(client, monkeypatch)

    client._on_message(ws, json.dumps({"event": "error", "code": "60018", "msg": "bad channel"}))
    assert len(frames) == 1
    assert client.next_event(0.05) is None

    client._reconnect_count = 1
    client._on_close(ws, 1006, "dropped")
    assert closed == [True]
    assert client.next_event(0.05) is None
