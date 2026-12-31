"""Concurrency, exclusive session pooling, and teardown safety for PolymarketNbaPriceClient."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

from rivus.adapters.espn.market_data import helpers as nba_espn_helpers
from rivus.adapters.polymarket.game_markets import nba_price_client as client_mod
from rivus.adapters.polymarket.game_markets.nba_helpers import NbaTokenResolution
from rivus.adapters.polymarket.game_markets.nba_types import NbaDiscoveredGame
from rivus.core.prediction_markets.data.constant import (
    NBA_LIVE_COMPLETION_MAX_WORKERS,
    NBA_TRADE_FETCH_MAX_WORKERS,
)


class _Gate:
    """Passes only when ``size`` calls are in flight together; records the most ever seen."""

    def __init__(self, size: int) -> None:
        self._barrier = threading.Barrier(size, timeout=2)
        self._lock = threading.Lock()
        self._in_flight = 0
        self.peak = 0
        self.passed = 0

    def enter(self) -> None:
        with self._lock:
            self._in_flight += 1
            self.peak = max(self.peak, self._in_flight)
        try:
            self._barrier.wait()  # a serial sweep never gets a second caller here
            # Hold the slot so a pool above the cap shows in ``peak``; time.sleep is patched here.
            threading.Event().wait(0.05)
            with self._lock:
                self.passed += 1
        finally:
            with self._lock:
                self._in_flight -= 1


def test_one_sweep_is_concurrent_within_the_caps_and_retires_per_game(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games = 2 * NBA_TRADE_FETCH_MAX_WORKERS
    tape_gate = _Gate(NBA_TRADE_FETCH_MAX_WORKERS)
    espn_gate = _Gate(NBA_LIVE_COMPLETION_MAX_WORKERS)

    class _ExclusiveDataClient:
        lock = threading.Lock()
        instances: list[_ExclusiveDataClient] = []
        connects = 0
        disconnects = 0

        def __init__(self) -> None:
            self._inst_lock = threading.Lock()
            self.in_flight = 0
            self.peak_per_instance = 0
            with self.lock:
                self.instances.append(self)

        async def connect(self) -> None:
            with self.lock:
                _ExclusiveDataClient.connects += 1

        async def disconnect(self) -> None:
            with self.lock:
                _ExclusiveDataClient.disconnects += 1

    def read_tape(data_client: _ExclusiveDataClient, *_args: object) -> list[object]:
        with data_client._inst_lock:
            data_client.in_flight += 1
            data_client.peak_per_instance = max(
                data_client.peak_per_instance, data_client.in_flight
            )
        try:
            tape_gate.enter()
            return []
        finally:
            with data_client._inst_lock:
                data_client.in_flight -= 1

    def espn_get(_url: str, *, params: dict[str, str], timeout: int) -> MagicMock:
        espn_gate.enter()
        if params["event"] == "0":
            raise ConnectionError("espn down for this game")
        response = MagicMock()
        response.json.return_value = {
            "header": {"competitions": [{"status": {"type": {"completed": True}}}]}
        }
        return response

    monkeypatch.setattr(client_mod, "PolymarketDataClient", _ExclusiveDataClient)
    monkeypatch.setattr(client_mod, "_fetch_recent_trades", read_tape)
    monkeypatch.setattr(nba_espn_helpers._SESSION, "get", espn_get)
    client = client_mod.PolymarketNbaPriceClient(
        game_types=("regular",), frequency_seconds=15, poll_interval_s=15
    )
    client.connect([])
    monkeypatch.setattr(client, "_discover_games", list)
    for n in range(games):
        state = client_mod._PriceGameState(
            game_id=str(n),
            home_tricode="BOS",
            away_tricode="MIA",
            game_date="2026-06-01",
            espn_game_id=str(n),
        )
        state.token_id, state.away_token_id = "home", "away"
        client._games[f"polymarket_nba:{n}"] = state
    retired: list[str] = []
    client.add_market_retire_listener(retired.append)
    client.add_market_retire_listener(retired.append)
    assert len(client._retire_listeners) == 1

    def end_after_one_sweep(_seconds: float) -> None:
        client._connected = False

    monkeypatch.setattr(client_mod.time, "sleep", end_after_one_sweep)
    list(client.stream_events())

    assert (tape_gate.passed, tape_gate.peak) == (games, NBA_TRADE_FETCH_MAX_WORKERS)
    assert (espn_gate.passed, espn_gate.peak) == (games, NBA_LIVE_COMPLETION_MAX_WORKERS)
    # Zero cross-thread sharing of any PolymarketDataClient / requests.Session instance.
    assert 1 <= _ExclusiveDataClient.connects <= NBA_TRADE_FETCH_MAX_WORKERS
    assert all(inst.peak_per_instance == 1 for inst in _ExclusiveDataClient.instances)
    # The game ESPN could not answer for stays live; the rest retire in game order.
    assert retired == [f"polymarket_nba:{n}" for n in range(1, games)]
    assert list(client._games) == ["polymarket_nba:0"]

    client.disconnect()
    assert _ExclusiveDataClient.disconnects == _ExclusiveDataClient.connects


def test_nba_price_client_disconnect_is_running_loop_and_reentrant_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    trigger_reentrant = [True]

    class _LifecycleClient:
        def __init__(self, label: str = "live", *, fail_disconnect: bool = False) -> None:
            self._label = label
            self._fail_disconnect = fail_disconnect

        async def connect(self) -> None:
            events.append(f"connect:{self._label}")
            if trigger_reentrant[0]:
                trigger_reentrant[0] = False
                # Re-entrant disconnect during connect() would deadlock if lock were held.
                feed.disconnect()

        async def disconnect(self) -> None:
            events.append(f"disconnect:{self._label}")
            if self._fail_disconnect:
                raise OSError("disconnect boom")

    monkeypatch.setattr(client_mod, "PolymarketDataClient", _LifecycleClient)
    feed = client_mod.PolymarketNbaPriceClient(game_types=("regular",), poll_interval_s=0)
    feed.connect([])

    # 1. Re-entrant disconnect() inside connect() neither deadlocks nor leaks the client.
    with pytest.raises(RuntimeError, match="not connected"):
        with feed._borrow_data_client():
            pass
    assert events == ["connect:live", "disconnect:live"]
    assert feed._data_client_pool.idle_count == 0

    # 2. disconnect() from inside a running asyncio event loop isolates per-client errors.
    events.clear()
    feed.connect([])
    feed._data_client_pool._idle.extend(
        [_LifecycleClient("bad", fail_disconnect=True), _LifecycleClient("good")]
    )

    async def _call_disconnect() -> None:
        feed.disconnect()

    asyncio.run(_call_disconnect())
    assert events == ["disconnect:bad", "disconnect:good"]
    assert not feed.is_connected
    assert feed._data_client_pool.idle_count == 0


def test_nba_price_client_tracks_new_games_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_gate = _Gate(NBA_TRADE_FETCH_MAX_WORKERS)

    def _fake_resolve(home: str, away: str, game_date: str) -> NbaTokenResolution:
        del away, game_date
        init_gate.enter()
        if home == "FAIL":
            raise RuntimeError("gamma down")
        return NbaTokenResolution(
            home_token_id=f"yes-{home}",
            away_token_id=f"no-{home}",
            tick_size="0.01",
            neg_risk=False,
            condition_id="0x" + "1" * 64,
            gamma_market_row={},
        )

    monkeypatch.setattr(client_mod, "resolve_home_token", _fake_resolve)
    monkeypatch.setattr(client_mod, "_fetch_espn_game_id", lambda *_a: "espn-1")

    feed = client_mod.PolymarketNbaPriceClient(game_types=("regular",), poll_interval_s=0)
    discovered = [
        NbaDiscoveredGame(
            game_id=f"g{i}",
            game_status=1,
            home_tricode="FAIL" if i == 1 else f"H{i}",
            away_tricode=f"A{i}",
            game_date="2026-06-01",
            espn_event_id=f"e{i}",
        )
        for i in range(NBA_TRADE_FETCH_MAX_WORKERS)
    ]
    feed._track_new_games(discovered)
    assert (init_gate.passed, init_gate.peak) == (
        NBA_TRADE_FETCH_MAX_WORKERS,
        NBA_TRADE_FETCH_MAX_WORKERS,
    )
    assert list(feed._games) == ["polymarket_nba:g0", "polymarket_nba:g2", "polymarket_nba:g3"]
