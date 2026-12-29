"""One live sweep reads every game's tape and ESPN completion concurrently, up to the cap."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest

from rivus.adapters.espn.market_data import helpers as nba_espn_helpers
from rivus.adapters.polymarket.game_markets import nba_price_client as client_mod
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

    def read_tape(*_: object) -> list[object]:
        tape_gate.enter()
        return []

    def espn_get(_url: str, *, params: dict[str, str], timeout: int) -> MagicMock:
        espn_gate.enter()
        if params["event"] == "0":
            raise ConnectionError("espn down for this game")
        response = MagicMock()
        response.json.return_value = {
            "header": {"competitions": [{"status": {"type": {"completed": True}}}]}
        }
        return response

    monkeypatch.setattr(client_mod, "_fetch_recent_trades", read_tape)
    monkeypatch.setattr(nba_espn_helpers._SESSION, "get", espn_get)
    client = client_mod.PolymarketNbaPriceClient(
        game_types=("regular",), frequency_seconds=15, poll_interval_s=15
    )
    monkeypatch.setattr(client, "_connected", True)
    monkeypatch.setattr(client, "_shared_data_client", MagicMock())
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

    def end_after_one_sweep(_seconds: float) -> None:
        client._connected = False

    monkeypatch.setattr(client_mod.time, "sleep", end_after_one_sweep)
    list(client.stream_events())

    assert (tape_gate.passed, tape_gate.peak) == (games, NBA_TRADE_FETCH_MAX_WORKERS)
    assert (espn_gate.passed, espn_gate.peak) == (games, NBA_LIVE_COMPLETION_MAX_WORKERS)
    # The game ESPN could not answer for stays live; the rest retire in game order.
    assert retired == [f"polymarket_nba:{n}" for n in range(1, games)]
    assert list(client._games) == ["polymarket_nba:0"]
