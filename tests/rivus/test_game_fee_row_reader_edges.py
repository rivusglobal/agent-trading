"""Retries, missing rows and the stored row of the game fee-row reader."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import game_fee_schedules_by_instrument as capture
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet

GAMES = [f"polymarket_sports:nfl-a{i}-b{i}-2026-09-01" for i in range(2)]
CONDITION = "0x" + "b" * 64


def _event(slug: str, rate: float) -> dict[str, Any]:
    return {
        "slug": slug,
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "conditionId": CONDITION,
                "feesEnabled": True,
                "feeType": "sports_fees_v3",
                "feeSchedule": {"rate": rate, "exponent": 1, "takerOnly": True, "rebateRate": 0},
            }
        ],
    }


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStorageBackend:
    local = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(capture, "get_storage_backend", lambda: local)
    return local


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr(capture.time, "sleep", waited.append)
    return waited


@pytest.mark.parametrize(("status", "calls", "waits"), [(503, 3, [1, 2]), (400, 1, [])])
def test_only_an_unavailable_venue_is_retried_with_backoff(
    backend: LocalStorageBackend, sleeps: list[float], status: int, calls: int, waits: list[int]
) -> None:
    seen: list[str] = []

    def get_json(url: str, params: Mapping[str, str]) -> list[Any]:
        seen.append(params["slug"])
        raise GameMarketFetchError("down", status=status)

    with pytest.raises(GameMarketFetchError):
        capture.game_fee_schedules_by_instrument(GAMES[:1], get_json)

    assert (len(seen), sleeps) == (calls, waits)


def test_a_third_attempt_that_answers_is_read(
    backend: LocalStorageBackend, sleeps: list[float]
) -> None:
    seen: list[str] = []

    def get_json(url: str, params: Mapping[str, str]) -> list[Any]:
        seen.append(params["slug"])
        if len(seen) < 3:
            raise GameMarketFetchError("down", status=503)
        return [_event(params["slug"], 0.05)]

    assert list(capture.game_fee_schedules_by_instrument(GAMES[:1], get_json)) == GAMES[:1]


@pytest.mark.parametrize("first", ["no_event", "no_moneyline", "no_key", "bad_value"])
def test_a_missing_row_does_not_hide_the_next_game(
    backend: LocalStorageBackend, first: str
) -> None:
    def get_json(url: str, params: Mapping[str, str]) -> list[Any]:
        event = _event(params["slug"], 0.05)
        if params["slug"] == GAMES[1].partition(":")[2]:
            return [event]
        if first == "no_event":
            return []
        if first == "no_moneyline":
            event["markets"] = []
        elif first == "no_key":
            del event["markets"][0]["feeType"]
        else:
            event["markets"][0]["feesEnabled"] = "yes"
        return [event]

    assert list(capture.game_fee_schedules_by_instrument(GAMES, get_json)) == GAMES[1:]


def test_a_stored_condition_keeps_its_row(backend: LocalStorageBackend) -> None:
    def venue_at(rate: float) -> JsonGet:
        def get_json(url: str, params: Mapping[str, str]) -> list[Any]:
            return [_event(params["slug"], rate)]

        return get_json

    first = capture.game_fee_schedules_by_instrument(GAMES[:1], venue_at(0.03))
    again = capture.game_fee_schedules_by_instrument(GAMES[:1], venue_at(0.05))

    assert again == first
    assert str(again[GAMES[0]].rate) == "0.03"
    rows = VenueFeeScheduleStore(backend).load_all()
    assert [str(row.rate) for row in rows] == ["0.03"]
    assert rows[0].captured_at.utcoffset() == timedelta(0)
    assert rows[0].source_host == capture.GAMMA_API_HOST
