"""A game's fee schedule is read from its own Gamma moneyline row."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import game_fee_schedules_by_instrument as capture
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError

GAMES = [f"polymarket_sports:nfl-a{i}-b{i}-2026-09-01" for i in range(2)]


def _event(slug: str, rate: float) -> dict[str, Any]:
    return {
        "slug": slug,
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "conditionId": "0x" + "b" * 64,
                "feesEnabled": True,
                "feeType": "sports_fees_v3",
                "feeSchedule": {"rate": rate, "exponent": 1, "takerOnly": True, "rebateRate": 0},
            }
        ],
    }


def test_the_schedule_comes_from_the_games_own_market_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(capture, "get_storage_backend", lambda: backend)
    listed = GAMES[0].partition(":")[2]

    def get_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        return [_event(listed, 0.05)] if params["slug"] == listed else []

    found = capture.game_fee_schedules_by_instrument(GAMES, get_json)

    assert {i: str(s.rate) for i, s in found.items()} == {GAMES[0]: "0.05"}
    assert str(VenueFeeScheduleStore(backend).load_latest()["0x" + "b" * 64].rate) == "0.05"


def test_a_venue_outage_fails_instead_of_reading_as_a_missing_row() -> None:
    def get_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        raise GameMarketFetchError("HTTP 400", status=400)

    with pytest.raises(GameMarketFetchError):
        capture.game_fee_schedules_by_instrument(GAMES[:1], get_json)


def test_a_malformed_fee_row_reads_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        capture, "get_storage_backend", lambda: LocalStorageBackend(root_dir=tmp_path)
    )
    slug = GAMES[0].partition(":")[2]
    event = _event(slug, 0.05)
    del event["markets"][0]["feesEnabled"]

    def get_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        return [event]

    assert capture.game_fee_schedules_by_instrument(GAMES[:1], get_json) == {}
