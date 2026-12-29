"""Outcome and look-ahead tests for the ESPN NBA plus-minus fields (made-up games)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS,
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS,
    ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS,
)
from rivus.adapters.espn.nba_pbp_features import NbaPbpFeatureSnapshot, parse_nba_pbp_features
from rivus.adapters.espn.nba_pbp_features_job import EspnNbaPbpFeaturesPorts
from rivus.adapters.espn.nba_plus_minus import (
    NbaBoxLine,
    NbaPlayedGame,
    previous_starter_plus_minus,
)
from rivus.adapters.espn.nba_plus_minus_job import run_espn_nba_plus_minus_job
from rivus.adapters.espn.nba_plus_minus_source import SOURCE, nba_plus_minus_field_definitions
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.types import CarryRoute
from tests.adapters.espn.test_nba_pbp_features import _InMemoryCoverageLedger
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
HOME = ("h1", "h2", "h3", "h4", "h5")
AWAY = ("a1", "a2", "a3", "a4", "a5")


def _play(
    second: int,
    type_text: str,
    score: tuple[int, int],
    *,
    who: tuple[str, ...] = (),
    points: int = 0,
) -> EspnPlay:
    return cast(
        EspnPlay,
        {
            "period": {"number": 1},
            "clock": {"displayValue": "10:00"},
            "type": {"text": type_text},
            "text": "",
            "team": {"id": "29" if who[0].startswith("a") else "5"},
            "participants": [{"athlete": {"id": pid}} for pid in who],
            "shootingPlay": points > 0,
            "scoringPlay": points > 0,
            "pointsAttempted": points,
            "scoreValue": points,
            "homeScore": score[0],
            "awayScore": score[1],
            "wallclock": f"2025-11-16T00:10:{second:02d}Z",
        },
    )


_PLAYS = [
    _play(0, "Jump Shot", (2, 0), who=("h1",), points=2),
    _play(1, "Shooting Foul", (2, 0), who=("a1",)),
    _play(2, "Substitution", (2, 0), who=("h6", "h5")),
    _play(3, "Free Throw - 1 of 1", (3, 0), who=("h1",), points=1),
    _play(4, "Jump Shot", (3, 3), who=("a2",), points=3),
    _play(5, "Jump Shot", (5, 3), who=("h6",), points=2),
]


def _box_block(team_id: str, abbr: str, lines: Mapping[str, int]) -> dict[str, object]:
    starters = HOME if abbr == "CLE" else AWAY
    return {
        "team": {"id": team_id, "abbreviation": abbr},
        "statistics": [
            {
                "keys": ["minutes", "plusMinus"],
                "athletes": [
                    {
                        "athlete": {"id": pid},
                        "starter": pid in starters,
                        "stats": ["20", f"{value:+d}"],
                    }
                    for pid, value in lines.items()
                ],
            }
        ],
    }


def _summary(home_pm: int, away_pm: int) -> EspnSummary:
    competitors = [
        {"homeAway": side, "team": {"id": tid, "abbreviation": abbr}}
        for side, tid, abbr in (("home", "5", "CLE"), ("away", "29", "MEM"))
    ]
    status = {"type": {"completed": True}}
    return cast(
        EspnSummary,
        {
            "header": {"competitions": [{"status": status, "competitors": competitors}]},
            "boxscore": {
                "players": [
                    _box_block("5", "CLE", {pid: home_pm for pid in HOME}),
                    _box_block("29", "MEM", {pid: away_pm for pid in AWAY}),
                ]
            },
            "plays": _PLAYS,
        },
    )


def test_on_court_mean_credits_free_throw_to_the_lineup_at_the_foul() -> None:
    last = parse_nba_pbp_features(_summary(0, 0))[-1]
    # h1-h4: +2 +1 -3 +2 = 2; h6 came on before the free throw but after the foul: -3 +2 = -1.
    assert_allclose(last.home_on_court_plus_minus, (2 * 4 - 1) / 5)
    assert_allclose(last.away_on_court_plus_minus, -2.0)


def _on_court_series(
    snapshots: Sequence[NbaPbpFeatureSnapshot],
) -> list[tuple[datetime, float, float]]:
    return [
        (snap.timestamp, snap.home_on_court_plus_minus, snap.away_on_court_plus_minus)
        for snap in snapshots
    ]


def test_on_court_mean_never_reads_the_box_score_or_later_plays() -> None:
    full = _on_court_series(parse_nba_pbp_features(_summary(0, 0)))
    assert _on_court_series(parse_nba_pbp_features(_summary(40, -40))) == full
    prefix = dict(_summary(0, 0))
    prefix["plays"] = _PLAYS[:3]
    assert _on_court_series(parse_nba_pbp_features(cast(EspnSummary, prefix))) == full[:3]


def _game(day: int, plus_minus: int) -> NbaPlayedGame:
    return NbaPlayedGame(
        tipoff_utc=datetime(2025, 11, day, tzinfo=UTC),
        lines=tuple(NbaBoxLine("CLE", pid, True, plus_minus) for pid in HOME),
    )


def test_previous_starter_mean_uses_last_ten_games_and_needs_five() -> None:
    games = [_game(day, day) for day in range(12, 0, -1)]
    value = previous_starter_plus_minus("CLE", previous_game=games[0], season_games=games)
    assert_allclose(value, sum(range(3, 13)) / 10)
    four = previous_starter_plus_minus("CLE", previous_game=games[0], season_games=games[:4])
    assert math.isnan(four)


def _event(day: date, status: str) -> dict[str, JsonValue]:
    done = status == "post"
    kind: dict[str, JsonValue] = {
        "state": status,
        "name": "STATUS_FINAL" if done else "STATUS_IN_PROGRESS",
        "completed": done,
    }
    tipoff = f"{day.isoformat()}T23:00Z"
    return {
        "id": f"4018{day:%m%d}",
        "date": tipoff,
        "season": {"type": 2, "year": 2026},
        "status": {"type": kind},
        "competitions": [
            {
                "date": tipoff,
                "type": {"abbreviation": "STD"},
                "status": {"type": kind},
                "competitors": [
                    {
                        "homeAway": side,
                        "score": "100" if done else "0",
                        "team": {"id": tid, "abbreviation": abbr, "shortDisplayName": abbr},
                    }
                    for side, tid, abbr in (("home", "5", "CLE"), ("away", "29", "MEM"))
                ],
            }
        ],
    }


def _run_job(
    tmp_path: Path, days: Mapping[date, str], target: date
) -> tuple[FieldStore, tuple[str, ...], str]:
    """One game per day; game n has home box plus-minus n, and the target's is 40."""
    events = {day: _event(day, status) for day, status in days.items()}
    numbers = {str(events[day]["id"]): n for n, day in enumerate(sorted(days), 1)}
    target_id = str(events[target]["id"])

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue]:
        day = datetime.strptime(params["dates"], "%Y%m%d").date()
        return {"events": [events[day]] if day in events else []}

    def fetch(event_id: str) -> EspnSummary:
        value = 40 if event_id == target_id else numbers[event_id]
        return _summary(value, -value)

    ports = EspnNbaPbpFeaturesPorts(
        get_json=get_json,
        fetch_summary=fetch,
        load_cached_summary=lambda _slug, _event_id: None,
        store_cached_summary=lambda _slug, _summary_: None,
        sleep=lambda _s: None,
    )
    store = FieldStore(
        {d.name: d for d in nba_plus_minus_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend())),
        instruments=["nba"],
        start=target,
        end=target,
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    result = run_espn_nba_plus_minus_job(scope=scope, ports=ports)
    instrument = f"polymarket_sports:nba-mem-cle-{target.isoformat()}"
    return store, result.games_unsettled_prior_skipped, instrument


@pytest.fixture(autouse=True)
def _ledger_and_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _InMemoryCoverageLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    monkeypatch.setattr(source_registry, "_sources", {SOURCE.client: SOURCE})


def test_job_stamps_pregame_value_from_earlier_games_only(tmp_path: Path) -> None:
    target = date(2025, 11, 10)
    days = {target - timedelta(days=n): "post" for n in range(0, 12, 2)}
    days[target + timedelta(days=2)] = "post"
    store, unsettled, instrument = _run_job(tmp_path, days, target)

    assert unsettled == ()
    (row,) = store.read_stored(instrument, ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS)
    assert row.timestamp == datetime(2025, 11, 10, 20, tzinfo=UTC)
    assert_allclose(row.value, (1 + 2 + 3 + 4 + 5) / 5)
    for name in (ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS):
        assert store.series_exists(name, instrument)


def test_job_skips_pregame_value_while_a_prior_game_is_unsettled(tmp_path: Path) -> None:
    target = date(2025, 11, 10)
    days = {target - timedelta(days=n): "post" for n in range(0, 12, 2)}
    days[target - timedelta(days=2)] = "in"
    store, unsettled, instrument = _run_job(tmp_path, days, target)

    assert unsettled == (instrument,)
    assert not store.series_exists(ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS, instrument)
    assert store.series_exists(ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, instrument)
