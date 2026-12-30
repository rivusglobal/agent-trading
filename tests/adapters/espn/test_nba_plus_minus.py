"""Outcome and look-ahead tests for the ESPN NBA plus-minus fields (made-up games)."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PLUS_MINUS,
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS,
    ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS,
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS,
    ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS,
    ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES,
)
from rivus.adapters.espn.errors import EspnNbaPlusMinusError
from rivus.adapters.espn.nba_pbp_features import NbaPbpFeatureSnapshot, parse_nba_pbp_features
from rivus.adapters.espn.nba_pbp_features_job import EspnNbaPbpFeaturesPorts
from rivus.adapters.espn.nba_plus_minus import (
    NbaBoxLine,
    NbaPlayedGame,
    parse_box_lines,
    previous_starter_plus_minus,
)
from rivus.adapters.espn.nba_plus_minus_job import run_espn_nba_plus_minus_job
from rivus.adapters.espn.nba_plus_minus_source import SOURCE, nba_plus_minus_field_definitions
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.prediction_markets.game_market.constant import GAMMA_BASE_URL
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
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


@dataclass(frozen=True)
class _TeamSpec:
    team_id: str
    abbr: str
    short_name: str


_CLE = _TeamSpec("5", "CLE", "Cavaliers")
_MEM = _TeamSpec("29", "MEM", "Grizzlies")
_CHI = _TeamSpec("4", "CHI", "Bulls")
_ATL = _TeamSpec("1", "ATL", "Hawks")
_BOS = _TeamSpec("2", "BOS", "Celtics")
_DAL = _TeamSpec("6", "DAL", "Mavericks")


@dataclass(frozen=True)
class _EventOpts:
    tipoff_iso: str | None = None
    season_type: int = 2
    season_year: int = 2026
    home: _TeamSpec = _CLE
    away: _TeamSpec = _MEM
    event_id: str | None = None


def _event(day: date, status: str, opts: _EventOpts | None = None) -> dict[str, JsonValue]:
    cfg = opts or _EventOpts()
    done = status == "post"
    kind: dict[str, JsonValue] = {
        "state": status,
        "name": "STATUS_FINAL" if done else "STATUS_IN_PROGRESS",
        "completed": done,
    }
    tipoff = cfg.tipoff_iso or f"{day.isoformat()}T23:00Z"
    resolved_id = cfg.event_id or f"4018{cfg.season_type}{day:%m%d}"
    return {
        "id": resolved_id,
        "date": tipoff,
        "season": {"type": cfg.season_type, "year": cfg.season_year},
        "status": {"type": kind},
        "competitions": [
            {
                "id": resolved_id,
                "date": tipoff,
                "type": {"abbreviation": "STD"},
                "status": {"type": kind},
                "competitors": [
                    {
                        "homeAway": side,
                        "score": "100" if done else "0",
                        "team": {
                            "id": team.team_id,
                            "abbreviation": team.abbr,
                            "shortDisplayName": team.short_name,
                        },
                    }
                    for side, team in (("home", cfg.home), ("away", cfg.away))
                ],
            }
        ],
    }


def _gamma_event(
    slug: str, team_names: tuple[str, ...] | None, end_date: str
) -> dict[str, JsonValue]:
    teams: list[JsonValue] | None = (
        None if team_names is None else [{"name": name} for name in team_names]
    )
    return {
        "id": f"gamma-{slug}",
        "slug": slug,
        "endDate": end_date,
        "teams": teams,
    }


def _stub_get_json(
    events_by_day: Mapping[date, Sequence[dict[str, JsonValue]]],
    gamma_events: Sequence[dict[str, JsonValue]] = (),
):
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url == f"{GAMMA_BASE_URL}/sports":
            return [{"sport": "nba", "primaryTagId": 745}]
        if url == f"{GAMMA_BASE_URL}/events":
            offset = int(params.get("offset", "0"))
            return list(gamma_events) if offset == 0 else []
        day = datetime.strptime(params["dates"], "%Y%m%d").date()
        return {"events": list(events_by_day.get(day, ()))}

    return get_json


def _run_job(
    tmp_path: Path, days: Mapping[date, str], target: date
) -> tuple[FieldStore, tuple[str, ...], str]:
    """One game per day; game n has home box plus-minus n, and the target's is 40."""
    events = {day: _event(day, status) for day, status in days.items()}
    numbers = {str(events[day]["id"]): n for n, day in enumerate(sorted(days), 1)}
    target_id = str(events[target]["id"])

    def fetch(event_id: str) -> EspnSummary:
        value = 40 if event_id == target_id else numbers[event_id]
        return _summary(value, -value)

    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({day: [ev] for day, ev in events.items()}),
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


def _two_team_boxscore(
    home_keys: list[str],
    home_athletes: list[dict[str, object]],
    away_athletes: list[dict[str, object]] | None = None,
) -> Mapping[str, object]:
    away = away_athletes if away_athletes is not None else []
    return {
        "boxscore": {
            "players": [
                {
                    "team": {"id": "4", "abbreviation": "CHI"},
                    "statistics": [{"keys": home_keys, "athletes": home_athletes}],
                },
                {
                    "team": {"id": "11", "abbreviation": "IND"},
                    "statistics": [{"keys": ["minutes", "plusMinus"], "athletes": away}],
                },
            ]
        }
    }


def test_parse_box_lines_skips_unlinked_and_non_playing_entries() -> None:
    keys = [
        "minutes",
        "points",
        "fieldGoalsMade-fieldGoalsAttempted",
        "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
        "freeThrowsMade-freeThrowsAttempted",
        "rebounds",
        "assists",
        "turnovers",
        "steals",
        "blocks",
        "offensiveRebounds",
        "defensiveRebounds",
        "fouls",
        "plusMinus",
    ]
    summary = _two_team_boxscore(
        keys,
        [
            {
                "athlete": {"id": "4711294", "shortName": "M. Buzelis"},
                "starter": True,
                "didNotPlay": False,
                "stats": [
                    "34",
                    "8",
                    "3-9",
                    "2-5",
                    "0-2",
                    "11",
                    "2",
                    "3",
                    "1",
                    "3",
                    "4",
                    "7",
                    "0",
                    "-12",
                ],
            },
            {
                "active": False,
                "athlete": {"links": [], "shortName": "Olbrich"},
                "starter": False,
                "didNotPlay": False,
                "reason": "COACH'S DECISION",
                "ejected": False,
                "stats": [
                    "--",
                    "0",
                    "0-0",
                    "0-0",
                    "0-0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                ],
            },
            {
                "athlete": {"id": "4683024"},
                "starter": False,
                "didNotPlay": False,
                "stats": [
                    "--",
                    "0",
                    "0-0",
                    "0-0",
                    "0-0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                ],
            },
            {
                "athlete": {"id": "5105553"},
                "starter": False,
                "didNotPlay": True,
                "stats": [
                    "5",
                    "0",
                    "0-0",
                    "0-0",
                    "0-0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "+3",
                ],
            },
            {
                "athlete": {"id": "4395626"},
                "starter": False,
                "didNotPlay": False,
                "stats": [
                    "12",
                    "4",
                    "2-3",
                    "0-0",
                    "0-0",
                    "1",
                    "1",
                    "0",
                    "0",
                    "0",
                    "0",
                    "1",
                    "0",
                    "--",
                ],
            },
            {
                "athlete": {"links": [], "shortName": "Unlinked"},
                "starter": False,
                "didNotPlay": False,
                "stats": [
                    "11",
                    "2",
                    "1-3",
                    "0-1",
                    "0-0",
                    "3",
                    "0",
                    "1",
                    "0",
                    "0",
                    "0",
                    "3",
                    "2",
                    "+15",
                ],
            },
            {
                "athlete": {"id": "4432872"},
                "starter": False,
                "didNotPlay": False,
                "stats": [
                    "0",
                    "0",
                    "0-0",
                    "0-0",
                    "0-0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                    "-2",
                ],
            },
        ],
        away_athletes=[
            {
                "athlete": {"id": "3149673"},
                "starter": True,
                "didNotPlay": False,
                "stats": ["36", "+22"],
            },
            {"athlete": {"id": "4065673"}, "starter": False, "didNotPlay": True, "stats": []},
        ],
    )

    lines = parse_box_lines(summary, "nba-chi-ind-2025-11-29")
    assert lines == (
        NbaBoxLine(team_tricode="CHI", athlete_id="4711294", starter=True, plus_minus=-12),
        NbaBoxLine(team_tricode="CHI", athlete_id="4432872", starter=False, plus_minus=-2),
        NbaBoxLine(team_tricode="IND", athlete_id="3149673", starter=True, plus_minus=22),
    )


def test_parse_box_lines_does_not_fabricate_zeros_for_unrecorded_play_in_boxscore() -> None:
    placeholder_starters = [
        {"athlete": {"id": pid}, "starter": True, "didNotPlay": False, "stats": ["--", "0"]}
        for pid in HOME
    ]
    summary = _two_team_boxscore(["minutes", "plusMinus"], placeholder_starters)
    lines = parse_box_lines(summary, "nba-cha-ind-2021-05-18")
    assert lines == ()
    played = NbaPlayedGame(tipoff_utc=datetime(2021, 5, 18, 22, 30, tzinfo=UTC), lines=lines)
    assert math.isnan(
        previous_starter_plus_minus("CHI", previous_game=played, season_games=[played])
    )


@pytest.mark.parametrize(
    "summary",
    [
        _two_team_boxscore(
            ["minutes", "plusMinus"],
            [{"athlete": {"id": "1"}, "starter": True, "stats": ["20", "N/A"]}],
        ),
        _two_team_boxscore(
            ["minutes", "plusMinus"],
            [{"athlete": {"id": "1"}, "starter": True, "stats": ["20"]}],
        ),
        {
            "boxscore": {
                "players": [
                    {"team": {"id": "4"}, "statistics": []},
                    {"team": {"id": "11", "abbreviation": "IND"}, "statistics": []},
                ]
            }
        },
        {
            "boxscore": {
                "players": [
                    {"team": {"id": "4", "abbreviation": "CHI"}, "statistics": [{"athletes": []}]},
                    {"team": {"id": "11", "abbreviation": "IND"}, "statistics": []},
                ]
            }
        },
    ],
)
def test_parse_box_lines_rejects_malformed_rows_loudly(summary: Mapping[str, object]) -> None:
    with pytest.raises(EspnNbaPlusMinusError):
        parse_box_lines(summary, "malformed-game")


def _summary_for_teams(
    event_id: str,
    teams: tuple[_TeamSpec, _TeamSpec],
    plus_minus: tuple[int, int],
    *,
    plays: Sequence[EspnPlay] | None = None,
) -> EspnSummary:
    home, away = teams
    home_pm, away_pm = plus_minus
    competitors = [
        {"homeAway": "home", "team": {"id": home.team_id, "abbreviation": home.abbr}},
        {"homeAway": "away", "team": {"id": away.team_id, "abbreviation": away.abbr}},
    ]
    status = {"type": {"completed": True}}
    resolved_plays = (
        list(plays)
        if plays is not None
        else [
            cast(
                EspnPlay,
                {
                    **play,
                    "team": {
                        "id": away.team_id
                        if play["participants"][0]["athlete"]["id"].startswith("a")
                        else home.team_id
                    },
                },
            )
            for play in _PLAYS
        ]
    )
    return cast(
        EspnSummary,
        {
            "header": {
                "id": event_id,
                "competitions": [{"id": event_id, "status": status, "competitors": competitors}],
            },
            "boxscore": {
                "players": [
                    {
                        "team": {"id": home.team_id, "abbreviation": home.abbr},
                        "statistics": [
                            {
                                "keys": ["minutes", "plusMinus"],
                                "athletes": [
                                    {
                                        "athlete": {"id": pid},
                                        "starter": True,
                                        "stats": ["20", f"{home_pm:+d}"],
                                    }
                                    for pid in HOME
                                ],
                            }
                        ],
                    },
                    {
                        "team": {"id": away.team_id, "abbreviation": away.abbr},
                        "statistics": [
                            {
                                "keys": ["minutes", "plusMinus"],
                                "athletes": [
                                    {
                                        "athlete": {"id": pid},
                                        "starter": True,
                                        "stats": ["20", f"{away_pm:+d}"],
                                    }
                                    for pid in AWAY
                                ],
                            }
                        ],
                    },
                ]
            },
            "plays": resolved_plays,
        },
    )


def _new_scope(
    tmp_path: Path,
    start: date,
    end: date,
    *,
    instruments: Sequence[str] = ("nba",),
) -> FieldJobScope:
    store = FieldStore(
        {d.name: d for d in nba_plus_minus_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    return FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=list(instruments),
        start=start,
        end=end,
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )


def test_job_resolves_utc_shifted_polymarket_slug_and_avoids_orphan_et_slug(
    tmp_path: Path,
) -> None:
    """An evening ET 2025-10-27 game listed as UTC 2025-10-28 on Gamma writes under 2025-10-28."""
    et_day = date(2025, 10, 27)
    utc_day = date(2025, 10, 28)
    event_id = "401809970"
    espn_event = _event(
        et_day,
        "post",
        _EventOpts(tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id=event_id),
    )
    gamma = [_gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z")]
    summary = _summary_for_teams(event_id, (_CHI, _ATL), (6, -6))
    stored_summaries: list[str] = []
    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({et_day: [espn_event]}, gamma),
        fetch_summary=lambda _eid: summary,
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda slug, _s: stored_summaries.append(slug),
        sleep=lambda _s: None,
    )

    et_scope = _new_scope(tmp_path / "et_only", et_day, et_day)
    et_result = run_espn_nba_plus_minus_job(scope=et_scope, ports=ports)
    assert et_result.targets_discovered == 0
    assert et_result.games_ingested == ()
    assert not et_scope.store.series_exists(
        ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, "polymarket_sports:nba-atl-chi-2025-10-27"
    )

    utc_scope = _new_scope(tmp_path / "utc_day", utc_day, utc_day)
    utc_result = run_espn_nba_plus_minus_job(scope=utc_scope, ports=ports)
    expected_id = "polymarket_sports:nba-atl-chi-2025-10-28"
    assert utc_result.games_ingested == (expected_id,)
    assert stored_summaries == ["nba-atl-chi-2025-10-28"]
    for field_name in ESPN_NBA_PLUS_MINUS_FIELD_NAMES:
        assert utc_scope.store.series_exists(field_name, expected_id)
        row = utc_scope.catalog.get_availability(
            field_name, expected_id, CLIENT_ESPN_NBA_PLUS_MINUS
        )
        assert row is not None and row.status is AvailabilityStatus.CACHED
    assert not utc_scope.store.series_exists(
        ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, "polymarket_sports:nba-atl-chi-2025-10-27"
    )


def test_job_falls_back_to_et_slug_for_pre_polymarket_unmatched_games(tmp_path: Path) -> None:
    """Pre-Polymarket counted games use ET slugs while unmatched preseason games stay excluded."""
    day = date(2022, 10, 25)
    reg_event = _event(
        day, "post", _EventOpts(season_type=2, season_year=2023, event_id="401468101")
    )
    pre_event = _event(
        day,
        "post",
        _EventOpts(
            season_type=1,
            season_year=2023,
            home=_CHI,
            away=_ATL,
            event_id="401468099",
        ),
    )
    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({day: [reg_event, pre_event]}, gamma_events=()),
        fetch_summary=lambda _eid: _summary(4, -4),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    scope = _new_scope(tmp_path, day, day)
    result = run_espn_nba_plus_minus_job(scope=scope, ports=ports)
    expected_id = "polymarket_sports:nba-mem-cle-2022-10-25"
    assert result.games_ingested == (expected_id,)
    for field_name in ESPN_NBA_PLUS_MINUS_FIELD_NAMES:
        assert scope.store.series_exists(field_name, expected_id)
        row = scope.catalog.get_availability(field_name, expected_id, CLIENT_ESPN_NBA_PLUS_MINUS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
    assert not scope.store.series_exists(
        ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, "polymarket_sports:nba-atl-chi-2022-10-25"
    )


def test_preseason_gamma_target_writes_all_catalog_rows_without_polluting_regular_priors(
    tmp_path: Path,
) -> None:
    """Gamma-matched preseason games stamp all 4 fields and never enter regular-season priors."""
    pre_no_plays_day = date(2026, 10, 13)
    pre_day = date(2026, 10, 16)
    reg_days = [date(2026, 10, 20) + timedelta(days=2 * i) for i in range(5)]
    target_day = date(2026, 11, 1)

    events_by_day: dict[date, list[dict[str, JsonValue]]] = {
        pre_no_plays_day: [
            _event(
                pre_no_plays_day,
                "post",
                _EventOpts(season_type=1, season_year=2027, event_id="401900013"),
            )
        ],
        pre_day: [
            _event(
                pre_day,
                "post",
                _EventOpts(season_type=1, season_year=2027, event_id="401900016"),
            )
        ],
        target_day: [
            _event(
                target_day,
                "post",
                _EventOpts(season_type=2, season_year=2027, event_id="401900099"),
            )
        ],
    }
    summaries_by_id: dict[str, EspnSummary] = {
        "401900013": _summary_for_teams("401900013", (_CLE, _MEM), (90, -90), plays=[]),
        "401900016": _summary_for_teams("401900016", (_CLE, _MEM), (80, -80)),
        "401900099": _summary_for_teams("401900099", (_CLE, _MEM), (40, -40)),
    }
    for idx, day in enumerate(reg_days, start=1):
        eid = f"40190002{idx}"
        events_by_day[day] = [
            _event(day, "post", _EventOpts(season_type=2, season_year=2027, event_id=eid))
        ]
        summaries_by_id[eid] = _summary_for_teams(eid, (_CLE, _MEM), (idx, -idx))

    gamma = [
        _gamma_event(
            f"nba-mem-cle-{pre_no_plays_day.isoformat()}",
            ("Grizzlies", "Cavaliers"),
            "2026-10-14T04:00:00Z",
        ),
        _gamma_event(
            f"nba-mem-cle-{pre_day.isoformat()}",
            ("Grizzlies", "Cavaliers"),
            "2026-10-17T04:00:00Z",
        ),
        _gamma_event(
            f"nba-mem-cle-{target_day.isoformat()}",
            ("Grizzlies", "Cavaliers"),
            "2026-11-02T04:00:00Z",
        ),
    ]
    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json(events_by_day, gamma),
        fetch_summary=lambda eid: summaries_by_id[eid],
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )

    pre_scope = _new_scope(tmp_path / "pre", pre_no_plays_day, pre_day)
    pre_result = run_espn_nba_plus_minus_job(scope=pre_scope, ports=ports)
    pre_id = f"polymarket_sports:nba-mem-cle-{pre_day.isoformat()}"
    pre_no_plays_id = f"polymarket_sports:nba-mem-cle-{pre_no_plays_day.isoformat()}"
    assert pre_result.games_ingested == (pre_no_plays_id, pre_id)
    assert pre_result.games_without_play_times == (pre_no_plays_id,)

    for field_name in ESPN_NBA_PLUS_MINUS_FIELD_NAMES:
        row = pre_scope.catalog.get_availability(field_name, pre_id, CLIENT_ESPN_NBA_PLUS_MINUS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
        assert pre_scope.store.series_exists(field_name, pre_id)
    for field_name in ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES:
        (obs,) = pre_scope.store.read_stored(pre_id, field_name)
        assert obs.timestamp == datetime(2026, 10, 16, 20, tzinfo=UTC)
        assert math.isnan(obs.value)

    for field_name in ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES:
        row = pre_scope.catalog.get_availability(
            field_name, pre_no_plays_id, CLIENT_ESPN_NBA_PLUS_MINUS
        )
        assert row is not None and row.status is AvailabilityStatus.UNAVAILABLE
        assert not pre_scope.store.series_exists(field_name, pre_no_plays_id)
    for field_name in ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES:
        row = pre_scope.catalog.get_availability(
            field_name, pre_no_plays_id, CLIENT_ESPN_NBA_PLUS_MINUS
        )
        assert row is not None and row.status is AvailabilityStatus.CACHED

    reg_scope = _new_scope(tmp_path / "reg", target_day, target_day)
    reg_result = run_espn_nba_plus_minus_job(scope=reg_scope, ports=ports)
    reg_id = f"polymarket_sports:nba-mem-cle-{target_day.isoformat()}"
    assert reg_result.games_ingested == (reg_id,)
    (home_prev,) = reg_scope.store.read_stored(reg_id, ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS)
    (away_prev,) = reg_scope.store.read_stored(reg_id, ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS)
    # Only the 5 regular-season games (+1..+5) count; +80/+90 preseason games are excluded.
    assert_allclose(home_prev.value, 3.0)
    assert_allclose(away_prev.value, -3.0)


def test_job_reuses_polymarket_summary_cache_without_duplicate_fetches(tmp_path: Path) -> None:
    """UTC-shifted target and prior lookups hit the existing Polymarket summary cache blob."""
    et_day = date(2025, 10, 27)
    utc_day = date(2025, 10, 28)
    shifted_id = "401809970"
    prior_days = [date(2025, 10, 29) + timedelta(days=2 * i) for i in range(4)]
    later_day = date(2025, 11, 12)

    events_by_day: dict[date, list[dict[str, JsonValue]]] = {
        et_day: [
            _event(
                et_day,
                "post",
                _EventOpts(
                    tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id=shifted_id
                ),
            )
        ],
        later_day: [
            _event(later_day, "post", _EventOpts(home=_CHI, away=_ATL, event_id="401810099"))
        ],
    }
    cache: dict[str, EspnSummary] = {
        "nba-atl-chi-2025-10-28": _summary_for_teams(shifted_id, (_CHI, _ATL), (10, -10)),
        "nba-atl-chi-2025-11-12": _summary_for_teams("401810099", (_CHI, _ATL), (99, -99)),
    }
    for idx, day in enumerate(prior_days, start=1):
        eid = f"40180998{idx}"
        events_by_day[day] = [_event(day, "post", _EventOpts(home=_CHI, away=_ATL, event_id=eid))]
        cache[f"nba-atl-chi-{day.isoformat()}"] = _summary_for_teams(eid, (_CHI, _ATL), (idx, -idx))

    gamma = [
        _gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z"),
        _gamma_event("nba-atl-chi-2025-11-12", ("Hawks", "Bulls"), "2025-11-13T04:00:00Z"),
    ]
    fetched_ids: list[str] = []
    stored_slugs: list[str] = []

    def fetch(eid: str) -> EspnSummary:
        fetched_ids.append(eid)
        raise AssertionError(f"unexpected HTTP summary fetch for {eid}")

    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json(events_by_day, gamma),
        fetch_summary=fetch,
        load_cached_summary=lambda slug, _eid: cache.get(slug),
        store_cached_summary=lambda slug, _s: stored_slugs.append(slug),
        sleep=lambda _s: None,
    )

    utc_scope = _new_scope(tmp_path / "utc", utc_day, utc_day)
    utc_result = run_espn_nba_plus_minus_job(scope=utc_scope, ports=ports)
    assert utc_result.games_ingested == ("polymarket_sports:nba-atl-chi-2025-10-28",)

    later_scope = _new_scope(tmp_path / "later", later_day, later_day)
    later_result = run_espn_nba_plus_minus_job(scope=later_scope, ports=ports)
    assert later_result.games_ingested == ("polymarket_sports:nba-atl-chi-2025-11-12",)
    (home_prev,) = later_scope.store.read_stored(
        "polymarket_sports:nba-atl-chi-2025-11-12", ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS
    )
    assert_allclose(home_prev.value, (10 + 1 + 2 + 3 + 4) / 5)
    assert fetched_ids == []
    assert stored_slugs == []


def test_prior_alternate_cache_lookup_does_not_collide_on_back_to_back_matchup(
    tmp_path: Path,
) -> None:
    """Back-to-back UTC/ET collisions verify event_id, avoid clobber, and compute exact priors."""
    day1 = date(2025, 10, 27)
    day2 = date(2025, 10, 28)
    prior_days = [date(2025, 10, 30), date(2025, 11, 1), date(2025, 11, 3)]
    target_day = date(2025, 11, 5)

    events_by_day: dict[date, list[dict[str, JsonValue]]] = {
        day1: [
            _event(
                day1,
                "post",
                _EventOpts(
                    tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id="401809971"
                ),
            )
        ],
        day2: [
            _event(
                day2,
                "post",
                _EventOpts(
                    tipoff_iso="2025-10-29T00:00Z", home=_CHI, away=_ATL, event_id="401809972"
                ),
            )
        ],
        target_day: [
            _event(target_day, "post", _EventOpts(home=_CHI, away=_ATL, event_id="401809999"))
        ],
    }
    day1_summary = _summary_for_teams("401809971", (_CHI, _ATL), (10, -10))
    day2_summary = _summary_for_teams("401809972", (_CHI, _ATL), (20, -20))
    cache: dict[str, EspnSummary] = {
        "nba-atl-chi-2025-10-28": day1_summary,
        "nba-atl-chi-2025-10-29": day2_summary,
        "nba-atl-chi-2025-11-05": _summary_for_teams("401809999", (_CHI, _ATL), (0, 0)),
    }
    for idx, day in enumerate(prior_days, start=1):
        eid = f"40180998{idx}"
        events_by_day[day] = [_event(day, "post", _EventOpts(home=_CHI, away=_ATL, event_id=eid))]
        cache[f"nba-atl-chi-{day.isoformat()}"] = _summary_for_teams(eid, (_CHI, _ATL), (idx, -idx))

    fetched: list[str] = []
    stored_slugs: list[str] = []

    def fetch(eid: str) -> EspnSummary:
        fetched.append(eid)
        raise AssertionError(f"unexpected HTTP fetch for {eid}")

    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json(events_by_day, gamma_events=()),
        fetch_summary=fetch,
        load_cached_summary=lambda slug, _eid: cache.get(slug),
        store_cached_summary=lambda slug, s: (
            stored_slugs.append(slug),
            cache.__setitem__(slug, s),
        ),
        sleep=lambda _s: None,
    )
    scope = _new_scope(tmp_path / "both_cached", target_day, target_day)
    run_espn_nba_plus_minus_job(scope=scope, ports=ports)
    assert fetched == []
    assert stored_slugs == []
    (home_prev,) = scope.store.read_stored(
        "polymarket_sports:nba-atl-chi-2025-11-05", ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS
    )
    assert_allclose(home_prev.value, (10 + 20 + 1 + 2 + 3) / 5)

    cache_no_day2: dict[str, EspnSummary] = {
        k: v for k, v in cache.items() if k != "nba-atl-chi-2025-10-29"
    }
    cache_no_day2["nba-atl-chi-2025-10-27"] = _summary(999, -999)
    fetched2: list[str] = []
    stored2: list[str] = []

    def fetch2(eid: str) -> EspnSummary:
        fetched2.append(eid)
        assert eid == "401809972"
        return day2_summary

    ports2 = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json(events_by_day, gamma_events=()),
        fetch_summary=fetch2,
        load_cached_summary=lambda slug, _eid: cache_no_day2.get(slug),
        store_cached_summary=lambda slug, s: (
            stored2.append(slug),
            cache_no_day2.__setitem__(slug, s),
        ),
        sleep=lambda _s: None,
    )
    scope2 = _new_scope(tmp_path / "no_clobber", target_day, target_day)
    run_espn_nba_plus_minus_job(scope=scope2, ports=ports2)
    assert fetched2 == ["401809972"]
    assert "nba-atl-chi-2025-10-28" not in stored2
    assert cache_no_day2["nba-atl-chi-2025-10-28"] is day1_summary
    (home_prev2,) = scope2.store.read_stored(
        "polymarket_sports:nba-atl-chi-2025-11-05", ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS
    )
    assert_allclose(home_prev2.value, (10 + 20 + 1 + 2 + 3) / 5)


def test_target_primary_cache_rejects_mismatched_event_and_repairs_authoritative_slug(
    tmp_path: Path,
) -> None:
    """Authoritative Gamma targets reject a colliding wrong-event blob and overwrite with true."""
    et_day = date(2025, 10, 27)
    utc_day = date(2025, 10, 28)
    espn_event = _event(
        et_day,
        "post",
        _EventOpts(tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id="401809971"),
    )
    gamma = [_gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z")]
    wrong_blob = _summary_for_teams("401809972", (_CHI, _ATL), (99, -99), plays=[])
    true_blob = _summary_for_teams("401809971", (_CHI, _ATL), (10, -10))
    cache: dict[str, EspnSummary] = {"nba-atl-chi-2025-10-28": wrong_blob}
    fetched: list[str] = []

    def fetch(eid: str) -> EspnSummary:
        fetched.append(eid)
        return true_blob

    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({et_day: [espn_event]}, gamma),
        fetch_summary=fetch,
        load_cached_summary=lambda slug, _eid: cache.get(slug),
        store_cached_summary=lambda slug, s: cache.__setitem__(slug, s),
        sleep=lambda _s: None,
    )
    scope = _new_scope(tmp_path, utc_day, utc_day)
    result = run_espn_nba_plus_minus_job(scope=scope, ports=ports)
    assert result.games_ingested == ("polymarket_sports:nba-atl-chi-2025-10-28",)
    assert result.games_without_play_times == ()
    assert fetched == ["401809971"]
    assert cache["nba-atl-chi-2025-10-28"] is true_blob


def test_out_of_window_lookahead_events_do_not_abort_target_window(tmp_path: Path) -> None:
    """An unmatched or reversed-orientation Gamma event on end+1d never aborts [start, end]."""
    day = date(2025, 10, 27)
    next_day = date(2025, 10, 28)
    target_event = _event(day, "post", _EventOpts(home=_CLE, away=_MEM, event_id="401809901"))
    reversed_event = _event(
        day,
        "post",
        _EventOpts(tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id="401809902"),
    )
    gamma = [
        _gamma_event(
            f"nba-mem-cle-{day.isoformat()}", ("Grizzlies", "Cavaliers"), "2025-10-28T04:00:00Z"
        ),
        _gamma_event(
            f"nba-chi-atl-{next_day.isoformat()}", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z"
        ),
        _gamma_event(
            f"nba-bos-nyk-{next_day.isoformat()}", ("Celtics", "Knicks"), "2025-10-28T04:00:00Z"
        ),
    ]
    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({day: [target_event, reversed_event]}, gamma),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CLE, _MEM), (5, -5)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    scope = _new_scope(
        tmp_path / "targeted",
        day,
        day,
        instruments=[f"polymarket_sports:nba-mem-cle-{day.isoformat()}"],
    )
    result = run_espn_nba_plus_minus_job(scope=scope, ports=ports)
    assert result.games_ingested == (f"polymarket_sports:nba-mem-cle-{day.isoformat()}",)

    et_only_day = date(2025, 10, 20)
    et_only_event = _event(
        et_only_day, "post", _EventOpts(home=_CLE, away=_MEM, event_id="401809800")
    )
    next_unmatched = [
        _gamma_event("nba-bos-nyk-2025-10-21", ("Celtics", "Knicks"), "2025-10-21T04:00:00Z")
    ]
    et_only_ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({et_only_day: [et_only_event]}, next_unmatched),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CLE, _MEM), (3, -3)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    et_scope = _new_scope(tmp_path / "et_only", et_only_day, et_only_day)
    et_result = run_espn_nba_plus_minus_job(scope=et_scope, ports=et_only_ports)
    assert et_result.games_ingested == ("polymarket_sports:nba-mem-cle-2025-10-20",)


def test_invalid_instrument_rejected_before_network_and_explicit_slug_narrows_query(
    tmp_path: Path,
) -> None:
    """Non-NBA instruments fail loudly before HTTP; explicit slugs narrow Gamma/ESPN dates."""
    called_urls: list[str] = []

    def fail_get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue]:
        called_urls.append(url)
        raise AssertionError(f"unexpected network call {url} {params}")

    ports = EspnNbaPbpFeaturesPorts(
        get_json=fail_get_json,
        fetch_summary=lambda _eid: _summary(0, 0),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    bad_scope = _new_scope(
        tmp_path / "bad",
        date(2025, 10, 22),
        date(2025, 11, 11),
        instruments=["nba", "us_equity:AAPL"],
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_espn_nba_plus_minus_job(scope=bad_scope, ports=ports)
    assert called_urls == []

    et_day = date(2025, 10, 27)
    espn_event = _event(
        et_day,
        "post",
        _EventOpts(tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id="401809970"),
    )
    gamma = [_gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z")]
    queried_dates: list[str] = []
    base_get = _stub_get_json({et_day: [espn_event]}, gamma)

    def tracking_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if "dates" in params:
            queried_dates.append(params["dates"])
        return base_get(url, params)

    narrow_ports = EspnNbaPbpFeaturesPorts(
        get_json=tracking_get,
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CHI, _ATL), (4, -4)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    narrow_scope = _new_scope(
        tmp_path / "narrow",
        date(2025, 10, 1),
        date(2025, 12, 31),
        instruments=["polymarket_sports:nba-atl-chi-2025-10-28"],
    )
    narrow_result = run_espn_nba_plus_minus_job(
        scope=narrow_scope, dry_run=True, ports=narrow_ports
    )
    assert narrow_result.targets_discovered == 1
    assert set(queried_dates) <= {"20251027", "20251028", "20251029", "20251030"}


def test_legacy_2023_24_non_canonical_and_teamless_gamma_events_are_skipped_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Legacy 2023-24 non-canonical props/futures and teamless slugs skip cleanly with warning."""
    prop_day = date(2023, 12, 26)
    prop_espn = _event(
        prop_day,
        "post",
        _EventOpts(season_type=2, season_year=2024, home=_CLE, away=_MEM, event_id="401585040"),
    )
    prop_gamma = [
        _gamma_event(
            "detroit-pistons-longest-single-season-losing-streak-in-nba-history-26-games",
            None,
            "2023-12-26T00:00:00Z",
        )
    ]
    prop_ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({prop_day: [prop_espn]}, prop_gamma),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CLE, _MEM), (5, -5)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    with caplog.at_level(logging.WARNING, logger="rivus.adapters.espn.nba_plus_minus_job"):
        prop_result = run_espn_nba_plus_minus_job(
            scope=_new_scope(tmp_path / "sub1", prop_day, prop_day),
            ports=prop_ports,
        )
    assert prop_result.games_ingested == ("polymarket_sports:nba-mem-cle-2023-12-26",)
    sub1_logs = [
        r for r in caplog.records if r.message == "espn_nba_plus_minus_gamma_events_skipped"
    ]
    assert len(sub1_logs) >= 1
    assert sub1_logs[0].__dict__["skipped_non_canonical_slugs"] == 1
    assert sub1_logs[0].__dict__["skipped_missing_team_names"] == 0
    assert sub1_logs[0].__dict__["canonical_games_kept"] == 0

    caplog.clear()
    sub2_start = date(2024, 4, 20)
    finals_day = date(2024, 6, 6)
    finals_espn = _event(
        finals_day,
        "post",
        _EventOpts(
            tipoff_iso="2024-06-07T00:30Z",
            season_type=3,
            season_year=2024,
            home=_BOS,
            away=_DAL,
            event_id="401656359",
        ),
    )
    legacy_sub2_gamma = [
        _gamma_event("nba-play-in-lakers-vs-pelicans", None, "2024-04-20T00:00:00Z"),
        _gamma_event("nba-play-in-2024-04-20", None, "2024-04-20T00:00:00Z"),
        _gamma_event("nba-dailies-2024-04-20", None, "2024-04-21T00:00:00Z"),
        _gamma_event("bucks-vs-pacers-series-winner", None, "2024-05-03T00:00:00Z"),
        _gamma_event("nba-bos-dal-series-winner-1", None, "2024-06-06T12:00:00Z"),
        _gamma_event("nba-bos-dal-2024-04-31", ("Celtics", "Mavericks"), "2024-05-01T12:00:00Z"),
        _gamma_event(
            "nba-kys-cgs-2024-05-01",
            ("Chuck's Global Stars", "Kenny's Young Stars"),
            "2024-05-01T12:00:00Z",
        ),
        _gamma_event("nba-bos-dal-2024-06-06", None, "2024-06-06T12:00:00Z"),
    ]
    sub2_ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({finals_day: [finals_espn]}, legacy_sub2_gamma),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_BOS, _DAL), (18, -18)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    sub2_scope = _new_scope(tmp_path / "sub2", sub2_start, finals_day)
    with caplog.at_level(logging.WARNING, logger="rivus.adapters.espn.nba_plus_minus_job"):
        sub2_result = run_espn_nba_plus_minus_job(scope=sub2_scope, ports=sub2_ports)

    expected_id = "polymarket_sports:nba-dal-bos-2024-06-06"
    assert sub2_result.games_ingested == (expected_id,)
    assert sub2_scope.store.series_exists(ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, expected_id)
    sub2_logs = [
        r for r in caplog.records if r.message == "espn_nba_plus_minus_gamma_events_skipped"
    ]
    assert len(sub2_logs) >= 1
    first_sub2_log = sub2_logs[0].__dict__
    assert first_sub2_log["skipped_non_canonical_slugs"] == 7
    assert first_sub2_log["skipped_missing_team_names"] == 1
    assert first_sub2_log["canonical_games_kept"] == 0


def test_real_canonical_utc_shifted_slug_still_joins_alongside_non_canonical_gamma_events(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-canonical props/futures alongside a real UTC-shifted game do not affect its join."""
    et_day = date(2025, 10, 27)
    utc_day = date(2025, 10, 28)
    espn_event = _event(
        et_day,
        "post",
        _EventOpts(tipoff_iso="2025-10-28T00:00Z", home=_CHI, away=_ATL, event_id="401809970"),
    )
    gamma = [
        _gamma_event(
            "detroit-pistons-longest-single-season-losing-streak-in-nba-history-26-games",
            None,
            "2025-10-28T00:00:00Z",
        ),
        _gamma_event("nba-play-in-lakers-vs-pelicans", None, "2025-10-28T00:00:00Z"),
        _gamma_event("nba-dailies-2025-10-28", None, "2025-10-28T00:00:00Z"),
        _gamma_event("bucks-vs-pacers-series-winner", None, "2025-10-28T00:00:00Z"),
        _gamma_event("nba-cle-wsh-2025-10-28", None, "2025-10-28T00:00:00Z"),
        _gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z"),
    ]
    ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({et_day: [espn_event]}, gamma),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CHI, _ATL), (6, -6)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    scope = _new_scope(tmp_path, utc_day, utc_day)
    with caplog.at_level(logging.WARNING, logger="rivus.adapters.espn.nba_plus_minus_job"):
        result = run_espn_nba_plus_minus_job(scope=scope, ports=ports)

    expected_id = "polymarket_sports:nba-atl-chi-2025-10-28"
    assert result.games_ingested == (expected_id,)
    assert scope.store.series_exists(ESPN_NBA_HOME_ON_COURT_PLUS_MINUS, expected_id)
    skip_logs = [
        r for r in caplog.records if r.message == "espn_nba_plus_minus_gamma_events_skipped"
    ]
    assert skip_logs[0].__dict__["skipped_non_canonical_slugs"] == 5
    assert skip_logs[0].__dict__["skipped_missing_team_names"] == 0
    assert skip_logs[0].__dict__["canonical_games_kept"] == 1


def test_real_canonical_game_slug_with_unmatched_or_failing_espn_window_still_fails_loudly(
    tmp_path: Path,
) -> None:
    """A real canonical NBA game slug still raises GameMarketFetchError when ESPN cannot match."""
    day = date(2025, 10, 28)
    gamma = [
        _gamma_event("nba-dailies-2025-10-28", None, "2025-10-28T00:00:00Z"),
        _gamma_event("nba-atl-chi-2025-10-28", ("Hawks", "Bulls"), "2025-10-28T04:00:00Z"),
    ]
    unmatched_ports = EspnNbaPbpFeaturesPorts(
        get_json=_stub_get_json({}, gamma),
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CHI, _ATL), (0, 0)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    with pytest.raises(GameMarketFetchError) as exc_info:
        run_espn_nba_plus_minus_job(
            scope=_new_scope(tmp_path / "unmatched", day, day),
            ports=unmatched_ports,
        )
    assert exc_info.value.check == "no_usable_scoreboard_day"

    base_get = _stub_get_json({}, gamma)

    def failing_espn_get(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.startswith(GAMMA_BASE_URL):
            return base_get(url, params)
        raise GameMarketFetchError("espn scoreboard HTTP 503")

    failing_ports = EspnNbaPbpFeaturesPorts(
        get_json=failing_espn_get,
        fetch_summary=lambda eid: _summary_for_teams(eid, (_CHI, _ATL), (0, 0)),
        load_cached_summary=lambda _slug, _eid: None,
        store_cached_summary=lambda _slug, _s: None,
        sleep=lambda _s: None,
    )
    with pytest.raises(GameMarketFetchError) as fail_info:
        run_espn_nba_plus_minus_job(
            scope=_new_scope(tmp_path / "espn_down", day, day),
            ports=failing_ports,
        )
    assert fail_info.value.check == "no_usable_scoreboard_day"
