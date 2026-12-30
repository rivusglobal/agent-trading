"""Regression tests for ESPN NBA scoreboard parsing of exhibition and competitive events."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import cast

import pytest

from rivus.adapters.espn.errors import EspnNbaPlusMinusError
from rivus.adapters.espn.nba_plus_minus_job import _scoreboard_day
from rivus.adapters.espn.nba_scoreboard import (
    EspnNbaScoreboardError,
    games_and_skips_from_espn_scoreboard,
    games_from_espn_scoreboard,
)
from rivus.adapters.espn.types import EspnEvent, EspnScoreboard
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.constant import (
    SCOREBOARD_EVENT_NON_NBA_CLUB_REASON,
    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
)
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit


@dataclass(frozen=True)
class _EventSpec:
    et_date: str
    tipoff_utc: str
    event_id: str
    home_abbr: str | None
    away_abbr: str | None
    season_type: int = 2
    comp_type: str = "STD"
    notes: tuple[dict[str, object], ...] = ()
    home_score: str = "110"
    away_score: str = "105"


def _competitor(side: str, abbreviation: str | None, score: str) -> dict[str, object]:
    team: dict[str, object] = {}
    if abbreviation is not None:
        team["abbreviation"] = abbreviation
    return {"homeAway": side, "score": score, "team": team}


def _event(spec: _EventSpec) -> EspnEvent:
    competition: dict[str, object] = {
        "type": {"abbreviation": spec.comp_type},
        "competitors": [
            _competitor("home", spec.home_abbr, spec.home_score),
            _competitor("away", spec.away_abbr, spec.away_score),
        ],
    }
    if spec.notes:
        competition["notes"] = list(spec.notes)
    return cast(
        EspnEvent,
        {
            "id": spec.event_id,
            "date": spec.tipoff_utc,
            "season": {"type": spec.season_type, "year": int(spec.tipoff_utc[:4])},
            "status": {"type": {"state": "post", "completed": True, "name": "STATUS_FINAL"}},
            "competitions": [competition],
        },
    )


def _board(*specs: _EventSpec) -> EspnScoreboard:
    return cast(EspnScoreboard, {"events": [_event(spec) for spec in specs]})


def test_2024_all_star_event_401623259_is_skipped_cleanly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = _EventSpec(
        et_date="2024-02-18",
        tipoff_utc="2024-02-19T01:00Z",
        event_id="401623259",
        home_abbr="EAST",
        away_abbr="WEST",
        season_type=2,
        comp_type="ALLSTAR",
        notes=({"type": "event", "headline": "NBA All-Star Game"},),
        home_score="211",
        away_score="186",
    )
    payload = _board(spec)

    with caplog.at_level(logging.ERROR):
        assert games_from_espn_scoreboard(payload, spec.et_date) == []
        games, skips = games_and_skips_from_espn_scoreboard(payload, spec.et_date)

    assert games == []
    assert skips == [
        SkippedScoreboardUnit.game(
            spec.et_date, spec.event_id, SCOREBOARD_EVENT_NON_NBA_CLUB_REASON
        )
    ]
    assert any(
        rec.message == "espn_nba_scoreboard_non_nba_team_event_skipped" for rec in caplog.records
    )


@pytest.mark.parametrize(
    "spec",
    [
        _EventSpec(
            "2018-02-18",
            "2018-02-19T01:00Z",
            "401001760",
            "STE",
            "LEB",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA ALL-STAR GAME"},),
        ),
        _EventSpec(
            "2019-02-15",
            "2019-02-16T02:00Z",
            "401098038",
            "USA",
            "WORLD",
            comp_type="STD",
            notes=({"type": "event", "headline": "RISING STARS"},),
        ),
        _EventSpec(
            "2019-02-17",
            "2019-02-18T01:00Z",
            "401098037",
            "GIA",
            "LEB",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA ALL-STAR GAME"},),
        ),
        _EventSpec(
            "2020-02-14",
            "2020-02-15T02:00Z",
            "401197814",
            "USA",
            "WORLD",
            comp_type="STD",
            notes=({"type": "event", "headline": "RISING STARS"},),
        ),
        _EventSpec(
            "2020-02-16",
            "2020-02-17T01:00Z",
            "401197813",
            "GIA",
            "LEB",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA ALL-STAR GAME"},),
        ),
        _EventSpec(
            "2021-03-07",
            "2021-03-08T01:00Z",
            "401306581",
            "DUR",
            "LEB",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA All-Star Game"},),
        ),
        _EventSpec(
            "2022-02-20",
            "2022-02-21T01:00Z",
            "401410564",
            "LEB",
            "DUR",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA All-Star Game"},),
        ),
        _EventSpec(
            "2023-02-19",
            "2023-02-20T01:00Z",
            "401524696",
            "LEB",
            "GIA",
            comp_type="ALLSTAR",
            notes=({"type": "event", "headline": "NBA All-Star Game"},),
        ),
    ],
)
def test_historical_all_star_and_rising_stars_events_are_skipped_cleanly(
    spec: _EventSpec,
) -> None:
    payload = _board(spec)

    assert games_from_espn_scoreboard(payload, spec.et_date) == []
    games, skips = games_and_skips_from_espn_scoreboard(payload, spec.et_date)
    assert games == []
    assert skips == [
        SkippedScoreboardUnit.game(
            spec.et_date, spec.event_id, SCOREBOARD_EVENT_NON_NBA_CLUB_REASON
        )
    ]


def test_exhibition_skip_preserves_real_nba_games_on_same_scoreboard_day() -> None:
    payload = _board(
        _EventSpec(
            "2024-02-18",
            "2024-02-19T01:00Z",
            "401623259",
            "EAST",
            "WEST",
            comp_type="ALLSTAR",
        ),
        _EventSpec(
            "2024-02-18",
            "2024-02-19T00:00Z",
            "401623999",
            "BOS",
            "NY",
            home_score="118",
            away_score="112",
        ),
    )

    games, skips = games_and_skips_from_espn_scoreboard(payload, "2024-02-18")
    assert len(games) == 1
    assert games[0]["espnEventId"] == "401623999"
    assert games[0]["homeTeam"]["teamTricode"] == "BOS"
    assert games[0]["awayTeam"]["teamTricode"] == "NYK"
    assert games[0]["gameType"] == NbaGameType.REGULAR.value
    assert skips == [
        SkippedScoreboardUnit.game("2024-02-18", "401623259", SCOREBOARD_EVENT_NON_NBA_CLUB_REASON)
    ]


def test_known_exhibition_abbreviations_still_parse_as_all_star() -> None:
    payload = _board(
        _EventSpec(
            "2025-02-16",
            "2025-02-17T01:20Z",
            "401752955",
            "CHK",
            "KEN",
            comp_type="ALLSTAR",
            home_score="41",
            away_score="32",
        )
    )

    games, skips = games_and_skips_from_espn_scoreboard(payload, "2025-02-16")
    assert skips == []
    assert len(games) == 1
    assert games[0]["gameType"] == NbaGameType.ALL_STAR.value
    assert games[0]["homeTeam"]["teamTricode"] == "CHK"
    assert games[0]["awayTeam"]["teamTricode"] == "KEN"


def test_preseason_non_nba_club_is_skipped_and_two_unknown_preseason_teams_raise() -> None:
    nba_vs_club = _board(
        _EventSpec("2024-10-16", "2024-10-17T02:00Z", "401717012", "POR", None, season_type=1)
    )
    games, skips = games_and_skips_from_espn_scoreboard(nba_vs_club, "2024-10-16")
    assert games == []
    assert skips == [
        SkippedScoreboardUnit.game("2024-10-16", "401717012", SCOREBOARD_EVENT_NON_NBA_CLUB_REASON)
    ]

    two_unknown = _board(
        _EventSpec("2024-10-16", "2024-10-17T02:00Z", "401717999", "FOO", "BAR", season_type=1)
    )
    with pytest.raises(EspnNbaScoreboardError, match="unknown team abbreviation 'FOO'"):
        games_from_espn_scoreboard(two_unknown, "2024-10-16")


@pytest.mark.parametrize(
    "spec",
    [
        _EventSpec("2024-04-20", "2024-04-20T23:00Z", "401999001", "BOS", "XYZ"),
        _EventSpec("2024-04-20", "2024-04-20T23:00Z", "401999002", "EAST", "WEST"),
        _EventSpec("2024-04-20", "2024-04-20T23:00Z", "401999003", "BOS", None),
        _EventSpec(
            "2024-04-20",
            "2024-04-20T23:00Z",
            "401999004",
            "BOS",
            "XYZ",
            notes=({"type": "event", "headline": "Makeup from Jan 17"},),
        ),
        _EventSpec(
            "2024-04-20",
            "2024-04-20T23:00Z",
            "401999005",
            "OKC",
            "XYZ",
            comp_type="CC",
            notes=({"type": "event", "headline": "NBA Cup Championship"},),
        ),
        _EventSpec("2024-04-20", "2024-04-20T23:00Z", "401999006", "LAL", "XYZ", season_type=3),
        _EventSpec(
            "2024-04-20",
            "2024-04-20T23:00Z",
            "401999007",
            "MIL",
            "XYZ",
            season_type=3,
            comp_type="FINAL",
            notes=({"type": "event", "headline": "RISING STARS"},),
        ),
        _EventSpec("2024-04-20", "2024-04-20T23:00Z", "401999008", "MEM", "XYZ", season_type=5),
    ],
)
def test_competitive_game_with_unknown_abbreviation_raises_loudly(spec: _EventSpec) -> None:
    payload = _board(spec)

    with pytest.raises(EspnNbaScoreboardError, match="unknown team abbreviation"):
        games_from_espn_scoreboard(payload, spec.et_date)

    games, skips = games_and_skips_from_espn_scoreboard(payload, spec.et_date)
    assert games == []
    assert skips == [
        SkippedScoreboardUnit.game(spec.et_date, spec.event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON)
    ]


def test_plus_minus_scoreboard_day_tolerates_all_star_and_rejects_bad_regular_game() -> None:
    all_star_board = cast(
        dict[str, JsonValue],
        _board(
            _EventSpec(
                "2024-02-18",
                "2024-02-19T01:00Z",
                "401623259",
                "EAST",
                "WEST",
                comp_type="ALLSTAR",
            )
        ),
    )

    def fetch_all_star(url: str, params: Mapping[str, str]) -> dict[str, JsonValue]:
        del url, params
        return all_star_board

    assert _scoreboard_day(date(2024, 2, 18), fetch_all_star, counted_only=True) == []

    bad_regular_board = cast(
        dict[str, JsonValue],
        _board(_EventSpec("2024-02-18", "2024-02-19T01:00Z", "401623998", "BOS", "XYZ")),
    )

    def fetch_bad_regular(url: str, params: Mapping[str, str]) -> dict[str, JsonValue]:
        del url, params
        return bad_regular_board

    with pytest.raises(EspnNbaPlusMinusError, match="unparseable events"):
        _scoreboard_day(date(2024, 2, 18), fetch_bad_regular, counted_only=True)


def test_regular_nba_game_with_rising_stars_note_stays_regular() -> None:
    payload = _board(
        _EventSpec(
            "2024-02-15",
            "2024-02-16T00:00Z",
            "401623900",
            "BOS",
            "LAL",
            notes=({"type": "event", "headline": "Rising Stars Night"},),
        )
    )

    games, skips = games_and_skips_from_espn_scoreboard(payload, "2024-02-15")
    assert skips == []
    assert len(games) == 1
    assert games[0]["gameType"] == NbaGameType.REGULAR.value
    assert games[0]["homeTeam"]["teamTricode"] == "BOS"
    assert games[0]["awayTeam"]["teamTricode"] == "LAL"


@pytest.mark.parametrize(
    "raw_notes",
    [
        "RISING STARS",
        [None, "RISING STARS", 123],
        [{"headline": "RISING STARS"}],
        [{"type": "broadcast", "headline": "RISING STARS"}],
        [{"type": "event", "headline": 123}],
    ],
)
def test_malformed_or_non_event_notes_never_mask_unknown_regular_team(raw_notes: object) -> None:
    event = _event(_EventSpec("2024-02-15", "2024-02-16T00:00Z", "401623901", "USA", "WORLD"))
    cast(dict[str, object], event["competitions"][0])["notes"] = raw_notes
    payload = cast(EspnScoreboard, {"events": [event]})

    with pytest.raises(EspnNbaScoreboardError, match="unknown team abbreviation"):
        games_from_espn_scoreboard(payload, "2024-02-15")

    games, skips = games_and_skips_from_espn_scoreboard(payload, "2024-02-15")
    assert games == []
    assert skips == [
        SkippedScoreboardUnit.game("2024-02-15", "401623901", SCOREBOARD_EVENT_UNPARSEABLE_REASON)
    ]
