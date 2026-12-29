"""Unit tests for the ESPN NHL ``summary["plays"]`` parser, shootout PIT guard, and manpower."""

from __future__ import annotations

import io
import math
from datetime import datetime, timezone
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.constant import ESPN_NFL_MAX_PLAYS_PER_PAYLOAD
from rivus.adapters.espn.nfl_summary_parser import (
    parse_nfl_summary,
    row_field_values,
    summary_has_plays,
)
from rivus.adapters.espn.play_row_frame import frame_to_rows, rows_to_frame
from rivus.adapters.espn.types import EspnPlay, EspnPlayRow, EspnSummary
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import parquet_bytes
from rivus.core.prediction_markets.game_market import gamestate_fields as sg
from rivus.core.prediction_markets.game_market.types import GamestateParserKey

_HOME_ID = "6"
_AWAY_ID = "2"
_UTC = timezone.utc


def _nhl_summary(
    plays: list[EspnPlay],
    *,
    season_type: int | None = 2,
    completed: bool = True,
    final_scores: tuple[str | int | None, str | int | None] | None = ("3", "2"),
) -> EspnSummary:
    competition: dict[str, object] = {
        "status": {"type": {"state": "post" if completed else "in", "completed": completed}},
    }
    if final_scores is not None:
        home_final, away_final = final_scores
        home_comp: dict[str, object] = {
            "homeAway": "home",
            "team": {"id": _HOME_ID, "abbreviation": "EDM"},
        }
        away_comp: dict[str, object] = {
            "homeAway": "away",
            "team": {"id": _AWAY_ID, "abbreviation": "BUF"},
        }
        if home_final is not None:
            home_comp["score"] = home_final
        if away_final is not None:
            away_comp["score"] = away_final
        competition["competitors"] = [home_comp, away_comp]
    header: dict[str, object] = {"competitions": [competition]}
    if season_type is not None:
        header["season"] = {"type": season_type}
    return cast(EspnSummary, {"header": header, "plays": plays})


def _play(
    seq: str,
    wallclock: str,
    period_clock: tuple[int, str],
    scores: tuple[int, int],
    extra: dict[str, object] | None = None,
) -> EspnPlay:
    period, clock = period_clock
    home_score, away_score = scores
    item: dict[str, object] = {
        "sequenceNumber": seq,
        "wallclock": wallclock,
        "period": {"number": period},
        "clock": {"displayValue": clock},
        "homeScore": home_score,
        "awayScore": away_score,
        "scoringPlay": False,
        "text": "",
        "strength": {"id": "701"},
    }
    if extra is not None:
        item.update(extra)
    return cast(EspnPlay, item)


def test_nhl_clock_inversion_regulation_reg_ot_playoff_ot_and_bounds() -> None:
    reg_plays = [
        _play("20", "2026-01-10T00:05:00Z", (1, "0:00"), (0, 0)),
        _play("10", "2026-01-10T00:00:00Z", (1, "0:00"), (0, 0)),
        _play("30", "2026-01-10T00:25:00Z", (1, "19:31"), (1, 0)),
        _play("40", "2026-01-10T01:40:00Z", (3, "20:00"), (2, 2)),
        _play("50", "2026-01-10T01:55:00Z", (4, "0:00"), (2, 2)),
        _play(
            "60",
            "2026-01-10T01:59:43Z",
            (4, "4:43"),
            (3, 2),
            {"scoringPlay": True, "team": {"id": _HOME_ID}},
        ),
    ]
    rows = parse_nfl_summary(_nhl_summary(reg_plays, season_type=2), GamestateParserKey.NHL_PLAYS)
    assert [r.sequence for r in rows] == [10, 20, 30, 40, 50, 60]
    assert [r.period_seconds_remaining for r in rows] == [1200, 1200, 29, 0, 300, 17]
    assert [r.home_skaters for r in rows] == [5, 5, 5, 5, 3, 3]
    assert [r.away_skaters for r in rows] == [5, 5, 5, 5, 3, 3]
    assert [r.is_empty_net for r in rows] == [False] * 6
    assert [r.ended for r in rows] == [False, False, False, False, False, True]

    # Playoff OT (season.type == 3) uses 20-minute (1200s) periods and 5v5 baseline.
    playoff_plays = [
        _play("10", "2026-05-12T03:00:00Z", (3, "20:00"), (2, 2)),
        _play("20", "2026-05-12T03:35:00Z", (4, "19:31"), (2, 2)),
        _play(
            "30",
            "2026-05-12T04:15:00Z",
            (5, "12:10"),
            (3, 2),
            {"scoringPlay": True, "team": {"id": _HOME_ID}},
        ),
    ]
    po_rows = parse_nfl_summary(
        _nhl_summary(playoff_plays, season_type=3), GamestateParserKey.NHL_PLAYS
    )
    assert [r.period_seconds_remaining for r in po_rows] == [0, 29, 470]
    assert [(r.home_skaters, r.away_skaters) for r in po_rows] == [(5, 5), (5, 5), (5, 5)]

    # Out-of-range clocks fail loudly across regulation, reg OT, and shootout.
    for bad_period, bad_clock, season_t in (
        (1, "20:01", 2),
        (4, "5:01", 2),
        (4, "20:01", 3),
        (5, "0:01", 2),
    ):
        bad_plays = [
            _play("1", "2026-01-10T00:00:00Z", (1, "0:00"), (0, 0)),
            _play("2", "2026-01-10T01:00:00Z", (bad_period, bad_clock), (0, 0)),
        ]
        with pytest.raises(ValueError, match="exceeds period length"):
            parse_nfl_summary(
                _nhl_summary(bad_plays, season_type=season_t), GamestateParserKey.NHL_PLAYS
            )

    # Period >= 4 without header.season.type fails loudly (no silent OT-length guess).
    with pytest.raises(ValueError, match="requires header.season.type"):
        parse_nfl_summary(
            _nhl_summary(
                [_play("1", "2026-01-10T01:55:00Z", (4, "1:00"), (2, 2))],
                season_type=None,
            ),
            GamestateParserKey.NHL_PLAYS,
        )

    # Non-playoff period > 5 fails loudly.
    with pytest.raises(ValueError, match="unexpected NHL non-playoff period 6"):
        parse_nfl_summary(
            _nhl_summary(
                [_play("1", "2026-01-10T02:00:00Z", (6, "0:00"), (2, 2))],
                season_type=2,
            ),
            GamestateParserKey.NHL_PLAYS,
        )


def test_nhl_shootout_pit_score_guard_holds_tied_score_until_completed_final_row() -> None:
    # ESPN stamps the final shootout
    # tally (2-0) on Start of Shootout BEFORE shot #1!
    plays = [
        _play("100", "2026-12-01T03:00:00Z", (3, "20:00"), (2, 2)),
        _play("200", "2026-12-01T03:10:00Z", (4, "5:00"), (2, 2)),
        _play("300", "2026-12-01T03:12:00Z", (5, "0:00"), (2, 0), {"text": "Start of Shootout"}),
        _play(
            "301",
            "2026-12-01T03:13:00Z",
            (5, "0:00"),
            (2, 0),
            {"team": {"id": _HOME_ID}, "text": "SO Goal"},
        ),
        _play("302", "2026-12-01T03:14:00Z", (5, "0:00"), (2, 0), {"text": "End of Game"}),
    ]

    # In-progress shootout: ZERO look-ahead; every P5 row holds tied (2, 2) and ended=False.
    in_prog = parse_nfl_summary(
        _nhl_summary(plays, season_type=2, completed=False, final_scores=("3", "2")),
        GamestateParserKey.NHL_PLAYS,
    )
    assert [(r.home_score, r.away_score) for r in in_prog] == [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
    ]
    assert [r.ended for r in in_prog] == [False] * 5
    assert [(r.home_skaters, r.away_skaters) for r in in_prog[2:]] == [
        (None, None),
        (None, None),
        (None, None),
    ]
    assert [r.period_seconds_remaining for r in in_prog[2:]] == [0, 0, 0]

    # Completed shootout: non-final P5 rows hold (2, 2); ONLY rows[-1] carries official 3-2.
    done = parse_nfl_summary(
        _nhl_summary(plays, season_type=2, completed=True, final_scores=("3", "2")),
        GamestateParserKey.NHL_PLAYS,
    )
    assert [(r.home_score, r.away_score) for r in done] == [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (3, 2),
    ]
    assert [r.ended for r in done] == [False, False, False, False, True]
    for so_row in done[2:]:
        vals = row_field_values(so_row)
        assert math.isnan(vals[sg.SG_HOME_SKATERS])
        assert math.isnan(vals[sg.SG_AWAY_SKATERS])
        assert vals[sg.SG_IS_EMPTY_NET] == 0.0

    # Completed shootout with away winner (401802385 COL 4-5 DAL SO) and missing header score guard.
    away_win = parse_nfl_summary(
        _nhl_summary(
            [
                _play("1", "2025-10-12T03:00:00Z", (4, "5:00"), (4, 4)),
                _play("2", "2025-10-12T03:02:00Z", (5, "0:00"), (1, 2)),
                _play("3", "2025-10-12T03:05:00Z", (5, "0:00"), (1, 2)),
            ],
            season_type=2,
            completed=True,
            final_scores=("4", "5"),
        ),
        GamestateParserKey.NHL_PLAYS,
    )
    assert [(r.home_score, r.away_score) for r in away_win] == [(4, 4), (4, 4), (4, 5)]

    with pytest.raises(ValueError, match="without preceding regulation/OT score"):
        parse_nfl_summary(
            _nhl_summary([_play("1", "2026-12-01T03:12:00Z", (5, "0:00"), (2, 0))]),
            GamestateParserKey.NHL_PLAYS,
        )
    with pytest.raises(ValueError, match="missing official final score"):
        parse_nfl_summary(
            _nhl_summary(plays, season_type=2, completed=True, final_scores=(None, "2")),
            GamestateParserKey.NHL_PLAYS,
        )


def test_nhl_legacy_2025_manpower_tracker_minor_double_minor_major_fighting_misconduct() -> None:
    # Legacy 2025-26 schema (type.id == "509", text-only penalty duration).
    legacy_pen = {"id": "509", "text": "Penalty", "abbreviation": "penalty"}
    goal = {"id": "505", "text": "Goal"}
    shot = {"id": "506", "text": "Shot"}
    home = {"id": _HOME_ID}
    away = {"id": _AWAY_ID}
    plays = [
        _play("1", "2025-10-12T00:00:00Z", (1, "0:00"), (0, 0), {"team": home, "type": shot}),
        _play(
            "2",
            "2025-10-12T00:03:00Z",
            (1, "2:00"),
            (0, 0),
            {"team": home, "type": legacy_pen, "text": "Tripping - 2 min"},
        ),
        _play(
            "3",
            "2025-10-12T00:03:30Z",
            (1, "2:30"),
            (0, 0),
            {"team": away, "type": shot, "strength": {"id": "702"}},
        ),
        _play(
            "4",
            "2025-10-12T00:04:00Z",
            (1, "3:00"),
            (0, 1),
            {"team": away, "type": goal, "strength": {"id": "702"}, "scoringPlay": True},
        ),
        _play(
            "5",
            "2025-10-12T00:07:00Z",
            (1, "5:00"),
            (0, 1),
            {"team": home, "type": legacy_pen, "text": "High-sticking - Double Minor"},
        ),
        _play(
            "6",
            "2025-10-12T00:08:00Z",
            (1, "5:45"),
            (0, 2),
            {"team": away, "type": goal, "strength": {"id": "702"}, "scoringPlay": True},
        ),
        _play(
            "7",
            "2025-10-12T00:09:00Z",
            (1, "6:30"),
            (0, 2),
            {"team": home, "type": shot, "strength": {"id": "703"}},
        ),
        _play("8", "2025-10-12T00:11:00Z", (1, "7:50"), (0, 2), {"team": home, "type": shot}),
        _play(
            "9",
            "2025-10-12T00:14:00Z",
            (1, "10:00"),
            (0, 2),
            {"team": home, "type": legacy_pen, "text": "Fighting - 5 min"},
        ),
        _play(
            "10",
            "2025-10-12T00:14:01Z",
            (1, "10:00"),
            (0, 2),
            {"team": away, "type": legacy_pen, "text": "Fighting - 5 min"},
        ),
        _play("11", "2025-10-12T00:15:00Z", (1, "10:30"), (0, 2), {"team": home, "type": shot}),
        _play(
            "12",
            "2025-10-12T00:16:00Z",
            (1, "11:00"),
            (0, 2),
            {"team": away, "type": legacy_pen, "text": "10-minute Misconduct"},
        ),
        _play(
            "13",
            "2025-10-12T00:17:00Z",
            (1, "12:00"),
            (0, 2),
            {"team": away, "type": legacy_pen, "text": "Boarding - Major"},
        ),
        _play(
            "14",
            "2025-10-12T00:18:00Z",
            (1, "13:00"),
            (1, 2),
            {"team": home, "type": goal, "strength": {"id": "702"}, "scoringPlay": True},
        ),
        _play("15", "2025-10-12T00:23:00Z", (1, "17:00"), (1, 2), {"team": home, "type": shot}),
    ]
    rows = parse_nfl_summary(_nhl_summary(plays, season_type=2), GamestateParserKey.NHL_PLAYS)
    by_seq = {r.sequence: r for r in rows}

    assert (by_seq[1].home_skaters, by_seq[1].away_skaters) == (5, 5)
    assert (by_seq[2].home_skaters, by_seq[2].away_skaters) == (4, 5)
    assert (by_seq[3].home_skaters, by_seq[3].away_skaters) == (4, 5)
    assert (by_seq[4].home_skaters, by_seq[4].away_skaters) == (5, 5)
    assert (by_seq[5].home_skaters, by_seq[5].away_skaters) == (4, 5)
    assert (by_seq[6].home_skaters, by_seq[6].away_skaters) == (4, 5)
    assert (by_seq[7].home_skaters, by_seq[7].away_skaters) == (4, 5)
    assert (by_seq[8].home_skaters, by_seq[8].away_skaters) == (5, 5)
    assert (by_seq[10].home_skaters, by_seq[10].away_skaters) == (5, 5)
    assert (by_seq[11].home_skaters, by_seq[11].away_skaters) == (5, 5)
    assert (by_seq[12].home_skaters, by_seq[12].away_skaters) == (5, 5)
    assert (by_seq[13].home_skaters, by_seq[13].away_skaters) == (5, 4)
    assert (by_seq[14].home_skaters, by_seq[14].away_skaters) == (5, 4)
    assert (by_seq[15].home_skaters, by_seq[15].away_skaters) == (5, 5)

    # Cross-validate non-empty-net shot plays against ESPN strength id (701/702/703).
    assert by_seq[3].away_skaters is not None and by_seq[3].home_skaters is not None
    assert by_seq[3].away_skaters > by_seq[3].home_skaters  # Away 702 PP
    assert by_seq[7].home_skaters is not None and by_seq[7].away_skaters is not None
    assert by_seq[7].home_skaters < by_seq[7].away_skaters  # Home 703 SH
    assert by_seq[11].home_skaters == by_seq[11].away_skaters  # 701 Even


def test_nhl_2026_schema_5v3_4v4_carryover_ot_3v3_and_empty_net_flag() -> None:
    # 2026+ schema with explicit type.penaltyMinutes & type.penaltyType.
    minor_26 = {"id": "37", "text": "Tripping", "penaltyMinutes": "2", "penaltyType": "Minor"}
    bench_26 = {
        "id": "55",
        "text": "Too Many Men",
        "penaltyMinutes": "2",
        "penaltyType": "Bench",
    }
    game_misc_26 = {
        "id": "80",
        "text": "Game Misconduct",
        "penaltyMinutes": "10",
        "penaltyType": "Game",
    }
    goal = {"id": "505", "text": "Goal"}
    shot = {"id": "506", "text": "Shot"}
    home = {"id": _HOME_ID}
    away = {"id": _AWAY_ID}
    plays = [
        _play("1", "2026-11-05T00:25:00Z", (1, "18:30"), (0, 0), {"team": home, "type": minor_26}),
        _play("2", "2026-11-05T00:26:00Z", (1, "19:00"), (0, 0), {"team": home, "type": bench_26}),
        _play("3", "2026-11-05T00:27:00Z", (1, "19:15"), (0, 0), {"team": home, "type": minor_26}),
        _play(
            "4",
            "2026-11-05T00:45:00Z",
            (2, "0:10"),
            (0, 1),
            {"team": away, "type": goal, "strength": {"id": "702"}, "scoringPlay": True},
        ),
        _play(
            "5",
            "2026-11-05T00:46:30Z",
            (2, "1:05"),
            (0, 1),
            {"team": away, "type": shot, "strength": {"id": "702"}},
        ),
        _play(
            "6",
            "2026-11-05T00:47:00Z",
            (2, "1:20"),
            (1, 1),
            {"team": home, "type": goal, "strength": {"id": "703"}, "scoringPlay": True},
        ),
        _play("7", "2026-11-05T00:48:30Z", (2, "2:15"), (1, 1), {"team": home, "type": shot}),
        _play("8", "2026-11-05T00:52:00Z", (2, "5:00"), (1, 1), {"team": home, "type": minor_26}),
        _play("9", "2026-11-05T00:52:01Z", (2, "5:00"), (1, 1), {"team": away, "type": minor_26}),
        _play(
            "10",
            "2026-11-05T00:53:00Z",
            (2, "5:30"),
            (2, 1),
            {"team": home, "type": goal, "strength": {"id": "701"}, "scoringPlay": True},
        ),
        _play(
            "11",
            "2026-11-05T00:54:00Z",
            (2, "6:00"),
            (2, 1),
            {"team": away, "type": game_misc_26},
        ),
        _play("12", "2026-11-05T01:40:00Z", (3, "18:30"), (2, 1), {"team": away, "type": shot}),
        _play(
            "13",
            "2026-11-05T01:41:00Z",
            (3, "18:50"),
            (2, 2),
            {"team": away, "type": goal, "strength": {"id": "903"}, "scoringPlay": True},
        ),
        _play("14", "2026-11-05T01:43:00Z", (3, "19:30"), (2, 2), {"team": away, "type": minor_26}),
        _play(
            "15",
            "2026-11-05T01:55:00Z",
            (4, "0:10"),
            (2, 2),
            {"team": home, "type": shot, "strength": {"id": "702"}},
        ),
        _play("16", "2026-11-05T01:55:30Z", (4, "0:20"), (2, 2), {"team": away, "type": minor_26}),
        _play("17", "2026-11-05T01:58:00Z", (4, "2:30"), (2, 2), {"team": home, "type": shot}),
    ]
    rows = parse_nfl_summary(_nhl_summary(plays, season_type=2), GamestateParserKey.NHL_PLAYS)
    by_seq = {r.sequence: r for r in rows}

    assert (by_seq[1].home_skaters, by_seq[1].away_skaters) == (4, 5)
    assert (by_seq[2].home_skaters, by_seq[2].away_skaters) == (3, 5)
    assert (by_seq[3].home_skaters, by_seq[3].away_skaters) == (3, 5)
    assert (by_seq[4].home_skaters, by_seq[4].away_skaters) == (3, 5)
    assert (by_seq[5].home_skaters, by_seq[5].away_skaters) == (4, 5)
    assert (by_seq[6].home_skaters, by_seq[6].away_skaters) == (4, 5)
    assert (by_seq[7].home_skaters, by_seq[7].away_skaters) == (5, 5)
    assert (by_seq[9].home_skaters, by_seq[9].away_skaters) == (4, 4)
    assert (by_seq[10].home_skaters, by_seq[10].away_skaters) == (4, 4)
    assert (by_seq[11].home_skaters, by_seq[11].away_skaters) == (4, 4)
    assert by_seq[12].is_empty_net is False
    assert by_seq[13].is_empty_net is True
    assert by_seq[14].is_empty_net is False
    assert (by_seq[15].home_skaters, by_seq[15].away_skaters) == (4, 3)
    assert (by_seq[16].home_skaters, by_seq[16].away_skaters) == (5, 3)
    assert (by_seq[17].home_skaters, by_seq[17].away_skaters) == (3, 3)


def test_nhl_wallclock_skew_duplicates_summary_has_plays_and_parquet_roundtrip() -> None:
    plays = [
        _play("10", "2026-01-10T00:05:00Z", (1, "5:00"), (0, 0)),
        _play("20", "2026-01-10T00:04:45Z", (1, "5:15"), (1, 0), {"strength": {"id": "903"}}),
        cast(
            EspnPlay,
            {
                "sequenceNumber": "25",
                "period": {"number": 1},
                "clock": {"displayValue": "5:20"},
                "homeScore": 99,
                "awayScore": 99,
            },
        ),
    ]
    summary = _nhl_summary(plays, season_type=2)
    assert summary_has_plays(summary, GamestateParserKey.NHL_PLAYS)
    assert not summary_has_plays({"header": summary["header"]}, GamestateParserKey.NHL_PLAYS)

    # 15s backwards skew repaired by delaying row 2 to row 1's stamp; untimed play 25 skipped.
    rows = parse_nfl_summary(summary, GamestateParserKey.NHL_PLAYS)
    assert [r.sequence for r in rows] == [10, 20]
    assert rows[1].wallclock == datetime(2026, 1, 10, 0, 5, 0, tzinfo=_UTC)
    assert rows[1].is_empty_net is True

    # >60s backwards skew fails loudly.
    bad_skew = _nhl_summary(
        [
            _play("10", "2026-01-10T00:05:00Z", (1, "5:00"), (0, 0)),
            _play("20", "2026-01-10T00:03:50Z", (1, "5:15"), (1, 0)),
        ]
    )
    with pytest.raises(ValueError, match="before the preceding play"):
        parse_nfl_summary(bad_skew, GamestateParserKey.NHL_PLAYS)

    # Duplicate sequence fails loudly.
    dup_seq = _nhl_summary(
        [
            _play("10", "2026-01-10T00:05:00Z", (1, "5:00"), (0, 0)),
            _play("10", "2026-01-10T00:05:10Z", (1, "5:10"), (0, 0)),
        ]
    )
    with pytest.raises(ValueError, match="duplicate play sequence 10"):
        parse_nfl_summary(dup_seq, GamestateParserKey.NHL_PLAYS)

    # Over-limit plays payload fails loudly.
    too_many = _nhl_summary([plays[0]] * (ESPN_NFL_MAX_PLAYS_PER_PAYLOAD + 1))
    with pytest.raises(ValueError, match=f"more than {ESPN_NFL_MAX_PLAYS_PER_PAYLOAD}"):
        summary_has_plays(too_many, GamestateParserKey.NHL_PLAYS)

    # Parquet round-trip + row_field_values + corrupt optional column bounds.
    frame = rows_to_frame(rows)
    roundtripped = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame))))
    assert roundtripped == rows

    vals = row_field_values(roundtripped[1])
    assert vals[sg.SG_HOME_SKATERS] == 5.0
    assert vals[sg.SG_AWAY_SKATERS] == 5.0
    assert vals[sg.SG_IS_EMPTY_NET] == 1.0
    assert math.isnan(vals[sg.SG_DOWN])

    # Non-NHL row emits NaN for NHL optional fields.
    non_nhl = EspnPlayRow(1, datetime(2026, 1, 10, 0, 0, tzinfo=_UTC), 7, 0, 1, 900, False)
    non_nhl_vals = row_field_values(non_nhl)
    assert math.isnan(non_nhl_vals[sg.SG_HOME_SKATERS])
    assert math.isnan(non_nhl_vals[sg.SG_AWAY_SKATERS])
    assert math.isnan(non_nhl_vals[sg.SG_IS_EMPTY_NET])

    bad_skaters = frame.copy()
    bad_skaters.loc[0, "home_skaters"] = 2.0
    with pytest.raises(ValueError, match="home_skaters"):
        frame_to_rows(bad_skaters)

    bad_empty_net = frame.copy()
    bad_empty_net.loc[0, "is_empty_net"] = 2.0
    with pytest.raises(ValueError, match="is_empty_net"):
        frame_to_rows(bad_empty_net)
