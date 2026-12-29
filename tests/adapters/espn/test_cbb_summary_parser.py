"""Unit tests for the ESPN CBB ``summary["plays"]`` parser, retroactive-edit filter & PIT."""

from __future__ import annotations

import io
import math
from datetime import datetime, timedelta, timezone
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.constant import ESPN_NFL_MAX_PLAYS_PER_PAYLOAD
from rivus.adapters.espn.nfl_summary_parser import (
    MAX_CBB_RETROACTIVE_EDIT_FRACTION,
    parse_nfl_summary,
    row_field_values,
    summary_has_plays,
)
from rivus.adapters.espn.play_row_frame import frame_to_rows, rows_to_frame
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import parquet_bytes
from rivus.core.prediction_markets.game_market import gamestate_fields as sg
from rivus.core.prediction_markets.game_market.types import GamestateParserKey

_UTC = timezone.utc


def _cbb_summary(
    plays: list[EspnPlay],
    *,
    completed: bool = True,
    extra_keys: dict[str, object] | None = None,
) -> EspnSummary:
    payload: dict[str, object] = {
        "header": {
            "competitions": [
                {
                    "status": {
                        "type": {"state": "post" if completed else "in", "completed": completed}
                    }
                }
            ]
        },
        "plays": plays,
    }
    if extra_keys is not None:
        payload.update(extra_keys)
    return cast(EspnSummary, payload)


def _play(
    wallclock: str,
    period_clock: tuple[int, str],
    scores: tuple[int, int],
) -> EspnPlay:
    period, clock = period_clock
    home_score, away_score = scores
    return cast(
        EspnPlay,
        {
            "sequenceNumber": "1",
            "wallclock": wallclock,
            "period": {"number": period},
            "clock": {"displayValue": clock},
            "homeScore": home_score,
            "awayScore": away_score,
        },
    )


def test_cbb_countdown_halves_and_multi_ot_clocks_and_bounds() -> None:
    plays = [
        _play("2026-03-19T18:00:00Z", (1, "20:00"), (0, 0)),
        _play("2026-03-19T18:25:00Z", (1, "0:00"), (34, 31)),
        _play("2026-03-19T18:45:00Z", (2, "20:00"), (34, 31)),
        _play("2026-03-19T19:15:00Z", (2, "0:00"), (68, 68)),
        _play("2026-03-19T19:20:00Z", (3, "5:00"), (68, 68)),
        _play("2026-03-19T19:28:00Z", (3, "0:00"), (75, 75)),
        _play("2026-03-19T19:33:00Z", (4, "5:00"), (75, 75)),
        _play("2026-03-19T19:41:00Z", (4, "0:00"), (83, 81)),
    ]
    rows = parse_nfl_summary(_cbb_summary(plays, completed=True), GamestateParserKey.CBB_PLAYS)
    assert [r.sequence for r in rows] == list(range(1, 9))
    assert [r.period for r in rows] == [1, 1, 2, 2, 3, 3, 4, 4]
    assert [r.period_seconds_remaining for r in rows] == [1200, 0, 1200, 0, 300, 0, 300, 0]
    assert [(r.home_score, r.away_score) for r in rows[-2:]] == [(75, 75), (83, 81)]
    assert [r.ended for r in rows] == [False] * 7 + [True]

    in_progress = parse_nfl_summary(
        _cbb_summary(plays, completed=False), GamestateParserKey.CBB_PLAYS
    )
    assert [r.ended for r in in_progress] == [False] * 8

    # Countdown over-limit clocks fail loudly across halves (>1200s) and OT (>300s).
    for bad_period, bad_clock in ((1, "20:01"), (2, "21:00"), (3, "5:01"), (4, "6:00")):
        with pytest.raises(ValueError, match="exceeds period length"):
            parse_nfl_summary(
                _cbb_summary([_play("2026-03-19T18:00:00Z", (bad_period, bad_clock), (0, 0))]),
                GamestateParserKey.CBB_PLAYS,
            )


def test_cbb_retroactive_edit_filter_recovers_small_fraction_and_rejects_corrupted_game() -> None:
    assert MAX_CBB_RETROACTIVE_EDIT_FRACTION == pytest.approx(0.05)
    t0 = datetime(2026, 3, 19, 18, 0, 0, tzinfo=_UTC)
    # 50 plays where 2 plays (4% <= 5%) carry post-game scorekeeper edits stamped +2h later.
    plays: list[EspnPlay] = []
    for idx in range(50):
        wc = t0 + timedelta(seconds=idx * 45)
        if idx in (12, 31):
            wc = t0 + timedelta(hours=3)
        period = 1 if idx < 25 else 2
        rem = 1200 - (idx % 25) * 45
        clock = f"{rem // 60}:{rem % 60:02d}"
        plays.append(_play(wc.strftime("%Y-%m-%dT%H:%M:%SZ"), (period, clock), (idx, idx)))

    rows = parse_nfl_summary(_cbb_summary(plays, completed=True), GamestateParserKey.CBB_PLAYS)
    assert len(rows) == 48
    kept_seqs = {r.sequence for r in rows}
    assert 13 not in kept_seqs and 32 not in kept_seqs
    # Strictly non-decreasing wallclocks with zero lookahead (timestamps never moved earlier).
    for prev, nxt in zip(rows, rows[1:], strict=False):
        assert nxt.wallclock >= prev.wallclock
    assert rows[-1].ended is True

    # Corrupted game (mirrors ESPN 401823474: >5% plays have overwritten post-game stamps) fails.
    corrupted = list(plays)
    for idx in range(5):
        corrupted[idx] = _play(
            (t0 + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ"), (1, "19:00"), (idx, 0)
        )
    with pytest.raises(ValueError, match="retroactive-edit plays"):
        parse_nfl_summary(_cbb_summary(corrupted, completed=True), GamestateParserKey.CBB_PLAYS)


def test_cbb_minor_backwards_jitter_delays_causally_and_never_reads_injuries() -> None:
    plays = [
        _play("2026-03-19T18:05:00Z", (1, "15:00"), (10, 8)),
        _play("2026-03-19T18:04:30Z", (1, "14:40"), (12, 8)),
        cast(
            EspnPlay,
            {
                "sequenceNumber": "99",
                "period": {"number": 1},
                "clock": {"displayValue": "14:30"},
                "homeScore": 99,
                "awayScore": 99,
            },
        ),
        _play("2026-03-19T18:06:00Z", (2, "0:00"), (72, 65)),
    ]

    class _NoInjuriesSummary(dict[str, object]):
        def __getitem__(self, key: str) -> object:
            if key == "injuries":
                raise AssertionError("CBB parser must never read summary['injuries']")
            return super().__getitem__(key)

        def get(self, key: str, default: object = None) -> object:
            if key == "injuries":
                raise AssertionError("CBB parser must never read summary['injuries']")
            return super().get(key, default)

    summary = cast(EspnSummary, _NoInjuriesSummary(_cbb_summary(plays, completed=True)))
    assert summary_has_plays(summary, GamestateParserKey.CBB_PLAYS)
    assert not summary_has_plays(
        cast(EspnSummary, {"header": summary["header"]}), GamestateParserKey.CBB_PLAYS
    )

    rows = parse_nfl_summary(summary, GamestateParserKey.CBB_PLAYS)
    assert [r.sequence for r in rows] == [1, 2, 4]
    # 30s backwards jitter delayed forward to 18:05:00Z (zero lookahead); untimed play 3 skipped.
    assert rows[1].wallclock == datetime(2026, 3, 19, 18, 5, 0, tzinfo=_UTC)
    assert rows[-1].ended is True

    frame = rows_to_frame(rows)
    roundtripped = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame))))
    assert roundtripped == rows

    vals = row_field_values(roundtripped[-1])
    assert vals[sg.SG_HOME_SCORE] == 72.0
    assert vals[sg.SG_AWAY_SCORE] == 65.0
    assert vals[sg.SG_PERIOD] == 2.0
    assert vals[sg.SG_PERIOD_SECONDS_REMAINING] == 0.0
    assert vals[sg.SG_LIVE] == 0.0
    assert vals[sg.SG_ENDED] == 1.0
    assert math.isnan(vals[sg.SG_DOWN])
    assert math.isnan(vals[sg.SG_HOME_SKATERS])

    # Over-limit play payload fails loudly.
    too_many = _cbb_summary([plays[0]] * (ESPN_NFL_MAX_PLAYS_PER_PAYLOAD + 1))
    with pytest.raises(ValueError, match=f"more than {ESPN_NFL_MAX_PLAYS_PER_PAYLOAD}"):
        summary_has_plays(too_many, GamestateParserKey.CBB_PLAYS)


def _cbb_summary_with_teams(
    plays: list[EspnPlay],
    *,
    home_id: str = "150",
    away_id: str = "251",
    completed: bool = True,
) -> EspnSummary:
    return cast(
        EspnSummary,
        {
            "header": {
                "competitions": [
                    {
                        "status": {
                            "type": {
                                "state": "post" if completed else "in",
                                "completed": completed,
                            }
                        },
                        "competitors": [
                            {"homeAway": "home", "team": {"id": home_id}},
                            {"homeAway": "away", "team": {"id": away_id}},
                        ],
                    }
                ]
            },
            "plays": plays,
        },
    )


def _box_play(
    wallclock: str,
    period_clock: tuple[int, str],
    scores: tuple[int, int],
    *,
    team_id: str,
    **extra: object,
) -> EspnPlay:
    period, clock = period_clock
    home_score, away_score = scores
    payload: dict[str, object] = {
        "sequenceNumber": "1",
        "wallclock": wallclock,
        "period": {"number": period},
        "clock": {"displayValue": clock},
        "homeScore": home_score,
        "awayScore": away_score,
        "team": {"id": team_id},
        "type": {"text": extra.get("type_text", "")},
        "text": extra.get("text", ""),
        "shootingPlay": extra.get("shooting", False),
        "scoringPlay": extra.get("scoring", False),
        "pointsAttempted": extra.get("points_attempted", 0),
        "scoreValue": extra.get("score_value", 0),
    }
    if "participants" in extra and extra["participants"] is not None:
        payload["participants"] = extra["participants"]
    return cast(EspnPlay, payload)


def test_cbb_causal_boxscore_nov2025_and_2026_ast_ot_team_reb_deadball_and_team_tov() -> None:
    """Verify causal CBB box-score reconstruction across both ESPN AST text formats, OT, live
    team vs deadball rebounds, player + team turnovers, and strict zero-boxscore/injuries reads."""
    plays = [
        # Nov 2025 format ("Assisted by ...") with 2 participants -> home 3PM/3PA/FGM/FGA/AST +1.
        _box_play(
            "2025-11-04T23:01:00Z",
            (1, "19:40"),
            (3, 0),
            team_id="150",
            type_text="JumpShot",
            text="Dame Sarr made Three Point Jumper. Assisted by Maliq Brown.",
            shooting=True,
            scoring=True,
            points_attempted=3,
            score_value=3,
            participants=[{"athlete": {"id": "p1"}}, {"athlete": {"id": "p2"}}],
        ),
        # Jan-Dec 2026 format ("(X assists)") with 2 participants -> away FGM/FGA/AST +1.
        _box_play(
            "2025-11-04T23:01:30Z",
            (1, "19:10"),
            (3, 2),
            team_id="251",
            type_text="LayUpShot",
            text="Denzel Aberdeen makes driving layup (Andrija Jelavic assists)",
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
            participants=[{"athlete": {"id": "p3"}}, {"athlete": {"id": "p4"}}],
        ),
        # Missed 3PT (blocked, 2 participants on missed shot must NOT count as an assist!).
        _box_play(
            "2025-11-04T23:02:00Z",
            (1, "18:45"),
            (3, 2),
            team_id="150",
            type_text="JumpShot",
            text="Shot blocked",
            shooting=True,
            scoring=False,
            points_attempted=3,
            score_value=0,
            participants=[{"athlete": {"id": "p1"}}, {"athlete": {"id": "p9"}}],
        ),
        # Live team offensive rebound (participants == []) -> MUST be included in OREB & REB.
        _box_play(
            "2025-11-04T23:02:05Z",
            (1, "18:40"),
            (3, 2),
            team_id="150",
            type_text="Offensive Rebound",
            text="Duke Offensive Rebound.",
            participants=[],
        ),
        # Player defensive rebound -> away DREB & REB +1.
        _box_play(
            "2025-11-04T23:02:40Z",
            (1, "18:05"),
            (3, 2),
            team_id="251",
            type_text="Defensive Rebound",
            text="Player Defensive Rebound.",
            participants=[{"athlete": {"id": "p3"}}],
        ),
        # Dead ball rebound -> MUST be excluded from OREB/DREB/REB.
        _box_play(
            "2025-11-04T23:03:00Z",
            (1, "17:45"),
            (3, 2),
            team_id="150",
            type_text="Dead Ball Rebound",
            text="Duke Deadball Team Rebound.",
            participants=[],
        ),
        # Free throws: 1 made (spaceless MadeFreeThrow without pointsAttempted), 1 missed ->
        # home FTM=1, FTA=2 (must NOT touch FGA/AST).
        _box_play(
            "2025-11-04T23:03:10Z",
            (1, "17:45"),
            (4, 2),
            team_id="150",
            type_text="MadeFreeThrow",
            text="Free throw 1 of 2 made",
            shooting=True,
            scoring=True,
            score_value=1,
            participants=[{"athlete": {"id": "p1"}}, {"athlete": {"id": "p2"}}],
        ),
        _box_play(
            "2025-11-04T23:03:20Z",
            (1, "17:45"),
            (4, 2),
            team_id="150",
            type_text="MissedFreeThrow",
            text="Free throw 2 of 2 missed",
            shooting=True,
            scoring=False,
            points_attempted=1,
            score_value=0,
            participants=[{"athlete": {"id": "p1"}}],
        ),
        # Player turnover with embedded newline + team turnover with participants == [].
        _box_play(
            "2025-11-04T23:04:00Z",
            (1, "17:00"),
            (4, 2),
            team_id="251",
            type_text="Lost Ball\nTurnover",
            text="Luke McEldon bad pass\nturnover",
            participants=[{"athlete": {"id": "p3"}}],
        ),
        _box_play(
            "2025-11-04T23:04:30Z",
            (2, "10:00"),
            (4, 2),
            team_id="251",
            type_text="Lost Ball Turnover",
            text="Texas Turnover.",
            participants=[],
        ),
        # OT period 3 unassisted made 2PT + live team defensive rebound.
        _box_play(
            "2025-11-05T00:55:00Z",
            (3, "2:15"),
            (6, 2),
            team_id="150",
            type_text="LayUpShot",
            text="Unassisted layup",
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
            participants=[{"athlete": {"id": "p1"}}],
        ),
        _box_play(
            "2025-11-05T00:56:00Z",
            (3, "0:00"),
            (6, 2),
            team_id="150",
            type_text="Defensive Rebound",
            text="Duke Defensive Rebound.",
            participants=[],
        ),
    ]

    class _StrictNoBoxscoreNoInjuries(dict[str, object]):
        def __getitem__(self, key: str) -> object:
            if key in ("injuries", "boxscore"):
                raise AssertionError(f"CBB parser must never read summary[{key!r}]")
            return super().__getitem__(key)

        def get(self, key: str, default: object = None) -> object:
            if key in ("injuries", "boxscore"):
                raise AssertionError(f"CBB parser must never read summary[{key!r}]")
            return super().get(key, default)

    summary = cast(
        EspnSummary, _StrictNoBoxscoreNoInjuries(_cbb_summary_with_teams(plays, completed=True))
    )
    rows = parse_nfl_summary(summary, GamestateParserKey.CBB_PLAYS)
    assert len(rows) == len(plays)

    # First row: home FG% is 1/1 = 1.0, away FGA is 0 -> away FG% is None (NaN in field values).
    assert rows[0].home_fg_pct == pytest.approx(1.0)
    assert rows[0].away_fg_pct is None
    assert math.isnan(row_field_values(rows[0])[sg.SG_AWAY_FG_PCT])

    # Final OT row totals.
    last = rows[-1]
    assert last.period == 3
    assert last.ended is True
    assert (last.home_fgm, last.home_fga) == (2, 3)
    assert last.home_fg_pct == pytest.approx(2.0 / 3.0)
    assert (last.home_3pm, last.home_3pa) == (1, 2)
    assert (last.home_ftm, last.home_fta) == (1, 2)
    assert (last.home_oreb, last.home_dreb, last.home_reb) == (1, 1, 2)
    assert last.home_tov == 0
    assert last.home_ast == 1

    assert (last.away_fgm, last.away_fga) == (1, 1)
    assert last.away_fg_pct == pytest.approx(1.0)
    assert (last.away_3pm, last.away_3pa) == (0, 0)
    assert (last.away_ftm, last.away_fta) == (0, 0)
    assert (last.away_oreb, last.away_dreb, last.away_reb) == (0, 1, 1)
    assert last.away_tov == 2
    assert last.away_ast == 1

    # Full parquet roundtrip preserves every box-score field exactly.
    frame = rows_to_frame(rows)
    roundtripped = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame))))
    assert roundtripped == rows
    vals = row_field_values(roundtripped[-1])
    assert vals[sg.SG_HOME_FG_PCT] == pytest.approx(2.0 / 3.0)
    assert vals[sg.SG_HOME_REB] == 2.0
    assert vals[sg.SG_AWAY_TOV] == 2.0
    assert vals[sg.SG_HOME_AST] == 1.0
    assert vals[sg.SG_AWAY_AST] == 1.0


def test_cbb_retroactive_edit_preserves_non_substitution_stat_delta_causally() -> None:
    """Retroactive Substitution edit is dropped cleanly; a retroactively edited shooting play
    defers its stat delta until running-max wallclock reaches its edit stamp (zero lookahead,
    zero silently lost stats)."""
    t0 = datetime(2026, 1, 17, 19, 0, 0, tzinfo=_UTC)
    plays: list[EspnPlay] = []
    for idx in range(50):
        wc = t0 + timedelta(seconds=idx * 30)
        period = 1 if idx < 25 else 2
        rem = 1200 - (idx % 25) * 30
        clock = f"{rem // 60}:{rem % 60:02d}"
        if idx == 5:
            # Retroactive Substitution stamped +5m later: dropped, zero stat impact.
            plays.append(
                _box_play(
                    (t0 + timedelta(seconds=5 * 30 + 300)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (period, clock),
                    (0, 0),
                    team_id="150",
                    type_text="Substitution",
                    text="Player sub",
                )
            )
        elif idx == 10:
            # Retroactive made 3PT stamped at t0 + 600s (matches play idx=20's wallclock).
            plays.append(
                _box_play(
                    (t0 + timedelta(seconds=600)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (period, clock),
                    (3, 0),
                    team_id="150",
                    type_text="JumpShot",
                    text="Three point jumper (Teammate assists)",
                    shooting=True,
                    scoring=True,
                    points_attempted=3,
                    score_value=3,
                    participants=[{"athlete": {"id": "p1"}}, {"athlete": {"id": "p2"}}],
                )
            )
        else:
            plays.append(
                _box_play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (period, clock),
                    (3 if idx >= 10 else 0, 0),
                    team_id="150",
                    type_text="Timeout",
                    text="Official TV Timeout",
                )
            )

    rows = parse_nfl_summary(
        _cbb_summary_with_teams(plays, completed=True), GamestateParserKey.CBB_PLAYS
    )
    assert len(rows) == 48
    # Strictly non-decreasing wallclocks.
    for prev, nxt in zip(rows, rows[1:], strict=False):
        assert nxt.wallclock >= prev.wallclock
    # Before edit timestamp (t0 + 600s), deferred stat delta must NOT leak early (zero lookahead).
    before_edit = [r for r in rows if r.wallclock < t0 + timedelta(seconds=600)]
    at_or_after_edit = [r for r in rows if r.wallclock >= t0 + timedelta(seconds=600)]
    assert before_edit and at_or_after_edit
    assert all(r.home_fgm == 0 and r.home_3pm == 0 and r.home_ast == 0 for r in before_edit)
    # Once running-max wallclock reaches t0 + 600s, the deferred delta is applied causally.
    assert all(r.home_fgm == 1 and r.home_3pm == 1 and r.home_ast == 1 for r in at_or_after_edit)


def test_legacy_sg_gamestate_parquet_without_boxscore_columns_loads_cleanly_as_none_nan() -> None:
    """Stored 7-col or 16-col parquets without CBB box-score columns read cleanly as None on
    EspnPlayRow and NaN in row_field_values."""
    legacy_df = pd.DataFrame(
        {
            "sequence": [1, 2],
            "timestamp": pd.to_datetime(["2026-01-17T19:01:00Z", "2026-01-17T20:55:00Z"], utc=True),
            "home_score": [2, 70],
            "away_score": [0, 64],
            "period": [1, 2],
            "period_seconds_remaining": [1150, 0],
            "ended": [False, True],
        }
    )
    rows = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(legacy_df))))
    assert len(rows) == 2
    assert rows[-1].home_score == 70
    assert rows[-1].home_fgm is None
    assert rows[-1].home_fg_pct is None
    assert rows[-1].home_ast is None
    vals = row_field_values(rows[-1])
    for name in sg.SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES:
        assert math.isnan(vals[name])


def test_nba_and_nfl_parsers_leave_cbb_boxscore_fields_none_and_nan() -> None:
    """Non-regression: NBA and NFL parsers keep all CBB box-score fields None / NaN."""
    nba_summary = cast(
        EspnSummary,
        {
            "header": {
                "competitions": [
                    {
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "1"}},
                            {"homeAway": "away", "team": {"id": "2"}},
                        ],
                    }
                ]
            },
            "plays": [
                _box_play(
                    "2026-01-17T19:01:00Z",
                    (1, "11:30"),
                    (3, 0),
                    team_id="1",
                    type_text="JumpShot",
                    shooting=True,
                    scoring=True,
                    points_attempted=3,
                    score_value=3,
                    participants=[{"athlete": {"id": "a"}}, {"athlete": {"id": "b"}}],
                )
            ],
        },
    )
    nba_rows = parse_nfl_summary(nba_summary, GamestateParserKey.NBA_PLAYS)
    assert len(nba_rows) == 1
    assert nba_rows[0].home_fgm is None
    for name in sg.SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES:
        assert math.isnan(row_field_values(nba_rows[0])[name])

    nfl_summary = cast(
        EspnSummary,
        {
            "header": {
                "competitions": [
                    {
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "10"}},
                            {"homeAway": "away", "team": {"id": "20"}},
                        ],
                    }
                ]
            },
            "drives": {
                "previous": [
                    {
                        "plays": [
                            {
                                "sequenceNumber": "100",
                                "wallclock": "2026-01-17T18:05:00Z",
                                "period": {"number": 1},
                                "clock": {"displayValue": "14:50"},
                                "homeScore": 7,
                                "awayScore": 0,
                                "isTurnover": False,
                                "end": {
                                    "down": 1,
                                    "distance": 10,
                                    "yardLine": 25,
                                    "yardsToEndzone": 75,
                                    "team": {"id": "20"},
                                },
                            }
                        ]
                    }
                ]
            },
        },
    )
    nfl_rows = parse_nfl_summary(nfl_summary, GamestateParserKey.NFL_SUMMARY)
    assert len(nfl_rows) == 1
    assert nfl_rows[0].down == 1
    assert nfl_rows[0].home_fgm is None
    for name in sg.SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES:
        assert math.isnan(row_field_values(nfl_rows[0])[name])
