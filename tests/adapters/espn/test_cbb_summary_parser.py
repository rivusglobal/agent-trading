"""Unit tests for the ESPN CBB ``summary["plays"]`` parser, retroactive-edit filter & PIT."""

from __future__ import annotations

import io
import math
import time
from datetime import datetime, timedelta, timezone
from typing import cast

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.adapters.espn.constant import ESPN_NFL_MAX_PLAYS_PER_PAYLOAD
from rivus.adapters.espn.nfl_summary_parser import (
    CBB_LIVE_MIN_PLAYS_DENOMINATOR,
    MAX_CBB_LIVE_RETROACTIVE_EDIT_FRACTION,
    MAX_CBB_RETROACTIVE_EDIT_FRACTION,
    MAX_WALLCLOCK_SKEW,
    _skew_valid_keep_mask,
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
    assert rows[0].home_ft_pct is None
    assert rows[0].away_ft_pct is None
    assert math.isnan(row_field_values(rows[0])[sg.SG_AWAY_FG_PCT])
    assert math.isnan(row_field_values(rows[0])[sg.SG_HOME_FT_PCT])
    assert math.isnan(row_field_values(rows[0])[sg.SG_AWAY_FT_PCT])

    # Final OT row totals.
    last = rows[-1]
    assert last.period == 3
    assert last.ended is True
    assert (last.home_fgm, last.home_fga) == (2, 3)
    assert last.home_fg_pct == pytest.approx(2.0 / 3.0)
    assert (last.home_3pm, last.home_3pa) == (1, 2)
    assert (last.home_ftm, last.home_fta) == (1, 2)
    assert last.home_ft_pct == pytest.approx(0.5)
    assert (last.home_oreb, last.home_dreb, last.home_reb) == (1, 1, 2)
    assert last.home_tov == 0
    assert last.home_ast == 1

    assert (last.away_fgm, last.away_fga) == (1, 1)
    assert last.away_fg_pct == pytest.approx(1.0)
    assert (last.away_3pm, last.away_3pa) == (0, 0)
    assert (last.away_ftm, last.away_fta) == (0, 0)
    assert last.away_ft_pct is None
    assert (last.away_oreb, last.away_dreb, last.away_reb) == (0, 1, 1)
    assert last.away_tov == 2
    assert last.away_ast == 1

    # Full parquet roundtrip preserves every box-score field exactly.
    frame = rows_to_frame(rows)
    roundtripped = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame))))
    assert roundtripped == rows
    vals = row_field_values(roundtripped[-1])
    assert vals[sg.SG_HOME_FG_PCT] == pytest.approx(2.0 / 3.0)
    assert vals[sg.SG_HOME_FT_PCT] == pytest.approx(0.5)
    assert math.isnan(vals[sg.SG_AWAY_FT_PCT])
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


def test_nfl_parser_leaves_basketball_boxscore_fields_none_and_nan() -> None:
    """Non-regression: NFL parser keeps all basketball box-score fields None / NaN."""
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


def test_cbb_clock_reset_dip_drops_only_dip_play_without_cascading() -> None:
    """A single downward wallclock dip (e.g., an earlier play sorted after a clock-reset stoppage)
    must drop only that play rather than cascading across preceding normal plays, and must flush
    its boxscore delta causally on the next kept play."""
    t0 = datetime(2026, 12, 29, 4, 0, 0, tzinfo=_UTC)
    plays: list[EspnPlay] = []
    # 50 plays: idx 0..19 normal (15s spacing), idx 20..29 stoppage at 0:56 (12s spacing -> 108s),
    # idx 30 single downward dip stamped 120s before idx 29 (before officials put 1s back),
    # idx 31..49 normal continuing monotonically after idx 29.
    for idx in range(50):
        if idx < 20:
            wc = t0 + timedelta(seconds=idx * 15)
            clock = f"{(1200 - idx * 15) // 60}:{(1200 - idx * 15) % 60:02d}"
            plays.append(
                _box_play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (1, clock),
                    (idx, 0),
                    team_id="150",
                    type_text="Timeout",
                )
            )
        elif idx < 30:
            wc = t0 + timedelta(seconds=300 + (idx - 20) * 12)
            plays.append(
                _box_play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (1, "0:56"),
                    (20 + (idx - 20), 0),
                    team_id="150",
                    type_text="MadeFreeThrow",
                    shooting=True,
                    scoring=True,
                    points_attempted=1,
                    score_value=1,
                )
            )
        elif idx == 30:
            # Downward dip: stamped at t0 + 288s (120s before idx 29 at t0 + 408s).
            wc = t0 + timedelta(seconds=288)
            plays.append(
                _box_play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (1, "0:55"),
                    (30, 0),
                    team_id="251",
                    type_text="Offensive Rebound",
                    text="Away Offensive Rebound",
                )
            )
        else:
            wc = t0 + timedelta(seconds=420 + (idx - 31) * 15)
            rem = max(0, 54 - (idx - 31))
            plays.append(
                _box_play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (1, f"0:{rem:02d}"),
                    (30, 0),
                    team_id="150",
                    type_text="Timeout",
                )
            )

    rows = parse_nfl_summary(
        _cbb_summary_with_teams(plays, completed=True), GamestateParserKey.CBB_PLAYS
    )
    # Only play 31 (0-indexed idx=30) is dropped; all 10 preceding free throws (seqs 21..30) stay!
    assert len(rows) == 49
    kept_seqs = {r.sequence for r in rows}
    assert 31 not in kept_seqs
    assert set(range(21, 31)).issubset(kept_seqs)
    for prev, nxt in zip(rows, rows[1:], strict=False):
        assert nxt.wallclock >= prev.wallclock
    # All 10 made free throws are credited in real time by seq 30; the dropped dip's offensive
    # rebound delta (away_oreb=1) is NOT leaked before seq 30 and flushes causally at seq 32.
    by_seq = {r.sequence: r for r in rows}
    assert by_seq[30].home_ftm == 10
    assert by_seq[30].away_oreb == 0
    assert by_seq[32].away_oreb == 1
    assert rows[-1].home_ftm == 10
    assert rows[-1].away_oreb == 1


def test_cbb_live_partial_prefix_floors_denominator_and_still_rejects_corruption() -> None:
    """In-progress (completed=False) games floor the denominator at 200 plays while also enforcing
    a 25% relative cap on the observed prefix so early live edits pass without accepting heavily
    corrupted small prefixes; completed games keep the strict 5% cap."""
    assert CBB_LIVE_MIN_PLAYS_DENOMINATOR == 200
    assert MAX_CBB_LIVE_RETROACTIVE_EDIT_FRACTION == pytest.approx(0.25)
    t0 = datetime(2026, 12, 29, 4, 0, 0, tzinfo=_UTC)

    def _build_plays(total: int, retro_indices: set[int]) -> list[EspnPlay]:
        out: list[EspnPlay] = []
        for idx in range(total):
            wc = (
                t0 + timedelta(hours=12) - timedelta(seconds=idx * 120)
                if idx in retro_indices
                else t0 + timedelta(seconds=idx * 20)
            )
            period = 1 if idx < 150 else 2
            rem = max(0, 1200 - (idx % 150) * 8)
            out.append(
                _play(
                    wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    (period, f"{rem // 60}:{rem % 60:02d}"),
                    (idx, 0),
                )
            )
        return out

    # Realistic early partial prefixes pass live: 2/15 (13.3%) and 3/50 (6.0%).
    early_15 = _build_plays(15, {3, 4})
    live_rows = parse_nfl_summary(
        _cbb_summary(early_15, completed=False), GamestateParserKey.CBB_PLAYS
    )
    assert len(live_rows) == 13
    assert all(not r.ended for r in live_rows)
    for prev, nxt in zip(live_rows, live_rows[1:], strict=False):
        assert nxt.wallclock >= prev.wallclock

    early_50 = _build_plays(50, {5, 18, 32})
    assert (
        len(
            parse_nfl_summary(_cbb_summary(early_50, completed=False), GamestateParserKey.CBB_PLAYS)
        )
        == 47
    )

    # Same 15-play feed marked completed=True enforces exact 5% cap and rejects.
    with pytest.raises(ValueError, match="retroactive-edit plays"):
        parse_nfl_summary(_cbb_summary(early_15, completed=True), GamestateParserKey.CBB_PLAYS)

    # Small corrupted live prefixes (dropped <= 10 but high fraction) fail closed.
    for total, bad_count in ((11, 10), (10, 9), (12, 10), (20, 10), (2, 1), (39, 10)):
        corrupted_small = _build_plays(total, set(range(bad_count)))
        with pytest.raises(ValueError, match="retroactive-edit plays"):
            parse_nfl_summary(
                _cbb_summary(corrupted_small, completed=False), GamestateParserKey.CBB_PLAYS
            )

    # Exact boundaries: 10/40 (25.0% <= 25%, 10/200 = 5.0%) passes; 10/50 passes; 11/50 rejects.
    live_10_of_40 = _build_plays(40, set(range(10)))
    assert (
        len(
            parse_nfl_summary(
                _cbb_summary(live_10_of_40, completed=False), GamestateParserKey.CBB_PLAYS
            )
        )
        == 30
    )
    live_10 = _build_plays(50, set(range(10)))
    assert (
        len(parse_nfl_summary(_cbb_summary(live_10, completed=False), GamestateParserKey.CBB_PLAYS))
        == 40
    )
    live_11 = _build_plays(50, set(range(11)))
    with pytest.raises(ValueError, match="retroactive-edit plays"):
        parse_nfl_summary(_cbb_summary(live_11, completed=False), GamestateParserKey.CBB_PLAYS)

    # Above 200 plays, live uses exact total (16/300 = 5.33% > 5% rejects).
    live_over_cap = _build_plays(300, set(range(16)))
    with pytest.raises(ValueError, match="retroactive-edit plays"):
        parse_nfl_summary(
            _cbb_summary(live_over_cap, completed=False), GamestateParserKey.CBB_PLAYS
        )

    # Genuinely corrupted feed (40% out-of-order timestamps) rejects for both completed and live.
    corrupted_300 = _build_plays(300, set(range(0, 240, 2)))
    for is_done in (True, False):
        with pytest.raises(ValueError, match="retroactive-edit plays"):
            parse_nfl_summary(
                _cbb_summary(corrupted_300, completed=is_done), GamestateParserKey.CBB_PLAYS
            )


def test_cbb_tie_breaking_preserves_earlier_normal_plays_and_live_boxscore_monotonicity() -> None:
    """On equal-length optimal subsequences, tie-breaking must keep earlier normal plays rather
    than dropping them for later downward dips, preventing live boxscore counter regressions."""
    t0 = datetime(2026, 12, 29, 4, 0, 0, tzinfo=_UTC)

    # Completed 25-play game: [0 (made FG), -100 (dip), 10, 20, ..., 230].
    plays_single_tie: list[EspnPlay] = [
        _box_play(
            t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            (1, "19:50"),
            (2, 0),
            team_id="150",
            type_text="LayUpShot",
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
        ),
        _box_play(
            (t0 - timedelta(seconds=100)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            (1, "19:45"),
            (2, 0),
            team_id="251",
            type_text="Defensive Rebound",
        ),
    ]
    for idx in range(2, 25):
        wc = t0 + timedelta(seconds=(idx - 1) * 10)
        rem = 1180 - idx * 10
        plays_single_tie.append(
            _box_play(
                wc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                (1, f"{rem // 60}:{rem % 60:02d}"),
                (2, 0),
                team_id="150",
                type_text="Timeout",
            )
        )

    rows = parse_nfl_summary(
        _cbb_summary_with_teams(plays_single_tie, completed=True), GamestateParserKey.CBB_PLAYS
    )
    assert len(rows) == 24
    assert rows[0].sequence == 1
    assert rows[0].home_fgm == 1
    assert 2 not in {r.sequence for r in rows}
    assert rows[1].away_dreb == 1

    # Equal-sized multi-play dip tie: [0, 10, -200, -190, 20, 30, ..., 410] keeps opening plays.
    offsets_multi_tie = [0, 10, -200, -190, *[20 + 10 * i for i in range(40)]]
    multi_plays = [
        _play(
            (t0 + timedelta(seconds=off)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            (1, f"{(1200 - idx * 10) // 60}:{(1200 - idx * 10) % 60:02d}"),
            (idx, 0),
        )
        for idx, off in enumerate(offsets_multi_tie)
    ]
    multi_rows = parse_nfl_summary(
        _cbb_summary(multi_plays, completed=True), GamestateParserKey.CBB_PLAYS
    )
    kept_multi = [r.sequence for r in multi_rows]
    assert kept_multi[:2] == [1, 2]
    assert 3 not in kept_multi and 4 not in kept_multi

    # Live prefix monotonicity across polls: [p1(0, FG), p2..p4] -> +dip(-100) -> +p6(40).
    live_base = [
        plays_single_tie[0],
        *[
            _box_play(
                (t0 + timedelta(seconds=10 * k)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                (1, f"19:{40 - 5 * k:02d}"),
                (2, 0),
                team_id="150",
                type_text="Timeout",
            )
            for k in (1, 2, 3)
        ],
    ]
    live_with_dip = [*live_base, plays_single_tie[1]]
    live_after_dip = [
        *live_with_dip,
        _box_play(
            (t0 + timedelta(seconds=40)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            (1, "19:15"),
            (2, 0),
            team_id="150",
            type_text="Timeout",
        ),
    ]
    for poll_plays, expected_len in ((live_base, 4), (live_with_dip, 4), (live_after_dip, 5)):
        poll_rows = parse_nfl_summary(
            _cbb_summary_with_teams(poll_plays, completed=False), GamestateParserKey.CBB_PLAYS
        )
        assert len(poll_rows) == expected_len
        assert poll_rows[0].sequence == 1
        assert poll_rows[-1].home_fgm == 1

    # Direct mask tie check on minimal growing prefix [0] -> [0, -100] -> [0, -100, 10].
    assert _skew_valid_keep_mask([t0, t0 - timedelta(seconds=100)], MAX_WALLCLOCK_SKEW) == [
        True,
        False,
    ]
    assert _skew_valid_keep_mask(
        [t0, t0 - timedelta(seconds=100), t0 + timedelta(seconds=10)], MAX_WALLCLOCK_SKEW
    ) == [True, False, True]


def test_cbb_extreme_timestamps_and_negative_max_skew() -> None:
    """Timestamps near datetime.max / datetime.min must never raise OverflowError, and negative
    max_skew must fail loudly with ValueError."""
    # Valid ISO timestamp within 60s of datetime.max as a retroactive spike in a 50-play game.
    t0 = datetime(2026, 12, 29, 4, 0, 0, tzinfo=_UTC)
    plays = [
        _play(
            "9999-12-31T23:59:30Z"
            if idx == 10
            else (t0 + timedelta(seconds=idx * 15)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            (1, f"{(1200 - idx * 15) // 60}:{(1200 - idx * 15) % 60:02d}"),
            (idx, 0),
        )
        for idx in range(50)
    ]
    rows = parse_nfl_summary(_cbb_summary(plays, completed=True), GamestateParserKey.CBB_PLAYS)
    assert len(rows) == 49
    assert 11 not in {r.sequence for r in rows}

    # Timestamps near datetime.max and datetime.min directly in _skew_valid_keep_mask.
    near_max = [
        datetime(9999, 12, 31, 23, 59, 0, tzinfo=_UTC),
        datetime(9999, 12, 31, 23, 59, 30, tzinfo=_UTC),
    ]
    assert _skew_valid_keep_mask(near_max, MAX_WALLCLOCK_SKEW) == [True, True]
    near_min = [
        datetime(1, 1, 1, 0, 0, 30, tzinfo=_UTC),
        datetime(1, 1, 1, 0, 5, 0, tzinfo=_UTC),
    ]
    assert _skew_valid_keep_mask(near_min, MAX_WALLCLOCK_SKEW) == [True, True]

    # Negative max_skew fails loudly even on empty or single-element inputs.
    for sample in ([], [t0], [t0, t0 + timedelta(seconds=10)]):
        with pytest.raises(ValueError, match="max_skew must be non-negative"):
            _skew_valid_keep_mask(sample, timedelta(seconds=-1))


def _bruteforce_lex_first_skew_valid_mask(offsets: list[int], max_skew_s: int) -> list[bool]:
    n = len(offsets)
    best_len = 0
    best_keep = [False] * n
    for mask in range(1, 1 << n):
        count = mask.bit_count()
        if count < best_len:
            continue
        running_max = -(10**9)
        valid = True
        for idx in range(n):
            if not (mask & (1 << idx)):
                continue
            val = offsets[idx]
            if val > running_max:
                running_max = val
            elif running_max - val > max_skew_s:
                valid = False
                break
        if not valid:
            continue
        candidate = [bool(mask & (1 << idx)) for idx in range(n)]
        if count > best_len or candidate > best_keep:
            best_len = count
            best_keep = candidate
    return best_keep


@settings(max_examples=200, deadline=None)
@given(
    offsets=st.lists(st.integers(min_value=0, max_value=300), min_size=0, max_size=11),
)
def test_skew_valid_keep_mask_matches_exact_bruteforce_oracle(offsets: list[int]) -> None:
    """Property check: _skew_valid_keep_mask always returns the exact lexicographically first
    maximum-length skew-valid subsequence (including non-transitive chains and ties)."""
    t0 = datetime(2026, 12, 29, 4, 0, 0, tzinfo=_UTC)
    wallclocks = [t0 + timedelta(seconds=off) for off in offsets]
    keep = _skew_valid_keep_mask(wallclocks, MAX_WALLCLOCK_SKEW)
    assert keep == _bruteforce_lex_first_skew_valid_mask(offsets, 60)

    kept_wcs = [wc for wc, flag in zip(wallclocks, keep, strict=True) if flag]
    if kept_wcs:
        running_max = kept_wcs[0]
        for wc in kept_wcs[1:]:
            if wc > running_max:
                running_max = wc
            assert running_max - wc <= MAX_WALLCLOCK_SKEW


def test_skew_valid_keep_mask_performance_on_large_play_count() -> None:
    """O(n log n) scaling sanity check: 6,000 plays with mixed upward spikes and downward dips
    complete rapidly with exact anomaly isolation (no quadratic blowup)."""
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=_UTC)
    n = 6000
    spike_indices = set(range(50, n, 120))
    dip_indices = set(range(110, n, 120))
    wallclocks: list[datetime] = []
    for idx in range(n):
        if idx in spike_indices:
            wallclocks.append(t0 + timedelta(seconds=n * 10 + idx))
        elif idx in dip_indices:
            wallclocks.append(t0 - timedelta(seconds=500))
        else:
            wallclocks.append(t0 + timedelta(seconds=idx * 5))

    start = time.perf_counter()
    keep = _skew_valid_keep_mask(wallclocks, MAX_WALLCLOCK_SKEW)
    elapsed = time.perf_counter() - start

    expected_dropped = spike_indices | dip_indices
    actual_dropped = {idx for idx, flag in enumerate(keep) if not flag}
    assert actual_dropped == expected_dropped
    assert elapsed < 2.0


def test_nba_plays_populates_boxscore_and_ft_pct_with_edge_cases() -> None:
    """NBA_PLAYS accumulates all basketball box-score fields including ft_pct and enforces
    zero-attempt NaN semantics, monotonicity, and OT/sub-minute clocks."""
    plays: list[EspnPlay] = [
        # Play 1: home assisted made 3PT.
        _box_play(
            "2026-01-17T19:01:00Z",
            (1, "11:30"),
            (3, 0),
            team_id="1",
            type_text="Jump Shot",
            text="Home Player makes 26-foot three point jumper (Teammate assists)",
            shooting=True,
            scoring=True,
            points_attempted=3,
            score_value=3,
            participants=[{"athlete": {"id": "h1"}}, {"athlete": {"id": "h2"}}],
        ),
        # Play 2: missing team id and text -> safely ignored, counters unchanged.
        cast(
            EspnPlay,
            {
                "sequenceNumber": "2",
                "wallclock": "2026-01-17T19:01:15Z",
                "period": {"number": 1},
                "clock": {"displayValue": "11:15"},
                "homeScore": 3,
                "awayScore": 0,
            },
        ),
        # Play 3: away unassisted made 2PT layup.
        _box_play(
            "2026-01-17T19:01:30Z",
            (1, "11:00"),
            (3, 2),
            team_id="2",
            type_text="Driving Layup Shot",
            text="Away Player makes driving layup",
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
            participants=[{"athlete": {"id": "a1"}}],
        ),
        # Play 4: away missed 3PT (2 participants for block must NOT increment assists).
        _box_play(
            "2026-01-17T19:01:45Z",
            (1, "45.3"),
            (3, 2),
            team_id="2",
            type_text="Jump Shot",
            text="Away Player misses three point jumper (Home Player blocks)",
            shooting=True,
            scoring=False,
            points_attempted=3,
            score_value=0,
            participants=[{"athlete": {"id": "a1"}}, {"athlete": {"id": "h3"}}],
        ),
        # Play 5: home missed 2PT.
        _box_play(
            "2026-01-17T19:02:00Z",
            (2, "10:00"),
            (3, 2),
            team_id="1",
            type_text="Hook Turnaround Bank",
            text="Home Player misses 8-foot hook shot",
            shooting=True,
            scoring=False,
            points_attempted=2,
            score_value=0,
            participants=[{"athlete": {"id": "h1"}}],
        ),
        # Play 6: home made FT 1 of 2 (small backward wallclock step <= 5 min delays stamp).
        _box_play(
            "2026-01-17T19:01:20Z",
            (4, "2:00"),
            (4, 2),
            team_id="1",
            type_text="Free Throw - 1 of 2",
            text="Home Player makes free throw 1 of 2",
            shooting=True,
            scoring=True,
            points_attempted=1,
            score_value=1,
            participants=[{"athlete": {"id": "h1"}}],
        ),
        # Play 7: home missed FT 2 of 2.
        _box_play(
            "2026-01-17T19:02:30Z",
            (4, "2:00"),
            (4, 2),
            team_id="1",
            type_text="Free Throw - 2 of 2",
            text="Home Player misses free throw 2 of 2",
            shooting=True,
            scoring=False,
            points_attempted=1,
            score_value=0,
            participants=[{"athlete": {"id": "h1"}}],
        ),
        # Play 8: OT assisted made 2PT for away, sub-minute clock "0.0".
        _box_play(
            "2026-01-17T19:05:00Z",
            (5, "0.0"),
            (4, 4),
            team_id="2",
            type_text="Jump Shot",
            text="Away Player makes 18-foot jumper (Teammate assists)",
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
            participants=[{"athlete": {"id": "a1"}}, {"athlete": {"id": "a2"}}],
        ),
    ]
    summary = cast(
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
            "plays": plays,
        },
    )
    rows = parse_nfl_summary(summary, GamestateParserKey.NBA_PLAYS)
    assert len(rows) == len(plays)

    # First row: away has 0 FGA and 0 FTA, home has 0 FTA -> all zero-attempt pcts are None / NaN.
    first_vals = row_field_values(rows[0])
    assert rows[0].home_fg_pct == pytest.approx(1.0)
    assert rows[0].away_fg_pct is None
    assert rows[0].home_ft_pct is None
    assert rows[0].away_ft_pct is None
    assert first_vals[sg.SG_HOME_FG_PCT] == pytest.approx(1.0)
    assert math.isnan(first_vals[sg.SG_AWAY_FG_PCT])
    assert math.isnan(first_vals[sg.SG_HOME_FT_PCT])
    assert math.isnan(first_vals[sg.SG_AWAY_FT_PCT])

    # Small backward wallclock step at play 6 is clamped to running max without raising.
    assert rows[5].wallclock == rows[4].wallclock
    for prev, nxt in zip(rows, rows[1:], strict=False):
        assert nxt.wallclock >= prev.wallclock
        assert (nxt.home_ftm or 0) >= (prev.home_ftm or 0)
        assert (nxt.home_fta or 0) >= (prev.home_fta or 0)
        assert (nxt.home_ast or 0) >= (prev.home_ast or 0)
        assert (nxt.away_ftm or 0) >= (prev.away_ftm or 0)
        assert (nxt.away_fta or 0) >= (prev.away_fta or 0)
        assert (nxt.away_ast or 0) >= (prev.away_ast or 0)

    # Missing team/text play leaves counters identical to play 1.
    assert rows[1].home_fgm == rows[0].home_fgm
    assert rows[1].away_fgm == rows[0].away_fgm
    assert rows[1].home_ast == rows[0].home_ast

    # Sub-minute clock parsed accurately.
    assert rows[3].period_seconds_remaining == 45
    assert rows[-1].period == 5
    assert rows[-1].period_seconds_remaining == 0
    assert rows[-1].ended is True

    # Verify all 10 fields on the final OT row and in row_field_values.
    last = rows[-1]
    vals = row_field_values(last)
    assert last.home_fg_pct == pytest.approx(0.5)
    assert last.away_fg_pct == pytest.approx(2.0 / 3.0)
    assert (last.home_ftm, last.home_fta) == (1, 2)
    assert last.home_ft_pct == pytest.approx(0.5)
    assert (last.away_ftm, last.away_fta) == (0, 0)
    assert last.away_ft_pct is None
    assert (last.home_ast, last.away_ast) == (1, 1)

    assert vals[sg.SG_HOME_FG_PCT] == pytest.approx(0.5)
    assert vals[sg.SG_AWAY_FG_PCT] == pytest.approx(2.0 / 3.0)
    assert vals[sg.SG_HOME_FTM] == 1.0
    assert vals[sg.SG_AWAY_FTM] == 0.0
    assert vals[sg.SG_HOME_FTA] == 2.0
    assert vals[sg.SG_AWAY_FTA] == 0.0
    assert vals[sg.SG_HOME_FT_PCT] == pytest.approx(0.5)
    assert math.isnan(vals[sg.SG_AWAY_FT_PCT])
    assert vals[sg.SG_HOME_AST] == 1.0
    assert vals[sg.SG_AWAY_AST] == 1.0

    # Full parquet roundtrip preserves both populated and NaN ft_pct values.
    frame = rows_to_frame(rows)
    assert frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame)))) == rows


def test_nba_plays_missing_teams_and_wallclock_skew_guard() -> None:
    """ft_pct fields are registered across sport-neutral gamestate maps; NBA_PLAYS leaves
    box-score fields None without header team IDs and still enforces MAX_NBA_WALLCLOCK_SKEW."""
    assert sg.SG_HOME_FT_PCT in sg.SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES
    assert sg.SG_AWAY_FT_PCT in sg.SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES
    assert sg.SG_HOME_FT_PCT in sg.SPORTS_GAMESTATE_FIELD_NAMES
    assert sg.SG_AWAY_FT_PCT in sg.SPORTS_GAMESTATE_FIELD_NAMES
    assert sg.SG_HOME_FT_PCT in sg.SPORTS_AUX_KEY_TO_GAMESTATE_FIELD
    assert sg.SG_AWAY_FT_PCT in sg.SPORTS_AUX_KEY_TO_GAMESTATE_FIELD
    no_teams_summary = cast(
        EspnSummary,
        {
            "header": {
                "competitions": [{"status": {"type": {"state": "post", "completed": True}}}]
            },
            "plays": [
                _box_play(
                    "2026-01-17T19:01:00Z",
                    (1, "11:30"),
                    (3, 0),
                    team_id="1",
                    type_text="Jump Shot",
                    shooting=True,
                    scoring=True,
                    points_attempted=3,
                    score_value=3,
                    participants=[{"athlete": {"id": "h1"}}, {"athlete": {"id": "h2"}}],
                )
            ],
        },
    )
    no_team_rows = parse_nfl_summary(no_teams_summary, GamestateParserKey.NBA_PLAYS)
    assert no_team_rows[0].home_fgm is None
    assert no_team_rows[0].home_ft_pct is None

    skewed_summary = cast(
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
                _box_play("2026-01-17T19:10:00Z", (1, "10:00"), (0, 0), team_id="1"),
                _box_play("2026-01-17T19:04:00Z", (1, "9:50"), (0, 0), team_id="1"),
            ],
        },
    )
    with pytest.raises(ValueError, match="before the preceding play"):
        parse_nfl_summary(skewed_summary, GamestateParserKey.NBA_PLAYS)
