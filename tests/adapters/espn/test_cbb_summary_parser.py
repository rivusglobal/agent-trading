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
