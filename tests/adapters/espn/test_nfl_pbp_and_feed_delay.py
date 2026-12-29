"""Regression tests for ``SPORTS_GAME_GAMESTATE`` feed delay and NFL ``sg_*`` fields."""

from __future__ import annotations

import io
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.espn.descriptor import ESPN_SPORTS_PBP_FEED
from rivus.adapters.espn.nfl_summary_parser import parse_nfl_summary, row_field_values
from rivus.adapters.espn.play_row_frame import frame_to_rows, rows_to_frame
from rivus.adapters.espn.types import EspnPlay, EspnPlayRow, EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import sports_backtest_gamestate_seed
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import parquet_bytes
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.timestamp_convention import stamped_parquet_bytes
from rivus.core.market_data.closure.object import (
    declared_object_path,
    source_prefix,
    sports_object_requirements,
    stage_closure_objects,
)
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.game_market import gamestate_fields as sg
from rivus.core.prediction_markets.game_market.types import GamestateParserKey
from rivus.core.research.features.bar.grid import BarGrid

_NFL_INSTRUMENT = "polymarket_sports:nfl-atl-ind-2025-11-09"
_FREQ = "5m"
_HOME_ID = "11"
_AWAY_ID = "1"


def _nfl_summary(
    plays: list[EspnPlay],
    *,
    competitors: object = None,
    include_competitors: bool = True,
    completed: bool = True,
) -> EspnSummary:
    competition: dict[str, object] = {
        "status": {"type": {"state": "post" if completed else "in", "completed": completed}},
    }
    if include_competitors:
        competition["competitors"] = (
            [
                {"homeAway": "home", "team": {"id": _HOME_ID, "abbreviation": "IND"}},
                {"homeAway": "away", "team": {"id": _AWAY_ID, "abbreviation": "ATL"}},
            ]
            if competitors is None
            else competitors
        )
    return cast(
        EspnSummary,
        {
            "header": {"competitions": [competition]},
            "drives": {"previous": [{"team": {"id": _HOME_ID}, "plays": plays}]},
        },
    )


def _real_shaped_plays() -> list[EspnPlay]:
    return [
        {
            "sequenceNumber": "3900",
            "wallclock": "2025-11-09T14:35:07Z",
            "homeScore": 0,
            "awayScore": 0,
            "period": {"number": 1},
            "clock": {"displayValue": "15:00"},
            "type": {"text": "Kickoff"},
            "start": {
                "down": 0,
                "distance": 0,
                "yardLine": 65,
                "yardsToEndzone": 65,
                "team": {"id": _AWAY_ID},
            },
            "end": {
                "down": 1,
                "distance": 10,
                "yardLine": 25,
                "yardsToEndzone": 75,
                "team": {"id": _HOME_ID},
            },
            "isTurnover": False,
        },
        {
            "sequenceNumber": "6200",
            "wallclock": "2025-11-09T14:35:53Z",
            "homeScore": 0,
            "awayScore": 0,
            "period": {"number": 1},
            "clock": {"displayValue": "14:55"},
            "type": {"text": "Rush"},
            "start": {
                "down": 1,
                "distance": 10,
                "yardLine": 25,
                "yardsToEndzone": 75,
                "team": {"id": _HOME_ID},
            },
            "end": {
                "down": 2,
                "distance": 8,
                "yardLine": 27,
                "yardsToEndzone": 73,
                "team": {"id": _HOME_ID},
            },
            "isTurnover": False,
        },
        {
            "sequenceNumber": "34900",
            "wallclock": "2025-11-09T14:45:52Z",
            "homeScore": 0,
            "awayScore": 7,
            "period": {"number": 1},
            "clock": {"displayValue": "7:14"},
            "type": {"text": "Sack Opp Fumble Recovery"},
            "start": {
                "down": 3,
                "distance": 8,
                "yardLine": 54,
                "yardsToEndzone": 54,
                "team": {"id": _AWAY_ID},
            },
            "end": {
                "down": 1,
                "distance": 10,
                "yardLine": 77,
                "yardsToEndzone": 23,
                "team": {"id": _HOME_ID},
            },
            "isTurnover": True,
        },
        {
            "sequenceNumber": "40200",
            "wallclock": "2025-11-09T14:47:41Z",
            "homeScore": 7,
            "awayScore": 7,
            "period": {"number": 1},
            "clock": {"displayValue": "5:10"},
            "type": {"text": "Rushing Touchdown"},
            "start": {
                "down": 1,
                "distance": 1,
                "yardLine": 99,
                "yardsToEndzone": 1,
                "team": {"id": _HOME_ID},
            },
            "end": {
                "down": -1,
                "distance": 10,
                "yardLine": 100,
                "yardsToEndzone": 0,
                "team": {"id": _HOME_ID},
            },
            "isTurnover": False,
        },
        {
            "sequenceNumber": "41000",
            "wallclock": "2025-11-09T14:48:30Z",
            "homeScore": 7,
            "awayScore": 7,
            "period": {"number": 1},
            "clock": {"displayValue": "5:10"},
            "type": {"text": "Official Timeout"},
            "end": {
                "down": -1,
                "distance": 0,
                "yardLine": 85,
                "yardsToEndzone": 0,
                "team": {"id": _AWAY_ID},
            },
            "isTurnover": False,
        },
        {
            "sequenceNumber": "99000",
            "wallclock": "2025-11-09T17:30:00Z",
            "homeScore": 24,
            "awayScore": 17,
            "period": {"number": 4},
            "clock": {"displayValue": "0:00"},
            "type": {"text": "End of Game"},
            "end": {
                "down": 0,
                "distance": 10,
                "yardLine": 85,
                "yardsToEndzone": 15,
                "team": {"id": _HOME_ID},
            },
            "isTurnover": False,
        },
    ]


def test_sports_gamestate_closure_kind_is_wired_to_espn_sports_pbp_feed() -> None:
    assert ESPN_SPORTS_PBP_FEED == FeedId("espn_sports_pbp")
    assert ClosureObjectKind.SPORTS_GAME_GAMESTATE.delayed_by_feed == ESPN_SPORTS_PBP_FEED
    assert ClosureObjectKind.SPORTS_GAME_GAMESTATE.require_delay_feed() == ESPN_SPORTS_PBP_FEED
    assert ClosureObjectKind.SPORTS_GAME_BARS.delayed_by_feed is None


def test_rivus_config_validates_espn_sports_pbp_feed_delay() -> None:
    cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "instruments": [_NFL_INSTRUMENT],
            "feed_delay_seconds": {"espn_sports_pbp": 45},
        }
    )
    assert cfg.feed_delay(ESPN_SPORTS_PBP_FEED) == 45

    default_cfg = RivusConfig.from_dict({"mode": "backtest", "instruments": [_NFL_INSTRUMENT]})
    assert default_cfg.feed_delay(ESPN_SPORTS_PBP_FEED) == 0

    for bad_value in (-1, True, 86401, 1.5, "30"):
        with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
            RivusConfig.from_dict(
                {
                    "mode": "backtest",
                    "instruments": [_NFL_INSTRUMENT],
                    "feed_delay_seconds": {"espn_sports_pbp": bad_value},
                }
            )

    with pytest.raises(ConfigValidationError, match="paper and live"):
        RivusConfig(
            mode=ExecutionMode.PAPER,
            instruments=[_NFL_INSTRUMENT],
            feed_delay_seconds={ESPN_SPORTS_PBP_FEED: 15},
        ).validate()


def test_nfl_summary_parses_post_play_state_turnovers_possession_and_non_scrimmage_nans() -> None:
    rows = parse_nfl_summary(_nfl_summary(_real_shaped_plays()), GamestateParserKey.NFL_SUMMARY)
    assert len(rows) == 6

    # Kickoff: post-play state is receiving home team's 1st & 10 at own 25 (75 yds to endzone).
    kickoff = row_field_values(rows[0])
    assert kickoff[sg.SG_DOWN] == 1.0
    assert kickoff[sg.SG_DISTANCE] == 10.0
    assert kickoff[sg.SG_YARD_LINE] == 25.0
    assert kickoff[sg.SG_YARDS_TO_ENDZONE] == 75.0
    assert kickoff[sg.SG_HOME_POSSESSION] == 1.0
    assert kickoff[sg.SG_IS_TURNOVER] == 0.0

    # Scrimmage rush: post-play state (2nd & 8 at 27, 73 to go), NOT start (1st & 10) or next play.
    rush = row_field_values(rows[1])
    assert rush[sg.SG_DOWN] == 2.0
    assert rush[sg.SG_DISTANCE] == 8.0
    assert rush[sg.SG_YARD_LINE] == 27.0
    assert rush[sg.SG_YARDS_TO_ENDZONE] == 73.0
    assert rush[sg.SG_HOME_POSSESSION] == 1.0
    assert rush[sg.SG_IS_TURNOVER] == 0.0

    # Turnover: away fumbled, home recovers -> 1st & 10 at 77 (23 to go), home_poss=1, turnover=1.
    turnover = row_field_values(rows[2])
    assert turnover[sg.SG_DOWN] == 1.0
    assert turnover[sg.SG_DISTANCE] == 10.0
    assert turnover[sg.SG_YARD_LINE] == 77.0
    assert turnover[sg.SG_YARDS_TO_ENDZONE] == 23.0
    assert turnover[sg.SG_HOME_POSSESSION] == 1.0
    assert turnover[sg.SG_IS_TURNOVER] == 1.0

    # Non-scrimmage ends (TD down=-1, Official Timeout down=-1, End of Game down=0):
    # down/distance/yard_line/yards_to_endzone MUST be NaN, never fabricated 0.0 or sentinel 10/85.
    for row, expected_home_poss in ((rows[3], 1.0), (rows[4], 0.0), (rows[5], 1.0)):
        vals = row_field_values(row)
        assert math.isnan(vals[sg.SG_DOWN])
        assert math.isnan(vals[sg.SG_DISTANCE])
        assert math.isnan(vals[sg.SG_YARD_LINE])
        assert math.isnan(vals[sg.SG_YARDS_TO_ENDZONE])
        assert vals[sg.SG_HOME_POSSESSION] == expected_home_poss
        assert vals[sg.SG_IS_TURNOVER] == 0.0


def test_nfl_missing_end_unmapped_team_and_missing_competitors_emit_nan() -> None:
    plays: list[EspnPlay] = [
        {
            "sequenceNumber": "100",
            "wallclock": "2025-11-09T14:35:00Z",
            "homeScore": 0,
            "awayScore": 0,
            "period": {"number": 1},
            "clock": {"displayValue": "15:00"},
        },
        {
            "sequenceNumber": "200",
            "wallclock": "2025-11-09T14:36:00Z",
            "homeScore": 0,
            "awayScore": 0,
            "period": {"number": 1},
            "clock": {"displayValue": "14:30"},
            "end": {
                "down": 2,
                "distance": 0,
                "yardLine": 40,
                "yardsToEndzone": 0,
                "team": {"id": "999"},
            },
        },
    ]
    rows = parse_nfl_summary(_nfl_summary(plays), GamestateParserKey.NFL_SUMMARY)
    no_end = row_field_values(rows[0])
    for name in (
        sg.SG_DOWN,
        sg.SG_DISTANCE,
        sg.SG_YARD_LINE,
        sg.SG_YARDS_TO_ENDZONE,
        sg.SG_HOME_POSSESSION,
        sg.SG_IS_TURNOVER,
    ):
        assert math.isnan(no_end[name])

    zero_sentinels = row_field_values(rows[1])
    assert zero_sentinels[sg.SG_DOWN] == 2.0
    assert math.isnan(zero_sentinels[sg.SG_DISTANCE])
    assert zero_sentinels[sg.SG_YARD_LINE] == 40.0
    assert math.isnan(zero_sentinels[sg.SG_YARDS_TO_ENDZONE])
    assert math.isnan(zero_sentinels[sg.SG_HOME_POSSESSION])
    assert math.isnan(zero_sentinels[sg.SG_IS_TURNOVER])

    no_comp_rows = parse_nfl_summary(
        _nfl_summary(_real_shaped_plays()[:1], include_competitors=False),
        GamestateParserKey.NFL_SUMMARY,
    )
    assert math.isnan(row_field_values(no_comp_rows[0])[sg.SG_HOME_POSSESSION])


@pytest.mark.parametrize(
    ("bad_play_patch", "match"),
    [
        ({"end": {"down": True, "distance": 10, "yardLine": 25, "yardsToEndzone": 75}}, "end.down"),
        ({"end": {"down": 5, "distance": 10, "yardLine": 25, "yardsToEndzone": 75}}, "end.down"),
        ({"end": {"down": -2, "distance": 10, "yardLine": 25, "yardsToEndzone": 75}}, "end.down"),
        (
            {"end": {"down": 1, "distance": False, "yardLine": 25, "yardsToEndzone": 75}},
            "end.distance",
        ),
        (
            {"end": {"down": 1, "distance": -1, "yardLine": 25, "yardsToEndzone": 75}},
            "end.distance",
        ),
        (
            {"end": {"down": 1, "distance": 101, "yardLine": 25, "yardsToEndzone": 75}},
            "end.distance",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": True, "yardsToEndzone": 75}},
            "end.yardLine",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": -1, "yardsToEndzone": 75}},
            "end.yardLine",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": 101, "yardsToEndzone": 75}},
            "end.yardLine",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": 25, "yardsToEndzone": True}},
            "end.yardsToEndzone",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": 25, "yardsToEndzone": -1}},
            "end.yardsToEndzone",
        ),
        (
            {"end": {"down": 1, "distance": 10, "yardLine": 25, "yardsToEndzone": 101}},
            "end.yardsToEndzone",
        ),
        ({"isTurnover": 1}, "isTurnover"),
        ({"isTurnover": "true"}, "isTurnover"),
        ({"end": "bad"}, "play end"),
        ({"end": {"down": 1, "team": {"id": 11}}}, "end.team.id"),
    ],
)
def test_nfl_parser_rejects_malformed_types_and_bounds(
    bad_play_patch: dict[str, object], match: str
) -> None:
    play = cast(
        EspnPlay,
        {
            "sequenceNumber": "100",
            "wallclock": "2025-11-09T14:35:00Z",
            "homeScore": 0,
            "awayScore": 0,
            "period": {"number": 1},
            "clock": {"displayValue": "15:00"},
            **bad_play_patch,
        },
    )
    with pytest.raises(ValueError, match=match):
        parse_nfl_summary(_nfl_summary([play]), GamestateParserKey.NFL_SUMMARY)


def test_nfl_parser_rejects_corrupt_competitors() -> None:
    play = _real_shaped_plays()[0]
    with pytest.raises(ValueError, match="share team id"):
        parse_nfl_summary(
            _nfl_summary(
                [play],
                competitors=[
                    {"homeAway": "home", "team": {"id": "11"}},
                    {"homeAway": "away", "team": {"id": "11"}},
                ],
            ),
            GamestateParserKey.NFL_SUMMARY,
        )
    with pytest.raises(ValueError, match="duplicate home"):
        parse_nfl_summary(
            _nfl_summary(
                [play],
                competitors=[
                    {"homeAway": "home", "team": {"id": "11"}},
                    {"homeAway": "home", "team": {"id": "12"}},
                ],
            ),
            GamestateParserKey.NFL_SUMMARY,
        )


def test_stage_closure_objects_shifts_sports_gamestate_and_leaks_zero_raw_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = parse_nfl_summary(_nfl_summary(_real_shaped_plays()), GamestateParserKey.NFL_SUMMARY)
    raw_stamps = [r.wallclock for r in rows]
    gs_frame = rows_to_frame(rows)
    bars_frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([raw_stamps[0], raw_stamps[1]], utc=True),
            "open": [0.55, 0.56],
            "high": [0.57, 0.58],
            "low": [0.54, 0.55],
            "close": [0.56, 0.57],
            "volume": [100.0, 120.0],
        }
    )

    backend = LocalStorageBackend(tmp_path / "durable")
    reqs = sports_object_requirements(_NFL_INSTRUMENT, _FREQ)
    bars_req, gs_req = reqs
    backend.write_bytes(
        f"{source_prefix(bars_req)}20251109_20251109.parquet",
        stamped_parquet_bytes(bars_frame),
    )
    backend.write_bytes(
        f"{source_prefix(gs_req)}20251109_20251109_sg_gamestate.parquet",
        parquet_bytes(gs_frame),
    )

    delay_seconds = 45
    scratch = tmp_path / "scratch"
    config = RivusConfig(
        mode=ExecutionMode.BACKTEST,
        instruments=[_NFL_INSTRUMENT],
        feed_delay_seconds={ESPN_SPORTS_PBP_FEED: delay_seconds},
    )
    skipped = stage_closure_objects(reqs, backend, scratch, config=config)
    assert skipped == {}

    staged_gs_path = declared_object_path(scratch, gs_req)
    staged_df = pd.read_parquet(io.BytesIO(staged_gs_path.read_bytes()))
    staged_stamps = list(
        pd.DatetimeIndex(pd.to_datetime(staged_df["timestamp"], utc=True)).to_pydatetime()
    )
    expected_shifted = [t + timedelta(seconds=delay_seconds) for t in raw_stamps]
    assert staged_stamps == expected_shifted
    # No unshifted raw play timestamps may leak into any staged column.
    assert set(staged_stamps).isdisjoint(set(raw_stamps))
    assert not any(col != "timestamp" and "time" in col.lower() for col in staged_df.columns)

    # Seed FieldStore from the staged delayed object and verify as-of visibility.
    monkeypatch.setattr(sports_backtest_gamestate_seed, "closure_object_root", lambda: scratch)
    store = FieldStore(
        {d.name: d for d in sg.sports_gamestate_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "field_store"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.ENGINE),
    )
    sports_backtest_gamestate_seed.seed_sports_game(
        store, _NFL_INSTRUMENT, _FREQ, sg.SPORTS_GAMESTATE_FIELD_NAMES
    )

    # 1 second before first shifted observation -> nothing visible yet.
    just_before_first = raw_stamps[0] + timedelta(seconds=delay_seconds - 1)
    assert store.read_raw(_NFL_INSTRUMENT, sg.SG_DOWN, 1, just_before_first) == []
    grid = BarGrid(Frequency(_FREQ), MarketCalendar.CONTINUOUS)
    (aligned_before,) = store.read_aligned(_NFL_INSTRUMENT, sg.SG_DOWN, 1, grid, just_before_first)
    assert math.isnan(aligned_before)

    # At exact shifted timestamp of play 0 (kickoff) -> play 0 visible, play 1 not yet visible.
    at_play0_visible = raw_stamps[0] + timedelta(seconds=delay_seconds)
    assert_allclose(
        [o.value for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_DOWN, 1, at_play0_visible)],
        [1.0],
    )
    assert_allclose(
        [
            o.value
            for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_YARDS_TO_ENDZONE, 1, at_play0_visible)
        ],
        [75.0],
    )

    # At exact shifted timestamp of turnover (play 2) -> turnover=1.0, home_poss=1.0, yte=23.0.
    at_turnover_visible = raw_stamps[2] + timedelta(seconds=delay_seconds)
    assert_allclose(
        [
            o.value
            for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_IS_TURNOVER, 1, at_turnover_visible)
        ],
        [1.0],
    )
    assert_allclose(
        [
            o.value
            for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_HOME_POSSESSION, 1, at_turnover_visible)
        ],
        [1.0],
    )
    assert_allclose(
        [
            o.value
            for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_YARDS_TO_ENDZONE, 1, at_turnover_visible)
        ],
        [23.0],
    )

    # Negative control: delay=0 stages exact unshifted timestamps.
    zero_scratch = tmp_path / "scratch_zero"
    zero_config = RivusConfig(mode=ExecutionMode.BACKTEST, instruments=[_NFL_INSTRUMENT])
    assert stage_closure_objects(reqs, backend, zero_scratch, config=zero_config) == {}
    zero_df = pd.read_parquet(declared_object_path(zero_scratch, gs_req))
    assert (
        list(pd.DatetimeIndex(pd.to_datetime(zero_df["timestamp"], utc=True)).to_pydatetime())
        == raw_stamps
    )


def test_legacy_six_field_parquet_is_backward_compatible_for_both_old_and_new_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2025, 11, 9, 14, 35, 0, tzinfo=timezone.utc)
    t1 = datetime(2025, 11, 9, 14, 36, 0, tzinfo=timezone.utc)
    legacy_df = pd.DataFrame(
        {
            "sequence": [100, 200],
            "timestamp": pd.to_datetime([t0, t1], utc=True),
            "home_score": [0, 7],
            "away_score": [0, 0],
            "period": [1, 1],
            "period_seconds_remaining": [900, 840],
            "ended": [False, True],
        }
    )

    rows = frame_to_rows(legacy_df)
    assert rows == [
        EspnPlayRow(100, t0, 0, 0, 1, 900, False),
        EspnPlayRow(200, t1, 7, 0, 1, 840, True),
    ]

    backend = LocalStorageBackend(tmp_path / "durable")
    reqs = sports_object_requirements(_NFL_INSTRUMENT, _FREQ)
    bars_req, gs_req = reqs
    bars_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([t0], utc=True),
            "open": [0.5],
            "high": [0.5],
            "low": [0.5],
            "close": [0.5],
            "volume": [10.0],
        }
    )
    backend.write_bytes(
        f"{source_prefix(bars_req)}20251109_20251109.parquet",
        stamped_parquet_bytes(bars_df),
    )
    backend.write_bytes(
        f"{source_prefix(gs_req)}20251109_20251109_sg_gamestate.parquet",
        parquet_bytes(legacy_df),
    )
    scratch = tmp_path / "scratch"
    cfg = RivusConfig(
        mode=ExecutionMode.BACKTEST,
        instruments=[_NFL_INSTRUMENT],
        feed_delay_seconds={ESPN_SPORTS_PBP_FEED: 30},
    )
    assert stage_closure_objects(reqs, backend, scratch, config=cfg) == {}

    monkeypatch.setattr(sports_backtest_gamestate_seed, "closure_object_root", lambda: scratch)
    store = FieldStore(
        {d.name: d for d in sg.sports_gamestate_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "store"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.ENGINE),
    )
    sports_backtest_gamestate_seed.seed_sports_game(
        store,
        _NFL_INSTRUMENT,
        _FREQ,
        (sg.SG_HOME_SCORE, sg.SG_DOWN, sg.SG_HOME_POSSESSION, sg.SG_IS_TURNOVER),
    )
    after_t1 = t1 + timedelta(seconds=30)
    assert_allclose(
        [o.value for o in store.read_raw(_NFL_INSTRUMENT, sg.SG_HOME_SCORE, 1, after_t1)],
        [7.0],
    )
    for new_field in (sg.SG_DOWN, sg.SG_HOME_POSSESSION, sg.SG_IS_TURNOVER):
        obs = store.read_raw(_NFL_INSTRUMENT, new_field, 1, after_t1)
        assert len(obs) == 1
        assert math.isnan(obs[0].value)


def test_play_row_frame_roundtrip_and_corrupt_optional_cell_rejection() -> None:
    rows = parse_nfl_summary(_nfl_summary(_real_shaped_plays()), GamestateParserKey.NFL_SUMMARY)
    frame = rows_to_frame(rows)
    roundtripped = frame_to_rows(pd.read_parquet(io.BytesIO(parquet_bytes(frame))))
    assert roundtripped == rows

    bad_down = frame.copy()
    bad_down.loc[0, "down"] = 1.5
    with pytest.raises(ValueError, match="whole integer"):
        frame_to_rows(bad_down)

    bad_range = frame.copy()
    bad_range.loc[0, "down"] = 5.0
    with pytest.raises(ValueError, match="out of bounds"):
        frame_to_rows(bad_range)

    bad_flag = frame.copy()
    bad_flag.loc[0, "home_possession"] = 2.0
    with pytest.raises(ValueError, match="0.0, 1.0, or NaN"):
        frame_to_rows(bad_flag)
