"""Unit, PIT, 1m BarGrid parity, Core /plays QB, timeouts, box correction, and job tests."""

from __future__ import annotations

import ast
import gzip
import io
import json
import math
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from numpy.testing import assert_allclose
from urllib3.response import HTTPResponse

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_PBP_FEATURES,
    ESPN_NFL_FETCH_CHUNK_BYTES,
    ESPN_NFL_HOME_NET_PASS_YARDS,
    ESPN_NFL_MAX_BODY_BYTES,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_NFL_SEASON_TYPE_POSTSEASON,
    ESPN_NFL_SEASON_TYPE_REGULAR,
)
from rivus.adapters.espn.errors import EspnNflPbpFeaturesError
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.nba_pbp_features_job import EspnPoliteFetchConfig
from rivus.adapters.espn.nfl_pbp_features import (
    nfl_pbp_feature_observations,
    parse_nfl_pbp_features,
)
from rivus.adapters.espn.nfl_pbp_features_job import (
    EspnNflPbpFeaturesPorts,
    NflPbpRawBundle,
    PoliteEspnNflPbpFetcher,
    nfl_pbp_raw_cache_key,
    run_espn_nfl_pbp_features_job,
    run_source,
)
from rivus.adapters.espn.nfl_pbp_features_source import (
    SOURCE,
    nfl_pbp_features_field_definitions,
)
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
    UnrecordableCoverageError,
    ensure_recordable,
    merge_interval,
)
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.series_writer import stage_series_file_with_delay
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.research.features.bar.grid import BarGrid, MarketCalendar
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
HOME_ID = "11"  # IND
AWAY_ID = "33"  # BAL (uses GSIS BLT text alias)
T0 = datetime(2025, 11, 9, 18, 0, 0, tzinfo=UTC)


def _ts(offset_s: int) -> str:
    return (T0 + timedelta(seconds=offset_s)).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class _NflPlay:
    seq: int
    offset_s: int
    period: int
    clock: str
    type_id: str
    type_text: str
    text: str
    start_team_id: str | None
    stat_yardage: int = 0
    is_penalty: bool = False
    penalty: Mapping[str, object] | None = None
    core_participants: tuple[tuple[str, str, str], ...] = ()

    def to_summary_play(self) -> EspnPlay:
        play: dict[str, object] = {
            "id": str(401772636000 + self.seq),
            "sequenceNumber": str(self.seq),
            "period": {"number": self.period},
            "clock": {"displayValue": self.clock},
            "type": {"id": self.type_id, "text": self.type_text},
            "text": self.text,
            "statYardage": self.stat_yardage,
            "isPenalty": self.is_penalty,
            "wallclock": _ts(self.offset_s),
        }
        if self.start_team_id is not None:
            play["start"] = {"team": {"id": self.start_team_id}}
        if self.penalty is not None:
            play["penalty"] = self.penalty
        return cast(EspnPlay, play)

    def to_core_play(self) -> EspnPlay:
        parts = [
            {
                "type": role,
                "athlete": {
                    "$ref": f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/athletes/{aid}"
                },
                "position": {
                    "$ref": f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/positions/{pid}?lang=en"
                },
            }
            for role, aid, pid in self.core_participants
        ]
        return cast(
            EspnPlay,
            {
                "id": str(401772636000 + self.seq),
                "sequenceNumber": str(self.seq),
                "participants": parts,
            },
        )


def _summary(
    plays: list[_NflPlay],
    *,
    completed: bool = True,
    season_type: int = ESPN_NFL_SEASON_TYPE_REGULAR,
    home_abbr: str = "IND",
    away_abbr: str = "BAL",
) -> EspnSummary:
    return cast(
        EspnSummary,
        {
            "header": {
                "season": {"year": 2025, "type": season_type},
                "competitions": [
                    {
                        "status": {"type": {"completed": completed}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "id": HOME_ID,
                                "team": {
                                    "id": HOME_ID,
                                    "abbreviation": home_abbr,
                                    "displayName": "Indianapolis Colts",
                                },
                            },
                            {
                                "homeAway": "away",
                                "id": AWAY_ID,
                                "team": {
                                    "id": AWAY_ID,
                                    "abbreviation": away_abbr,
                                    "displayName": "Baltimore Ravens",
                                },
                            },
                        ],
                    }
                ],
            },
            "drives": {
                "previous": [{"plays": [p.to_summary_play() for p in plays]}],
            },
        },
    )


class _InjuriesAndBoxscoreTrapMapping(Mapping[str, object]):
    """Fails loudly if any Package A code touches ``injuries`` or post-game ``boxscore``."""

    def __init__(self, inner: Mapping[str, object]) -> None:
        self._inner = dict(inner)

    def __getitem__(self, key: str) -> object:
        if key in ("injuries", "boxscore"):
            raise AssertionError(f"Package A must NEVER read summary.{key}")
        return self._inner[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, key: object) -> bool:
        if key in ("injuries", "boxscore"):
            raise AssertionError(f"Package A must NEVER inspect summary.{key}")
        return key in self._inner


class _InMemoryCoverageLedger:
    def __init__(self) -> None:
        self._pins: dict[str, SeriesPin] = {}
        self._intervals: dict[tuple[str, int], list[CoverageInterval]] = {}
        self._contents: dict[str, SeriesContent] = {}

    def content_of(self, series_keys: Sequence[str]) -> dict[str, SeriesContent]:
        return {k: self._contents[k] for k in series_keys if k in self._contents}

    def record_content(self, series_key: str, content: SeriesContent) -> None:
        self._contents[series_key] = content

    def swap_content(
        self, series_key: str, expected: SeriesContent | None, content: SeriesContent
    ) -> bool:
        if self._contents.get(series_key) != expected:
            return False
        self._contents[series_key] = content
        return True

    def coverage_of(self, series_keys: Sequence[str]) -> dict[str, tuple[CoverageInterval, ...]]:
        out: dict[str, tuple[CoverageInterval, ...]] = {}
        for key in series_keys:
            pin = self._pins.get(key)
            held = self._intervals.get((key, 0 if pin is None else pin.epoch), [])
            if held:
                out[key] = tuple(sorted(held, key=lambda iv: (iv.start, iv.kind)))
        return out

    def pin(self, series_key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        return self._pins.setdefault(series_key, SeriesPin(vendor, 0, convention))

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> SeriesPin:
        if interval.vendor is None:
            raise UnrecordableCoverageError("a recorded interval names its vendor")
        ensure_recordable(series_key, interval, now)
        pin = self.pin(series_key, interval.vendor, convention)
        held = self._intervals.setdefault((series_key, pin.epoch), [])
        touching = [iv for iv in held if iv.kind is interval.kind and iv.touches(interval)]
        merged = merge_interval(touching, interval)
        self._intervals[(series_key, pin.epoch)] = [iv for iv in held if iv not in touching] + [
            merged
        ]
        return pin


@pytest.fixture(autouse=True)
def _standalone_ledger_and_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    ledger = _InMemoryCoverageLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    existing = dict(source_registry._sources) if source_registry._sources is not None else {}
    monkeypatch.setattr(source_registry, "_sources", {**existing, SOURCE.client: SOURCE})
    yield


def test_source_contract_and_strict_zero_summary_injuries_reads() -> None:
    root = Path(__file__).resolve().parents[3]
    for fname in ("nfl_pbp_features.py", "nfl_pbp_features_source.py", "nfl_pbp_features_job.py"):
        path = root / "rivus" / "adapters" / "espn" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("injuries", "boxscore"):
                raise AssertionError(f"Forbidden .{node.attr} attribute access in {path}")
            if isinstance(node, ast.Subscript):
                sl = node.slice
                if isinstance(sl, ast.Constant) and sl.value in ("injuries", "boxscore"):
                    raise AssertionError(f"Forbidden summary[{sl.value!r}] in {path}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value in ("injuries", "boxscore"):
                        raise AssertionError(f"Forbidden .get({arg0.value!r}) in {path}")

    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.owned_scope == ("nfl",)
    assert CLIENT_ESPN_NFL_PBP_FEATURES in source_registry.ingestion_sources()
    defs_by_name = {defn.name: defn for defn in nfl_pbp_features_field_definitions()}
    for field_name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES:
        assert field_name in EVENT_FIELD_MAX_AGE_DAYS
        policy = freshness_policy_for(defs_by_name[field_name])
        assert policy.live_capable is True
        assert policy.max_age_days is None

    # Runtime poison test: _InjuriesAndBoxscoreTrapMapping blows up if touched.
    play = _NflPlay(
        seq=100,
        offset_s=10,
        period=1,
        clock="14:40",
        type_id="24",
        type_text="Pass Reception",
        text="A.Luck pass short right to T.Hilton to IND 35 for 12 yards.",
        start_team_id=HOME_ID,
        stat_yardage=12,
        core_participants=(("passer", "qb_h1", "8"),),
    )
    snaps = parse_nfl_pbp_features(
        cast(EspnSummary, _InjuriesAndBoxscoreTrapMapping(_summary([play]))),
        core_plays=(play.to_core_play(),),
        expected_home_code="ind",
        expected_away_code="bal",
    )
    assert len(snaps) == 1


def test_timeouts_sack_fumble_penalty_corrections_and_core_q1_3m_qb() -> None:
    plays = [
        _NflPlay(
            seq=100,
            offset_s=60,
            period=1,
            clock="14:40",
            type_id="24",
            type_text="Pass Reception",
            text="D.Jones pass short right to T.Warren to IND 37 for 12 yards.",
            start_team_id=HOME_ID,
            stat_yardage=12,
            core_participants=(("passer", "qb_h1", "8"),),
        ),
        _NflPlay(
            seq=200,
            offset_s=120,
            period=1,
            clock="13:50",
            type_id="8",
            type_text="Penalty",
            text=(
                "J.Taylor rush for 9 yards."
                "PENALTY on IND-Q.Nelson, False Start, 5 yards, enforced - No Play."
            ),
            start_team_id=HOME_ID,
            stat_yardage=-5,
            is_penalty=True,
            penalty={"yards": 5, "status": {"slug": "accepted"}},
        ),
        # WildCat RB throws pass (position=9, NOT position=8) -> must not trigger qb_changed
        _NflPlay(
            seq=250,
            offset_s=180,
            period=1,
            clock="13:00",
            type_id="3",
            type_text="Pass Incompletion",
            text="J.Taylor pass incomplete short left.",
            start_team_id=HOME_ID,
            core_participants=(("passer", "rb_wildcat", "9"),),
        ),
        # Past Q1+3m (11:50 <= 12:00): statYardage=23 must not corrupt rush yards ("for 8 yards")
        _NflPlay(
            seq=300,
            offset_s=240,
            period=1,
            clock="11:50",
            type_id="5",
            type_text="Rush",
            text=(
                "J.Taylor left end to BAL 45 for 8 yards."
                "PENALTY on BLT-K.Hamilton, Unnecessary Roughness, 15 yards."
            ),
            start_team_id=HOME_ID,
            stat_yardage=23,
            is_penalty=True,
            penalty={"yards": 15, "status": {"slug": "accepted"}},
        ),
        _NflPlay(
            seq=350,
            offset_s=300,
            period=1,
            clock="10:30",
            type_id="21",
            type_text="Timeout",
            text="Timeout #1 by BLT at 10:30.",
            start_team_id=HOME_ID,
        ),
        _NflPlay(
            seq=360,
            offset_s=360,
            period=1,
            clock="10:30",
            type_id="74",
            type_text="Official Timeout",
            text="Official Timeout at 10:30.",
            start_team_id=HOME_ID,
        ),
        # Sack + Opp Fumble Recovery (type=80) with statYardage=+9 return yards
        _NflPlay(
            seq=400,
            offset_s=420,
            period=2,
            clock="05:00",
            type_id="80",
            type_text="Sack Opp Fumble Recovery",
            text=(
                "L.Jackson sacked at BAL 20 for -6 yards. "
                "FUMBLES, RECOVERED by IND at BAL 17 for 9 yards."
            ),
            start_team_id=AWAY_ID,
            stat_yardage=9,
            core_participants=(("sackedBy", "def1", "36"), ("passer", "qb_a1", "8")),
        ),
        # Pass Reception + Own Fumble Recovery (type=9, no penalty -> net statYardage=17)
        _NflPlay(
            seq=450,
            offset_s=480,
            period=2,
            clock="03:00",
            type_id="9",
            type_text="Fumble Recovery (Own)",
            text=(
                "D.Jones pass short right to J.Downs to BAL 30 for 14 yards. "
                "FUMBLES, recovered by IND at BAL 27."
            ),
            start_team_id=HOME_ID,
            stat_yardage=17,
            core_participants=(("passer", "qb_h1", "8"),),
        ),
        # Unsuccessful Coach Challenge on non-timeout play charges away timeout #2
        _NflPlay(
            seq=500,
            offset_s=540,
            period=2,
            clock="01:00",
            type_id="24",
            type_text="Pass Reception",
            text=(
                "D.Jones pass short left to M.Pittman for 5 yards."
                "Baltimore Ravens challenged the spot ruling, and the play was Upheld. "
                "(Timeout #2.)"
            ),
            start_team_id=HOME_ID,
            stat_yardage=5,
            core_participants=(("passer", "qb_h1", "8"),),
        ),
        # Q3 resets timeouts to 3; qb_a2 replaces qb_a1 -> away_qb_changed=1.0
        _NflPlay(
            seq=600,
            offset_s=600,
            period=3,
            clock="14:30",
            type_id="5",
            type_text="Rush",
            text="T.Huntley scrambles left end for 4 yards.",
            start_team_id=AWAY_ID,
            stat_yardage=4,
            core_participants=(("rusher", "qb_a2", "8"),),
        ),
        # OT Q5 regular season resets timeouts to 2
        _NflPlay(
            seq=700,
            offset_s=660,
            period=5,
            clock="09:00",
            type_id="3",
            type_text="Pass Incompletion",
            text="T.Huntley pass incomplete deep middle.",
            start_team_id=AWAY_ID,
            core_participants=(("passer", "qb_a2", "8"),),
        ),
    ]

    snaps = parse_nfl_pbp_features(
        _summary(plays, season_type=ESPN_NFL_SEASON_TYPE_REGULAR),
        core_plays=[p.to_core_play() for p in plays],
        expected_home_code="ind",
        expected_away_code="bal",
    )
    by_offset = {int((s.timestamp - T0).total_seconds()): s for s in snaps}

    s1 = by_offset[60]
    assert (s1.home_qb_started, s1.home_q1_3m_qb_confirmed, s1.home_qb_changed) == (1.0, 0.0, 0.0)
    assert (s1.home_pass_attempts, s1.home_completions, s1.home_net_pass_yards) == (1.0, 1.0, 12.0)
    assert (s1.home_timeouts_remaining, s1.away_timeouts_remaining) == (3.0, 3.0)

    s2 = by_offset[120]
    assert (s2.home_penalty_yards, s2.home_pass_attempts, s2.home_net_pass_yards) == (
        5.0,
        1.0,
        12.0,
    )

    s3 = by_offset[180]
    assert (s3.home_pass_attempts, s3.home_qb_changed) == (2.0, 0.0)

    s4 = by_offset[240]
    assert (s4.home_q1_3m_qb_confirmed, s4.away_qb_started, s4.away_q1_3m_qb_confirmed) == (
        1.0,
        0.0,
        0.0,
    )
    assert s4.away_penalty_yards == 15.0

    assert (by_offset[300].away_timeouts_used, by_offset[300].away_timeouts_remaining) == (1.0, 2.0)
    assert by_offset[360].away_timeouts_remaining == 2.0

    s7 = by_offset[420]
    assert (s7.away_sacks_taken, s7.away_net_pass_yards, s7.away_rush_attempts) == (1.0, -6.0, 0.0)
    assert (s7.away_turnovers, s7.away_qb_started, s7.away_q1_3m_qb_confirmed) == (1.0, 1.0, 1.0)

    s8 = by_offset[480]
    assert (s8.home_pass_attempts, s8.home_completions, s8.home_net_pass_yards) == (3.0, 2.0, 29.0)
    assert s8.home_turnovers == 0.0

    assert (by_offset[540].away_timeouts_used, by_offset[540].away_timeouts_remaining) == (2.0, 1.0)
    assert by_offset[540].home_net_pass_yards == 34.0

    s10 = by_offset[600]
    assert (s10.away_timeouts_remaining, s10.away_timeouts_used) == (3.0, 2.0)
    assert (s10.away_qb_changed, s10.away_q1_3m_qb_confirmed) == (1.0, 0.0)
    assert (s10.away_rush_attempts, s10.away_rush_yards) == (1.0, 4.0)

    s11 = by_offset[660]
    assert (s11.away_timeouts_remaining, s11.home_timeouts_remaining) == (2.0, 2.0)

    # Verify FieldValues conversion and postseason OT timeout rule (3 timeouts in postseason OT)
    post_snaps = parse_nfl_pbp_features(
        _summary(plays, season_type=ESPN_NFL_SEASON_TYPE_POSTSEASON),
        core_plays=[p.to_core_play() for p in plays],
    )
    assert post_snaps[-1].home_timeouts_remaining == 3.0
    assert post_snaps[-1].away_timeouts_remaining == 3.0


def test_fumble_return_td_scrimmage_and_muff_accounting() -> None:
    plays = [
        _NflPlay(
            seq=10,
            offset_s=60,
            period=1,
            clock="14:15",
            type_id="39",
            type_text="Fumble Recovery (Opponent) Touchdown",
            text=(
                "D.Jones pass short right to T.Warren to IND 42 for 12 yards. "
                "FUMBLES, RECOVERED by BLT at IND 42, 42 yards, TOUCHDOWN."
            ),
            start_team_id=HOME_ID,
            stat_yardage=42,
        ),
        _NflPlay(
            seq=20,
            offset_s=120,
            period=1,
            clock="12:30",
            type_id="39",
            type_text="Fumble Recovery (Opponent) Touchdown",
            text=(
                "J.Taylor up the middle to IND 30 for 4 yards. "
                "FUMBLES, RECOVERED by BLT at IND 30, 30 yards, TOUCHDOWN."
            ),
            start_team_id=HOME_ID,
            stat_yardage=30,
        ),
        _NflPlay(
            seq=30,
            offset_s=180,
            period=1,
            clock="10:45",
            type_id="39",
            type_text="Fumble Recovery (Opponent) Touchdown",
            text=(
                "D.Jones sacked at IND 15 for -7 yards. "
                "FUMBLES, RECOVERED by BLT at IND 15, 15 yards, TOUCHDOWN."
            ),
            start_team_id=HOME_ID,
            stat_yardage=15,
        ),
    ]
    snaps = parse_nfl_pbp_features(_summary(plays))
    assert len(snaps) == 3

    s1, s2, s3 = snaps
    assert (s1.home_pass_attempts, s1.home_completions, s1.home_net_pass_yards) == (1.0, 1.0, 12.0)
    assert s1.home_turnovers == 1.0

    assert (s2.home_rush_attempts, s2.home_rush_yards, s2.home_turnovers) == (1.0, 4.0, 2.0)

    assert (s3.home_sacks_taken, s3.home_net_pass_yards, s3.home_turnovers) == (1.0, 5.0, 3.0)


def test_1m_bargrid_pit_alignment_and_feed_delay_prevents_lookahead(tmp_path: Path) -> None:
    plays = [
        _NflPlay(
            seq=100,
            offset_s=10,
            period=1,
            clock="14:40",
            type_id="24",
            type_text="Pass Reception",
            text="D.Jones pass short right to T.Warren for 12 yards.",
            start_team_id=HOME_ID,
            stat_yardage=12,
            core_participants=(("passer", "qb_h1", "8"),),
        ),
        _NflPlay(
            seq=200,
            offset_s=200,  # +3m20s
            period=1,
            clock="11:30",
            type_id="7",
            type_text="Sack",
            text="L.Jackson sacked for -8 yards.",
            start_team_id=AWAY_ID,
            stat_yardage=-8,
            core_participants=(("passer", "qb_a1", "8"),),
        ),
    ]
    snaps = parse_nfl_pbp_features(
        _summary(plays),
        core_plays=[p.to_core_play() for p in plays],
    )
    obs_by_field = nfl_pbp_feature_observations(snaps)
    defs = {d.name: d for d in nfl_pbp_features_field_definitions()}
    canonical = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "canonical"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nfl-bal-ind-2025-11-09"
    for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES:
        canonical.append_many(inst, name, list(obs_by_field[name]))

    # Canonical 1m BarGrid read at T0 + 0s (before play 1 at +10s) MUST be NaN (zero lookahead!)
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    asof = T0 + timedelta(minutes=4)
    vals_net_pass = canonical.read_aligned(inst, ESPN_NFL_HOME_NET_PASS_YARDS, 5, grid, asof)
    assert math.isnan(vals_net_pass[0])
    assert_allclose(vals_net_pass[1:], [12.0, 12.0, 12.0, 12.0])

    # +120s feed_delay_seconds shifts T0+10s -> T0+130s (visible starting at T0+180s = bar index 3!)
    delayed = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "delayed"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    stage_series_file_with_delay(
        canonical.series_path(ESPN_NFL_HOME_NET_PASS_YARDS, inst),
        delayed.series_path(ESPN_NFL_HOME_NET_PASS_YARDS, inst),
        120,
    )
    delayed_vals = delayed.read_aligned(inst, ESPN_NFL_HOME_NET_PASS_YARDS, 5, grid, asof)
    for idx in range(3):
        assert math.isnan(delayed_vals[idx])
    assert_allclose(delayed_vals[3:], [12.0, 12.0])


class _ChunkedRawBody(io.RawIOBase):
    """Streaming file-like body for real ``urllib3.HTTPResponse`` without eager draining."""

    def __init__(self, chunks: Iterator[bytes] | Sequence[bytes]) -> None:
        self._iter = iter(chunks)
        self._buf = bytearray()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            out = bytes(self._buf) + b"".join(self._iter)
            self._buf.clear()
            return out
        while len(self._buf) < size:
            try:
                self._buf.extend(next(self._iter))
            except StopIteration:
                break
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out


def _real_http_response(
    status_code: int,
    chunks: bytes | Iterator[bytes] | Sequence[bytes],
    headers: Mapping[str, str] | None = None,
) -> requests.Response:
    """Build a real ``requests.Response`` backed by ``urllib3.HTTPResponse``."""
    hdrs = dict(headers) if headers is not None else {}
    body_stream: io.RawIOBase | io.BytesIO = (
        io.BytesIO(chunks) if isinstance(chunks, bytes) else _ChunkedRawBody(chunks)
    )
    raw = HTTPResponse(
        body=body_stream,
        headers=hdrs,
        status=status_code,
        preload_content=False,
    )
    resp = requests.Response()
    resp.status_code = status_code
    resp.headers.update(hdrs)
    resp.raw = raw
    return resp


def test_fetcher_politeness_retry_circuit_breaker_and_validation() -> None:
    sleeps: list[float] = []
    clock = [100.0]

    def monotonic() -> float:
        return clock[0]

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        clock[0] += dt

    calls: list[str] = []
    issued: list[requests.Response] = []

    def _json_resp(status_code: int, payload: object) -> requests.Response:
        resp = _real_http_response(
            status_code,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        issued.append(resp)
        return resp

    session = MagicMock(spec=requests.Session)
    session.headers = {}

    def fake_get(url: str, *, params: Mapping[str, str], **kwargs: object) -> requests.Response:
        assert kwargs.get("allow_redirects") is False
        assert kwargs.get("stream") is True
        calls.append(f"{url}?event={params.get('event', '')}&page={params.get('page', '')}")
        if len(calls) == 1:
            return _json_resp(429, {})
        if "summary" in url:
            return _json_resp(
                200,
                {
                    "header": {"competitions": []},
                    "drives": {"previous": []},
                    "injuries": [{"MUST_NEVER": "PERSIST"}],
                    "boxscore": {"teams": []},
                },
            )
        return _json_resp(200, {"pageCount": 1, "items": [{"id": "1", "participants": []}]})

    session.get.side_effect = fake_get
    fetcher = PoliteEspnNflPbpFetcher(
        session=session,
        sleep=sleep,
        monotonic=monotonic,
        config=EspnPoliteFetchConfig(
            min_interval_seconds=0.8,
            max_attempts=3,
            backoff_base_seconds=2.0,
            max_consecutive_throttles=3,
        ),
    )
    bundle = fetcher.fetch("401772636")
    assert "injuries" not in bundle.summary
    assert "boxscore" not in bundle.summary
    assert sleeps[0] == pytest.approx(2.0)  # backoff after 429
    assert len(issued) == len(calls)
    assert all(resp.raw.closed for resp in issued)

    # Bad event ID fails loudly before network
    with pytest.raises(EspnNflPbpFeaturesError, match="invalid ESPN event_id"):
        fetcher.fetch("../etc/passwd")

    # 3 consecutive throttles trip circuit breaker
    session.get.side_effect = lambda *_a, **_kw: _json_resp(403, {})
    with pytest.raises(EspnRequestError, match="x3"):
        fetcher.fetch("401772636")
    assert all(resp.raw.closed for resp in issued)


def _make_security_fetcher(side_effect: object) -> tuple[PoliteEspnNflPbpFetcher, MagicMock]:
    session = MagicMock(spec=requests.Session)
    session.headers = {}
    session.get.side_effect = side_effect
    fetcher = PoliteEspnNflPbpFetcher(
        session=session,
        sleep=lambda _dt: None,
        monotonic=lambda: 100.0,
        config=EspnPoliteFetchConfig(
            min_interval_seconds=0.0,
            max_attempts=2,
            backoff_base_seconds=0.0,
            max_consecutive_throttles=3,
        ),
    )
    return fetcher, session


def test_fetcher_refuses_redirects_and_bad_encoding_or_content_length() -> None:
    redir_resp = _real_http_response(302, b"", {"Location": "https://evil.example/steal"})
    fetcher, session = _make_security_fetcher(lambda *_a, **_kw: redir_resp)
    with pytest.raises(EspnNflPbpFeaturesError, match="redirect refused"):
        fetcher.fetch("401772636")
    assert session.get.call_count == 1
    assert redir_resp.raw.closed is True

    br_drained = [False]

    def br_chunks() -> Iterator[bytes]:
        br_drained[0] = True
        yield b"compressed"

    br_resp = _real_http_response(200, br_chunks(), {"Content-Encoding": "br"})
    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: br_resp)
    with pytest.raises(EspnNflPbpFeaturesError, match="unsupported Content-Encoding"):
        fetcher.fetch("401772636")
    assert br_drained[0] is False
    assert br_resp.raw.closed is True

    cl_drained = [False]

    def cl_chunks() -> Iterator[bytes]:
        cl_drained[0] = True
        yield b"{}"

    cl_resp = _real_http_response(
        200, cl_chunks(), {"Content-Length": str(ESPN_NFL_MAX_BODY_BYTES + 1)}
    )
    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: cl_resp)
    with pytest.raises(EspnNflPbpFeaturesError, match="exceeded"):
        fetcher.fetch("401772636")
    assert cl_drained[0] is False
    assert cl_resp.raw.closed is True


def test_fetcher_enforces_streaming_cap_gzip_and_malformed_json() -> None:
    tail_yielded = [False]

    def oversize_wire() -> Iterator[bytes]:
        yield b"x" * (ESPN_NFL_MAX_BODY_BYTES // 2 + ESPN_NFL_FETCH_CHUNK_BYTES)
        yield b"y" * (ESPN_NFL_MAX_BODY_BYTES // 2 + ESPN_NFL_FETCH_CHUNK_BYTES)
        tail_yielded[0] = True
        yield b"never_read"

    wire_resp = _real_http_response(200, oversize_wire())
    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: wire_resp)
    with pytest.raises(EspnNflPbpFeaturesError, match="exceeded"):
        fetcher.fetch("401772636")
    assert tail_yielded[0] is False
    assert wire_resp.raw.closed is True

    valid_summary = gzip.compress(b'{"header": {}, "drives": {"previous": []}}')
    valid_core = gzip.compress(b'{"pageCount": 1, "items": []}')
    gzip_resps = iter(
        [
            _real_http_response(200, [valid_summary], {"Content-Encoding": "gzip"}),
            _real_http_response(200, [valid_core], {"Content-Encoding": "gzip"}),
        ]
    )
    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: next(gzip_resps))
    bundle = fetcher.fetch("401772636")
    assert bundle.core_plays == ()

    bomb_bytes = gzip.compress(b"a" * (ESPN_NFL_MAX_BODY_BYTES + 1024))
    assert len(bomb_bytes) < ESPN_NFL_MAX_BODY_BYTES
    bomb_resp = _real_http_response(200, [bomb_bytes], {"Content-Encoding": "gzip"})
    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: bomb_resp)
    with pytest.raises(EspnNflPbpFeaturesError, match="exceeded"):
        fetcher.fetch("401772636")
    assert bomb_resp.raw.closed is True

    truncated_gzip = valid_summary[:-4]
    fetcher, _ = _make_security_fetcher(
        lambda *_a, **_kw: _real_http_response(200, [truncated_gzip], {"Content-Encoding": "gzip"})
    )
    with pytest.raises(EspnNflPbpFeaturesError, match="corrupt gzip payload"):
        fetcher.fetch("401772636")

    fetcher, _ = _make_security_fetcher(lambda *_a, **_kw: _real_http_response(200, [b'{"bad": ']))
    with pytest.raises(EspnNflPbpFeaturesError, match="malformed JSON") as exc_info:
        fetcher.fetch("401772636")
    assert "Expecting" not in str(exc_info.value)


class _LocalEspnServerState:
    def __init__(self) -> None:
        self.mode = "plain"
        self.seen_accept_encoding: list[str] = []
        self.redirect_target_hits = 0
        self.flaky_attempts = 0
        self.oversize_wire_disconnect = ""
        self.summary_json = json.dumps(
            {
                "header": {"competitions": [{"id": "401772636"}]},
                "drives": {"previous": []},
                "injuries": [{"MUST_NEVER": "PERSIST"}],
                "boxscore": {"teams": []},
            }
        ).encode("utf-8")
        self.core_json = json.dumps(
            {
                "pageCount": 1,
                "items": [
                    {
                        "id": "p1",
                        "sequenceNumber": "1",
                        "participants": [
                            {"type": "passer", "athlete_id": "99", "position_id": "8"}
                        ],
                    }
                ],
            }
        ).encode("utf-8")
        self.summary_gzip = gzip.compress(self.summary_json)
        self.core_gzip = gzip.compress(self.core_json)
        self.gzip_bomb = gzip.compress(b"a" * (ESPN_NFL_MAX_BODY_BYTES + 1024))


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        state: _LocalEspnServerState,
    ) -> None:
        self.state = state
        super().__init__(server_address, handler_cls)

    def handle_error(self, request: object, client_address: object) -> None:
        del request, client_address


class _LocalEspnHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietThreadingHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_encoding: str | None = None,
        chunked: bool = False,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if content_encoding is not None:
            self.send_header("Content-Encoding", content_encoding)
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for idx in range(0, len(body), 64):
                piece = body[idx : idx + 64]
                self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        self.wfile.flush()

    def _send_oversize_cl(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(ESPN_NFL_MAX_BODY_BYTES + 1))
        self.end_headers()

    def _send_oversize_wire(self) -> None:
        state = self.server.state
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        chunk = b"x" * (256 * 1024)
        chunks_needed = (ESPN_NFL_MAX_BODY_BYTES // len(chunk)) + 2
        try:
            for _ in range(chunks_needed):
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError as exc:
            state.oversize_wire_disconnect = type(exc).__name__

    def _send_flaky_disconnect(self, *, is_summary: bool, chunked: bool) -> None:
        state = self.server.state
        state.flaky_attempts += 1
        if is_summary and state.flaky_attempts == 1:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b'a\r\n{"header":\r\n')
            else:
                self.send_header("Content-Length", "1000")
                self.end_headers()
                self.wfile.write(b'{"header":')
            self.wfile.flush()
            self.close_connection = True
            return
        self._send_bytes(200, state.summary_json if is_summary else state.core_json)

    def do_GET(self) -> None:
        state = self.server.state
        parsed = urlsplit(self.path)
        if parsed.path == "/redirect-target":
            state.redirect_target_hits += 1
            self._send_bytes(200, b"{}")
            return
        state.seen_accept_encoding.append(self.headers.get("Accept-Encoding", ""))
        is_summary = parsed.path == "/summary"
        if is_summary:
            assert parse_qs(parsed.query).get("event") == ["401772636"]
        dispatch = {
            "plain": lambda: self._send_bytes(
                200,
                state.summary_json if is_summary else state.core_json,
                content_encoding=None if is_summary else "identity",
            ),
            "gzip": lambda: self._send_bytes(
                200,
                state.summary_gzip if is_summary else state.core_gzip,
                content_encoding="gzip",
                chunked=not is_summary,
            ),
            "redirect": lambda: self._send_bytes(
                302, b"", extra_headers={"Location": "/redirect-target"}
            ),
            "oversize_cl": self._send_oversize_cl,
            "oversize_wire": self._send_oversize_wire,
            "gzip_bomb": lambda: self._send_bytes(
                200, state.gzip_bomb, content_encoding="gzip", chunked=True
            ),
            "truncated_gzip": lambda: self._send_bytes(
                200, state.summary_gzip[:-4], content_encoding="gzip"
            ),
            "flaky_cl": lambda: self._send_flaky_disconnect(is_summary=is_summary, chunked=False),
            "flaky_chunked": lambda: self._send_flaky_disconnect(
                is_summary=is_summary, chunked=True
            ),
        }
        dispatch[state.mode]()


def test_fetcher_real_localhost_http_server_plain_gzip_and_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise ``PoliteEspnNflPbpFetcher`` over a real localhost HTTP server."""
    state = _LocalEspnServerState()
    assert len(state.gzip_bomb) < ESPN_NFL_MAX_BODY_BYTES
    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), _LocalEspnHandler, state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(
            "rivus.adapters.espn.nfl_pbp_features_job.ESPN_SUMMARY_URL_TEMPLATE",
            f"http://127.0.0.1:{port}/summary",
        )
        monkeypatch.setattr(
            "rivus.adapters.espn.nfl_pbp_features_job.ESPN_NFL_CORE_PLAYS_URL_TEMPLATE",
            f"http://127.0.0.1:{port}/events/{{event_id}}/plays",
        )
        with requests.Session() as session:
            session.trust_env = False
            fetcher = PoliteEspnNflPbpFetcher(
                session=session,
                sleep=lambda _dt: None,
                monotonic=lambda: 100.0,
                config=EspnPoliteFetchConfig(
                    min_interval_seconds=0.0,
                    max_attempts=2,
                    backoff_base_seconds=0.0,
                    max_consecutive_throttles=3,
                ),
            )

            state.mode = "plain"
            plain_bundle = fetcher.fetch("401772636")
            assert "header" in plain_bundle.summary
            assert "drives" in plain_bundle.summary
            assert "injuries" not in plain_bundle.summary
            assert "boxscore" not in plain_bundle.summary
            assert len(plain_bundle.core_plays) == 1
            assert plain_bundle.core_plays[0]["id"] == "p1"
            assert state.seen_accept_encoding == ["identity", "identity"]

            state.mode = "gzip"
            gzip_bundle = fetcher.fetch("401772636")
            assert gzip_bundle.summary == plain_bundle.summary
            assert gzip_bundle.core_plays == plain_bundle.core_plays

            state.mode = "redirect"
            with pytest.raises(EspnNflPbpFeaturesError, match="redirect refused"):
                fetcher.fetch("401772636")
            assert state.redirect_target_hits == 0

            for mode, pattern in (
                ("oversize_cl", "exceeded"),
                ("oversize_wire", "exceeded"),
                ("gzip_bomb", "exceeded"),
                ("truncated_gzip", "corrupt gzip payload"),
            ):
                state.mode = mode
                with pytest.raises(EspnNflPbpFeaturesError, match=pattern):
                    fetcher.fetch("401772636")

            for mode in ("flaky_cl", "flaky_chunked"):
                state.flaky_attempts = 0
                state.mode = mode
                recovered = fetcher.fetch("401772636")
                assert recovered.summary == plain_bundle.summary
                assert state.flaky_attempts == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _mock_nfl_discovery_get(
    slug: str, event_id: str, url: str, params: Mapping[str, str]
) -> dict[str, JsonValue] | list[JsonValue]:
    if url.endswith("/sports"):
        return [{"sport": "nfl", "primaryTagId": 450, "series": "450"}]
    if url.endswith("/events"):
        if params.get("offset", "0") != "0":
            return []
        return [
            {
                "slug": slug,
                "teams": [{"name": "Baltimore Ravens"}, {"name": "Indianapolis Colts"}],
                "endDate": "2025-11-09T18:00:00Z",
            }
        ]
    if "scoreboard" in url:
        if params.get("dates") == "20251109":
            return {
                "events": [
                    {
                        "id": event_id,
                        "date": "2025-11-09T18:00:00Z",
                        "season": {"year": 2025, "type": 2},
                        "week": {"number": 10},
                        "status": {
                            "type": {"state": "post", "name": "STATUS_FINAL", "completed": True}
                        },
                        "competitions": [
                            {
                                "id": event_id,
                                "date": "2025-11-09T18:00:00Z",
                                "status": {
                                    "type": {
                                        "state": "post",
                                        "name": "STATUS_FINAL",
                                        "completed": True,
                                    }
                                },
                                "competitors": [
                                    {
                                        "homeAway": "home",
                                        "team": {
                                            "id": HOME_ID,
                                            "abbreviation": "IND",
                                            "displayName": "Indianapolis Colts",
                                        },
                                    },
                                    {
                                        "homeAway": "away",
                                        "team": {
                                            "id": AWAY_ID,
                                            "abbreviation": "BAL",
                                            "displayName": "Baltimore Ravens",
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        return {"events": []}
    raise AssertionError(f"Unexpected URL {url} params={params}")


def test_job_end_to_end_cache_reuse_skips_and_source_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(tmp_path / "artifacts")
    monkeypatch.setattr(
        "rivus.adapters.espn.nfl_pbp_features_job.get_storage_backend", lambda: backend
    )

    slug = "nfl-bal-ind-2025-11-09"
    inst = f"polymarket_sports:{slug}"
    event_id = "401772636"
    plays = [
        _NflPlay(
            seq=100,
            offset_s=10,
            period=1,
            clock="14:40",
            type_id="24",
            type_text="Pass Reception",
            text="D.Jones pass short right to T.Warren for 12 yards.",
            start_team_id=HOME_ID,
            stat_yardage=12,
            core_participants=(("passer", "qb_h1", "8"),),
        )
    ]

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        return _mock_nfl_discovery_get(slug, event_id, url, params)

    fetch_count = [0]

    def fake_fetch(eid: str) -> NflPbpRawBundle:
        assert eid == event_id
        fetch_count[0] += 1
        return NflPbpRawBundle(
            summary=_summary(plays, completed=True),
            core_plays=tuple(p.to_core_play() for p in plays),
        )

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    defs = {d.name: d for d in nfl_pbp_features_field_definitions()}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    ports = EspnNflPbpFeaturesPorts(
        get_json=fake_get,
        fetch_bundle=fake_fetch,
        sleep=lambda _s: None,
        monotonic=lambda: 100.0,
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 11, 9),
        end=date(2025, 11, 9),
    )

    res1 = run_espn_nfl_pbp_features_job(scope=scope, dry_run=False, ports=ports)
    assert res1.games_ingested == (inst,)
    assert res1.games_http_fetched == 1
    assert fetch_count[0] == 1
    assert backend.exists(nfl_pbp_raw_cache_key(slug))

    # Re-running with APPEND_NEWER skips already-stored series with 0 HTTP calls.
    scope_append = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=[inst],
        start=date(2025, 11, 9),
        end=date(2025, 11, 9),
        write_mode=FieldSeriesWriteMode.APPEND_NEWER,
    )
    res2 = run_espn_nfl_pbp_features_job(scope=scope_append, dry_run=False, ports=ports)
    assert res2.games_http_fetched == 0
    assert fetch_count[0] == 1

    # Non-NFL rejected loudly
    with pytest.raises(SourceCannotServeInstrumentError):
        run_espn_nfl_pbp_features_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nba-mem-cle-2025-11-15"],
                start=date(2025, 11, 15),
                end=date(2025, 11, 15),
            ),
            ports=ports,
        )

    # Dry run through run_source writes nothing
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=IngestionPorts(
            runners={CLIENT_ESPN_NFL_PBP_FEATURES: run_source},
            instrument_lister=lambda _ac: (),
            mark_lister=lambda: (),
            build_producer_lease=MagicMock(),
            wallet_follow=MagicMock(),
            closure=MagicMock(),
            nport_basket_fetcher=MagicMock(),
        ),
        dry_run=True,
    )
    monkeypatch.setattr(
        "rivus.adapters.espn.nfl_pbp_features_job.EspnNflPbpFeaturesPorts", lambda: ports
    )
    outcome = run_source(
        IngestionRequest(
            instruments=("nfl",),
            window=(date(2025, 11, 9), date(2025, 11, 9)),
            as_of=None,
        ),
        ctx,
    )
    assert outcome.observations_written == 0


def test_job_cached_artifact_strips_injuries_and_skips_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(tmp_path / "artifacts")
    monkeypatch.setattr(
        "rivus.adapters.espn.nfl_pbp_features_job.get_storage_backend", lambda: backend
    )
    cached_slug = "nfl-bal-ind-2025-11-09"
    cached_inst = f"polymarket_sports:{cached_slug}"
    cached_event_id = "401772699"
    cached_plays = [
        _NflPlay(
            seq=10,
            offset_s=5,
            period=1,
            clock="14:55",
            type_id="24",
            type_text="Pass Reception",
            text="D.Jones pass short right to T.Warren for 8 yards.",
            start_team_id=HOME_ID,
            stat_yardage=8,
            core_participants=(("passer", "qb_h1", "8"),),
        )
    ]
    cached_summary = _summary(cached_plays)
    cached_summary_dict = dict(cast(Mapping[str, JsonValue], cached_summary))
    cached_summary_dict["injuries"] = [{"team": "IND", "status": "poison"}]
    cached_payload: dict[str, JsonValue] = {
        "schema": "espn_nfl_pbp_raw_v1",
        "event_id": cached_event_id,
        "summary": cached_summary_dict,
        "core_plays": [cast(JsonValue, dict(p.to_core_play())) for p in cached_plays],
    }
    backend.write_bytes(
        nfl_pbp_raw_cache_key(cached_slug),
        json.dumps(cached_payload).encode("utf-8"),
    )

    def cached_scoreboard_get(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        return _mock_nfl_discovery_get(cached_slug, cached_event_id, url, params)

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    defs = {d.name: d for d in nfl_pbp_features_field_definitions()}
    cached_store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields_cached"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    res_cached = run_espn_nfl_pbp_features_job(
        scope=FieldJobScope(
            store=cached_store,
            catalog=catalog,
            instruments=[cached_inst],
            start=date(2025, 11, 9),
            end=date(2025, 11, 9),
        ),
        dry_run=False,
        ports=EspnNflPbpFeaturesPorts(
            get_json=cached_scoreboard_get,
            fetch_bundle=lambda _eid: (_ for _ in ()).throw(AssertionError("should use cache")),
            sleep=lambda _s: None,
            monotonic=lambda: 100.0,
        ),
    )
    assert res_cached.games_cache_hits == 1
    assert res_cached.games_http_fetched == 0
    assert res_cached.games_ingested == (cached_inst,)
