"""Unit, PIT, 15s BarGrid parity, politeness, and job tests for ESPN NBA PBP features."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PBP_FEATURES,
    ESPN_NBA_AWAY_QUARTER_FOULS,
    ESPN_NBA_HOME_EFG_PCT,
    ESPN_NBA_HOME_POSSESSION,
    ESPN_NBA_PBP_FEATURES_CLI_NAME,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
)
from rivus.adapters.espn.errors import EspnNbaPbpFeaturesError
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.nba_data_client import summary_key
from rivus.adapters.espn.nba_pbp_features import (
    parse_nba_pbp_features,
    pbp_feature_observations,
)
from rivus.adapters.espn.nba_pbp_features_job import (
    EspnNbaPbpFeaturesPorts,
    EspnPoliteFetchConfig,
    PoliteEspnSummaryFetcher,
    run_espn_nba_pbp_features_job,
    run_source,
)
from rivus.adapters.espn.nba_pbp_features_source import (
    SOURCE,
    nba_pbp_features_field_definitions,
)
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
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
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence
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
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.research.features.bar.grid import BarGrid, MarketCalendar
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
HOME_ID = "5"
AWAY_ID = "29"
HOME_STARTERS = ("h1", "h2", "h3", "h4", "h5")
AWAY_STARTERS = ("a1", "a2", "a3", "a4", "a5")
T0 = datetime(2025, 11, 16, 0, 10, 0, tzinfo=UTC)


def _ts(offset_s: int) -> str:
    return (T0 + timedelta(seconds=offset_s)).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class _Play:
    offset_s: int
    period: int
    clock: str
    type_text: str
    text: str = ""
    team_id: str | None = None
    participants: tuple[str, ...] = ()
    shooting: bool = False
    scoring: bool = False
    points_attempted: int = 0
    score_value: int = 0

    def to_espn(self) -> EspnPlay:
        row: EspnPlay = {
            "period": {"number": self.period},
            "clock": {"displayValue": self.clock},
            "type": {"text": self.type_text},
            "text": self.text,
            "shootingPlay": self.shooting,
            "scoringPlay": self.scoring,
            "pointsAttempted": self.points_attempted,
            "scoreValue": self.score_value,
            "wallclock": _ts(self.offset_s),
        }
        if self.team_id is not None:
            row["team"] = {"id": self.team_id}
        if self.participants:
            row["participants"] = [{"athlete": {"id": pid}} for pid in self.participants]
        return row


def _boxscore_players(
    home_starters: tuple[str, ...] = HOME_STARTERS,
    away_starters: tuple[str, ...] = AWAY_STARTERS,
) -> dict[str, object]:
    return {
        "players": [
            {
                "team": {"id": HOME_ID, "abbreviation": "CLE"},
                "statistics": [
                    {
                        "athletes": [
                            {"athlete": {"id": pid}, "starter": True} for pid in home_starters
                        ]
                        + [{"athlete": {"id": "h6"}, "starter": False}]
                    }
                ],
            },
            {
                "team": {"id": AWAY_ID, "abbreviation": "MEM"},
                "statistics": [
                    {
                        "athletes": [
                            {"athlete": {"id": pid}, "starter": True} for pid in away_starters
                        ]
                        + [{"athlete": {"id": "a6"}, "starter": False}]
                    }
                ],
            },
        ]
    }


def _summary(
    plays: list[EspnPlay],
    *,
    completed: bool = True,
    home_abbr: str = "CLE",
    away_abbr: str = "MEM",
    include_boxscore: bool = True,
) -> EspnSummary:
    payload: dict[str, object] = {
        "header": {
            "competitions": [
                {
                    "date": "2025-11-16T00:00Z",
                    "status": {
                        "type": {
                            "state": "post" if completed else "in",
                            "completed": completed,
                        }
                    },
                    "competitors": [
                        {
                            "homeAway": "home",
                            "id": HOME_ID,
                            "team": {"id": HOME_ID, "abbreviation": home_abbr},
                        },
                        {
                            "homeAway": "away",
                            "id": AWAY_ID,
                            "team": {"id": AWAY_ID, "abbreviation": away_abbr},
                        },
                    ],
                }
            ]
        },
        "plays": plays,
    }
    if include_boxscore:
        payload["boxscore"] = _boxscore_players()
    return cast(EspnSummary, payload)


class _InjuriesTrapMapping(Mapping[str, object]):
    """Mapping wrapper that fails loudly if any code path ever inspects ``injuries``."""

    def __init__(self, inner: Mapping[str, object]) -> None:
        self._inner = dict(inner)

    def __getitem__(self, key: str) -> object:
        if key == "injuries":
            raise AssertionError("Package A must NEVER read summary.injuries[]")
        return self._inner[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, key: object) -> bool:
        if key == "injuries":
            raise AssertionError("Package A must NEVER inspect summary.injuries[]")
        return key in self._inner


class _InMemoryCoverageLedger:
    """Minimal standalone coverage ledger for FieldStore tests (zero Product dependency)."""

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


def _make_store_and_catalog(tmp_path: Path) -> tuple[FieldStore, FieldCatalogStore]:
    defs = {d.name: d for d in nba_pbp_features_field_definitions()}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    return store, catalog


@dataclass(frozen=True)
class _ScoreboardSpec:
    event_id: str
    tipoff_iso: str
    home_abbr: str
    home_short: str
    away_abbr: str
    away_short: str
    state: str = "post"


def _scoreboard_event(spec: _ScoreboardSpec) -> dict[str, JsonValue]:
    completed = spec.state == "post"
    status_name = "STATUS_FINAL" if completed else "STATUS_IN_PROGRESS"
    return {
        "id": spec.event_id,
        "date": spec.tipoff_iso,
        "season": {"type": 2},
        "status": {"type": {"state": spec.state, "name": status_name, "completed": completed}},
        "competitions": [
            {
                "date": spec.tipoff_iso,
                "type": {"abbreviation": "STD"},
                "status": {
                    "type": {"state": spec.state, "name": status_name, "completed": completed}
                },
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": "108" if completed else "0",
                        "team": {
                            "id": HOME_ID,
                            "abbreviation": spec.home_abbr,
                            "shortDisplayName": spec.home_short,
                        },
                    },
                    {
                        "homeAway": "away",
                        "score": "100" if completed else "0",
                        "team": {
                            "id": AWAY_ID,
                            "abbreviation": spec.away_abbr,
                            "shortDisplayName": spec.away_short,
                        },
                    },
                ],
            }
        ],
    }


def _gamma_event(slug: str, away_short: str, home_short: str, end_iso: str) -> dict[str, JsonValue]:
    return {
        "slug": slug,
        "teams": [{"name": away_short}, {"name": home_short}],
        "endDate": end_iso,
    }


def _basic_game_plays() -> list[EspnPlay]:
    return [
        _Play(
            offset_s=0,
            period=1,
            clock="12:00",
            type_text="Jumpball",
            team_id=HOME_ID,
            participants=("h1", "a1", "h2"),
        ).to_espn(),
        _Play(
            offset_s=15,
            period=1,
            clock="11:45",
            type_text="Jump Shot",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
        ).to_espn(),
    ]


def test_source_manifest_contract() -> None:
    assert SOURCE.client == CLIENT_ESPN_NBA_PBP_FEATURES
    assert SOURCE.cli_name == ESPN_NBA_PBP_FEATURES_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.owned_scope == ("nba",)
    assert SOURCE.lists_own_instruments is True
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.credentials == ()
    assert SOURCE.intraday is False
    assert SOURCE.refresh is not None
    assert SOURCE.refresh.cadence is FieldCadence.EVENT
    assert tuple(d.name for d in SOURCE.field_definitions) == ESPN_NBA_PBP_FEATURES_FIELD_NAMES
    assert len(SOURCE.field_definitions) == 27
    for defn in SOURCE.field_definitions:
        assert defn.cadence is FieldCadence.EVENT
        assert defn.alignment_policy is AlignmentPolicy.FFILL
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        policy = freshness_policy_for(defn)
        assert policy.live_capable is True
        assert policy.max_age_days is None


def test_four_factors_traps_steals_blocks_and_rebounds_exact() -> None:
    plays = [
        _Play(
            offset_s=0,
            period=1,
            clock="12:00",
            type_text="Jumpball",
            team_id=HOME_ID,
            participants=("h1", "a1", "h2"),
        ).to_espn(),
        # Substring trap: "Turnaround Jump Shot" contains "turn" and "jump" -> made 3PT, NOT TOV!
        _Play(
            offset_s=10,
            period=1,
            clock="11:45",
            type_text="Turnaround Jump Shot",
            text="Home Player makes 25-foot three point turnaround jumper",
            team_id=HOME_ID,
            participants=("h1", "h2"),
            shooting=True,
            scoring=True,
            points_attempted=3,
            score_value=3,
        ).to_espn(),
        # Away missed 2PT blocked by home -> away FGA=1, home BLK=1
        _Play(
            offset_s=20,
            period=1,
            clock="11:25",
            type_text="Layup Shot",
            text="Home Player blocks Away Player 's 2-foot layup",
            team_id=AWAY_ID,
            participants=("a1", "h3"),
            shooting=True,
            scoring=False,
            points_attempted=2,
        ).to_espn(),
        # Dead-ball team offensive rebound (no participants): updates possession, NOT OREB!
        _Play(
            offset_s=22,
            period=1,
            clock="11:23",
            type_text="Offensive Rebound",
            text="Grizzlies offensive team rebound",
            team_id=AWAY_ID,
        ).to_espn(),
        # Away missed 2PT -> individual home DREB (counts for away ORB% denominator!)
        _Play(
            offset_s=30,
            period=1,
            clock="11:10",
            type_text="Hook Turnaround Bank",
            text="Away Player misses 8-foot hook shot",
            team_id=AWAY_ID,
            participants=("a1",),
            shooting=True,
            scoring=False,
            points_attempted=2,
        ).to_espn(),
        _Play(
            offset_s=32,
            period=1,
            clock="11:08",
            type_text="Defensive Rebound",
            text="Home Player defensive rebound",
            team_id=HOME_ID,
            participants=("h3",),
        ).to_espn(),
        # Literal-newline Bad Pass\nTurnover with away steal -> home TOV=1, away STL=1
        _Play(
            offset_s=40,
            period=1,
            clock="10:55",
            type_text="Bad Pass\nTurnover",
            text="Home Player bad pass (Away Player steals)",
            team_id=HOME_ID,
            participants=("h2", "a2"),
        ).to_espn(),
        _Play(
            offset_s=50,
            period=1,
            clock="10:40",
            type_text="Driving Layup Shot",
            text="Away Player makes driving layup",
            team_id=AWAY_ID,
            participants=("a2",),
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
        ).to_espn(),
        _Play(
            offset_s=60,
            period=1,
            clock="10:30",
            type_text="Free Throw - 1 of 2",
            text="Home Player makes free throw 1 of 2",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=True,
            points_attempted=1,
            score_value=1,
        ).to_espn(),
        _Play(
            offset_s=65,
            period=1,
            clock="10:30",
            type_text="Free Throw - 2 of 2",
            text="Home Player misses free throw 2 of 2",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=False,
            points_attempted=1,
        ).to_espn(),
        # Individual home OREB -> home OREB=1, away DREB=0 -> home ORB% = 1.0
        _Play(
            offset_s=67,
            period=1,
            clock="10:28",
            type_text="Offensive Rebound",
            text="Home Player offensive rebound",
            team_id=HOME_ID,
            participants=("h4",),
        ).to_espn(),
        # Substring trap: Coach's Challenge (Overturned) contains "turn" -> NOT a turnover!
        _Play(
            offset_s=70,
            period=1,
            clock="10:20",
            type_text="Coach's Challenge (Overturned)",
            text="(10:20) [Cavs] COACH'S CHALLENGE (CALL OVERTURNED)",
            team_id=HOME_ID,
        ).to_espn(),
        _Play(
            offset_s=80,
            period=1,
            clock="10:05",
            type_text="Traveling",
            text="Away Player traveling",
            team_id=AWAY_ID,
            participants=("a3",),
        ).to_espn(),
    ]

    snaps = parse_nba_pbp_features(
        _summary(plays),
        expected_home_tricode="CLE",
        expected_away_tricode="MEM",
    )
    assert math.isnan(snaps[0].home_efg_pct)
    assert math.isnan(snaps[0].home_tov_pct)
    assert math.isnan(snaps[0].home_orb_pct)
    assert math.isnan(snaps[0].home_ftr)
    assert snaps[0].home_possession == 1.0

    # Dead-ball team OREB updates possession without inflating ORB%
    assert snaps[3].home_possession == 0.0
    assert math.isnan(snaps[3].away_orb_pct)

    final = snaps[-1]
    assert_allclose(final.home_efg_pct, (1 + 0.5 * 1) / 1)
    assert_allclose(final.home_tov_pct, 1.0 / (1.0 + 0.44 * 2.0 + 1.0))
    assert_allclose(final.home_orb_pct, 1.0)
    assert_allclose(final.home_ftr, 2.0)
    assert final.home_stl == 0.0
    assert final.home_blk == 1.0

    assert_allclose(final.away_efg_pct, 1.0 / 3.0)
    assert_allclose(final.away_tov_pct, 1.0 / (3.0 + 1.0))
    assert_allclose(final.away_orb_pct, 0.0)
    assert_allclose(final.away_ftr, 0.0)
    assert final.away_stl == 1.0
    assert final.away_blk == 0.0
    assert final.home_possession == 1.0


def test_quarter_fouls_bonus_exclusions_timeouts_and_ot_rules() -> None:
    plays = [
        _Play(
            offset_s=0,
            period=1,
            clock="11:00",
            type_text="Personal Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=10,
            period=1,
            clock="10:30",
            type_text="Shooting Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=20,
            period=1,
            clock="09:00",
            type_text="Loose Ball Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=30,
            period=1,
            clock="08:00",
            type_text="Offensive Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=31,
            period=1,
            clock="08:00",
            type_text="Offensive Foul Turnover",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=40,
            period=1,
            clock="07:00",
            type_text="Technical Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(
            offset_s=41,
            period=1,
            clock="07:00",
            type_text="Defensive 3-Seconds Technical",
            team_id=AWAY_ID,
        ).to_espn(),
        _Play(
            offset_s=42,
            period=1,
            clock="07:00",
            type_text="Free Throw - Technical",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=True,
            points_attempted=1,
            score_value=1,
        ).to_espn(),
        _Play(
            offset_s=50,
            period=1,
            clock="05:00",
            type_text="Personal Take Foul",
            team_id=AWAY_ID,
            participants=("a2",),
        ).to_espn(),
        _Play(
            offset_s=60, period=1, clock="04:30", type_text="Full Timeout", team_id=HOME_ID
        ).to_espn(),
        _Play(
            offset_s=61,
            period=1,
            clock="04:30",
            type_text="Coach's Challenge (Overturned)",
            text="(04:30) [Cavs] COACH'S CHALLENGE (CALL OVERTURNED) [Cavs] retain their timeout",
            team_id=HOME_ID,
        ).to_espn(),
        _Play(offset_s=65, period=1, clock="04:00", type_text="Official TV Timeout").to_espn(),
        _Play(offset_s=70, period=1, clock="0:00", type_text="End Period").to_espn(),
        _Play(
            offset_s=100,
            period=2,
            clock="1:45",
            type_text="Personal Foul",
            team_id=HOME_ID,
            participants=("h1",),
        ).to_espn(),
        _Play(
            offset_s=200, period=4, clock="11:30", type_text="Full Timeout", team_id=AWAY_ID
        ).to_espn(),
        _Play(
            offset_s=250, period=4, clock="2:55", type_text="Full Timeout", team_id=HOME_ID
        ).to_espn(),
        _Play(
            offset_s=300,
            period=5,
            clock="4:30",
            type_text="Personal Foul",
            team_id=AWAY_ID,
            participants=("a3",),
        ).to_espn(),
        _Play(
            offset_s=310,
            period=5,
            clock="4:00",
            type_text="Personal Foul",
            team_id=AWAY_ID,
            participants=("a3",),
        ).to_espn(),
        _Play(
            offset_s=320,
            period=5,
            clock="3:30",
            type_text="Personal Foul",
            team_id=AWAY_ID,
            participants=("a3",),
        ).to_espn(),
        _Play(offset_s=330, period=5, clock="0:00", type_text="End Game").to_espn(),
    ]

    snaps = parse_nba_pbp_features(_summary(plays))
    by_offset = {int((s.timestamp - T0).total_seconds()): s for s in snaps}

    s42 = by_offset[42]
    assert s42.away_quarter_fouls == 3.0
    assert s42.home_bonus == 0.0
    assert s42.away_max_player_fouls == 4.0

    s50 = by_offset[50]
    assert s50.away_quarter_fouls == 4.0
    assert s50.home_bonus == 1.0

    assert by_offset[60].home_timeouts_used == 1.0
    assert by_offset[60].home_timeouts_remaining == 6.0
    assert by_offset[61].home_timeouts_used == 0.0
    assert by_offset[61].home_timeouts_remaining == 7.0
    assert by_offset[65].home_timeouts_remaining == 7.0
    assert math.isnan(by_offset[70].home_possession)

    s100 = by_offset[100]
    assert s100.away_quarter_fouls == 0.0
    assert s100.home_bonus == 0.0
    assert s100.home_quarter_fouls == 1.0
    assert s100.away_bonus == 1.0

    # Q4 caps timeouts at 4 entering Q4 and at 2 at Q4 <= 3:00 before deducting timeouts used
    assert by_offset[200].away_timeouts_remaining == 3.0
    assert by_offset[200].home_timeouts_remaining == 4.0
    assert by_offset[250].home_timeouts_remaining == 1.0
    assert by_offset[250].away_timeouts_remaining == 2.0

    # OT1 resets timeouts to 2 and triggers bonus at 3 quarter fouls
    assert by_offset[300].home_timeouts_remaining == 2.0
    assert by_offset[300].away_timeouts_remaining == 2.0
    assert by_offset[310].home_bonus == 0.0
    assert by_offset[320].away_quarter_fouls == 3.0
    assert by_offset[320].home_bonus == 1.0
    assert math.isnan(by_offset[330].home_possession)


def test_q1_3m_starters_and_substitution_on_court_foul_tracking() -> None:
    plays = [
        _Play(
            offset_s=0,
            period=1,
            clock="11:50",
            type_text="Personal Foul",
            team_id=HOME_ID,
            participants=("h1",),
        ).to_espn(),
        _Play(
            offset_s=60,
            period=1,
            clock="10:30",
            type_text="Shooting Foul",
            team_id=HOME_ID,
            participants=("h1",),
        ).to_espn(),
        _Play(
            offset_s=120,
            period=1,
            clock="09:20",
            type_text="Personal Foul",
            team_id=HOME_ID,
            participants=("h2",),
        ).to_espn(),
        _Play(
            offset_s=180,
            period=1,
            clock="08:30",
            type_text="Substitution",
            team_id=HOME_ID,
            participants=("h6", "h1"),
        ).to_espn(),
        _Play(
            offset_s=400,
            period=2,
            clock="10:00",
            type_text="Substitution",
            team_id=HOME_ID,
            participants=("h1", "h6"),
        ).to_espn(),
    ]
    snaps = parse_nba_pbp_features(_summary(plays))

    assert snaps[0].home_starters_on_court == 5.0
    assert snaps[0].away_starters_on_court == 5.0
    assert snaps[1].home_max_player_fouls == 2.0
    assert snaps[1].home_on_court_max_fouls == 2.0

    # After h1 (2 fouls) subs OUT for h6 (0 fouls): team max stays 2, on-court max drops to 1
    assert snaps[3].home_starters_on_court == 4.0
    assert snaps[3].home_max_player_fouls == 2.0
    assert snaps[3].home_on_court_max_fouls == 1.0

    assert snaps[4].home_starters_on_court == 5.0
    assert snaps[4].home_on_court_max_fouls == 2.0


def test_causal_pre_sub_fallback_without_boxscore_and_never_reads_injuries() -> None:
    plays = [
        _Play(
            offset_s=0,
            period=1,
            clock="11:40",
            type_text="Jump Shot",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=True,
            points_attempted=2,
            score_value=2,
        ).to_espn(),
        _Play(
            offset_s=30,
            period=1,
            clock="11:00",
            type_text="Personal Foul",
            team_id=HOME_ID,
            participants=("h1",),
        ).to_espn(),
        _Play(
            offset_s=60,
            period=1,
            clock="10:30",
            type_text="Substitution",
            team_id=HOME_ID,
            participants=("h6", "h1"),
        ).to_espn(),
    ]
    summary_without_box = _summary(plays, include_boxscore=False)
    trapped = cast(
        EspnSummary, _InjuriesTrapMapping(cast(Mapping[str, object], summary_without_box))
    )

    snaps = parse_nba_pbp_features(trapped)
    assert snaps[0].home_starters_on_court == 1.0
    assert snaps[1].home_on_court_max_fouls == 1.0
    # After h1 subs out for h6, h1 was recognized causally as a starter so count drops to 0
    assert snaps[2].home_starters_on_court == 0.0
    assert snaps[2].home_on_court_max_fouls == 0.0
    assert snaps[2].home_max_player_fouls == 1.0


def test_strict_pit_prefix_invariance_monotonic_wallclock_and_15s_bar_grid_parity(
    tmp_path: Path,
) -> None:
    plays = [
        _Play(
            offset_s=0,
            period=1,
            clock="12:00",
            type_text="Jumpball",
            team_id=HOME_ID,
            participants=("h1", "a1", "h2"),
        ).to_espn(),
        _Play(
            offset_s=20,
            period=1,
            clock="11:40",
            type_text="Jump Shot",
            team_id=HOME_ID,
            participants=("h1",),
            shooting=True,
            scoring=True,
            points_attempted=3,
            score_value=3,
        ).to_espn(),
        _Play(
            offset_s=12,  # Out-of-order: clamps to +20s and collapses with play 1
            period=1,
            clock="11:38",
            type_text="Personal Foul",
            team_id=AWAY_ID,
            participants=("a1",),
        ).to_espn(),
        _Play(offset_s=50, period=1, clock="11:10", type_text="End Period").to_espn(),
    ]
    full_snaps = parse_nba_pbp_features(_summary(plays))
    assert [s.timestamp for s in full_snaps] == [
        T0,
        T0 + timedelta(seconds=20),
        T0 + timedelta(seconds=50),
    ]
    # Prefix invariance proves zero lookahead (compare NaN-aware per field)
    prefix_snaps = parse_nba_pbp_features(_summary(plays[:3]))
    assert [s.timestamp for s in prefix_snaps] == [s.timestamp for s in full_snaps[:2]]
    for pre, full in zip(prefix_snaps, full_snaps[:2], strict=True):
        pre_vals = pre.field_values()
        full_vals = full.field_values()
        for field_name in ESPN_NBA_PBP_FEATURES_FIELD_NAMES:
            assert_allclose(pre_vals[field_name], full_vals[field_name], equal_nan=True)

    store, _ = _make_store_and_catalog(tmp_path)
    inst = "polymarket_sports:nba-mem-cle-2025-11-15"
    for field_name, obs in pbp_feature_observations(full_snaps).items():
        store.append_many(inst, field_name, obs)

    grid_15s = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)
    for field_name in ESPN_NBA_PBP_FEATURES_FIELD_NAMES:
        val = store.read_aligned(inst, field_name, 1, grid_15s, T0 - timedelta(seconds=15))[0]
        assert math.isnan(val), f"{field_name} leaked before first play"

    assert (
        store.read_aligned(inst, ESPN_NBA_HOME_POSSESSION, 1, grid_15s, T0 + timedelta(seconds=15))[
            0
        ]
        == 1.0
    )
    assert math.isnan(
        store.read_aligned(inst, ESPN_NBA_HOME_EFG_PCT, 1, grid_15s, T0 + timedelta(seconds=15))[0]
    )
    assert (
        store.read_aligned(
            inst, ESPN_NBA_AWAY_QUARTER_FOULS, 1, grid_15s, T0 + timedelta(seconds=15)
        )[0]
        == 0.0
    )

    assert_allclose(
        store.read_aligned(inst, ESPN_NBA_HOME_EFG_PCT, 1, grid_15s, T0 + timedelta(seconds=30)),
        [1.5],
    )
    assert (
        store.read_aligned(
            inst, ESPN_NBA_AWAY_QUARTER_FOULS, 1, grid_15s, T0 + timedelta(seconds=30)
        )[0]
        == 1.0
    )
    assert math.isnan(
        store.read_aligned(inst, ESPN_NBA_HOME_POSSESSION, 1, grid_15s, T0 + timedelta(seconds=60))[
            0
        ]
    )
    assert_allclose(
        store.read_aligned(inst, ESPN_NBA_HOME_EFG_PCT, 1, grid_15s, T0 + timedelta(seconds=60)),
        [1.5],
    )


def test_polite_fetcher_enforces_interval_strips_injuries_and_circuit_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [10.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    class _FakeResponse:
        def __init__(self, status_code: int, body: dict[str, object] | None = None) -> None:
            self.status_code = status_code
            self._body = body or {}

        def json(self) -> dict[str, object]:
            return self._body

    responses = iter(
        [
            _FakeResponse(
                200,
                {
                    "header": {"competitions": []},
                    "boxscore": {"players": []},
                    "plays": [],
                    "injuries": [{"secret": "must_be_stripped"}],
                },
            ),
            _FakeResponse(200, {"header": {}, "plays": []}),
            _FakeResponse(429),
            _FakeResponse(403),
            _FakeResponse(429),
        ]
    )

    session = requests.Session()
    monkeypatch.setattr(session, "get", lambda *_args, **_kwargs: next(responses))

    fetcher = PoliteEspnSummaryFetcher(
        session=session,
        sleep=fake_sleep,
        monotonic=fake_monotonic,
        config=EspnPoliteFetchConfig(
            min_interval_seconds=0.8,
            max_attempts=5,
            backoff_base_seconds=5.0,
            max_consecutive_throttles=3,
        ),
    )

    first = fetcher.fetch("401810083")
    assert "injuries" not in first
    assert sleeps == []

    clock[0] += 0.2
    fetcher.fetch("401810084")
    assert_allclose(sleeps, [0.6])

    with pytest.raises(EspnRequestError) as exc_info:
        fetcher.fetch("401810085")
    assert exc_info.value.throttled is True

    with pytest.raises(EspnNbaPbpFeaturesError, match="invalid ESPN event_id"):
        fetcher.fetch("../bad-id")


def test_parse_refuses_orientation_mismatch_and_missing_wallclock() -> None:
    play_ok = _Play(
        offset_s=0, period=1, clock="12:00", type_text="Jumpball", team_id=HOME_ID
    ).to_espn()
    with pytest.raises(EspnNbaPbpFeaturesError, match="home tricode mismatch"):
        parse_nba_pbp_features(
            _summary([play_ok], home_abbr="CLE", away_abbr="MEM"),
            expected_home_tricode="MEM",
            expected_away_tricode="CLE",
        )

    play_no_wc: EspnPlay = {
        "period": {"number": 1},
        "clock": {"displayValue": "12:00"},
        "type": {"text": "Jumpball"},
        "wallclock": "",
    }
    with pytest.raises(EspnNbaPbpFeaturesError, match="missing wallclock"):
        parse_nba_pbp_features(_summary([play_no_wc]))

    with pytest.raises(EspnNbaPbpFeaturesError, match="empty plays"):
        parse_nba_pbp_features(_summary([]))


def _fake_window_get_json(
    slug_cached: str,
    slug_fetched: str,
    slug_live: str,
) -> Mapping[str, object]:
    return {
        "gamma": [
            _gamma_event(slug_cached, "Grizzlies", "Cavaliers", "2025-11-16T00:00:00Z"),
            _gamma_event(slug_fetched, "Celtics", "Knicks", "2025-11-16T00:30:00Z"),
            _gamma_event(slug_live, "Lakers", "Warriors", "2025-11-16T03:00:00Z"),
        ],
        "scoreboard": {
            "events": [
                _scoreboard_event(
                    _ScoreboardSpec(
                        "401810083", "2025-11-16T00:00Z", "CLE", "Cavaliers", "MEM", "Grizzlies"
                    )
                ),
                _scoreboard_event(
                    _ScoreboardSpec(
                        "401810084", "2025-11-16T00:30Z", "NY", "Knicks", "BOS", "Celtics"
                    )
                ),
                _scoreboard_event(
                    _ScoreboardSpec(
                        "401810085",
                        "2025-11-16T03:00Z",
                        "GS",
                        "Warriors",
                        "LAL",
                        "Lakers",
                        state="in",
                    )
                ),
            ]
        },
    }


def _assert_all_fields_cached(store: FieldStore, catalog: FieldCatalogStore, inst: str) -> None:
    for field_name in ESPN_NBA_PBP_FEATURES_FIELD_NAMES:
        row = catalog.get_availability(field_name, inst, CLIENT_ESPN_NBA_PBP_FEATURES)
        assert row is not None
        assert row.status is AvailabilityStatus.CACHED
        assert store.series_exists(field_name, inst)


def test_job_reuses_artifact_cache_dry_run_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slug_cached = "nba-mem-cle-2025-11-15"
    slug_fetched = "nba-bos-nyk-2025-11-15"
    slug_live = "nba-lal-gsw-2025-11-15"
    inst_cached = f"polymarket_sports:{slug_cached}"
    inst_fetched = f"polymarket_sports:{slug_fetched}"
    fixtures = _fake_window_get_json(slug_cached, slug_fetched, slug_live)

    backend = LocalStorageBackend(tmp_path / "artifacts")
    monkeypatch.setattr(
        "rivus.adapters.espn.nba_pbp_features_job.get_storage_backend", lambda: backend
    )
    monkeypatch.setattr(
        "rivus.adapters.espn.market_data.nba_data_client.get_storage_backend", lambda: backend
    )
    plays_ok = _basic_game_plays()
    cached_payload = dict(cast(Mapping[str, object], _summary(plays_ok)))
    cached_payload["injuries"] = [{"never": "read"}]
    backend.write_bytes(summary_key(slug_cached), json.dumps(cached_payload).encode("utf-8"))

    fetched_summary = _summary(plays_ok, home_abbr="NY", away_abbr="BOS")
    http_summary_calls: list[str] = []

    def fake_fetch_summary(event_id: str) -> EspnSummary:
        http_summary_calls.append(event_id)
        return fetched_summary

    def fake_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            return (
                []
                if int(params.get("offset", "0")) > 0
                else cast(list[JsonValue], fixtures["gamma"])
            )
        if params.get("dates") == "20251115":
            return cast(dict[str, JsonValue], fixtures["scoreboard"])
        return {"events": []}

    store, catalog = _make_store_and_catalog(tmp_path)
    ports = EspnNbaPbpFeaturesPorts(
        get_json=fake_get_json,
        fetch_summary=fake_fetch_summary,
        sleep=lambda _s: None,
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2025, 11, 15),
        end=date(2025, 11, 15),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    # Dry run writes 0 observations, 0 catalog rows, 0 artifact files, and makes 0 summary GETs
    dry_events: list[dict[str, object]] = []
    dry_res = run_espn_nba_pbp_features_job(
        scope=scope, dry_run=True, events=dry_events, ports=ports
    )
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 3
    assert dry_res.observations_written == 0
    assert http_summary_calls == []
    assert not backend.exists(summary_key(slug_fetched))
    assert dry_events[0]["event"] == "espn_nba_pbp_features_dry_run"

    # Execute reuses cached summary, fetches missing final game once, skips live game
    exec_res = run_espn_nba_pbp_features_job(scope=scope, dry_run=False, ports=ports)
    assert exec_res.games_cache_hits == 1
    assert exec_res.games_http_fetched == 1
    assert http_summary_calls == ["401810084"]
    assert set(exec_res.games_ingested) == {inst_cached, inst_fetched}
    assert exec_res.games_not_final_skipped == (f"polymarket_sports:{slug_live}",)
    assert backend.exists(summary_key(slug_fetched))
    assert "injuries" not in json.loads(backend.read_bytes(summary_key(slug_fetched)))

    _assert_all_fields_cached(store, catalog, inst_cached)
    _assert_all_fields_cached(store, catalog, inst_fetched)
    assert (
        catalog.get_availability(ESPN_NBA_HOME_EFG_PCT, "nba", CLIENT_ESPN_NBA_PBP_FEATURES) is None
    )

    # Daily APPEND_NEWER rerun skips already-stored final games with 0 HTTP calls
    daily_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2025, 11, 15),
        end=date(2025, 11, 15),
        write_mode=FieldSeriesWriteMode.APPEND_NEWER,
    )
    rerun = run_espn_nba_pbp_features_job(scope=daily_scope, dry_run=False, ports=ports)
    assert rerun.games_ingested == ()
    assert set(rerun.games_already_stored_skipped) == {inst_cached, inst_fetched}
    assert rerun.games_http_fetched == 0


def test_job_refuses_non_nba_and_run_source_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, catalog = _make_store_and_catalog(tmp_path)

    def empty_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        del params
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        return [] if url.endswith("/events") else {"events": []}

    ports = EspnNbaPbpFeaturesPorts(get_json=empty_get_json, sleep=lambda _s: None)
    bad_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["polymarket_sports:nfl-kc-buf-2025-11-15"],
        start=date(2025, 11, 15),
        end=date(2025, 11, 15),
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_espn_nba_pbp_features_job(scope=bad_scope, dry_run=False, ports=ports)

    monkeypatch.setattr(
        "rivus.adapters.espn.nba_pbp_features_job._default_ports",
        lambda: ports,
    )
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=cast(IngestionPorts, MagicMock()),
        dry_run=True,
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    outcome = run_source(
        IngestionRequest(
            instruments=("nba",),
            window=(date(2025, 11, 15), date(2025, 11, 15)),
            as_of=None,
        ),
        ctx,
    )
    assert outcome.observations_written == 0
    assert outcome.instruments_ingested == ()
