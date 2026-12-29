"""CBB 1m game-market LeagueSpec, series discovery, canonicalization, tokens, lines & gamestate."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.descriptor import ESPN_SPORTS_PBP_FEED
from rivus.adapters.espn.market_data.types import EspnGame
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import sports_backtest_gamestate_seed
from rivus.adapters.polymarket.game_markets.cbb_teams import (
    canonical_cbb_school_name,
    canonical_cbb_team_name,
    normalize_cbb_team_name,
)
from rivus.adapters.polymarket.game_markets.events_games import fetch_league_gamma_events
from rivus.adapters.polymarket.game_markets.game_join_types import ExclusionReason
from rivus.adapters.polymarket.game_markets.join import join_games
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import read_moneyline_tokens
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import plan_sports_objects
from rivus.adapters.polymarket.game_markets.sports_game_bars_job import (
    SportsGameBarsPorts,
    run_sports_game_bars,
)
from rivus.adapters.polymarket.game_markets.sports_gamestate_ingest import (
    run_sports_gamestate_ingest,
)
from rivus.adapters.polymarket.game_markets.sports_line_bars_job import run_sports_line_bars
from rivus.adapters.polymarket.game_markets.types import GammaGame
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.timestamp_convention import ensure_data_convention
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.object import (
    sports_object_requirements,
    stage_closure_objects,
    stored_object_keys,
)
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.game_market import gamestate_fields as sg
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import (
    LEAGUE_BY_CODE,
    VENUE_ONLY_LEAGUE_BY_CODE,
    league_spec,
)
from rivus.core.prediction_markets.game_market.types import (
    GamestateParserKey,
    GammaDiscoveryMode,
    ScoreboardTeamNameKey,
)
from rivus.core.research.features.bar.grid import BarGrid

_UTC = timezone.utc
_SLUG_UCONN = "cbb-stjns-uconn-2026-03-19"
_ID_UCONN = f"polymarket_sports:{_SLUG_UCONN}"
_SPREAD_UCONN = f"{_SLUG_UCONN}-spread-home-6pt5"
_TOTAL_UCONN = f"{_SLUG_UCONN}-total-146pt5"


def _cbb_market(
    slug: str,
    kind: str,
    outcomes: list[str],
    digit: str,
    *,
    closed: bool = True,
) -> dict[str, JsonValue]:
    return {
        "slug": slug,
        "sportsMarketType": kind,
        "question": slug,
        "outcomes": json.dumps(outcomes),
        "clobTokenIds": json.dumps([digit * 20, digit * 21]),
        "conditionId": "0x" + digit * 64,
        "gameStartTime": "2026-03-19 18:00:00+00",
        "closedTime": "2026-03-19 20:15:00+00",
        "closed": closed,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }


def _cbb_summary() -> EspnSummary:
    return cast(
        EspnSummary,
        {
            "header": {
                "competitions": [{"status": {"type": {"state": "post", "completed": True}}}]
            },
            "plays": [
                {
                    "sequenceNumber": "1",
                    "wallclock": "2026-03-19T18:05:00Z",
                    "homeScore": 3,
                    "awayScore": 0,
                    "period": {"number": 1},
                    "clock": {"displayValue": "18:30"},
                },
                {
                    "sequenceNumber": "2",
                    "wallclock": "2026-03-19T20:05:00Z",
                    "homeScore": 78,
                    "awayScore": 71,
                    "period": {"number": 2},
                    "clock": {"displayValue": "0:00"},
                },
            ],
        },
    )


def _cbb_router() -> tuple[JsonGet, dict[str, EspnSummary], list[tuple[str, dict[str, str]]]]:
    calls: list[tuple[str, dict[str, str]]] = []
    # Gamma CBB schema: alias is absent/None, outcomes equal teams[].name, Gamma uses
    # "Connecticut Huskies" while ESPN uses "UConn Huskies".
    uconn_event: dict[str, JsonValue] = {
        "id": "55001",
        "slug": _SLUG_UCONN,
        "endDate": "2026-03-26T18:00:00Z",
        "closed": True,
        "teams": [
            {"name": "St. John's Red Storm", "alias": None, "ordering": "away"},
            {"name": "Connecticut Huskies", "ordering": "home"},
        ],
        "markets": [
            _cbb_market(
                _SLUG_UCONN,
                "moneyline",
                ["St. John's Red Storm", "Connecticut Huskies"],
                "5",
            ),
            _cbb_market(
                _SPREAD_UCONN,
                "spreads",
                ["St. John's Red Storm", "Connecticut Huskies"],
                "6",
            ),
            _cbb_market(_TOTAL_UCONN, "totals", ["Over", "Under"], "7"),
        ],
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        calls.append((url, dict(params)))
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470", "primaryTagId": 101178}]
        if url.endswith("/events"):
            if "slug" in params:
                return [uconn_event] if params["slug"] == _SLUG_UCONN else []
            assert params.get("series_id") == "10470"
            assert "tag_id" not in params
            if int(params.get("offset", "0")) > 0:
                return []
            if params["end_date_min"] <= "2026-03-26T18:00:00Z" <= params["end_date_max"]:
                return [uconn_event]
            return []
        if url.endswith("/basketball/mens-college-basketball/scoreboard"):
            assert params.get("groups") == "50"
            assert params.get("limit") == "500"
            if params.get("dates") == "20260319":
                return {
                    "events": [
                        {
                            "id": "401856491",
                            "date": "2026-03-19T18:00Z",
                            "status": {"type": {"state": "post", "completed": True}},
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {
                                                "displayName": "UConn Huskies",
                                                "location": "UConn",
                                            },
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {
                                                "displayName": "St. John's Red Storm",
                                                "location": "St. John's",
                                            },
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url} params={dict(params)}")

    return get_json, {"401856491": _cbb_summary()}, calls


def test_cbb_league_spec_validation_and_table_membership() -> None:
    cbb = league_spec("cbb")
    assert cbb == LEAGUE_BY_CODE["cbb"]
    assert "cbb" not in VENUE_ONLY_LEAGUE_BY_CODE
    assert {"atp", "wta", "cwbb"} <= set(VENUE_ONLY_LEAGUE_BY_CODE)
    assert cbb.scoreboard_sport == "basketball"
    assert cbb.scoreboard_league == "mens-college-basketball"
    assert cbb.team_name_key is ScoreboardTeamNameKey.DISPLAY_NAME
    assert cbb.parser_key is GamestateParserKey.CBB_PLAYS
    assert cbb.bar_frequency is Frequency.M_1
    assert cbb.pre_game_window == timedelta(hours=3)
    assert cbb.max_games_per_day == 184
    assert cbb.scoreboard_query_params == (("groups", "50"), ("limit", "500"))
    assert cbb.gamma_discovery_mode is GammaDiscoveryMode.SERIES
    assert cbb.supports_frequency("1m")
    assert not cbb.supports_frequency("15s")
    with pytest.raises(ValueError, match="not supported"):
        GameMarketFilter(cbb, date(2026, 3, 1), date(2026, 3, 20), bar_frequency="15s")

    # Hyphenated scoreboard_league is valid; leading/double hyphens or hyphenated code fail.
    for bad_league in ("-cbb", "cbb-", "a--b", "mens_college"):
        with pytest.raises(ValueError, match="scoreboard_league"):
            LeagueSpec(
                "x",
                "basketball",
                bad_league,
                ScoreboardTeamNameKey.DISPLAY_NAME,
                GamestateParserKey.CBB_PLAYS,
                Frequency.M_1,
                timedelta(hours=3),
                10,
            )
    with pytest.raises(ValueError, match="LeagueSpec.code"):
        LeagueSpec(
            "bad-code",
            "basketball",
            "mens-college-basketball",
            ScoreboardTeamNameKey.DISPLAY_NAME,
            GamestateParserKey.CBB_PLAYS,
            Frequency.M_1,
            timedelta(hours=3),
            10,
        )
    # Reserved 'dates' query param and duplicates fail loudly.
    with pytest.raises(ValueError, match="reserved 'dates'"):
        LeagueSpec(
            "x",
            "basketball",
            "mens-college-basketball",
            ScoreboardTeamNameKey.DISPLAY_NAME,
            GamestateParserKey.CBB_PLAYS,
            Frequency.M_1,
            timedelta(hours=3),
            10,
            scoreboard_query_params=(("dates", "20260319"),),
        )
    with pytest.raises(ValueError, match="duplicate key"):
        LeagueSpec(
            "x",
            "basketball",
            "mens-college-basketball",
            ScoreboardTeamNameKey.DISPLAY_NAME,
            GamestateParserKey.CBB_PLAYS,
            Frequency.M_1,
            timedelta(hours=3),
            10,
            scoreboard_query_params=(("groups", "50"), ("groups", "50")),
        )


def test_cbb_team_and_school_canonicalizer_disambiguations() -> None:
    assert normalize_cbb_team_name("San José State Spartans") == "san jose state spartans"
    assert normalize_cbb_team_name("Hawaiʻi Rainbow Warriors") == "hawaii rainbow warriors"
    assert normalize_cbb_team_name("St. John's Red Storm") == "saint johns red storm"
    assert normalize_cbb_team_name("Colorado St.") == "colorado state"

    assert canonical_cbb_team_name("Connecticut Huskies") == canonical_cbb_team_name(
        "UConn Huskies"
    )
    assert canonical_cbb_team_name("Miami (FL) Hurricanes") == canonical_cbb_team_name(
        "Miami Hurricanes"
    )
    assert canonical_cbb_team_name("Miami (FL) Hurricanes") != canonical_cbb_team_name(
        "Miami (OH) RedHawks"
    )
    # Never map vendor typo South Carolina Gamecocks -> USC Upstate Spartans.
    assert canonical_cbb_team_name("South Carolina Gamecocks") != canonical_cbb_team_name(
        "USC Upstate Spartans"
    )

    # School disambiguations (ESPN location <-> Kalshi yes_sub_title).
    assert canonical_cbb_school_name("Miami") == canonical_cbb_school_name("Miami (FL)")
    assert canonical_cbb_school_name("Miami (FL)") != canonical_cbb_school_name("Miami (OH)")
    assert (
        len(
            {
                canonical_cbb_school_name("Loyola Chicago"),
                canonical_cbb_school_name("Loyola Maryland"),
                canonical_cbb_school_name("Loyola Marymount"),
            }
        )
        == 3
    )
    assert canonical_cbb_school_name("St. John's") != canonical_cbb_school_name("Saint John's (MN)")
    assert canonical_cbb_school_name("Saint Louis") != canonical_cbb_school_name("Saint Leo")
    assert canonical_cbb_school_name("University at Albany") == canonical_cbb_school_name("UAlbany")
    assert canonical_cbb_school_name("Southern University") == canonical_cbb_school_name("Southern")
    texas_schools = {
        canonical_cbb_school_name(s)
        for s in (
            "Texas",
            "Texas A&M",
            "Texas A&M-Corpus Christi",
            "East Texas A&M",
            "North Texas",
            "Texas Southern",
            "Texas St.",
            "Texas Tech",
        )
    }
    assert len(texas_schools) == 8


def test_cbb_series_chunked_discovery_join_and_moneyline_token_aliasing() -> None:
    cbb = league_spec("cbb")
    get_json, _, calls = _cbb_router()
    # 65-day window spans multiple 30-day series chunks via GammaDiscoveryMode.SERIES.
    fetched = fetch_league_gamma_events(cbb, date(2026, 2, 1), date(2026, 4, 7), get_json)
    assert [g.slug for g in fetched.games] == [_SLUG_UCONN]
    event_calls = [p for url, p in calls if url.endswith("/events")]
    assert len(event_calls) >= 3
    assert all(p.get("series_id") == "10470" for p in event_calls)

    # Join canonicalizes aliases, keeps raw ESPN displayName, and enforces _DAY_OFFSETS=(0, 1).
    gamma_games = (
        GammaGame(
            _SLUG_UCONN,
            frozenset({"Connecticut Huskies", "St. John's Red Storm"}),
        ),
        GammaGame(
            "cbb-miami-miaoh-2026-02-14",
            frozenset({"Miami (FL) Hurricanes", "Miami (OH) RedHawks"}),
        ),
        # Rescheduled d+1 (ESPN on Feb 15, Gamma slug on Feb 14): excluded by strict (0, 1).
        GammaGame(
            "cbb-duke-unc-2026-02-14",
            frozenset({"Duke Blue Devils", "North Carolina Tar Heels"}),
        ),
    )
    espn_games = (
        EspnGame(
            "401856491",
            date(2026, 3, 19),
            frozenset({"UConn Huskies", "St. John's Red Storm"}),
            "UConn Huskies",
        ),
        EspnGame(
            "401856500",
            date(2026, 2, 14),
            frozenset({"Miami Hurricanes", "Miami (OH) RedHawks"}),
            "Miami (OH) RedHawks",
        ),
        EspnGame(
            "401856501",
            date(2026, 2, 15),
            frozenset({"Duke Blue Devils", "North Carolina Tar Heels"}),
            "Duke Blue Devils",
        ),
    )
    joined = join_games(cbb, gamma_games, espn_games)
    by_slug = {m.slug: m for m in joined.matched}
    assert by_slug[_SLUG_UCONN].home_name == "UConn Huskies"
    assert by_slug["cbb-miami-miaoh-2026-02-14"].home_name == "Miami (OH) RedHawks"
    assert {e.slug: e.reason for e in joined.excluded} == {
        "cbb-duke-unc-2026-02-14": ExclusionReason.NO_ESPN_EVENT
    }

    # read_moneyline_tokens handles alias=None + aliased names, and refuses ambiguous matches.
    event: dict[str, JsonValue] = {
        "teams": [
            {"name": "St. John's Red Storm", "alias": None},
            {"name": "Connecticut Huskies"},
        ],
        "markets": [
            _cbb_market(
                _SLUG_UCONN,
                "moneyline",
                ["St. John's Red Storm", "Connecticut Huskies"],
                "5",
            )
        ],
    }
    tokens = read_moneyline_tokens(event, "UConn Huskies", _SLUG_UCONN)
    assert tokens.home_label == "Connecticut Huskies"
    assert tokens.away_label == "St. John's Red Storm"
    assert tokens.yes_token_id == "5" * 21

    miami_event: dict[str, JsonValue] = {
        "teams": [
            {"name": "Miami (FL) Hurricanes", "alias": None},
            {"name": "Miami (OH) RedHawks", "alias": None},
        ],
        "markets": [
            _cbb_market(
                "cbb-miami-miaoh-2026-02-14",
                "moneyline",
                ["Miami (FL) Hurricanes", "Miami (OH) RedHawks"],
                "8",
            )
        ],
    }
    miami_tokens = read_moneyline_tokens(
        miami_event, "Miami Hurricanes", "cbb-miami-miaoh-2026-02-14"
    )
    assert miami_tokens.home_label == "Miami (FL) Hurricanes"
    assert miami_tokens.yes_token_id == "8" * 20

    ambiguous_event: dict[str, JsonValue] = {
        "teams": [
            {"name": "Connecticut Huskies", "alias": None},
            {"name": "CONNECTICUT HUSKIES", "alias": None},
        ],
        "markets": [
            _cbb_market(
                _SLUG_UCONN,
                "moneyline",
                ["Connecticut Huskies", "CONNECTICUT HUSKIES"],
                "9",
            )
        ],
    }
    with pytest.raises(GameMarketFetchError, match="one home"):
        read_moneyline_tokens(ambiguous_event, "UConn Huskies", _SLUG_UCONN)


def test_cbb_game_bars_line_bars_gamestate_and_1m_feed_delay_seed_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_json, summaries, calls = _cbb_router()
    backend = LocalStorageBackend(tmp_path / "cold")
    bar_calls: list[tuple[str, str]] = []
    line_specs: list[PredictionContractSpec] = []

    def fetch_bars(spec: PredictionContractSpec, freq: str) -> list[Bar]:
        bar_calls.append((spec.slug or "", freq))
        return [
            Bar(
                instrument_id=spec.instrument_id,
                timestamp=spec.market_start,
                open=0.58,
                high=0.62,
                low=0.57,
                close=0.61,
                volume=500.0,
            )
        ]

    def fetch_line_bars(spec: PredictionContractSpec, freq: str) -> list[Bar]:
        line_specs.append(spec)
        return fetch_bars(spec, freq)

    def fetch_summary(_league: LeagueSpec, event_id: str) -> EspnSummary:
        return summaries[event_id]

    ports = SportsGameBarsPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_bars=fetch_bars,
        fetch_summary=fetch_summary,
        sleep=lambda _s: None,
    )
    req = IngestionRequest(
        instruments=("cbb",),
        window=(date(2026, 3, 19), date(2026, 3, 19)),
        as_of=None,
    )
    outcome = run_sports_game_bars(req, dry_run=False, events=[], ports=ports)
    assert outcome.instruments_ingested == (_SLUG_UCONN,)
    assert bar_calls == [(_SLUG_UCONN, "1m")]
    reqs = sports_object_requirements(_ID_UCONN, "1m")
    assert len(stored_object_keys(backend, reqs[0])) == 1
    assert len(stored_object_keys(backend, reqs[1])) == 1
    ensure_data_convention(
        backend.read_bytes(stored_object_keys(backend, reqs[0])[0]),
        ".parquet",
        stored_object_keys(backend, reqs[0])[0],
    )
    assert _ID_UCONN in GameSpecStore(backend).load_by_ids([_ID_UCONN])

    # Confirm ESPN scoreboard received groups=50&limit=500.
    sb_calls = [p for url, p in calls if url.endswith("/scoreboard")]
    assert sb_calls and all(p["groups"] == "50" and p["limit"] == "500" for p in sb_calls)

    # Spreads and totals auto-discover CBB and orient home / Over as YES.
    line_ports = SportsGameBarsPorts(
        get_json=get_json, backend=lambda: backend, fetch_bars=fetch_line_bars
    )
    run_sports_line_bars(req, dry_run=False, events=[], ports=line_ports)
    assert {s.slug: s.outcome_labels for s in line_specs} == {
        _SPREAD_UCONN: ("Connecticut Huskies", "St. John's Red Storm"),
        _TOTAL_UCONN: ("Over", "Under"),
    }

    # Gamestate staging with 60s ESPN_SPORTS_PBP_FEED delay & 1m BarGrid alignment.
    gs_backend = LocalStorageBackend(tmp_path / "gs_only")
    (gs_plan,) = plan_sports_objects(
        [_SLUG_UCONN],
        (date(2026, 3, 19), date(2026, 3, 19)),
        ClosureObjectKind.SPORTS_GAME_GAMESTATE,
    )
    gs_res = run_sports_gamestate_ingest(
        (gs_plan,), get_json=get_json, fetch_summary=fetch_summary, backend=gs_backend
    )
    assert gs_res.produced_slugs == (_SLUG_UCONN,)
    gs_req = sports_object_requirements(_ID_UCONN, "1m")[1]
    scratch = tmp_path / "scratch"
    cfg = RivusConfig(
        instruments=[_ID_UCONN],
        feed_delay_seconds={ESPN_SPORTS_PBP_FEED: 60},
    )
    assert stage_closure_objects((gs_req,), gs_backend, scratch, config=cfg) == {}

    monkeypatch.setattr(sports_backtest_gamestate_seed, "closure_object_root", lambda: scratch)
    store = FieldStore(
        {d.name: d for d in sg.sports_gamestate_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    sports_backtest_gamestate_seed.seed_sports_game(
        store, _ID_UCONN, "1m", sg.SPORTS_GAMESTATE_FIELD_NAMES
    )
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    # Play 1 at 18:05:00 + 60s delay -> NaN at 18:05:00, visible at 18:06:00.
    assert math.isnan(
        store.read_aligned(
            _ID_UCONN, sg.SG_HOME_SCORE, 1, grid, datetime(2026, 3, 19, 18, 5, tzinfo=_UTC)
        )[0]
    )
    assert (
        store.read_aligned(
            _ID_UCONN, sg.SG_HOME_SCORE, 1, grid, datetime(2026, 3, 19, 18, 6, tzinfo=_UTC)
        )[0]
        == 3.0
    )
    assert (
        store.read_aligned(
            _ID_UCONN, sg.SG_ENDED, 1, grid, datetime(2026, 3, 19, 20, 6, tzinfo=_UTC)
        )[0]
        == 1.0
    )
    assert pd.notna(
        store.read_aligned(
            _ID_UCONN,
            sg.SG_PERIOD_SECONDS_REMAINING,
            1,
            grid,
            datetime(2026, 3, 19, 20, 6, tzinfo=_UTC),
        )[0]
    )
