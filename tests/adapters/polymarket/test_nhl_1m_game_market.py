"""NHL 1m game-market LeagueSpec, mixed Utah moneyline tokens, lines, gamestate & feed delay."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.descriptor import ESPN_SPORTS_PBP_FEED
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import sports_backtest_gamestate_seed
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
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE, league_spec
from rivus.core.prediction_markets.game_market.types import (
    GamestateParserKey,
    ScoreboardTeamNameKey,
)
from rivus.core.research.features.bar.grid import BarGrid

_UTC = timezone.utc
_SLUG_UTAH = "nhl-utah-van-2025-12-06"
_ID_UTAH = f"polymarket_sports:{_SLUG_UTAH}"
_SPREAD_UTAH = f"{_SLUG_UTAH}-spread-home-1pt5"
_TOTAL_UTAH = f"{_SLUG_UTAH}-total-6pt5"


def _nhl_market(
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
        "gameStartTime": "2025-12-06 03:00:00+00",
        "closedTime": "2025-12-06 05:45:00+00",
        "closed": closed,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }


def _nhl_summary(event_id: str) -> EspnSummary:
    return cast(
        EspnSummary,
        {
            "header": {
                "id": event_id,
                "season": {"type": 2},
                "competitions": [
                    {
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "score": "3",
                                "team": {"id": "22", "abbreviation": "VAN"},
                            },
                            {
                                "homeAway": "away",
                                "score": "2",
                                "team": {"id": "129764", "abbreviation": "UTA"},
                            },
                        ],
                    }
                ],
            },
            "plays": [
                {
                    "sequenceNumber": "10",
                    "wallclock": "2025-12-06T03:10:00Z",
                    "homeScore": 0,
                    "awayScore": 0,
                    "period": {"number": 1},
                    "clock": {"displayValue": "2:00"},
                    "team": {"id": "129764"},
                    "type": {
                        "id": "37",
                        "text": "Tripping",
                        "penaltyMinutes": "2",
                        "penaltyType": "Minor",
                    },
                    "strength": {"id": "701"},
                },
                {
                    "sequenceNumber": "20",
                    "wallclock": "2025-12-06T03:11:00Z",
                    "homeScore": 1,
                    "awayScore": 0,
                    "period": {"number": 1},
                    "clock": {"displayValue": "2:30"},
                    "team": {"id": "22"},
                    "type": {"id": "505", "text": "Goal"},
                    "strength": {"id": "702"},
                    "scoringPlay": True,
                },
                {
                    "sequenceNumber": "30",
                    "wallclock": "2025-12-06T05:30:00Z",
                    "homeScore": 3,
                    "awayScore": 2,
                    "period": {"number": 3},
                    "clock": {"displayValue": "19:20"},
                    "team": {"id": "22"},
                    "type": {"id": "505", "text": "Goal"},
                    "strength": {"id": "903"},
                    "scoringPlay": True,
                },
            ],
        },
    )


def _nhl_router() -> tuple[JsonGet, dict[str, EspnSummary]]:
    utah_event: dict[str, JsonValue] = {
        "id": "98001",
        "slug": _SLUG_UTAH,
        "endDate": "2025-12-13T03:00:00Z",
        "closed": True,
        "teams": [
            {"name": "Canucks", "alias": "Vancouver Canucks"},
            {"name": "Mammoth", "alias": "Utah"},
        ],
        "markets": [
            _nhl_market(_SLUG_UTAH, "moneyline", ["Utah", "Canucks"], "5"),
            _nhl_market(_SPREAD_UTAH, "spreads", ["Utah", "Canucks"], "6"),
            _nhl_market(_TOTAL_UTAH, "totals", ["Over", "Under"], "7"),
        ],
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nhl", "series": "10346", "primaryTagId": 899}]
        if url.endswith("/events"):
            if "slug" in params:
                return [utah_event] if params["slug"] == _SLUG_UTAH else []
            if int(params.get("offset", "0")) > 0:
                return []
            return [utah_event]
        if url.endswith("/hockey/nhl/scoreboard"):
            if params.get("dates") == "20251206":
                return {
                    "events": [
                        {
                            "id": "401802373",
                            "date": "2025-12-06T03:00Z",
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"shortDisplayName": "Canucks"},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"shortDisplayName": "Mammoth"},
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url} params={dict(params)}")

    return get_json, {"401802373": _nhl_summary("401802373")}


def test_nhl_league_spec_contract() -> None:
    nhl = league_spec("nhl")
    assert nhl == LEAGUE_BY_CODE["nhl"]
    assert nhl.scoreboard_sport == "hockey"
    assert nhl.scoreboard_league == "nhl"
    assert nhl.team_name_key is ScoreboardTeamNameKey.SHORT_DISPLAY_NAME
    assert nhl.parser_key is GamestateParserKey.NHL_PLAYS
    assert nhl.bar_frequency is Frequency.M_1
    assert nhl.pre_game_window == timedelta(hours=3)
    assert nhl.max_games_per_day == 16
    assert nhl.read_only_bar_frequencies == ()
    assert nhl.supports_frequency("1m")
    assert not nhl.supports_frequency("15s")
    with pytest.raises(ValueError, match="not supported"):
        GameMarketFilter(nhl, date(2025, 12, 1), date(2025, 12, 10), bar_frequency="15s")


@dataclass(frozen=True)
class _UtahTokenCase:
    slug: str
    teams: list[dict[str, JsonValue]]
    outcomes: list[str]
    home_name: str
    expected_home_label: str
    expected_yes: str


@pytest.mark.parametrize(
    "case",
    [
        _UtahTokenCase(
            slug="nhl-utah-van-2025-12-06",
            teams=[
                {"name": "Canucks", "alias": "Vancouver Canucks"},
                {"name": "Mammoth", "alias": "Utah"},
            ],
            outcomes=["Utah", "Canucks"],
            home_name="Canucks",
            expected_home_label="Canucks",
            expected_yes="5" * 21,
        ),
        _UtahTokenCase(
            slug="nhl-utah-van-2026-12-21",
            teams=[
                {"name": "Canucks", "alias": "Vancouver Canucks"},
                {"name": "Mammoth", "alias": "Utah"},
            ],
            outcomes=["Utah", "Vancouver Canucks"],
            home_name="Canucks",
            expected_home_label="Vancouver Canucks",
            expected_yes="5" * 21,
        ),
        _UtahTokenCase(
            slug="nhl-pit-utah-2026-03-14",
            teams=[
                {"name": "Mammoth", "alias": "Utah"},
                {"name": "Penguins", "alias": "Pittsburgh Penguins"},
            ],
            outcomes=["Penguins", "Utah"],
            home_name="Mammoth",
            expected_home_label="Utah",
            expected_yes="5" * 21,
        ),
    ],
)
def test_read_moneyline_tokens_handles_mixed_nhl_utah_name_and_alias_outcomes(
    case: _UtahTokenCase,
) -> None:
    event: dict[str, JsonValue] = {
        "teams": cast(list[JsonValue], case.teams),
        "markets": [_nhl_market(case.slug, "moneyline", case.outcomes, "5")],
    }
    tokens = read_moneyline_tokens(event, case.home_name, case.slug)
    assert tokens.home_label == case.expected_home_label
    assert tokens.yes_token_id == case.expected_yes


def test_nhl_game_bars_line_bars_gamestate_and_feed_delay_seed_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_json, summaries = _nhl_router()
    backend = LocalStorageBackend(tmp_path / "cold")
    bar_calls: list[tuple[str, str]] = []
    line_specs: list[PredictionContractSpec] = []

    def fetch_bars(spec: PredictionContractSpec, freq: str) -> list[Bar]:
        bar_calls.append((spec.slug or "", freq))
        return [
            Bar(
                instrument_id=spec.instrument_id,
                timestamp=spec.market_start,
                open=0.52,
                high=0.55,
                low=0.50,
                close=0.54,
                volume=120.0,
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
        instruments=("nhl",),
        window=(date(2025, 12, 6), date(2025, 12, 6)),
        as_of=None,
    )
    outcome = run_sports_game_bars(req, dry_run=False, events=[], ports=ports)
    assert outcome.instruments_ingested == (_SLUG_UTAH,)
    assert bar_calls == [(_SLUG_UTAH, "1m")]
    reqs = sports_object_requirements(_ID_UTAH, "1m")
    bar_keys = stored_object_keys(backend, reqs[0])
    gs_keys = stored_object_keys(backend, reqs[1])
    assert len(bar_keys) == 1 and len(gs_keys) == 1
    ensure_data_convention(backend.read_bytes(bar_keys[0]), ".parquet", bar_keys[0])
    assert _ID_UTAH in GameSpecStore(backend).load_by_ids([_ID_UTAH])

    # Line bars resolve NHL spread (home as YES) and total (Over as YES) without edits.
    line_ports = SportsGameBarsPorts(
        get_json=get_json, backend=lambda: backend, fetch_bars=fetch_line_bars
    )
    run_sports_line_bars(req, dry_run=False, events=[], ports=line_ports)
    assert {s.slug: s.outcome_labels for s in line_specs} == {
        _SPREAD_UTAH: ("Canucks", "Utah"),
        _TOTAL_UTAH: ("Over", "Under"),
    }

    # Stage SPORTS_GAME_GAMESTATE with 60s ESPN_SPORTS_PBP_FEED delay & seed into FieldStore.
    assert ClosureObjectKind.SPORTS_GAME_GAMESTATE.delayed_by_feed == ESPN_SPORTS_PBP_FEED
    gs_backend = LocalStorageBackend(tmp_path / "gs_only")
    (gs_plan,) = plan_sports_objects(
        [_SLUG_UTAH],
        (date(2025, 12, 6), date(2025, 12, 6)),
        ClosureObjectKind.SPORTS_GAME_GAMESTATE,
    )
    gs_res = run_sports_gamestate_ingest(
        (gs_plan,), get_json=get_json, fetch_summary=fetch_summary, backend=gs_backend
    )
    assert gs_res.produced_slugs == (_SLUG_UTAH,)
    gs_req = sports_object_requirements(_ID_UTAH, "1m")[1]
    scratch = tmp_path / "scratch"
    cfg = RivusConfig(
        instruments=[_ID_UTAH],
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
        store, _ID_UTAH, "1m", sg.SPORTS_GAMESTATE_FIELD_NAMES
    )

    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    # Play 1 at 03:10:00 + 60s delay -> visible at 03:11:00 bar, NOT at 03:10:00!
    at_0310 = datetime(2025, 12, 6, 3, 10, 0, tzinfo=_UTC)
    assert math.isnan(store.read_aligned(_ID_UTAH, sg.SG_AWAY_SKATERS, 1, grid, at_0310)[0])
    at_0311 = datetime(2025, 12, 6, 3, 11, 0, tzinfo=_UTC)
    assert store.read_aligned(_ID_UTAH, sg.SG_HOME_SKATERS, 1, grid, at_0311)[0] == 5.0
    assert store.read_aligned(_ID_UTAH, sg.SG_AWAY_SKATERS, 1, grid, at_0311)[0] == 4.0
    assert store.read_aligned(_ID_UTAH, sg.SG_IS_EMPTY_NET, 1, grid, at_0311)[0] == 0.0
    # Play 3 (empty net goal at 05:30:00 + 60s delay -> 05:31:00)
    at_0531 = datetime(2025, 12, 6, 5, 31, 0, tzinfo=_UTC)
    assert store.read_aligned(_ID_UTAH, sg.SG_IS_EMPTY_NET, 1, grid, at_0531)[0] == 1.0
    assert store.read_aligned(_ID_UTAH, sg.SG_ENDED, 1, grid, at_0531)[0] == 1.0
    assert pd.notna(store.read_aligned(_ID_UTAH, sg.SG_HOME_SCORE, 1, grid, at_0531)[0])
