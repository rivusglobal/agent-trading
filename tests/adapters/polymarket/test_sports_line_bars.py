"""``sports-line-bars``: spread and total markets become their own stored trade-bar objects."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.constant import SPORTS_LINE_BARS_DAILY_MAX_WINDOW_DAYS
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import read_moneyline_tokens
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import FetchBars
from rivus.adapters.polymarket.game_markets.sports_game_bars_job import SportsGameBarsPorts
from rivus.adapters.polymarket.game_markets.sports_line_bars_job import run_sports_line_bars
from rivus.adapters.polymarket.market_data.errors import PolymarketFeedHorizonError
from rivus.adapters.polymarket.sports_line_bars_source import SOURCE
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.object import sports_object_requirements, stored_object_keys
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionRequest,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import RefreshPolicy
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE
from tests.adapters.polymarket.test_nfl_1m_game_market import _SLUG_NOV, _nfl_router

_SPREAD = f"{_SLUG_NOV}-spread-away-3pt5"
_TOTAL = f"{_SLUG_NOV}-total-44pt5"
_OPEN = f"{_SLUG_NOV}-total-48pt5"


def _line_market(slug: str, kind: str, outcomes: list[str], digit: str, closed: bool) -> JsonValue:
    return {
        "slug": slug,
        "sportsMarketType": kind,
        "question": slug,
        "outcomes": json.dumps(outcomes),
        "clobTokenIds": json.dumps([digit * 20, digit * 21]),
        "conditionId": "0x" + digit * 64,
        "gameStartTime": "2026-11-22 18:00:00+00",
        "closedTime": "2026-11-22 21:05:00+00",
        "closed": closed,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }


def test_nba_shaped_teams_resolve_the_home_token_by_the_team_name() -> None:
    event: dict[str, JsonValue] = {
        "teams": [
            {"name": "Pacers", "alias": "Indiana Pacers"},
            {"name": "Thunder", "alias": "Oklahoma City Thunder"},
        ],
        "markets": [_line_market("m", "moneyline", ["Pacers", "Thunder"], "8", True)],
    }

    tokens = read_moneyline_tokens(event, "Thunder", "nba-ind-okc-2025-06-22")

    assert (tokens.home_label, tokens.yes_token_id) == ("Thunder", "8" * 21)


_REQUEST = IngestionRequest(
    instruments=("nfl",), window=(date(2026, 11, 22), date(2026, 11, 22)), as_of=None
)


def _bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
    at = datetime(2026, 11, 22, 18, tzinfo=timezone.utc)
    return [
        Bar(
            instrument_id=spec.instrument_id,
            timestamp=at,
            open=0.5,
            high=0.5,
            low=0.5,
            close=0.5,
            volume=1.0,
        )
    ]


def _beyond_horizon(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
    raise PolymarketFeedHorizonError("0x1", 0, 1)


def _ports(
    backend: LocalStorageBackend, lines: list[JsonValue], fetch_bars: FetchBars
) -> SportsGameBarsPorts:
    base, _summaries = _nfl_router()

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base(url, params)
        if params.get("slug") == _SLUG_NOV:
            event = cast(list[dict[str, JsonValue]], payload)[0]
            markets = cast(list[JsonValue], event["markets"])
            return [{**event, "markets": [*markets, *lines]}]
        return payload

    return SportsGameBarsPorts(get_json=get_json, backend=lambda: backend, fetch_bars=fetch_bars)


def test_settled_line_markets_are_stored_once_with_home_and_over_as_yes(tmp_path: Path) -> None:
    lines = [
        # Away team favoured: the venue lists it first, YES must still be the home team.
        _line_market(_SPREAD, "spreads", ["Cardinals", "Chiefs"], "5", True),
        _line_market(_TOTAL, "totals", ["Over", "Under"], "6", True),
        # None of these may be fetched: unsettled, not a line type, another game's slug.
        _line_market(_OPEN, "totals", ["Over", "Under"], "7", False),
        _line_market(f"{_SLUG_NOV}-total-1pt5", "first_half", ["Over", "Under"], "3", True),
        _line_market("nfl-buf-mia-2026-11-22-total-44pt5", "totals", ["Over", "Under"], "4", True),
    ]
    fetched: list[PredictionContractSpec] = []

    def fetch_bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        fetched.append(spec)
        return _bars(spec, frequency)

    backend = LocalStorageBackend(root_dir=tmp_path)
    ports = _ports(backend, lines, fetch_bars)
    run_sports_line_bars(_REQUEST, dry_run=False, events=[], ports=ports)
    again = run_sports_line_bars(_REQUEST, dry_run=False, events=[], ports=ports)

    assert {s.slug: s.outcome_labels for s in fetched} == {
        _SPREAD: ("Chiefs", "Cardinals"),
        _TOTAL: ("Over", "Under"),
    }
    assert len(fetched) == 2
    assert again.observations_written == 0
    for slug in (_SPREAD, _TOTAL):
        instrument_id = f"polymarket_sports:{slug}"
        (requirement,) = sports_object_requirements(instrument_id, "1m")
        assert len(stored_object_keys(backend, requirement)) == 1
        assert GameSpecStore(backend).load_by_ids([instrument_id])


def test_a_run_fails_only_when_nothing_is_produced_or_already_stored(tmp_path: Path) -> None:
    lines = [
        _line_market(_SPREAD, "spreads", ["Cardinals", "Chiefs"], "5", True),
        _line_market(_TOTAL, "totals", ["Over", "Under"], "6", True),
    ]
    backend = LocalStorageBackend(root_dir=tmp_path)
    with pytest.raises(SportsBarIngestFailedError):
        run_sports_line_bars(
            _REQUEST, dry_run=False, events=[], ports=_ports(backend, lines, _beyond_horizon)
        )

    def total_beyond_horizon(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        return (_beyond_horizon if spec.slug == _TOTAL else _bars)(spec, frequency)

    ports = _ports(backend, lines, total_beyond_horizon)
    run_sports_line_bars(_REQUEST, dry_run=False, events=[], ports=ports)
    again = run_sports_line_bars(_REQUEST, dry_run=False, events=[], ports=ports)

    assert again.observations_written == 0


def test_only_a_settled_market_with_an_empty_tape_is_not_asked_again(tmp_path: Path) -> None:
    def lines(open_is_closed: bool) -> list[JsonValue]:
        return [
            _line_market(_SPREAD, "spreads", ["Cardinals", "Chiefs"], "5", True),
            _line_market(_TOTAL, "totals", ["Over", "Under"], "6", True),
            _line_market(_OPEN, "totals", ["Over", "Under"], "7", open_is_closed),
        ]

    backend = LocalStorageBackend(root_dir=tmp_path)
    asked: list[str] = []
    failing = {_TOTAL}

    def fetch_bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        asked.append(str(spec.slug))
        if spec.slug in failing:
            raise OSError("request failed")
        return []

    def run(open_is_closed: bool) -> list[str]:
        asked.clear()
        ports = _ports(backend, lines(open_is_closed), fetch_bars)
        run_sports_line_bars(_REQUEST, dry_run=False, events=[], ports=ports)
        return sorted(asked)

    with pytest.raises(OSError, match="request failed"):
        run(False)
    failing.clear()
    assert run(False) == [_TOTAL]
    assert run(True) == [_OPEN]
    assert run(True) == []


def test_source_manifest_declares_daily_maintenance_contract() -> None:
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.owned_scope == tuple(sorted(LEAGUE_BY_CODE))
    assert SOURCE.daily_max_window_days == SPORTS_LINE_BARS_DAILY_MAX_WINDOW_DAYS == 7
    assert SOURCE.bar_store is True
    assert SOURCE.lists_own_instruments is True
    assert SOURCE.refresh == RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    )


def test_offseason_empty_window_succeeds_without_fetching_bars(tmp_path: Path) -> None:
    def empty_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "series": "10187", "primaryTagId": 450}]
        return {"events": []} if "espn.com" in url else []

    def forbid_bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        raise AssertionError(f"unexpected bar fetch for {spec.slug}")

    backend = LocalStorageBackend(root_dir=tmp_path)
    events: list[dict[str, object]] = []
    request = IngestionRequest(
        instruments=("nfl",), window=(date(2026, 7, 10), date(2026, 7, 17)), as_of=None
    )
    ports = SportsGameBarsPorts(
        get_json=empty_json, backend=lambda: backend, fetch_bars=forbid_bars
    )
    outcome = run_sports_line_bars(request, dry_run=False, events=events, ports=ports)
    assert outcome.observations_written == 0
    assert outcome.instruments_ingested == ()
    assert len(events) == 1
    assert events[0]["games"] == 0
