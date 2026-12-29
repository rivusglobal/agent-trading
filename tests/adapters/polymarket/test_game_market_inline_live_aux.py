"""Unit, replay parity, and guardrail tests for inline live game-market aux feeds."""

from __future__ import annotations

import io
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_CORE_ODDS_HOST,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
)
from rivus.adapters.espn.core_odds_parser import (
    EspnOddsContext,
    parse_espn_core_odds,
    snapshot_field_observations,
)
from rivus.adapters.espn.core_odds_source import espn_core_odds_field_definitions
from rivus.adapters.espn.descriptor import ESPN_VENUE_ID
from rivus.adapters.espn.errors import EspnCoreOddsFetchError
from rivus.adapters.espn.market_data.constant import (
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_NBA_SUMMARY_URL,
)
from rivus.adapters.espn.market_data.core_odds_live_client import (
    EspnCoreOddsLiveClient,
    EspnCoreOddsLiveSeams,
)
from rivus.adapters.espn.market_data.sports_gamestate_client import (
    EspnSportsGamestateClient,
    SportsGamestateLiveSeams,
)
from rivus.adapters.espn.nfl_summary_parser import parse_nfl_summary
from rivus.adapters.espn.play_row_frame import rows_to_frame
from rivus.adapters.espn.types import EspnCoreOddsPayload, EspnSummary
from rivus.adapters.kalshi.market_data.client import HttpGet, KalshiPublicMarketDataClient
from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_CBB_GAME_SERIES,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_NBA_GAME_SERIES,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
    KALSHI_SPORTS_ODDS_FIELD_NAMES,
)
from rivus.adapters.kalshi.market_data.errors import (
    KalshiMarketDataFetchError,
    KalshiMarketDataParseError,
)
from rivus.adapters.kalshi.market_data.sports_odds_live_client import (
    KalshiSportsOddsLiveClient,
    KalshiSportsOddsLiveSeams,
)
from rivus.adapters.kalshi.market_data.sports_odds_parser import build_kalshi_sports_game_series
from rivus.adapters.kalshi.market_data.sports_odds_source import (
    kalshi_sports_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiMarketStatus,
    KalshiMarketSummary,
    KalshiSportsSeriesContext,
)
from rivus.adapters.local.process.engine_egress_urls import venue_urls
from rivus.adapters.polymarket.game_markets import sports_backtest_gamestate_seed
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import GameMarketFeedSeams
from rivus.adapters.polymarket.market_data.game_market_price_client import (
    PolymarketGameMarketPriceClient,
)
from rivus.core.contracts.market_event import EventType
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.freshness_policy import (
    FieldFreshnessPolicy,
    freshness_policy_for,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.game_market.gamestate_fields import (
    SG_ENDED,
    SG_LIVE,
    SPORTS_GAMESTATE_FIELD_NAMES,
)
from rivus.core.prediction_markets.game_market.league_table import (
    league_spec,
    venue_only_league_spec,
)
from rivus.core.prediction_markets.game_market.live_aux_fields import (
    GAME_MARKET_INLINE_LIVE_EXTERNAL_FIELDS,
    GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_FIELDS,
    GAME_MARKET_INLINE_LIVE_KALSHI_FIELDS,
    TrackedLiveGame,
    game_market_inline_live_external_fields,
)
from rivus.core.research.analysis.constant import FILL_RULES
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.field_store import build_engine_field_store
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

_UTC = timezone.utc
_CBB_SLUG = "cbb-stjns-uconn-2026-03-19"
_CBB_INST = f"polymarket_sports:{_CBB_SLUG}"
_KICKOFF = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)


@dataclass(frozen=True)
class _FakeConfig:
    mode: str
    prediction_universes: tuple[object, ...]
    required_fields: tuple[str, ...] | None
    instruments: tuple[str, ...] = ()


class _FakeRawStream:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read1(self, size: int = -1) -> bytes:
        return self._buf.read(size)


class _FakeRawResponse:
    def __init__(self, body: bytes) -> None:
        self._fp = _FakeRawStream(body)


class _FakeHttpResponse:
    def __init__(
        self,
        payload: object,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.raw = _FakeRawResponse(json.dumps(payload).encode("utf-8"))

    def close(self) -> None:
        return None


def _cbb_summary_fixture(*, completed: bool = True) -> EspnSummary:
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
                        }
                    }
                ]
            },
            "plays": [
                {
                    "sequenceNumber": "1",
                    "wallclock": "2026-03-19T18:01:00Z",
                    "homeScore": 2,
                    "awayScore": 0,
                    "period": {"number": 1},
                    "clock": {"displayValue": "19:20"},
                },
                {
                    "sequenceNumber": "2",
                    "homeScore": 99,
                    "awayScore": 99,
                    "period": {"number": 1},
                    "clock": {"displayValue": "19:10"},
                },
                {
                    "sequenceNumber": "3",
                    "wallclock": "2026-03-19T18:01:00Z",
                    "homeScore": 5,
                    "awayScore": 2,
                    "period": {"number": 1},
                    "clock": {"displayValue": "19:00"},
                },
                {
                    "sequenceNumber": "4",
                    "wallclock": "2026-03-19T18:03:00Z",
                    "homeScore": 7,
                    "awayScore": 4,
                    "period": {"number": 1},
                    "clock": {"displayValue": "17:45"},
                },
            ],
        },
    )


def _captured_cbb_pregame_odds_payload() -> EspnCoreOddsPayload:
    """Real-shaped CBB pregame ESPN Core Odds payload: open & current set, close absent."""
    return cast(
        EspnCoreOddsPayload,
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                    "spread": -12.5,
                    "overUnder": 144.5,
                    "open": {"total": {"american": "146.5", "alternateDisplayValue": "146.5"}},
                    "current": {"total": {"american": "144.5", "alternateDisplayValue": "144.5"}},
                    "homeTeamOdds": {
                        "open": {
                            "pointSpread": {"american": "-16.5"},
                            "moneyLine": {"american": "-900"},
                        },
                        "current": {
                            "pointSpread": {"american": "-12.5"},
                            "moneyLine": {"american": "-650"},
                        },
                    },
                    "awayTeamOdds": {
                        "open": {
                            "pointSpread": {"american": "+16.5"},
                            "moneyLine": {"american": "+600"},
                        },
                        "current": {
                            "pointSpread": {"american": "+12.5"},
                            "moneyLine": {"american": "+475"},
                        },
                    },
                }
            ]
        },
    )


def _captured_cbb_final_odds_payload() -> EspnCoreOddsPayload:
    """Real-shaped CBB post-tipoff ESPN Core Odds payload with distinct open, current, close."""
    return cast(
        EspnCoreOddsPayload,
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                    "spread": -27.5,
                    "overUnder": 137.5,
                    "open": {"total": {"american": "139.5", "alternateDisplayValue": "139.5"}},
                    "close": {"total": {"american": "137.5", "alternateDisplayValue": "137.5"}},
                    "current": {"total": {"american": "131.5", "alternateDisplayValue": "131.5"}},
                    "homeTeamOdds": {
                        "open": {
                            "pointSpread": {"american": "-28.5"},
                            "moneyLine": {"american": "-400"},
                        },
                        "close": {
                            "pointSpread": {"american": "-27.5"},
                            "moneyLine": {"american": "-350"},
                        },
                        "current": {
                            "pointSpread": {"american": "-20.5"},
                            "moneyLine": {"american": "-200"},
                        },
                    },
                    "awayTeamOdds": {
                        "open": {
                            "pointSpread": {"american": "+28.5"},
                            "moneyLine": {"american": "+320"},
                        },
                        "close": {
                            "pointSpread": {"american": "+27.5"},
                            "moneyLine": {"american": "+280"},
                        },
                        "current": {
                            "pointSpread": {"american": "+20.5"},
                            "moneyLine": {"american": "+170"},
                        },
                    },
                }
            ]
        },
    )


def _kalshi_cbb_markets() -> tuple[KalshiMarketSummary, ...]:
    event_ticker = "KXNCAAMBGAME-26MAR19STJNSUCONN"
    close_dt = _KICKOFF + timedelta(hours=3)
    return (
        KalshiMarketSummary(
            ticker=f"{event_ticker}-UCONN",
            event_ticker=event_ticker,
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=15000.0,
            open_time=_KICKOFF - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="UConn",
            title="UConn wins",
            is_historical=False,
        ),
        KalshiMarketSummary(
            ticker=f"{event_ticker}-STJNS",
            event_ticker=event_ticker,
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=12000.0,
            open_time=_KICKOFF - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="St. John's",
            title="St. John's wins",
            is_historical=False,
        ),
    )


def _tracked_cbb_game(*, provider_state: str | None = "pre") -> TrackedLiveGame:
    return TrackedLiveGame(
        instrument_id=_CBB_INST,
        slug=_CBB_SLUG,
        league=league_spec("cbb"),
        kickoff_utc=_KICKOFF,
        provider_event_id="401999001",
        home_name="UConn Huskies",
        away_name="St. John's Red Storm",
        home_school="UConn",
        away_school="St. John's",
        provider_state=provider_state,
    )


# ---------------------------------------------------------------------------
# Guardrail 1: Narrow contract, exact cross-check, zero bypass, untouched core
# ---------------------------------------------------------------------------


def test_inline_live_external_fields_cross_check_and_core_invariants() -> None:
    assert GAME_MARKET_INLINE_LIVE_KALSHI_FIELDS == frozenset(KALSHI_SPORTS_ODDS_FIELD_NAMES)
    assert GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_FIELDS == frozenset(ESPN_CORE_ODDS_FIELD_NAMES)
    assert GAME_MARKET_INLINE_LIVE_EXTERNAL_FIELDS == (
        frozenset(KALSHI_SPORTS_ODDS_FIELD_NAMES) | frozenset(ESPN_CORE_ODDS_FIELD_NAMES)
    )
    assert FILL_RULES == 3

    kalshi_defs = {d.name: d for d in kalshi_sports_odds_field_definitions()}
    assert freshness_policy_for(kalshi_defs[KALSHI_HOME_MID]) == FieldFreshnessPolicy(
        live_capable=False, max_age_days=None
    )
    assert freshness_policy_for(kalshi_defs[KALSHI_HOME_VOLUME]) == FieldFreshnessPolicy(
        live_capable=False, max_age_days=None
    )


def test_game_market_inline_live_external_fields_narrow_contract_and_negative_bypasses() -> None:
    all_target_fields = (
        KALSHI_HOME_MID,
        KALSHI_HOME_VOLUME,
        KALSHI_PREGAME_T2M_HOME_PROB,
        ESPN_ODDS_OPEN_HOME_SPREAD,
        ESPN_ODDS_CLOSE_TOTAL,
        "ofi",
    )
    # Supported ESPN-joined rolling game_market in paper mode: only declared inline fields.
    cbb_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market", "league": "cbb"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(cbb_cfg) == frozenset(
        {
            KALSHI_HOME_MID,
            KALSHI_HOME_VOLUME,
            KALSHI_PREGAME_T2M_HOME_PROB,
            ESPN_ODDS_OPEN_HOME_SPREAD,
            ESPN_ODDS_CLOSE_TOTAL,
        }
    )

    # Backtest mode: never exempted (must read cold store).
    backtest_cfg = _FakeConfig(
        mode="backtest",
        prediction_universes=({"asset_class": "game_market", "league": "cbb"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(backtest_cfg) == frozenset()

    # Unsupported / venue-only league cwbb: fail closed for BOTH Kalshi and ESPN odds.
    cwbb_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market", "league": "cwbb"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(cwbb_cfg) == frozenset()

    # Venue-only tennis (atp): Kalshi inline-live supported, ESPN Core Odds strictly refused.
    atp_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market", "league": "atp"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(atp_cfg) == frozenset(
        {KALSHI_HOME_MID, KALSHI_HOME_VOLUME, KALSHI_PREGAME_T2M_HOME_PROB}
    )

    # Mixed supported + unsupported leagues: fail closed.
    mixed_league_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=(
            {"asset_class": "game_market", "league": "cbb"},
            {"asset_class": "game_market", "league": "cwbb"},
        ),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(mixed_league_cfg) == frozenset()

    # Mixed game_market + non-game_market universe, or static instruments, or missing league:
    # zero bypass.
    mixed_universe_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=(
            {"asset_class": "game_market", "league": "cbb"},
            {"asset_class": "nba"},
        ),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(mixed_universe_cfg) == frozenset()

    static_inst_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market", "league": "cbb"},),
        required_fields=all_target_fields,
        instruments=("binance_spot:BTC-USDT",),
    )
    assert game_market_inline_live_external_fields(static_inst_cfg) == frozenset()

    missing_league_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(missing_league_cfg) == frozenset()

    unknown_league_cfg = _FakeConfig(
        mode="paper",
        prediction_universes=({"asset_class": "game_market", "league": "mls"},),
        required_fields=all_target_fields,
    )
    assert game_market_inline_live_external_fields(unknown_league_cfg) == frozenset()


# ---------------------------------------------------------------------------
# Guardrail 3: Egress allowlist strictly pinned to sports.core.api.espn.com
# ---------------------------------------------------------------------------


def test_espn_venue_egress_urls_include_core_odds_host() -> None:
    urls = venue_urls(ESPN_VENUE_ID)
    assert urls == (
        ESPN_NBA_SCOREBOARD_URL,
        ESPN_NBA_SUMMARY_URL,
        f"https://{ESPN_CORE_ODDS_HOST}",
    )


# ---------------------------------------------------------------------------
# Engine FieldStore + RunSpec + verify_declared_fields integration
# ---------------------------------------------------------------------------


def test_engine_field_store_routes_inline_live_fields_to_event_root_and_skips_static_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    kalshi_defs = {d.name: d for d in kalshi_sports_odds_field_definitions()}
    espn_defs = {d.name: d for d in espn_core_odds_field_definitions()}
    effective = {
        KALSHI_HOME_MID: kalshi_defs[KALSHI_HOME_MID],
        KALSHI_HOME_VOLUME: kalshi_defs[KALSHI_HOME_VOLUME],
        ESPN_ODDS_OPEN_HOME_SPREAD: espn_defs[ESPN_ODDS_OPEN_HOME_SPREAD],
    }
    inline_names = frozenset(effective)

    store, event_root = build_engine_field_store(
        {},
        effective_fields=effective,
        inline_live_field_names=inline_names,
    )
    ts = datetime(2026, 3, 19, 18, 1, tzinfo=_UTC)
    store.append(_CBB_INST, KALSHI_HOME_MID, FieldObservation(timestamp=ts, value=0.62))
    store.append(_CBB_INST, KALSHI_HOME_VOLUME, FieldObservation(timestamp=ts, value=7500.0))
    store.append(
        _CBB_INST,
        ESPN_ODDS_OPEN_HOME_SPREAD,
        FieldObservation(timestamp=_KICKOFF - timedelta(hours=2), value=-6.5),
    )

    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    assert_allclose(store.read_aligned(_CBB_INST, KALSHI_HOME_MID, 1, grid, ts)[-1], 0.62)
    assert_allclose(store.read_aligned(_CBB_INST, KALSHI_HOME_VOLUME, 1, grid, ts)[-1], 7500.0)
    assert_allclose(
        store.read_aligned(_CBB_INST, ESPN_ODDS_OPEN_HOME_SPREAD, 1, grid, ts)[-1], -6.5
    )
    assert event_root.is_dir()

    # Verify TradingEngine wires RunSpec.inline_live_field_names and excludes them from
    # static verify_declared_fields health checks.
    class _NoopStrategy:
        def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
            del ctx, portfolio
            return []

    engine = TradingEngine(
        strategy=_NoopStrategy(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
        ),
        attachments=EngineAttachments(
            run_spec=RunSpec(
                effective_fields=effective,
                inline_live_field_names=inline_names,
            )
        ),
    )
    assert isinstance(engine, TradingEngineState)
    assert engine.verify_declared_fields(_KICKOFF.date()) is None
    engine.append_field_observation(
        _CBB_INST, KALSHI_HOME_MID, FieldObservation(timestamp=ts, value=0.64)
    )
    assert_allclose(
        engine.field_store.read_aligned(_CBB_INST, KALSHI_HOME_MID, 1, grid, ts)[-1], 0.64
    )
    engine.stop()


# ---------------------------------------------------------------------------
# PolymarketGameMarketPriceClient.tracked_games() & scoreboard meta capture
# ---------------------------------------------------------------------------


def test_price_client_tracked_games_captures_and_refreshes_scoreboard_meta() -> None:
    espn_state_box = ["pre"]
    closed_box = [False]
    scoreboard_calls = [0]

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        del params
        if url.endswith("/sports"):
            return [{"sport": "cbb", "tags": "100", "series": "10470"}]
        if url.endswith("/events"):
            return [
                {
                    "id": "55001",
                    "slug": _CBB_SLUG,
                    "endDate": "2026-03-26T18:00:00Z",
                    "closed": closed_box[0],
                    "teams": [
                        {"name": "St. John's Red Storm", "ordering": "away"},
                        {"name": "Connecticut Huskies", "ordering": "home"},
                    ],
                    "markets": [
                        {
                            "slug": _CBB_SLUG,
                            "sportsMarketType": "moneyline",
                            "question": _CBB_SLUG,
                            "outcomes": json.dumps(["St. John's Red Storm", "Connecticut Huskies"]),
                            "clobTokenIds": json.dumps(["5" * 20, "6" * 20]),
                            "conditionId": "0x" + "5" * 64,
                            "gameStartTime": "2026-03-19 18:00:00+00",
                            "closed": closed_box[0],
                            "negRisk": False,
                            "orderPriceMinTickSize": 0.01,
                        }
                    ],
                }
            ]
        if url.endswith("/scoreboard"):
            scoreboard_calls[0] += 1
            return {
                "events": [
                    {
                        "id": "401999001",
                        "date": "2026-03-19T18:00Z",
                        "status": {"type": {"state": espn_state_box[0], "completed": False}},
                        "competitions": [
                            {
                                "date": "2026-03-19T18:00Z",
                                "competitors": [
                                    {
                                        "homeAway": "home",
                                        "team": {
                                            "location": "UConn",
                                            "displayName": "UConn Huskies",
                                            "shortDisplayName": "UConn",
                                        },
                                    },
                                    {
                                        "homeAway": "away",
                                        "team": {
                                            "location": "St. John's",
                                            "displayName": "St. John's Red Storm",
                                            "shortDisplayName": "St. John's",
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        raise AssertionError(f"unexpected url {url}")

    now_box = [_KICKOFF - timedelta(hours=1)]
    client = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=GameMarketFeedSeams(
            get_json=get_json,
            fetch_tape=lambda *_args, **_kwargs: [],
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )
    client.connect([])
    client._refresh_slate()

    tracked = client.tracked_games()
    assert len(tracked) == 1
    game = tracked[0]
    assert game.instrument_id == _CBB_INST
    assert game.provider_event_id == "401999001"
    assert game.home_school == "UConn"
    assert game.away_school == "St. John's"
    assert game.provider_state == "pre"

    # Transition ESPN scoreboard state from pre -> in: refreshed on existing tracked game
    # without extra HTTP calls beyond the normal slate refresh.
    espn_state_box[0] = "in"
    now_box[0] = _KICKOFF + timedelta(minutes=5)
    client._refresh_slate()
    tracked_in = client.tracked_games()
    assert len(tracked_in) == 1
    assert tracked_in[0].provider_state == "in"

    # Close market: retired from tracked_games().
    closed_box[0] = True
    client._refresh_slate()
    assert client.tracked_games() == ()
    assert scoreboard_calls[0] > 0


# ---------------------------------------------------------------------------
# KalshiPublicMarketDataClient: status filter + batch candlesticks <=100 chunk
# ---------------------------------------------------------------------------


def test_kalshi_client_status_filter_and_batch_candlesticks_chunking() -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_get(url: str, **kwargs: object) -> _FakeHttpResponse:
        raw_params = kwargs.get("params")
        recorded_params = dict(cast(Mapping[str, str], raw_params)) if raw_params else {}
        calls.append((url, recorded_params))
        if url.endswith("/markets"):
            return _FakeHttpResponse(
                {
                    "markets": [
                        {
                            "ticker": "KXNCAAMBGAME-26MAR19STJNSUCONN-UCONN",
                            "event_ticker": "KXNCAAMBGAME-26MAR19STJNSUCONN",
                            "status": "active",
                            "volume_fp": "12000.00",
                            "yes_sub_title": "UConn",
                            "title": "UConn wins",
                        }
                    ],
                    "cursor": "",
                }
            )
        if url.endswith("/markets/candlesticks"):
            tickers = recorded_params["market_tickers"].split(",")
            return _FakeHttpResponse(
                {
                    "markets": [
                        {
                            "market_ticker": ticker,
                            "candlesticks": [
                                {
                                    "end_period_ts": int(_KICKOFF.timestamp()),
                                    "yes_bid": {"close_dollars": "0.6000"},
                                    "yes_ask": {"close_dollars": "0.6400"},
                                    "volume_fp": "8500.00",
                                    "open_interest_fp": "22000.00",
                                }
                            ],
                        }
                        for ticker in tickers
                    ]
                }
            )
        raise AssertionError(f"unexpected url {url}")

    client = KalshiPublicMarketDataClient(
        http_get=cast(HttpGet, fake_get),
        min_interval_seconds=0.0,
        sleep=lambda _s: None,
    )
    markets = client.list_series_markets(
        KALSHI_CBB_GAME_SERIES, include_historical=False, include_live=True, status="open"
    )
    assert len(markets) == 1
    assert calls[0][1]["status"] == "open"

    with pytest.raises(KalshiMarketDataFetchError, match="status"):
        client.list_series_markets(
            KALSHI_CBB_GAME_SERIES, include_historical=False, status="bad/status"
        )

    # 105 distinct tickers -> strictly chunked into 100 + 5 requests.
    tickers = [f"KXTEST-26MAR19-T{i:03d}" for i in range(105)]
    start_ts = int((_KICKOFF - timedelta(minutes=2)).timestamp())
    end_ts = int(_KICKOFF.timestamp())
    batch = client.fetch_candlesticks_batch(
        tickers, start_ts=start_ts, end_ts=end_ts, period_interval=1
    )
    assert len(batch) == 105
    batch_calls = [c for c in calls if c[0].endswith("/markets/candlesticks")]
    assert len(batch_calls) == 2
    assert len(batch_calls[0][1]["market_tickers"].split(",")) == 100
    assert len(batch_calls[1][1]["market_tickers"].split(",")) == 5
    first_candle = batch[tickers[0]][0]
    assert first_candle.end_period_ts == _KICKOFF
    assert_allclose(first_candle.yes_bid_close or 0.0, 0.60)
    assert_allclose(first_candle.yes_ask_close or 0.0, 0.64)
    assert_allclose(first_candle.volume or 0.0, 8500.0)
    assert_allclose(first_candle.open_interest or 0.0, 22000.0)

    with pytest.raises(ValueError, match="end_ts"):
        client.fetch_candlesticks_batch(tickers[:1], start_ts=end_ts, end_ts=start_ts)


def test_kalshi_client_batch_candlesticks_malformed_payload_raises() -> None:
    def bad_get(*_args: object, **_kwargs: object) -> _FakeHttpResponse:
        return _FakeHttpResponse({"markets": "not-a-list"})

    client = KalshiPublicMarketDataClient(
        http_get=cast(HttpGet, bad_get),
        min_interval_seconds=0.0,
        sleep=lambda _s: None,
    )
    with pytest.raises(KalshiMarketDataParseError, match="markets field is not a list"):
        client.fetch_candlesticks_batch(
            ["KXTEST-26MAR19-T001"],
            start_ts=int(_KICKOFF.timestamp()) - 60,
            end_ts=int(_KICKOFF.timestamp()),
        )


# ---------------------------------------------------------------------------
# EspnSportsGamestateClient: parity vs seed_sports_game, lead, failures, prune
# ---------------------------------------------------------------------------


def test_espn_sports_gamestate_client_replay_parity_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    summary = _cbb_summary_fixture(completed=True)
    cbb_league = league_spec("cbb")

    # 1. Reference path: seed_sports_game into a FieldStore.
    rows = parse_nfl_summary(summary, cbb_league.parser_key)
    staged_path = tmp_path / "staged_gamestate.parquet"
    rows_to_frame(rows).to_parquet(staged_path)
    monkeypatch.setattr(sports_backtest_gamestate_seed, "closure_object_root", lambda: tmp_path)
    monkeypatch.setattr(
        sports_backtest_gamestate_seed, "declared_object_path", lambda _root, _req: staged_path
    )

    ref_store, _ = build_engine_field_store({}, effective_fields={})
    sports_backtest_gamestate_seed.seed_sports_game(
        ref_store, _CBB_INST, "1m", SPORTS_GAMESTATE_FIELD_NAMES
    )

    # 2. Live path: EspnSportsGamestateClient -> FieldStore.append.
    games_box: list[TrackedLiveGame] = [_tracked_cbb_game(provider_state="pre")]
    now_box = [_KICKOFF - timedelta(minutes=10)]
    fetch_count = [0]

    def fetch_summary(_league: object, _event_id: str) -> EspnSummary:
        fetch_count[0] += 1
        return summary

    client = EspnSportsGamestateClient(
        tracked_games=lambda: games_box,
        poll_interval_s=0.0,
        seams=SportsGamestateLiveSeams(
            fetch_summary=fetch_summary,
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )

    # Before kickoff - 5m: zero fetches.
    assert client.poll_once() == []
    assert fetch_count[0] == 0

    # After plays occurred: emits 3 timed plays (skips missing-wallclock play #2) and sets ended.
    # Plays #1 and #3 share 18:01:00Z -> strictly_increasing_stamp bumps play #3 by +1us so
    # same-second plays are never dropped by monotonic timestamp dedup.
    now_box[0] = datetime(2026, 3, 19, 18, 5, tzinfo=_UTC)
    assert client.aux_field_names == frozenset(SPORTS_GAMESTATE_FIELD_NAMES)
    events = client.poll_once()
    assert len(events) == 3
    assert all(ev.event_type is EventType.QUOTE for ev in events)
    assert events[0].timestamp == datetime(2026, 3, 19, 18, 1, 0, tzinfo=_UTC)
    assert events[1].timestamp == datetime(2026, 3, 19, 18, 1, 0, 1, tzinfo=_UTC)
    assert events[1].timestamp > events[0].timestamp
    assert events[2].timestamp == datetime(2026, 3, 19, 18, 3, 0, tzinfo=_UTC)
    assert fetch_count[0] == 1

    # Already ended: zero further HTTP calls.
    assert client.poll_once() == []
    assert fetch_count[0] == 1

    live_store, _ = build_engine_field_store({}, effective_fields={})
    for ev in events:
        for field_name, val in ev.metadata.items():
            live_store.append(
                ev.instrument_id, field_name, FieldObservation(timestamp=ev.timestamp, value=val)
            )

    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    eval_ts = datetime(2026, 3, 19, 18, 4, tzinfo=_UTC)
    for field_name in SPORTS_GAMESTATE_FIELD_NAMES:
        ref_vals = ref_store.read_aligned(_CBB_INST, field_name, 4, grid, eval_ts)
        live_vals = live_store.read_aligned(_CBB_INST, field_name, 4, grid, eval_ts)
        assert_allclose(live_vals, ref_vals, equal_nan=True)

    # Game retirement prunes per-game state.
    assert _CBB_INST in client._states
    games_box.clear()
    client.poll_once()
    assert client._states == {}

    # Consecutive fetch failures: WARNING on 1..4, ERROR on 5+, zero synthetic events.
    games_box.append(_tracked_cbb_game(provider_state="in"))

    def failing_fetch(_league: object, _event_id: str) -> EspnSummary:
        raise OSError("network timeout")

    failing_client = EspnSportsGamestateClient(
        tracked_games=lambda: games_box,
        poll_interval_s=0.0,
        seams=SportsGamestateLiveSeams(
            fetch_summary=failing_fetch,
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )
    caplog.set_level(logging.WARNING)
    for idx in range(5):
        assert failing_client.poll_once() == []
        assert failing_client._states[_CBB_INST].failure_streak == idx + 1
    assert any(
        r.levelno == logging.WARNING and r.message == "espn_sports_gamestate_fetch_failed"
        for r in caplog.records
    )
    assert any(
        r.levelno == logging.ERROR and r.message == "espn_sports_gamestate_fetch_failing"
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# EspnCoreOddsLiveClient: non-fallback close, max 2 events, parity, pruning
# ---------------------------------------------------------------------------


def test_espn_core_odds_live_client_non_fallback_close_parity_and_pruning() -> None:
    games_box: list[TrackedLiveGame] = [_tracked_cbb_game(provider_state="pre")]
    now_box = [_KICKOFF - timedelta(hours=2)]
    payload_box: list[EspnCoreOddsPayload] = [_captured_cbb_pregame_odds_payload()]
    fetch_count = [0]

    def fetch_odds(_league: object, _event_id: str) -> EspnCoreOddsPayload:
        fetch_count[0] += 1
        return payload_box[0]

    client = EspnCoreOddsLiveClient(
        tracked_games=lambda: games_box,
        poll_interval_s=0.0,
        seams=EspnCoreOddsLiveSeams(
            fetch_odds=fetch_odds,
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )

    assert client.aux_field_names == frozenset(ESPN_CORE_ODDS_FIELD_NAMES)
    open_events = client.poll_once()
    assert len(open_events) == 1
    assert open_events[0].timestamp == now_box[0]
    for field_name, expected in (
        (ESPN_ODDS_OPEN_HOME_SPREAD, -16.5),
        (ESPN_ODDS_OPEN_TOTAL, 146.5),
        (ESPN_ODDS_OPEN_HOME_MONEYLINE, -900.0),
        (ESPN_ODDS_OPEN_AWAY_MONEYLINE, 600.0),
    ):
        assert_allclose(open_events[0].metadata[field_name], expected)
    assert ESPN_ODDS_CLOSE_HOME_SPREAD not in open_events[0].metadata
    assert fetch_count[0] == 1

    # Guardrails: skip fetch pre-tipoff; allow_close stays False when state=="pre" or now<kickoff.
    for state_val, ts_val in (
        ("pre", _KICKOFF - timedelta(minutes=30)),
        ("pre", _KICKOFF + timedelta(minutes=1)),
        ("in", _KICKOFF - timedelta(seconds=1)),
    ):
        games_box[0] = _tracked_cbb_game(provider_state=state_val)
        now_box[0] = ts_val
        payload_box[0] = _captured_cbb_final_odds_payload()
        assert client.poll_once() == []
    assert fetch_count[0] == 1

    # State=="in" & now>=kickoff, payload has only current (no close): NEVER substitute current!
    now_box[0] = _KICKOFF + timedelta(minutes=2)
    payload_box[0] = _captured_cbb_pregame_odds_payload()
    assert client.poll_once() == []
    assert fetch_count[0] == 2

    # Once close populates post-tipoff: emits close @ kickoff_utc matching parse_espn_core_odds.
    payload_box[0] = _captured_cbb_final_odds_payload()
    close_events = client.poll_once()
    assert len(close_events) == 1
    close_ev = close_events[0]
    assert close_ev.timestamp == _KICKOFF
    ref_snapshot = parse_espn_core_odds(
        payload_box[0],
        context=EspnOddsContext(
            league=league_spec("cbb"), event_id="401999001", kickoff_utc=_KICKOFF
        ),
        observed_at=now_box[0],
        allow_close=True,
    )
    assert ref_snapshot is not None
    ref_obs = snapshot_field_observations(ref_snapshot)
    for field_name in (
        ESPN_ODDS_CLOSE_HOME_SPREAD,
        ESPN_ODDS_CLOSE_TOTAL,
        ESPN_ODDS_CLOSE_HOME_MONEYLINE,
        ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
        ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    ):
        assert_allclose(close_ev.metadata[field_name], ref_obs[field_name][0].value)
    assert_allclose(close_ev.metadata[ESPN_ODDS_CLOSE_HOME_SPREAD], -27.5)
    assert_allclose(close_ev.metadata[ESPN_ODDS_CLOSE_TOTAL], 137.5)

    # Max 2 events per game lifecycle + retirement pruning.
    assert client.poll_once() == []
    assert fetch_count[0] == 3
    games_box.clear()
    client.poll_once()
    assert client._states == {}


def test_espn_core_odds_live_client_failure_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Consecutive failure logging (WARNING 1..4, ERROR 5+, zero synthetic fallback)."""
    games_box: list[TrackedLiveGame] = [_tracked_cbb_game(provider_state="in")]
    now = _KICKOFF + timedelta(minutes=2)

    def failing_odds(_league: object, _event_id: str) -> EspnCoreOddsPayload:
        raise EspnCoreOddsFetchError("timeout")

    failing_client = EspnCoreOddsLiveClient(
        tracked_games=lambda: games_box,
        poll_interval_s=0.0,
        seams=EspnCoreOddsLiveSeams(
            fetch_odds=failing_odds,
            now=lambda: now,
            sleep=lambda _s: None,
        ),
    )
    caplog.set_level(logging.WARNING)
    for idx in range(5):
        assert failing_client.poll_once() == []
        assert failing_client._states[_CBB_INST].failure_streak == idx + 1
    assert any(
        r.levelno == logging.WARNING and r.message == "espn_core_odds_live_fetch_failed"
        for r in caplog.records
    )
    assert any(
        r.levelno == logging.ERROR and r.message == "espn_core_odds_live_fetch_failing"
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# KalshiSportsOddsLiveClient: parity, NaN FFILL break, inverted pair, retry, prune
# ---------------------------------------------------------------------------


def _kalshi_parity_candles() -> tuple[tuple[KalshiCandlestick, ...], tuple[KalshiCandlestick, ...]]:
    home = (
        KalshiCandlestick(_KICKOFF - timedelta(minutes=35), 0.58, 0.62, 4000.0, 12000.0),
        KalshiCandlestick(_KICKOFF - timedelta(minutes=15), 0.60, 0.64, 5200.0, 14000.0),
        KalshiCandlestick(_KICKOFF - timedelta(minutes=3), 0.62, 0.66, 6100.0, 15000.0),
        KalshiCandlestick(_KICKOFF + timedelta(minutes=1), 0.64, 0.68, 7000.0, 16000.0),
        # Empty / crossed book at +2m: MUST emit explicit NaN breaking FFILL.
        KalshiCandlestick(_KICKOFF + timedelta(minutes=2), 0.0, 1.0, 500.0, 16000.0),
        KalshiCandlestick(_KICKOFF + timedelta(minutes=3), 0.66, 0.70, 8200.0, 17500.0),
    )
    away = (
        KalshiCandlestick(_KICKOFF - timedelta(minutes=35), 0.38, 0.42, 3000.0, 10000.0),
        KalshiCandlestick(_KICKOFF - timedelta(minutes=15), 0.36, 0.40, 3100.0, 11000.0),
        KalshiCandlestick(_KICKOFF - timedelta(minutes=3), 0.34, 0.38, 3200.0, 12000.0),
        KalshiCandlestick(_KICKOFF + timedelta(minutes=1), 0.32, 0.36, 3300.0, 13000.0),
    )
    return home, away


def test_kalshi_sports_odds_live_client_parity_nan_ffill_break_and_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    markets = _kalshi_cbb_markets()
    home_ticker, away_ticker = markets[0].ticker, markets[1].ticker
    home_candles, away_candles = _kalshi_parity_candles()
    t_p1, t_p2, t_p3 = (
        _KICKOFF + timedelta(minutes=1),
        _KICKOFF + timedelta(minutes=2),
        _KICKOFF + timedelta(minutes=3),
    )

    now_box = [t_p1 + timedelta(seconds=5)]
    games_box: list[TrackedLiveGame] = [_tracked_cbb_game(provider_state="in")]
    batch_tickers_log: list[tuple[str, ...]] = []

    def fetch_batch(
        tickers: Sequence[str], start_ts: int, end_ts: int, _period: int
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        batch_tickers_log.append(tuple(tickers))
        return {
            ticker: tuple(
                c
                for c in (home_candles if ticker == home_ticker else away_candles)
                if start_ts <= int(c.end_period_ts.timestamp()) <= end_ts
            )
            for ticker in tickers
        }

    client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: games_box,
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=fetch_batch,
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )

    assert client.aux_field_names == frozenset(KALSHI_SPORTS_ODDS_FIELD_NAMES)
    emitted = list(client.poll_once())
    assert client._states[_CBB_INST].orientation_verified is True

    now_box[0] = t_p2 + timedelta(seconds=5)
    emitted_p2 = client.poll_once()
    emitted.extend(emitted_p2)
    assert away_ticker not in batch_tickers_log[-1]
    assert len(emitted_p2) == 1 and emitted_p2[0].timestamp == t_p2
    assert all(
        math.isnan(emitted_p2[0].metadata[k])
        for k in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK)
    )
    assert_allclose(emitted_p2[0].metadata[KALSHI_HOME_VOLUME], 500.0)

    now_box[0] = t_p3 + timedelta(seconds=5)
    emitted.extend(client.poll_once())

    kalshi_defs = {d.name: d for d in kalshi_sports_odds_field_definitions()}
    live_store, _ = build_engine_field_store(
        {}, effective_fields=kalshi_defs, inline_live_field_names=frozenset(kalshi_defs)
    )
    for ev in emitted:
        for field_name, val in ev.metadata.items():
            live_store.append(
                ev.instrument_id, field_name, FieldObservation(timestamp=ev.timestamp, value=val)
            )

    ref_series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug=_CBB_SLUG,
            home_ticker=home_ticker,
            away_ticker=away_ticker,
            kickoff_utc=_KICKOFF,
            now_utc=t_p3 + timedelta(seconds=5),
        ),
        home_candles=home_candles,
        away_candles=away_candles,
    )
    ref_store, _ = build_engine_field_store(
        {}, effective_fields=kalshi_defs, inline_live_field_names=frozenset(kalshi_defs)
    )
    for field_name, obs_seq in ref_series.observations_by_field.items():
        if obs_seq:
            ref_store.append_many(_CBB_INST, field_name, list(obs_seq))

    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    for field_name in KALSHI_SPORTS_ODDS_FIELD_NAMES:
        assert_allclose(
            live_store.read_aligned(_CBB_INST, field_name, 5, grid, t_p3),
            ref_store.read_aligned(_CBB_INST, field_name, 5, grid, t_p3),
            equal_nan=True,
        )

    assert math.isnan(live_store.read_aligned(_CBB_INST, KALSHI_HOME_MID, 1, grid, t_p2)[-1])
    for field_name, expected in (
        (KALSHI_HOME_MID, 0.68),
        (KALSHI_HOME_VOLUME, 8200.0),
        (KALSHI_PREGAME_T30M_HOME_PROB, 0.60),
        (KALSHI_PREGAME_T10M_HOME_PROB, 0.62),
        (KALSHI_PREGAME_T2M_HOME_PROB, 0.64),
    ):
        assert_allclose(live_store.read_aligned(_CBB_INST, field_name, 1, grid, t_p3)[-1], expected)

    games_box.clear()
    client.poll_once()
    assert client._states == {}


def test_kalshi_sports_odds_live_client_rejects_inverted_pair_and_unsupported_league(
    caplog: pytest.LogCaptureFixture,
) -> None:
    markets = _kalshi_cbb_markets()
    home_ticker = markets[0].ticker
    away_ticker = markets[1].ticker
    ts_list = [_KICKOFF - timedelta(minutes=m) for m in (15, 14, 13)]
    # Inverted pair: both sides ~0.75 (sum ~1.50 >> 1.0 + 0.08).
    inverted = tuple(KalshiCandlestick(ts, 0.74, 0.76, 5000.0, 10000.0) for ts in ts_list)

    cwbb_game = TrackedLiveGame(
        instrument_id="polymarket_sports:cwbb-a-b-2026-03-19",
        slug="cwbb-a-b-2026-03-19",
        league=venue_only_league_spec("cwbb"),
        kickoff_utc=_KICKOFF,
    )
    games = [_tracked_cbb_game(provider_state="pre"), cwbb_game]
    now = _KICKOFF - timedelta(minutes=10)

    def fetch_batch(
        tickers: Sequence[str], _start: int, _end: int, _period: int
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        return {t: inverted for t in tickers if t in (home_ticker, away_ticker)}

    client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: games,
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=fetch_batch,
            now=lambda: now,
            sleep=lambda _s: None,
        ),
    )
    caplog.set_level(logging.ERROR)
    assert client.poll_once() == []
    assert client._states[_CBB_INST].orientation_rejected is True
    assert cwbb_game.instrument_id not in client._states
    assert any(
        r.levelno == logging.ERROR and r.message == "kalshi_sports_odds_orientation_rejected"
        for r in caplog.records
    )


def test_kalshi_sports_odds_live_client_retry_at_15s_and_failure_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    markets = _kalshi_cbb_markets()
    home_ticker = markets[0].ticker
    t_p1 = _KICKOFF + timedelta(minutes=1)
    t_p2 = _KICKOFF + timedelta(minutes=2)

    clock = [t_p1 + timedelta(seconds=5)]
    delayed_arrived = [False]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] = clock[0] + timedelta(seconds=seconds)
        if clock[0] >= t_p2 + timedelta(seconds=15):
            delayed_arrived[0] = True

    def fetch_batch(
        tickers: Sequence[str], start_ts: int, end_ts: int, _period: int
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        home_rows = [
            KalshiCandlestick(_KICKOFF - timedelta(minutes=2), 0.60, 0.64, 5000.0, 10000.0),
            KalshiCandlestick(_KICKOFF - timedelta(minutes=1), 0.60, 0.64, 5000.0, 10000.0),
            KalshiCandlestick(t_p1, 0.62, 0.66, 6000.0, 11000.0),
        ]
        if delayed_arrived[0]:
            home_rows.append(KalshiCandlestick(t_p2, 0.68, 0.72, 9000.0, 12000.0))
        away_rows = [
            KalshiCandlestick(_KICKOFF - timedelta(minutes=2), 0.36, 0.40, 3000.0, 9000.0),
            KalshiCandlestick(_KICKOFF - timedelta(minutes=1), 0.36, 0.40, 3000.0, 9000.0),
            KalshiCandlestick(t_p1, 0.34, 0.38, 3000.0, 9000.0),
        ]
        out: dict[str, tuple[KalshiCandlestick, ...]] = {}
        for ticker in tickers:
            src = home_rows if ticker == home_ticker else away_rows
            out[ticker] = tuple(
                c for c in src if start_ts <= int(c.end_period_ts.timestamp()) <= end_ts
            )
        return out

    client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=fetch_batch,
            now=lambda: clock[0],
            sleep=fake_sleep,
        ),
    )
    client.connect([])
    # Bootstrap at t_p1+5s, then advance to t_p2+5s where t_p2 is initially missing -> :15s retry!
    received = []
    for ev in client.stream_events():
        received.append(ev)
        if ev.timestamp == t_p2:
            client.disconnect()
            break
    assert any(ev.timestamp == t_p2 and ev.metadata[KALSHI_HOME_MID] == 0.70 for ev in received)
    assert any(abs(s - 10.0) < 1e-6 for s in sleeps)

    # Consecutive failure logging on batch fetch errors (WARNING 1..4, ERROR 5+, zero fallback).
    def failing_batch(
        _tickers: Sequence[str], _start: int, _end: int, _period: int
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        raise KalshiMarketDataFetchError("upstream 503")

    failing_client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=failing_batch,
            now=lambda: t_p1 + timedelta(seconds=5),
            sleep=lambda _s: None,
        ),
    )
    caplog.set_level(logging.WARNING)
    for idx in range(5):
        assert failing_client.poll_once() == []
        assert failing_client._states[_CBB_INST].failure_streak == idx + 1
    assert any(
        r.levelno == logging.WARNING and r.message == "kalshi_sports_odds_fetch_failed"
        for r in caplog.records
    )
    assert any(
        r.levelno == logging.ERROR and r.message == "kalshi_sports_odds_fetch_failing"
        for r in caplog.records
    )


def test_partial_declared_fields_never_emit_undeclared_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1 alignment: partial field declarations emit only declared keys (no UnknownFieldError)."""
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    declared_espn = frozenset(
        {
            ESPN_ODDS_OPEN_HOME_SPREAD,
            ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
            ESPN_ODDS_CLOSE_HOME_SPREAD,
            ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
            ESPN_ODDS_CLOSE_TOTAL,
        }
    )
    declared_kalshi = frozenset(
        {
            KALSHI_HOME_MID,
            KALSHI_HOME_BID,
            KALSHI_HOME_ASK,
            KALSHI_HOME_VOLUME,
            KALSHI_HOME_OPEN_INTEREST,
            KALSHI_PREGAME_T30M_HOME_PROB,
            KALSHI_PREGAME_T2M_HOME_PROB,
        }
    )

    espn_client = EspnCoreOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        poll_interval_s=0.0,
        seams=EspnCoreOddsLiveSeams(
            fetch_odds=lambda _l, _e: _captured_cbb_final_odds_payload(),
            now=lambda: _KICKOFF + timedelta(minutes=5),
            sleep=lambda _s: None,
        ),
        declared_fields=declared_espn,
    )
    assert espn_client.aux_field_names == declared_espn
    espn_events = espn_client.poll_once()
    assert len(espn_events) == 2
    for ev in espn_events:
        assert set(ev.metadata) <= declared_espn

    markets = _kalshi_cbb_markets()
    home_ticker = markets[0].ticker
    t_m35 = _KICKOFF - timedelta(minutes=35)
    t_m15 = _KICKOFF - timedelta(minutes=15)
    t_m3 = _KICKOFF - timedelta(minutes=3)
    home_candles = (
        KalshiCandlestick(t_m35, 0.58, 0.62, 5000.0, 10000.0),
        KalshiCandlestick(t_m15, 0.60, 0.64, 5200.0, 11000.0),
        KalshiCandlestick(t_m3, 0.62, 0.66, 5400.0, 12000.0),
    )
    away_candles = (
        KalshiCandlestick(t_m35, 0.38, 0.42, 4000.0, 9000.0),
        KalshiCandlestick(t_m15, 0.36, 0.40, 4100.0, 9500.0),
        KalshiCandlestick(t_m3, 0.34, 0.38, 4200.0, 9800.0),
    )
    kalshi_client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=lambda tickers, _s, _e, _p: {
                t: (home_candles if t == home_ticker else away_candles) for t in tickers
            },
            now=lambda: _KICKOFF + timedelta(minutes=1),
            sleep=lambda _s: None,
        ),
        declared_fields=declared_kalshi,
    )
    assert kalshi_client.aux_field_names == declared_kalshi
    assert KALSHI_PREGAME_T10M_HOME_PROB not in kalshi_client.aux_field_names
    kalshi_events = kalshi_client.poll_once()
    assert kalshi_events
    for ev in kalshi_events:
        assert set(ev.metadata) <= declared_kalshi
        assert KALSHI_PREGAME_T10M_HOME_PROB not in ev.metadata

    # Append every emitted event into a FieldStore registered ONLY with declared_espn |
    # declared_kalshi: must succeed with zero UnknownFieldError.
    all_defs = {
        **{d.name: d for d in espn_core_odds_field_definitions()},
        **{d.name: d for d in kalshi_sports_odds_field_definitions()},
    }
    declared_all = declared_espn | declared_kalshi
    store, _ = build_engine_field_store(
        {},
        effective_fields={k: all_defs[k] for k in declared_all},
        inline_live_field_names=declared_all,
    )
    for ev in (*espn_events, *kalshi_events):
        for field_name, val in ev.metadata.items():
            store.append(
                ev.instrument_id, field_name, FieldObservation(timestamp=ev.timestamp, value=val)
            )


def test_tracked_live_game_requires_utc_kickoff() -> None:
    est = timezone(timedelta(hours=-5))
    with pytest.raises(ValueError, match="UTC"):
        TrackedLiveGame(
            instrument_id=_CBB_INST,
            slug=_CBB_SLUG,
            league=league_spec("cbb"),
            kickoff_utc=datetime(2026, 3, 19, 13, 0, tzinfo=est),
        )


def test_kalshi_client_rejects_trailing_newline_bool_interval_and_caps_inclusive_span() -> None:
    batch_windows: list[tuple[int, int, int]] = []

    def fake_get(url: str, **kwargs: object) -> _FakeHttpResponse:
        del url
        params = cast(Mapping[str, str], kwargs.get("params") or {})
        tickers = params["market_tickers"].split(",")
        batch_windows.append((len(tickers), int(params["start_ts"]), int(params["end_ts"])))
        return _FakeHttpResponse({"markets": []})

    client = KalshiPublicMarketDataClient(
        http_get=cast(HttpGet, fake_get),
        min_interval_seconds=0.0,
        sleep=lambda _s: None,
    )
    with pytest.raises(KalshiMarketDataFetchError, match="status"):
        client.list_series_markets(
            KALSHI_CBB_GAME_SERIES, include_historical=False, status="open\n"
        )
    with pytest.raises(KalshiMarketDataFetchError, match="ticker"):
        client.fetch_candlesticks_batch(
            ["KXTEST-26MAR19-T001\n"],
            start_ts=int(_KICKOFF.timestamp()) - 60,
            end_ts=int(_KICKOFF.timestamp()),
        )
    with pytest.raises(ValueError, match="period_interval"):
        client.fetch_candlesticks_batch(
            ["KXTEST-26MAR19-T001"],
            start_ts=int(_KICKOFF.timestamp()) - 60,
            end_ts=int(_KICKOFF.timestamp()),
            period_interval=True,
        )

    # 100 tickers across a 4h aligned window: every chunk must stay <= 10,000 inclusive candles.
    tickers = [f"KXTEST-26MAR19-T{i:03d}" for i in range(100)]
    start_ts = int((_KICKOFF - timedelta(hours=4)).timestamp())
    end_ts = int(_KICKOFF.timestamp())
    client.fetch_candlesticks_batch(tickers, start_ts=start_ts, end_ts=end_ts, period_interval=1)
    assert len(batch_windows) >= 3
    for count, chunk_start, chunk_end in batch_windows:
        inclusive_periods = ((chunk_end - chunk_start) // 60) + 1
        assert count * inclusive_periods <= 10_000


def test_espn_sports_gamestate_emits_sg_ended_on_completed_flip_without_new_sequence() -> None:
    completed_box = [False]
    fetch_count = [0]

    def fetch_summary(_league: object, _event_id: str) -> EspnSummary:
        fetch_count[0] += 1
        return _cbb_summary_fixture(completed=completed_box[0])

    now = datetime(2026, 3, 19, 18, 5, tzinfo=_UTC)
    client = EspnSportsGamestateClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        poll_interval_s=0.0,
        seams=SportsGamestateLiveSeams(
            fetch_summary=fetch_summary,
            now=lambda: now,
            sleep=lambda _s: None,
        ),
    )

    # Poll 1: completed=False -> emits all 3 timed plays with sg_ended=0.0.
    poll1 = client.poll_once()
    assert len(poll1) == 3
    assert poll1[-1].metadata[SG_ENDED] == 0.0
    assert client._states[_CBB_INST].ended is False

    # Poll 2: ESPN flips completed=True with NO new play sequence -> emits sg_ended=1.0 at +1us.
    completed_box[0] = True
    poll2 = client.poll_once()
    assert len(poll2) == 1
    assert poll2[0].metadata[SG_ENDED] == 1.0
    assert poll2[0].metadata[SG_LIVE] == 0.0
    assert poll2[0].timestamp > poll1[-1].timestamp
    assert client._states[_CBB_INST].ended is True

    # Poll 3: already ended -> stops fetching.
    assert client.poll_once() == []
    assert fetch_count[0] == 2


def test_kalshi_live_client_buffers_until_verified_isolates_match_errors_and_skips_empty() -> None:
    cbb_markets = _kalshi_cbb_markets()
    home_ticker = cbb_markets[0].ticker
    away_ticker = cbb_markets[1].ticker
    nba_markets = (
        KalshiMarketSummary(
            ticker="KXNBAGAME-26MAR19BOSLAL-LAL",
            event_ticker="KXNBAGAME-26MAR19BOSLAL",
            series_ticker=KALSHI_NBA_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=20000.0,
            open_time=_KICKOFF - timedelta(days=1),
            close_time=_KICKOFF + timedelta(hours=3),
            expected_expiration_time=_KICKOFF + timedelta(hours=3),
            settlement_ts=None,
            yes_sub_title="Lakers",
            title="Lakers wins",
            is_historical=False,
        ),
    )
    # Neutral-site / flipped ESPN home name triggers KalshiOrientationError in match_sports_game.
    flipped_nba = TrackedLiveGame(
        instrument_id="polymarket_sports:nba-bos-lal-2026-03-19",
        slug="nba-bos-lal-2026-03-19",
        league=league_spec("nba"),
        kickoff_utc=_KICKOFF,
        provider_event_id="401999002",
        home_name="Boston Celtics",
        away_name="Los Angeles Lakers",
        provider_state="in",
    )

    t1, t2, t3 = (
        _KICKOFF - timedelta(minutes=3),
        _KICKOFF - timedelta(minutes=2),
        _KICKOFF - timedelta(minutes=1),
    )
    home_all = (
        KalshiCandlestick(t1, 0.60, 0.64, 5000.0, 10000.0),
        KalshiCandlestick(t2, 0.62, 0.66, 5100.0, 10100.0),
        KalshiCandlestick(t3, 0.64, 0.68, 5200.0, 10200.0),
    )
    away_step: list[tuple[KalshiCandlestick, ...]] = [
        (
            KalshiCandlestick(t1, 0.36, 0.40, 4000.0, 9000.0),
            KalshiCandlestick(t2, 0.34, 0.38, 4100.0, 9100.0),
        )
    ]

    def list_open(series: str) -> tuple[KalshiMarketSummary, ...]:
        return cbb_markets if series == KALSHI_CBB_GAME_SERIES else nba_markets

    client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [flipped_nba, _tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=list_open,
            fetch_candlesticks_batch=lambda tickers, _s, _e, _p: {
                t: (home_all if t == home_ticker else away_step[0]) for t in tickers
            },
            now=lambda: _KICKOFF + timedelta(seconds=5),
            sleep=lambda _s: None,
        ),
    )

    # Poll 1: flipped NBA game is rejected cleanly (no crash!); CBB has only 2 overlaps so it
    # buffers fail-closed and emits 0 unverified bars.
    assert client.poll_once() == []
    assert client._states[flipped_nba.instrument_id].orientation_rejected is True
    assert client._states[_CBB_INST].orientation_verified is False

    # Poll 2: 3rd valid away overlap arrives -> CBB verifies and flushes all 3 buffered bars.
    away_step[0] = (
        *away_step[0],
        KalshiCandlestick(t3, 0.32, 0.36, 4200.0, 9200.0),
    )
    flushed = client.poll_once()
    assert client._states[_CBB_INST].orientation_verified is True
    assert sum(1 for ev in flushed if KALSHI_HOME_MID in ev.metadata) == 3

    # Inverted pair with only 2 overlaps (fewer than 3) rejects IMMEDIATELY with 0 emissions.
    inverted_client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _s: cbb_markets,
            fetch_candlesticks_batch=lambda tickers, _s, _e, _p: {
                home_ticker: home_all,
                away_ticker: (
                    KalshiCandlestick(t1, 0.74, 0.76, 4000.0, 9000.0),
                    KalshiCandlestick(t2, 0.74, 0.76, 4100.0, 9100.0),
                ),
            },
            now=lambda: _KICKOFF + timedelta(seconds=5),
            sleep=lambda _s: None,
        ),
    )
    assert inverted_client.poll_once() == []
    assert inverted_client._states[_CBB_INST].orientation_rejected is True

    # Empty declared_fields short-circuits with zero vendor calls.
    calls = [0]
    noop_client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _s: calls.__setitem__(0, calls[0] + 1) or (),
            fetch_candlesticks_batch=lambda *_args: {},
            now=lambda: _KICKOFF + timedelta(seconds=5),
            sleep=lambda _s: None,
        ),
        declared_fields=frozenset(),
    )
    assert noop_client.poll_once() == []
    assert calls[0] == 0


def test_kalshi_stream_events_skips_retry_when_15s_window_already_passed() -> None:
    markets = _kalshi_cbb_markets()
    batch_calls = [0]
    # Start at :20s (already past :15s retry target): must NOT trigger a 0s-backoff retry.
    now = _KICKOFF + timedelta(minutes=1, seconds=20)

    def fetch_batch(
        _tickers: Sequence[str], _s: int, _e: int, _p: int
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        batch_calls[0] += 1
        return {}

    client = KalshiSportsOddsLiveClient(
        tracked_games=lambda: [_tracked_cbb_game(provider_state="in")],
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _s: markets,
            fetch_candlesticks_batch=fetch_batch,
            now=lambda: now,
            sleep=lambda _s: client.disconnect(),
        ),
    )
    client.connect([])
    assert list(client.stream_events()) == []
    assert batch_calls[0] == 1
