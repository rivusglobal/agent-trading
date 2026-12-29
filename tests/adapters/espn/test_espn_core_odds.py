"""Unit, PIT, HTTP-boundary, and FieldStore job tests for ESPN Core API v2 open/close odds."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.espn import core_odds_fetch
from rivus.adapters.espn.constant import (
    CLIENT_ESPN_CORE_ODDS,
    ESPN_CORE_ODDS_CLI_NAME,
    ESPN_CORE_ODDS_DAILY_MAX_WINDOW_DAYS,
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_CORE_ODDS_MAX_BODY_BYTES,
    ESPN_CORE_ODDS_MAX_ITEMS,
    ESPN_CORE_ODDS_OWNED_SCOPE,
    ESPN_CORE_ODDS_SEED_LOOKBACK_DAYS,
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
from rivus.adapters.espn.core_odds_fetch import fetch_espn_core_odds
from rivus.adapters.espn.core_odds_job import (
    EspnCoreOddsPorts,
    run_espn_core_odds_job,
    run_source,
)
from rivus.adapters.espn.core_odds_parser import (
    EspnOddsContext,
    american_to_raw_implied_prob,
    devig_home_implied_prob,
    is_live_odds_provider,
    parse_espn_core_odds,
    parse_espn_utc_timestamp,
    select_pregame_odds_item,
    snapshot_field_observations,
)
from rivus.adapters.espn.core_odds_source import SOURCE, espn_core_odds_field_definitions
from rivus.adapters.espn.errors import EspnCoreOddsFetchError, EspnCoreOddsParseError
from rivus.adapters.espn.types import EspnCoreOddsItem, EspnCoreOddsPayload, EspnSummary
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import (
    FieldCatalogStore,
    builtin_bar_field_definitions,
)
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
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.ingestion.types import RefreshPolicy
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE
from rivus.core.research.features.bar.grid import BarGrid
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend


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


def _nfl_999000001_payload() -> EspnCoreOddsPayload:
    """Made-up ESPN Core Odds payload for NFL 999000001 (TEN vs NYJ, 2025-11-09)."""
    return {
        "count": 2,
        "items": [
            {
                "provider": {"id": "58", "name": "ESPN BET", "priority": 0},
                "details": "NYJ -2.5",
                "overUnder": 44.5,
                "spread": -2.5,
                "awayTeamOdds": {
                    "favorite": False,
                    "underdog": True,
                    "moneyLine": 130,
                    "open": {
                        "favorite": False,
                        "pointSpread": {"alternateDisplayValue": "+3.5", "american": "+3.5"},
                        "moneyLine": {"value": 2.7, "decimal": 2.7, "american": "+170"},
                    },
                    "close": {
                        "pointSpread": {"alternateDisplayValue": "+2.5", "american": "+2.5"},
                        "moneyLine": {"value": 2.3, "decimal": 2.3, "american": "+130"},
                    },
                    "current": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"american": "+130"},
                    },
                },
                "homeTeamOdds": {
                    "favorite": True,
                    "underdog": False,
                    "moneyLine": -150,
                    "open": {
                        "favorite": True,
                        # NOTE: ESPN populates pointSpread.value with decimal vig (1.909)!
                        "pointSpread": {
                            "value": 1.909,
                            "decimal": 1.909,
                            "alternateDisplayValue": "-3.5",
                            "american": "-3.5",
                        },
                        "moneyLine": {"value": 1.5, "decimal": 1.5, "american": "-200"},
                    },
                    "close": {
                        "pointSpread": {"alternateDisplayValue": "-2.5", "american": "-2.5"},
                        "moneyLine": {"value": 1.667, "decimal": 1.667, "american": "-150"},
                    },
                    "current": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"american": "-150"},
                    },
                },
                "open": {
                    # NOTE: ESPN populates open.total.value with decimal vig (1.909)!
                    "total": {
                        "value": 1.909,
                        "decimal": 1.909,
                        "alternateDisplayValue": "44.5",
                        "american": "44.5",
                    }
                },
                "close": {
                    "total": {"alternateDisplayValue": "44.5", "american": "44.5"},
                },
            },
            {
                "provider": {"id": "59", "name": "ESPN Bet - Live Odds", "priority": 0},
                "details": "NYJ -9.5",
                "overUnder": 38.5,
                "spread": -9.5,
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-9.5"},
                        "moneyLine": {"american": "-800"},
                    }
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+9.5"},
                        "moneyLine": {"american": "+500"},
                    }
                },
                "open": {"total": {"american": "38.5"}},
            },
        ],
    }


def _nba_999000002_payload() -> EspnCoreOddsPayload:
    """Made-up ESPN Core Odds payload for NBA 999000002 (NOP vs SAC, 2026-01-15)."""
    return {
        "count": 1,
        "items": [
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "details": "SAC -2.5",
                "overUnder": 221.5,
                "spread": -2.5,
                "awayTeamOdds": {
                    "favorite": False,
                    "underdog": True,
                    "moneyLine": 120,
                    "open": {
                        "pointSpread": {"american": "+3.5"},
                        "moneyLine": {"decimal": 2.4, "american": "+140"},
                    },
                    "close": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"decimal": 2.2, "american": "+120"},
                    },
                },
                "homeTeamOdds": {
                    "favorite": True,
                    "underdog": False,
                    "moneyLine": -140,
                    "open": {
                        "pointSpread": {"american": "-3.5"},
                        "moneyLine": {"decimal": 1.625, "american": "-160"},
                    },
                    "close": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"decimal": 1.714, "american": "-140"},
                    },
                },
                "open": {"total": {"american": "223.5"}},
                "close": {"total": {"american": "221.5"}},
            }
        ],
    }


def _nba_999000003_away_favored_with_live_priority_zero() -> EspnCoreOddsPayload:
    """Made-up NBA 999000003 (UTA @ DET): away favored (+1.5 home) + Live Odds priority=0."""
    return {
        "count": 2,
        "items": [
            {
                "provider": {"id": "200", "name": "Draft Kings - Live Odds", "priority": 0},
                "spread": 2.5,
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-120"},
                    },
                    "close": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"american": "+4000"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+100"},
                    },
                    "close": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"american": "-10000"},
                    },
                },
            },
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "details": "UTA -1.5",
                "spread": 1.5,
                "overUnder": 207.5,
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-115"},
                    },
                    "close": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+115"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+112"},
                    },
                    "close": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-135"},
                    },
                },
                "open": {"total": {"american": "209.5"}},
                "close": {"total": {"american": "207.5"}},
            },
        ],
    }


def _nba_999000004_pregame_payload() -> EspnCoreOddsPayload:
    """Made-up pre-game NBA 999000004 (MIL @ PHX): has open + current, NO close."""
    return {
        "count": 1,
        "items": [
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "spread": 6.5,
                "overUnder": 206.5,
                "homeTeamOdds": {
                    "moneyLine": 221,
                    "open": {
                        "pointSpread": {"american": "+6.5"},
                        "moneyLine": {"american": "+233"},
                    },
                    "current": {
                        "pointSpread": {"american": "+6.5"},
                        "moneyLine": {"american": "+221"},
                    },
                },
                "awayTeamOdds": {
                    "moneyLine": -265,
                    "open": {
                        "pointSpread": {"american": "-6.5"},
                        "moneyLine": {"american": "-290"},
                    },
                    "current": {
                        "pointSpread": {"american": "-6.5"},
                        "moneyLine": {"american": "-265"},
                    },
                },
                "open": {"total": {"american": "205.5"}},
                "current": {"total": {"american": "206.5"}},
            }
        ],
    }


def _eval_store(tmp_path: Path) -> FieldStore:
    defs = {
        d.name: d for d in (*builtin_bar_field_definitions(), *espn_core_odds_field_definitions())
    }
    return FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )


def _catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


def _assert_close(actual: float | None, expected: float) -> None:
    assert actual is not None
    assert_allclose(actual, expected)


class _FakeFp:
    def __init__(self, chunks: list[bytes], on_read: object | None = None) -> None:
        self._chunks = list(chunks)
        self._on_read = on_read

    def read1(self, _size: int) -> bytes:
        if callable(self._on_read):
            self._on_read()
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


class _FakeRaw:
    def __init__(self, fp: object) -> None:
        self._fp = fp


class _FakeResponse:
    def __init__(
        self,
        body: bytes | list[bytes],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        on_read: object | None = None,
        raw: object | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        chunks = body if isinstance(body, list) else [body]
        self.raw = raw if raw is not None else _FakeRaw(_FakeFp(chunks, on_read=on_read))
        self.closed = False

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Parser & math invariants (NFL & NBA)
# ---------------------------------------------------------------------------


def test_parse_nfl_999000001_extracts_open_close_and_ignores_vig_value_and_live_odds() -> None:
    kickoff = datetime(2025, 11, 9, 14, 30, tzinfo=timezone.utc)
    snap = parse_espn_core_odds(
        _nfl_999000001_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nfl"], "999000001", kickoff),
    )
    assert snap is not None
    assert snap.league_code == "nfl"
    assert snap.provider_id == "58"
    assert snap.provider_name == "ESPN BET"
    assert snap.open_timestamp == kickoff - LEAGUE_BY_CODE["nfl"].pre_game_window
    assert snap.close_timestamp == kickoff

    assert snap.open_line is not None
    _assert_close(snap.open_line.home_spread, -3.5)
    _assert_close(snap.open_line.total, 44.5)
    _assert_close(snap.open_line.home_moneyline, -200.0)
    _assert_close(snap.open_line.away_moneyline, 170.0)
    expected_open_p = (200.0 / 300.0) / ((200.0 / 300.0) + (100.0 / 270.0))
    _assert_close(snap.open_line.home_implied_prob, expected_open_p)

    assert snap.close_line is not None
    _assert_close(snap.close_line.home_spread, -2.5)
    _assert_close(snap.close_line.total, 44.5)
    _assert_close(snap.close_line.home_moneyline, -150.0)
    _assert_close(snap.close_line.away_moneyline, 130.0)
    expected_close_p = (150.0 / 250.0) / ((150.0 / 250.0) + (100.0 / 230.0))
    _assert_close(snap.close_line.home_implied_prob, expected_close_p)


def test_parse_nba_999000002_and_away_favored_999000003_excludes_live_priority_zero() -> None:
    kickoff_1 = datetime(2026, 1, 15, 19, 0, tzinfo=timezone.utc)
    snap_1 = parse_espn_core_odds(
        _nba_999000002_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff_1),
    )
    assert snap_1 is not None
    assert snap_1.provider_id == "100"
    assert snap_1.provider_name == "Draft Kings"
    assert snap_1.open_line is not None
    _assert_close(snap_1.open_line.home_spread, -3.5)
    _assert_close(snap_1.open_line.total, 223.5)
    _assert_close(snap_1.open_line.home_moneyline, -160.0)
    _assert_close(snap_1.open_line.away_moneyline, 140.0)
    assert snap_1.close_line is not None
    _assert_close(snap_1.close_line.home_spread, -2.5)
    _assert_close(snap_1.close_line.total, 221.5)
    _assert_close(snap_1.close_line.home_moneyline, -140.0)
    _assert_close(snap_1.close_line.away_moneyline, 120.0)

    kickoff_2 = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)
    snap_2 = parse_espn_core_odds(
        _nba_999000003_away_favored_with_live_priority_zero(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000003", kickoff_2),
    )
    assert snap_2 is not None
    assert snap_2.provider_id == "100"
    assert snap_2.open_line is not None
    _assert_close(snap_2.open_line.home_spread, -1.5)
    assert snap_2.close_line is not None
    # Home underdog (+1.5) and home underdog moneyline (+115) -> implied prob < 0.5.
    _assert_close(snap_2.close_line.home_spread, 1.5)
    _assert_close(snap_2.close_line.home_moneyline, 115.0)
    _assert_close(snap_2.close_line.away_moneyline, -135.0)
    assert snap_2.close_line.home_implied_prob is not None
    assert 0.4 < snap_2.close_line.home_implied_prob < 0.5


def test_provider_selection_preference_order_and_empty_live_only_returns_none() -> None:
    assert is_live_odds_provider("59", "ESPN Bet - Live Odds") is True
    assert is_live_odds_provider("200", "Draft Kings - Live Odds") is True
    assert is_live_odds_provider("999", "SomeBook Live Lines") is True
    assert is_live_odds_provider("100", "Draft Kings") is False
    assert is_live_odds_provider("58", "ESPN BET") is False
    assert is_live_odds_provider("998", "Oliver Sportsbook") is False

    # Draft Kings (100) beats ESPN BET (58) beats unlisted regardless of input order.
    items: list[EspnCoreOddsItem] = [
        {"provider": {"id": "777", "name": "Other Book", "priority": 0}},
        {"provider": {"id": "58", "name": "ESPN BET", "priority": 0}},
        {"provider": {"id": "100", "name": "Draft Kings", "priority": 1}},
        {"provider": {"id": "200", "name": "Draft Kings - Live Odds", "priority": 0}},
    ]
    chosen = select_pregame_odds_item(items)
    assert chosen is not None
    assert chosen["provider"]["id"] == "100"

    # Empty or live-only -> None (never fabricates odds).
    kickoff = datetime(2026, 1, 15, 19, 0, tzinfo=timezone.utc)
    assert (
        parse_espn_core_odds(
            {"count": 0, "items": []},
            context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff),
        )
        is None
    )
    assert (
        parse_espn_core_odds(
            {
                "count": 1,
                "items": [
                    {"provider": {"id": "200", "name": "Draft Kings - Live Odds", "priority": 0}}
                ],
            },
            context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff),
        )
        is None
    )


def test_pickem_even_off_and_partial_missing_moneyline_never_fabricate_zeros() -> None:
    kickoff = datetime(2026, 1, 15, 19, 0, tzinfo=timezone.utc)
    payload: EspnCoreOddsPayload = {
        "count": 1,
        "items": [
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "PK"},
                        "moneyLine": {"american": "EVEN"},
                    },
                    "close": {
                        "pointSpread": {"american": "OFF"},
                        "moneyLine": {"american": "-110"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "EVEN"},
                        "moneyLine": {"american": "OFF"},
                    },
                    "close": {
                        "pointSpread": {"american": "+3.5"},
                    },
                },
                "open": {"total": {"american": "OFF"}},
                "close": {"total": {"alternateDisplayValue": "224.5"}},
            }
        ],
    }
    snap = parse_espn_core_odds(
        payload,
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff),
    )
    assert snap is not None
    assert snap.open_line is not None
    assert snap.open_line.home_spread == 0.0
    assert snap.open_line.total is None
    assert snap.open_line.home_moneyline == 100.0
    assert snap.open_line.away_moneyline is None
    # One-sided moneyline -> implied probability stays None (never fabricated).
    assert snap.open_line.home_implied_prob is None

    assert snap.close_line is not None
    # Home pointSpread was OFF; away was +3.5 -> derived home spread = -3.5.
    _assert_close(snap.close_line.home_spread, -3.5)
    _assert_close(snap.close_line.total, 224.5)
    _assert_close(snap.close_line.home_moneyline, -110.0)
    assert snap.close_line.away_moneyline is None
    assert snap.close_line.home_implied_prob is None

    obs = snapshot_field_observations(snap)
    assert obs[ESPN_ODDS_OPEN_TOTAL] == []
    assert obs[ESPN_ODDS_OPEN_HOME_IMPLIED_PROB] == []
    assert obs[ESPN_ODDS_CLOSE_AWAY_MONEYLINE] == []
    assert obs[ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB] == []


def test_implied_prob_known_values_and_invalid_bounds() -> None:
    assert_allclose(american_to_raw_implied_prob(-100.0), 0.5)
    assert_allclose(american_to_raw_implied_prob(100.0), 0.5)
    assert_allclose(american_to_raw_implied_prob(-200.0), 2.0 / 3.0)
    assert_allclose(american_to_raw_implied_prob(200.0), 1.0 / 3.0)
    assert_allclose(devig_home_implied_prob(-110.0, -110.0), 0.5)

    for bad in (0.0, 50.0, -99.9, float("nan"), float("inf")):
        with pytest.raises(EspnCoreOddsParseError):
            american_to_raw_implied_prob(bad)


# ---------------------------------------------------------------------------
# 2. Strict PIT / zero-lookahead semantics (unit + FieldStore grid alignment)
# ---------------------------------------------------------------------------


def test_pregame_capture_never_emits_close_even_if_payload_has_close_block() -> None:
    kickoff = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)
    pregame_obs = datetime(2026, 12, 13, 14, 15, tzinfo=timezone.utc)

    # Even if a vendor erroneously includes a `close` block before kickoff, PIT suppresses it.
    snap = parse_espn_core_odds(
        _nba_999000002_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff),
        observed_at=pregame_obs,
        allow_close=True,
    )
    assert snap is not None
    assert snap.open_timestamp == pregame_obs
    assert snap.open_line is not None
    assert snap.close_line is None

    # A pre-game payload with `current` and no `close` never copies `current` into `close`.
    snap_pre = parse_espn_core_odds(
        _nba_999000004_pregame_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000004", kickoff),
        observed_at=kickoff + timedelta(hours=4),
        allow_close=True,
    )
    assert snap_pre is not None
    assert snap_pre.open_line is not None
    _assert_close(snap_pre.open_line.home_spread, 6.5)
    _assert_close(snap_pre.open_line.total, 205.5)
    assert snap_pre.close_line is None


def test_field_store_grid_alignment_proves_zero_lookahead_before_kickoff(tmp_path: Path) -> None:
    store = _eval_store(tmp_path)
    kickoff = datetime(2025, 11, 9, 14, 30, tzinfo=timezone.utc)
    inst_id = "polymarket_sports:nfl-ten-nyj-2025-11-09"

    snap = parse_espn_core_odds(
        _nfl_999000001_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nfl"], "999000001", kickoff),
    )
    assert snap is not None
    series = snapshot_field_observations(snap)
    for field_name, obs in series.items():
        store.append_newer_many(inst_id, field_name, obs)

    grid = BarGrid(Frequency.M_15, MarketCalendar.CONTINUOUS)

    # Pre-game bar at 14:15 UTC (15 min before kickoff): open visible, close strictly NaN!
    pregame_asof = datetime(2025, 11, 9, 14, 15, tzinfo=timezone.utc)
    open_pre = store.read_aligned(inst_id, ESPN_ODDS_OPEN_HOME_SPREAD, 2, grid, asof=pregame_asof)
    assert_allclose(open_pre, [-3.5, -3.5])
    close_pre = store.read_aligned(inst_id, ESPN_ODDS_CLOSE_HOME_SPREAD, 2, grid, asof=pregame_asof)
    assert all(math.isnan(v) for v in close_pre)

    # Spanning kickoff (14:15 -> 14:30 -> 14:45 UTC): close is NaN at 14:15, populated at 14:30+.
    inplay_asof = datetime(2025, 11, 9, 14, 45, tzinfo=timezone.utc)
    close_span = store.read_aligned(inst_id, ESPN_ODDS_CLOSE_HOME_SPREAD, 3, grid, asof=inplay_asof)
    assert math.isnan(close_span[0])
    assert_allclose(close_span[1:], [-2.5, -2.5])
    # Open remains simultaneously readable alongside close so line movement = close - open works.
    open_span = store.read_aligned(inst_id, ESPN_ODDS_OPEN_HOME_SPREAD, 3, grid, asof=inplay_asof)
    assert_allclose(open_span, [-3.5, -3.5, -3.5])


# ---------------------------------------------------------------------------
# 3. Corrupt / malformed payload validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"items": "not-a-list"},
        {"items": [42]},
        {"items": [{}]},
        {"items": [{"provider": {"id": "", "name": "Draft Kings"}}]},
        {"items": [{"provider": {"id": "100", "name": ""}}]},
        {"items": [{"provider": {"id": "100", "name": "Draft Kings", "priority": -1}}]},
        {"items": [{"provider": {"id": "100", "name": "Draft Kings", "priority": True}}]},
        {
            "items": [
                {"provider": {"id": str(i), "name": f"Book {i}"}}
                for i in range(ESPN_CORE_ODDS_MAX_ITEMS + 1)
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {"open": {"pointSpread": {"american": "-5.5"}}},
                    "awayTeamOdds": {"open": {"pointSpread": {"american": "+6.5"}}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {"open": {"pointSpread": {"american": "-150.5"}}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "open": {"total": {"american": "0"}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "open": {"total": {"american": "999.5"}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {"open": {"moneyLine": {"american": "-50"}}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {"open": {"moneyLine": {"american": True}}},
                }
            ]
        },
        {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {"open": {"moneyLine": {"american": "not-odds"}}},
                }
            ]
        },
    ],
)
def test_corrupt_payload_raises_parse_error(bad_payload: object) -> None:
    kickoff = datetime(2026, 1, 15, 19, 0, tzinfo=timezone.utc)
    with pytest.raises(EspnCoreOddsParseError):
        parse_espn_core_odds(
            cast(EspnCoreOddsPayload, bad_payload),
            context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000002", kickoff),
        )


def test_parse_rejects_naive_timestamps_and_bad_iso_strings() -> None:
    with pytest.raises(EspnCoreOddsParseError):
        parse_espn_core_odds(
            _nba_999000002_payload(),
            context=EspnOddsContext(
                LEAGUE_BY_CODE["nba"], "999000002", datetime(2026, 1, 15, 19, 0)
            ),
        )
    assert parse_espn_utc_timestamp("2025-11-09T14:30Z", "date") == datetime(
        2025, 11, 9, 14, 30, tzinfo=timezone.utc
    )
    assert parse_espn_utc_timestamp("2025-11-09T14:30:45Z", "date") == datetime(
        2025, 11, 9, 14, 30, 45, tzinfo=timezone.utc
    )
    for bad in ("2025-11-09T14:30:00+02:00", "2025-11-09", "2025-02-30T14:30Z", 12345):
        with pytest.raises(EspnCoreOddsParseError):
            parse_espn_utc_timestamp(bad, "date")


# ---------------------------------------------------------------------------
# 4. Bounded HTTP safety tests (core_odds_fetch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_id", ["", "abc", "../999000001", "999000001?x=1", "1" * 25])
def test_fetch_rejects_invalid_event_id_before_http(
    monkeypatch: pytest.MonkeyPatch, bad_id: str
) -> None:
    called = False

    def _boom(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("requests.get must not be called for invalid event_id")

    monkeypatch.setattr(core_odds_fetch.requests, "get", _boom)
    with pytest.raises(EspnCoreOddsFetchError, match="invalid event_id"):
        fetch_espn_core_odds(LEAGUE_BY_CODE["nfl"], bad_id)
    assert not called


def test_fetch_happy_path_enforces_identity_and_no_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    body = json.dumps(_nba_999000002_payload()).encode("utf-8")
    resp = _FakeResponse(body)

    def _fake_get(url: str, **kwargs: object) -> _FakeResponse:
        captured["url"] = url
        captured.update(kwargs)
        return resp

    monkeypatch.setattr(core_odds_fetch.requests, "get", _fake_get)
    got = fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "999000002")

    assert got["count"] == 1
    assert captured["url"] == (
        "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
        "/events/999000002/competitions/999000002/odds"
    )
    assert captured["headers"] == {"Accept-Encoding": "identity"}
    assert captured["allow_redirects"] is False
    assert captured["stream"] is True
    assert resp.closed


@pytest.mark.parametrize("status_code", [302, 404, 429, 503])
def test_fetch_rejects_non_200_and_never_leaks_url(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    monkeypatch.setattr(
        core_odds_fetch.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(b"{}", status_code=status_code),
    )
    with pytest.raises(EspnCoreOddsFetchError) as exc_info:
        fetch_espn_core_odds(LEAGUE_BY_CODE["nfl"], "999000001")
    assert exc_info.value.status_code == status_code
    assert "https://" not in str(exc_info.value)


def test_fetch_rejects_compressed_oversized_slow_corrupt_and_redacts_transport_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Compressed response refused before reading a byte.
    monkeypatch.setattr(
        core_odds_fetch.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(b"compressed", headers={"Content-Encoding": "gzip"}),
    )
    with pytest.raises(EspnCoreOddsFetchError, match="Content-Encoding"):
        fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "999000002")

    # 2. Oversized response refused mid-stream.
    oversized = [b"a" * (ESPN_CORE_ODDS_MAX_BODY_BYTES // 2 + 10)] * 2
    monkeypatch.setattr(
        core_odds_fetch.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(oversized),
    )
    with pytest.raises(EspnCoreOddsFetchError, match="body exceeds"):
        fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "999000002")

    # 3. Slow-drip deadline exceeded.
    ticks = iter([0.0, 5.0, 35.0])
    monkeypatch.setattr(
        core_odds_fetch.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse([b"{", b"}"]),
    )
    with pytest.raises(EspnCoreOddsFetchError, match="not complete within"):
        fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "999000002", monotonic=lambda: next(ticks))

    # 4. Undecodable JSON and non-object JSON array.
    for bad_body in (b"{not-json", b"[1, 2, 3]"):
        monkeypatch.setattr(
            core_odds_fetch.requests,
            "get",
            lambda *_a, _b=bad_body, **_kw: _FakeResponse(_b),
        )
        with pytest.raises(EspnCoreOddsFetchError):
            fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "999000002")

    # 5. Transport error never leaks URL or secret token from exception message.
    def _raise_conn(*_a: object, **_kw: object) -> object:
        raise requests.ConnectionError("failed https://sports.core.api.espn.com/?token=TOPSECRET")

    monkeypatch.setattr(core_odds_fetch.requests, "get", _raise_conn)
    with pytest.raises(EspnCoreOddsFetchError) as exc_info:
        fetch_espn_core_odds(LEAGUE_BY_CODE["nfl"], "999000001")
    assert "TOPSECRET" not in str(exc_info.value)
    assert "https://" not in str(exc_info.value)
    assert "ConnectionError" in str(exc_info.value)


def test_fetch_rejects_concurrent_call_while_previous_worker_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def _slow_get(*_a: object, **_kw: object) -> _FakeResponse:
        started.set()
        release.wait(timeout=5.0)
        return _FakeResponse(json.dumps(_nfl_999000001_payload()).encode("utf-8"))

    monkeypatch.setattr(core_odds_fetch.requests, "get", _slow_get)
    first_result: list[EspnCoreOddsPayload] = []
    worker = threading.Thread(
        target=lambda: first_result.append(fetch_espn_core_odds(LEAGUE_BY_CODE["nfl"], "999000001"))
    )
    worker.start()
    assert started.wait(timeout=2.0)
    try:
        with pytest.raises(EspnCoreOddsFetchError, match="previous fetch still in flight"):
            fetch_espn_core_odds(LEAGUE_BY_CODE["nfl"], "999000001")
    finally:
        release.set()
        worker.join(timeout=5.0)
    assert len(first_result) == 1


# ---------------------------------------------------------------------------
# 5. End-to-end FieldStore ingestion job & source manifest tests
# ---------------------------------------------------------------------------


def test_source_manifest_and_freshness_policy_are_complete() -> None:
    assert SOURCE.client == CLIENT_ESPN_CORE_ODDS
    assert SOURCE.cli_name == ESPN_CORE_ODDS_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.owned_scope == ESPN_CORE_ODDS_OWNED_SCOPE == ("cbb", "nba", "nfl", "nhl")
    assert SOURCE.seed_lookback_days == ESPN_CORE_ODDS_SEED_LOOKBACK_DAYS
    assert SOURCE.daily_max_window_days == ESPN_CORE_ODDS_DAILY_MAX_WINDOW_DAYS
    assert SOURCE.daily_max_window_days >= 3
    assert SOURCE.refresh == RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    )
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.credentials == ()
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.lists_own_instruments is True
    assert len(SOURCE.field_definitions) == 10
    for defn in SOURCE.field_definitions:
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        policy = freshness_policy_for(defn)
        assert policy.live_capable is True
        assert policy.max_age_days is None


def _mock_gamma_and_espn_json(
    url: str, params: Mapping[str, str]
) -> dict[str, JsonValue] | list[JsonValue]:
    if url.endswith("/sports"):
        return [
            {"sport": "nfl", "primaryTagId": 101},
            {"sport": "nba", "primaryTagId": 102},
        ]
    if url.endswith("/events"):
        if params.get("offset", "0") != "0":
            return []
        tag_id = params.get("tag_id")
        if tag_id == "101":
            return [
                {
                    "slug": "nfl-ten-nyj-2025-11-09",
                    "teams": [{"name": "Tennessee Titans"}, {"name": "New York Jets"}],
                    "endDate": "2025-11-09T18:00:00Z",
                }
            ]
        if tag_id == "102":
            return [
                {
                    "slug": "nba-nop-sac-2026-01-15",
                    "teams": [{"name": "Pelicans"}, {"name": "Kings"}],
                    "endDate": "2026-01-16T00:00:00Z",
                },
                {
                    "slug": "nba-mil-phx-2026-12-13",
                    "teams": [{"name": "Bucks"}, {"name": "Suns"}],
                    "endDate": "2026-12-14T00:00:00Z",
                },
            ]
        return []
    if url.endswith("/football/nfl/scoreboard"):
        if params.get("dates") == "20251109":
            return {
                "events": [
                    {
                        "id": "999000001",
                        "date": "2025-11-09T14:30Z",
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitions": [
                            {
                                "competitors": [
                                    {
                                        "homeAway": "home",
                                        "team": {"displayName": "New York Jets"},
                                    },
                                    {
                                        "homeAway": "away",
                                        "team": {"displayName": "Tennessee Titans"},
                                    },
                                ]
                            }
                        ],
                    }
                ]
            }
        return {"events": []}
    if url.endswith("/basketball/nba/scoreboard"):
        if params.get("dates") == "20260115":
            return {
                "events": [
                    {
                        "id": "999000002",
                        "date": "2026-01-15T19:00Z",
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitions": [
                            {
                                "competitors": [
                                    {"homeAway": "home", "team": {"shortDisplayName": "Kings"}},
                                    {"homeAway": "away", "team": {"shortDisplayName": "Pelicans"}},
                                ]
                            }
                        ],
                    }
                ]
            }
        if params.get("dates") == "20261213":
            return {
                "events": [
                    {
                        "id": "999000004",
                        "date": "2026-12-13T20:00Z",
                        "status": {"type": {"state": "pre", "completed": False}},
                        "competitions": [
                            {
                                "competitors": [
                                    {"homeAway": "home", "team": {"shortDisplayName": "Suns"}},
                                    {"homeAway": "away", "team": {"shortDisplayName": "Bucks"}},
                                ]
                            }
                        ],
                    }
                ]
            }
        return {"events": []}
    raise AssertionError(f"unexpected URL {url} params={dict(params)}")


def _mock_fetch_odds(_league: object, event_id: str) -> EspnCoreOddsPayload:
    by_id: dict[str, EspnCoreOddsPayload] = {
        "999000001": _nfl_999000001_payload(),
        "999000002": _nba_999000002_payload(),
        "999000004": _nba_999000004_pregame_payload(),
        "401000000": {"count": 0, "items": []},
    }
    return by_id[event_id]


def _mock_fetch_summary(_league: object, event_id: str) -> EspnSummary:
    dates = {
        "999000001": ("2025-11-09T14:30Z", "post", True),
        "999000002": ("2026-01-15T19:00Z", "post", True),
        "401000000": ("2026-01-15T21:00Z", "post", True),
    }
    dt_str, state, completed = dates[event_id]
    return {
        "header": {
            "competitions": [
                {
                    "date": dt_str,
                    "status": {"type": {"state": state, "completed": completed}},
                }
            ]
        }
    }


def test_job_dry_run_writes_nothing_and_execute_ingests_nfl_and_nba_idempotently(
    tmp_path: Path,
) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    ports = EspnCoreOddsPorts(
        get_json=_mock_gamma_and_espn_json,
        fetch_odds=_mock_fetch_odds,
        fetch_summary=_mock_fetch_summary,
        now=lambda: datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc),
    )

    # 1. Dry-run over NFL window discovers target without writing any parquet or catalog row.
    dry_events: list[dict[str, object]] = []
    nfl_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 11, 9),
        end=date(2025, 11, 9),
    )
    dry_res = run_espn_core_odds_job(scope=nfl_scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 1
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "espn_core_odds_dry_run"
    nfl_inst = "polymarket_sports:nfl-ten-nyj-2025-11-09"
    assert read_full_series(store, nfl_inst, ESPN_ODDS_CLOSE_HOME_SPREAD) == []
    assert (
        catalog.get_availability(ESPN_ODDS_CLOSE_HOME_SPREAD, nfl_inst, CLIENT_ESPN_CORE_ODDS)
        is None
    )

    # 2. Execute NFL + NBA league discovery.
    exec_events: list[dict[str, object]] = []
    exec_res = run_espn_core_odds_job(
        scope=nfl_scope, dry_run=False, events=exec_events, ports=ports
    )
    assert exec_res.games_ingested == (nfl_inst,)
    assert exec_res.observations_written == 10
    assert_allclose(read_full_series(store, nfl_inst, ESPN_ODDS_OPEN_HOME_SPREAD)[0].value, -3.5)
    assert_allclose(read_full_series(store, nfl_inst, ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, -2.5)
    assert_allclose(read_full_series(store, nfl_inst, ESPN_ODDS_CLOSE_TOTAL)[0].value, 44.5)
    avail = catalog.get_availability(ESPN_ODDS_CLOSE_HOME_SPREAD, nfl_inst, CLIENT_ESPN_CORE_ODDS)
    assert avail is not None and avail.status is AvailabilityStatus.CACHED

    # 3. Idempotent re-run keeps exactly 1 observation per field (no duplicates).
    run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nfl"],
            start=date(2025, 11, 9),
            end=date(2025, 11, 9),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        dry_run=False,
        ports=ports,
    )
    assert len(read_full_series(store, nfl_inst, ESPN_ODDS_CLOSE_HOME_SPREAD)) == 1

    # 4. NBA via polymarket_nba:<slug> AND direct espn:nba:<event_id> (zero Gamma needed for espn:).
    nba_inst = "polymarket_nba:nba-nop-sac-2026-01-15"
    direct_inst = "espn:nba:999000002"
    nba_res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[nba_inst, direct_inst],
            start=date(2026, 1, 15),
            end=date(2026, 1, 15),
        ),
        dry_run=False,
        ports=ports,
    )
    assert set(nba_res.games_ingested) == {nba_inst, direct_inst}
    for inst in (nba_inst, direct_inst):
        assert_allclose(read_full_series(store, inst, ESPN_ODDS_OPEN_TOTAL)[0].value, 223.5)
        assert_allclose(read_full_series(store, inst, ESPN_ODDS_CLOSE_TOTAL)[0].value, 221.5)
        assert_allclose(read_full_series(store, inst, ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, -2.5)


def test_job_pregame_writes_open_only_and_empty_odds_marks_unavailable(tmp_path: Path) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    obs_time = datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc)
    ports = EspnCoreOddsPorts(
        get_json=_mock_gamma_and_espn_json,
        fetch_odds=_mock_fetch_odds,
        fetch_summary=_mock_fetch_summary,
        now=lambda: obs_time,
    )

    pre_inst = "polymarket_sports:nba-mil-phx-2026-12-13"
    res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[pre_inst],
            start=date(2026, 12, 13),
            end=date(2026, 12, 13),
        ),
        dry_run=False,
        ports=ports,
    )
    assert res.games_ingested == (pre_inst,)
    assert res.observations_written == 5
    open_obs = read_full_series(store, pre_inst, ESPN_ODDS_OPEN_HOME_SPREAD)
    assert [(o.timestamp, o.value) for o in open_obs] == [(obs_time, 6.5)]
    assert read_full_series(store, pre_inst, ESPN_ODDS_CLOSE_HOME_SPREAD) == []
    close_avail = catalog.get_availability(
        ESPN_ODDS_CLOSE_HOME_SPREAD, pre_inst, CLIENT_ESPN_CORE_ODDS
    )
    assert close_avail is not None and close_avail.status is AvailabilityStatus.UNAVAILABLE

    # Game with empty odds writes zero parquets and marks all 10 fields UNAVAILABLE.
    empty_inst = "espn:nba:401000000"
    empty_res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[empty_inst],
            start=date(2026, 1, 15),
            end=date(2026, 1, 15),
        ),
        dry_run=False,
        ports=ports,
    )
    assert empty_res.games_ingested == ()
    assert empty_res.games_without_odds == (empty_inst,)
    for name in ESPN_CORE_ODDS_FIELD_NAMES:
        assert read_full_series(store, empty_inst, name) == []
        row = catalog.get_availability(name, empty_inst, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.UNAVAILABLE


def test_job_rejects_unknown_venue_only_wrong_prefix_and_out_of_window(tmp_path: Path) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    ports = EspnCoreOddsPorts(
        get_json=_mock_gamma_and_espn_json,
        fetch_odds=_mock_fetch_odds,
        fetch_summary=_mock_fetch_summary,
    )

    for bad_inst in (
        "espn:mlb:999000001",
        "espn:nfl:not-digits",
        "espn:only-two",
        "polymarket_sports:atp-alcaraz-sinner-2026-01-15",
        "polymarket_nba:nfl-ten-nyj-2025-11-09",
        "polymarket_sports:nfl-dal-nyg-2025-11-09",
        "not-a-valid-instrument",
    ):
        with pytest.raises(SourceCannotServeInstrumentError):
            run_espn_core_odds_job(
                scope=FieldJobScope(
                    store=store,
                    catalog=catalog,
                    instruments=[bad_inst],
                    start=date(2025, 11, 9),
                    end=date(2026, 1, 15),
                ),
                dry_run=True,
                ports=ports,
            )

    with pytest.raises(ValueError, match="outside window"):
        run_espn_core_odds_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nfl-ten-nyj-2025-11-09"],
                start=date(2026, 1, 1),
                end=date(2026, 1, 31),
            ),
            dry_run=True,
            ports=ports,
        )


def _nba_999000005_transition_payload() -> EspnCoreOddsPayload:
    """Nov 2025 transition payload: partial Draft Kings (5/10) + complete ESPN BET (10/10)."""
    return {
        "count": 3,
        "items": [
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"american": "-114"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"american": "-106"},
                    },
                },
                "open": {"total": {"american": "231.5"}},
            },
            {
                "provider": {"id": "200", "name": "Draft Kings - Live Odds", "priority": 0},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-9.5"},
                        "moneyLine": {"american": "-450"},
                    },
                    "close": {
                        "pointSpread": {"american": "-12.5"},
                        "moneyLine": {"american": "-900"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+9.5"},
                        "moneyLine": {"american": "+325"},
                    },
                    "close": {
                        "pointSpread": {"american": "+12.5"},
                        "moneyLine": {"american": "+600"},
                    },
                },
                "open": {"total": {"american": "215.5"}},
                "close": {"total": {"american": "214.5"}},
            },
            {
                "provider": {"id": "58", "name": "ESPN BET", "priority": 0},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"american": "+125"},
                    },
                    "close": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"american": "-140"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-2.5"},
                        "moneyLine": {"american": "-145"},
                    },
                    "close": {
                        "pointSpread": {"american": "+2.5"},
                        "moneyLine": {"american": "+120"},
                    },
                },
                "open": {"total": {"american": "229.5"}},
                "close": {"total": {"american": "226.5"}},
            },
        ],
    }


def test_partial_draft_kings_transition_selects_complete_single_book_espn_bet() -> None:
    kickoff = datetime(2025, 11, 25, 0, 0, tzinfo=timezone.utc)
    payload = _nba_999000005_transition_payload()

    chosen = select_pregame_odds_item(payload["items"])
    assert chosen is not None
    assert chosen["provider"]["id"] == "58"

    snap = parse_espn_core_odds(
        payload,
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000005", kickoff),
    )
    assert snap is not None
    assert snap.provider_id == "58"
    assert snap.provider_name == "ESPN BET"
    assert snap.open_line is not None
    assert snap.close_line is not None
    _assert_close(snap.open_line.home_spread, 2.5)
    _assert_close(snap.open_line.total, 229.5)
    _assert_close(snap.open_line.home_moneyline, 125.0)
    _assert_close(snap.open_line.away_moneyline, -145.0)
    _assert_close(snap.open_line.home_implied_prob, devig_home_implied_prob(125.0, -145.0))
    _assert_close(snap.close_line.home_spread, -2.5)
    _assert_close(snap.close_line.total, 226.5)
    _assert_close(snap.close_line.home_moneyline, -140.0)
    _assert_close(snap.close_line.away_moneyline, 120.0)
    _assert_close(snap.close_line.home_implied_prob, devig_home_implied_prob(-140.0, 120.0))

    obs = snapshot_field_observations(snap)
    assert sum(1 for series in obs.values() if series) == 10

    # Partial Draft Kings with open+close spread/total (4/10, no moneyline) also yields to ESPN BET.
    no_ml_dk_item: EspnCoreOddsItem = {
        "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
        "homeTeamOdds": {
            "open": {"pointSpread": {"american": "+10.5"}},
            "close": {"pointSpread": {"american": "+10.5"}},
        },
        "awayTeamOdds": {
            "open": {"pointSpread": {"american": "-10.5"}},
            "close": {"pointSpread": {"american": "-10.5"}},
        },
        "open": {"total": {"american": "229.5"}},
        "close": {"total": {"american": "233.5"}},
    }
    snap_no_ml = parse_espn_core_odds(
        {"count": 2, "items": [no_ml_dk_item, payload["items"][2]]},
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000008", kickoff),
    )
    assert snap_no_ml is not None
    assert snap_no_ml.provider_id == "58"
    assert snap_no_ml.open_line is not None
    _assert_close(snap_no_ml.open_line.home_spread, 2.5)


def test_complete_tie_preserves_preferred_priority_and_pregame_ignores_close_for_ranking() -> None:
    kickoff = datetime(2025, 11, 30, 23, 0, tzinfo=timezone.utc)
    espn_bet_full = _nba_999000005_transition_payload()["items"][2]
    dk_full = _nba_999000002_payload()["items"][0]

    # Both 10/10 complete: Draft Kings (100) beats ESPN BET (58) regardless of input order.
    snap = parse_espn_core_odds(
        {"count": 2, "items": [espn_bet_full, dk_full]},
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000009", kickoff),
    )
    assert snap is not None
    assert snap.provider_id == "100"
    assert snap.provider_name == "Draft Kings"
    assert snap.close_line is not None
    _assert_close(snap.close_line.home_spread, -2.5)

    # Pre-game capture ranks solely on open fields so close never leaks into selection.
    pregame_snap = parse_espn_core_odds(
        _nba_999000005_transition_payload(),
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000005", kickoff),
        observed_at=kickoff - timedelta(hours=2),
        allow_close=True,
    )
    assert pregame_snap is not None
    assert pregame_snap.provider_id == "100"
    assert pregame_snap.close_line is None
    assert pregame_snap.open_line is not None
    _assert_close(pregame_snap.open_line.total, 231.5)


def test_live_odds_more_complete_is_excluded_and_open_current_only_never_fabricates_close() -> None:
    kickoff = datetime(2025, 10, 23, 0, 0, tzinfo=timezone.utc)
    transition = _nba_999000005_transition_payload()
    # Live Odds (10/10) + partial Draft Kings (5/10) -> Live Odds is strictly excluded.
    snap_excl = parse_espn_core_odds(
        {"count": 2, "items": [transition["items"][1], transition["items"][0]]},
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000005", kickoff),
    )
    assert snap_excl is not None
    assert snap_excl.provider_id == "100"
    assert snap_excl.open_line is not None
    assert snap_excl.close_line is None
    _assert_close(snap_excl.open_line.total, 231.5)

    # Single provider with open + current and no close (999000010 shape) -> close stays None.
    control_payload: EspnCoreOddsPayload = {
        "count": 1,
        "items": [
            {
                "provider": {"id": "58", "name": "ESPN BET", "priority": 0},
                "spread": -7.5,
                "overUnder": 219.5,
                "homeTeamOdds": {
                    "moneyLine": -340,
                    "open": {
                        "pointSpread": {"american": "-7.5"},
                        "moneyLine": {"american": "-340"},
                    },
                    "current": {
                        "pointSpread": {"american": "-9.5"},
                        "moneyLine": {"american": "-360"},
                    },
                },
                "awayTeamOdds": {
                    "moneyLine": 270,
                    "open": {
                        "pointSpread": {"american": "+7.5"},
                        "moneyLine": {"american": "+270"},
                    },
                    "current": {
                        "pointSpread": {"american": "+9.5"},
                        "moneyLine": {"american": "+320"},
                    },
                },
                "open": {"total": {"american": "219.5"}},
                "current": {"total": {"american": "230.5"}},
            }
        ],
    }
    snap_ctrl = parse_espn_core_odds(
        control_payload,
        context=EspnOddsContext(LEAGUE_BY_CODE["nba"], "999000010", kickoff),
        observed_at=kickoff + timedelta(hours=6),
        allow_close=True,
    )
    assert snap_ctrl is not None
    assert snap_ctrl.provider_id == "58"
    assert snap_ctrl.open_line is not None
    assert snap_ctrl.open_line.populated_count == 5
    _assert_close(snap_ctrl.open_line.home_spread, -7.5)
    _assert_close(snap_ctrl.open_line.total, 219.5)
    assert snap_ctrl.close_line is None


def test_job_insert_missing_promotes_previously_unavailable_rows_to_cached(tmp_path: Path) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    transition_payload = _nba_999000005_transition_payload()
    partial_only_payload: EspnCoreOddsPayload = {
        "count": 1,
        "items": [transition_payload["items"][0]],
    }
    active_payload: dict[str, EspnCoreOddsPayload] = {"999000005": partial_only_payload}

    def fetch_summary(_league: object, _event_id: str) -> EspnSummary:
        return {
            "header": {
                "competitions": [
                    {
                        "date": "2025-11-25T00:00Z",
                        "status": {"type": {"state": "post", "completed": True}},
                    }
                ]
            }
        }

    ports = EspnCoreOddsPorts(
        get_json=_mock_gamma_and_espn_json,
        fetch_odds=lambda _league, eid: active_payload[eid],
        fetch_summary=fetch_summary,
        now=lambda: datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc),
    )
    inst_id = "espn:nba:999000005"

    first = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[inst_id],
            start=date(2025, 11, 24),
            end=date(2025, 11, 25),
        ),
        dry_run=False,
        ports=ports,
    )
    assert first.observations_written == 5
    close_fields = (
        ESPN_ODDS_CLOSE_HOME_SPREAD,
        ESPN_ODDS_CLOSE_TOTAL,
        ESPN_ODDS_CLOSE_HOME_MONEYLINE,
        ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
        ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    )
    for name in close_fields:
        row = catalog.get_availability(name, inst_id, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.UNAVAILABLE
        assert read_full_series(store, inst_id, name) == []

    # Re-ingest with --insert-missing promotes previously UNAVAILABLE rows to CACHED.
    active_payload["999000005"] = transition_payload
    second = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[inst_id],
            start=date(2025, 11, 24),
            end=date(2025, 11, 25),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        dry_run=False,
        ports=ports,
    )
    assert second.games_ingested == (inst_id,)
    for name in ESPN_CORE_ODDS_FIELD_NAMES:
        row = catalog.get_availability(name, inst_id, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
        assert len(read_full_series(store, inst_id, name)) == 1
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, -2.5)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_TOTAL)[0].value, 226.5)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_MONEYLINE)[0].value, -140.0)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_AWAY_MONEYLINE)[0].value, 120.0)
    _assert_close(
        read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB)[0].value,
        devig_home_implied_prob(-140.0, 120.0),
    )
    assert len(read_full_series(store, inst_id, ESPN_ODDS_OPEN_HOME_MONEYLINE)) == 1
    assert len(read_full_series(store, inst_id, ESPN_ODDS_OPEN_AWAY_MONEYLINE)) == 1


def test_run_source_entrypoint_returns_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    monkeypatch.setattr(
        "rivus.adapters.espn.core_odds_job.fetch_espn_core_odds",
        _mock_fetch_odds,
    )
    monkeypatch.setattr(
        "rivus.adapters.espn.core_odds_job.fetch_espn_nfl_summary",
        _mock_fetch_summary,
    )
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=cast(IngestionPorts, object()),
        dry_run=False,
    )
    request = IngestionRequest(
        instruments=("espn:nfl:999000001",),
        window=(date(2025, 11, 9), date(2025, 11, 9)),
        as_of=None,
    )
    outcome = run_source(request, ctx)
    assert outcome.client == CLIENT_ESPN_CORE_ODDS
    assert outcome.instruments_ingested == ("espn:nfl:999000001",)
    assert outcome.observations_written == 10


@pytest.mark.parametrize(
    "pretip_observed_at",
    [
        datetime(2026, 12, 13, 13, 6, 14, tzinfo=timezone.utc),
        datetime(2026, 12, 13, 22, 0, 0, tzinfo=timezone.utc),
    ],
    ids=["pre_window_observed_at", "in_window_observed_at"],
)
@pytest.mark.parametrize(
    "d1_write_mode",
    [FieldSeriesWriteMode.APPEND_NEWER, FieldSeriesWriteMode.INSERT_MISSING],
)
def test_job_pretip_to_postfinal_d1_populates_close_without_violating_open_monotonicity(
    tmp_path: Path,
    pretip_observed_at: datetime,
    d1_write_mode: FieldSeriesWriteMode,
) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    inst_id = "polymarket_sports:nba-mil-phx-2026-12-13"
    kickoff_utc = datetime(2026, 12, 14, 0, 30, tzinfo=timezone.utc)
    postfinal_now = datetime(2026, 12, 14, 13, 6, tzinfo=timezone.utc)

    pregame_payload = _nba_999000004_pregame_payload()
    postfinal_payload: EspnCoreOddsPayload = {
        "count": 1,
        "items": [
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "spread": 7.0,
                "overUnder": 207.5,
                "homeTeamOdds": {
                    "moneyLine": 225,
                    "open": {
                        "pointSpread": {"american": "+6.5"},
                        "moneyLine": {"american": "+233"},
                    },
                    "close": {
                        "pointSpread": {"american": "+7.0"},
                        "moneyLine": {"american": "+225"},
                    },
                },
                "awayTeamOdds": {
                    "moneyLine": -270,
                    "open": {
                        "pointSpread": {"american": "-6.5"},
                        "moneyLine": {"american": "-290"},
                    },
                    "close": {
                        "pointSpread": {"american": "-7.0"},
                        "moneyLine": {"american": "-270"},
                    },
                },
                "open": {"total": {"american": "205.5"}},
                "close": {"total": {"american": "207.5"}},
            }
        ],
    }

    current_payload: dict[str, EspnCoreOddsPayload] = {"999000004": pregame_payload}
    current_state: dict[str, str] = {"state": "pre"}
    current_now: dict[str, datetime] = {"now": pretip_observed_at}

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/scoreboard"):
            return {
                "events": [
                    {
                        "id": "999000004",
                        "date": "2026-12-14T00:30Z",
                        "name": "Milwaukee Bucks at Phoenix Suns",
                        "competitions": [
                            {
                                "competitors": [
                                    {"homeAway": "home", "team": {"shortDisplayName": "Suns"}},
                                    {"homeAway": "away", "team": {"shortDisplayName": "Bucks"}},
                                ]
                            }
                        ],
                        "status": {
                            "type": {
                                "state": current_state["state"],
                                "completed": current_state["state"] == "post",
                            }
                        },
                    }
                ]
            }
        return _mock_gamma_and_espn_json(url, params)

    ports = EspnCoreOddsPorts(
        get_json=get_json,
        fetch_odds=lambda _league, eid: current_payload[eid],
        fetch_summary=_mock_fetch_summary,
        now=lambda: current_now["now"],
    )

    day_d = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nba"],
            start=date(2026, 12, 13),
            end=date(2026, 12, 13),
            write_mode=FieldSeriesWriteMode.APPEND_NEWER,
        ),
        dry_run=False,
        ports=ports,
    )
    assert day_d.games_ingested == (inst_id,)
    assert day_d.observations_written == 5

    open_fields = (
        ESPN_ODDS_OPEN_HOME_SPREAD,
        ESPN_ODDS_OPEN_TOTAL,
        ESPN_ODDS_OPEN_HOME_MONEYLINE,
        ESPN_ODDS_OPEN_AWAY_MONEYLINE,
        ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    )
    close_fields = (
        ESPN_ODDS_CLOSE_HOME_SPREAD,
        ESPN_ODDS_CLOSE_TOTAL,
        ESPN_ODDS_CLOSE_HOME_MONEYLINE,
        ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
        ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    )
    for name in open_fields:
        series = read_full_series(store, inst_id, name)
        assert len(series) == 1
        assert series[0].timestamp == pretip_observed_at
    for name in close_fields:
        assert read_full_series(store, inst_id, name) == []
        row = catalog.get_availability(name, inst_id, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.UNAVAILABLE

    # Day D+1 post-final re-ingestion replaces UNAVAILABLE close_* rows and preserves open_* 1:1.
    current_payload["999000004"] = postfinal_payload
    current_state["state"] = "post"
    current_now["now"] = postfinal_now

    day_d1 = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nba"],
            start=date(2026, 12, 7),
            end=date(2026, 12, 14),
            write_mode=d1_write_mode,
        ),
        dry_run=False,
        ports=ports,
    )
    assert day_d1.games_ingested == (inst_id,)
    assert day_d1.games_without_odds == ()
    assert day_d1.observations_written == 5

    for name in open_fields:
        series = read_full_series(store, inst_id, name)
        assert len(series) == 1
        assert series[0].timestamp == pretip_observed_at
        row = catalog.get_availability(name, inst_id, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
    for name in close_fields:
        series = read_full_series(store, inst_id, name)
        assert len(series) == 1
        assert series[0].timestamp == kickoff_utc
        row = catalog.get_availability(name, inst_id, CLIENT_ESPN_CORE_ODDS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, 7.0)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_TOTAL)[0].value, 207.5)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_MONEYLINE)[0].value, 225.0)
    _assert_close(read_full_series(store, inst_id, ESPN_ODDS_CLOSE_AWAY_MONEYLINE)[0].value, -270.0)
    _assert_close(
        read_full_series(store, inst_id, ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB)[0].value,
        devig_home_implied_prob(225.0, -270.0),
    )


def test_job_d1_with_still_null_close_keeps_game_ingested_and_open_preserved(
    tmp_path: Path,
) -> None:
    store = _eval_store(tmp_path)
    catalog = _catalog()
    inst_id = "espn:nba:999000005"
    transition_payload = _nba_999000005_transition_payload()
    open_only_payload: EspnCoreOddsPayload = {
        "count": 1,
        "items": [transition_payload["items"][0]],
    }
    state_box = {"state": "pre"}
    now_box = {"now": datetime(2025, 11, 24, 14, 0, tzinfo=timezone.utc)}

    ports = EspnCoreOddsPorts(
        get_json=_mock_gamma_and_espn_json,
        fetch_odds=lambda _league, _eid: open_only_payload,
        fetch_summary=lambda _league, _eid: {
            "header": {
                "competitions": [
                    {
                        "date": "2025-11-25T00:00Z",
                        "status": {
                            "type": {
                                "state": state_box["state"],
                                "completed": state_box["state"] == "post",
                            }
                        },
                    }
                ]
            }
        },
        now=lambda: now_box["now"],
    )

    run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[inst_id],
            start=date(2025, 11, 24),
            end=date(2025, 11, 25),
        ),
        dry_run=False,
        ports=ports,
    )
    state_box["state"] = "post"
    now_box["now"] = datetime(2025, 11, 25, 12, 0, tzinfo=timezone.utc)
    d1_res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=[inst_id],
            start=date(2025, 11, 24),
            end=date(2025, 11, 25),
        ),
        dry_run=False,
        ports=ports,
    )
    assert d1_res.games_ingested == (inst_id,)
    assert d1_res.games_without_odds == ()
    assert len(read_full_series(store, inst_id, ESPN_ODDS_OPEN_TOTAL)) == 1
    assert read_full_series(store, inst_id, ESPN_ODDS_CLOSE_TOTAL) == []


def _nhl_999000006_payload() -> EspnCoreOddsPayload:
    """NHL payload with live provider 59 (filtered), ESPN BET 58, and preferred DraftKings 100."""
    return {
        "count": 3,
        "items": [
            {
                "provider": {"id": "59", "name": "ESPN Bet - Live Odds", "priority": 0},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-3.5"},
                        "moneyLine": {"american": "-800"},
                    },
                    "close": {
                        "pointSpread": {"american": "-4.5"},
                        "moneyLine": {"american": "-1100"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+3.5"},
                        "moneyLine": {"american": "+600"},
                    },
                    "close": {
                        "pointSpread": {"american": "+4.5"},
                        "moneyLine": {"american": "+750"},
                    },
                },
                "open": {"total": {"american": "9.5"}},
                "close": {"total": {"american": "10.5"}},
            },
            {
                "provider": {"id": "58", "name": "ESPN BET", "priority": 1},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-165"},
                    },
                    "close": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-175"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+140"},
                    },
                    "close": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+150"},
                    },
                },
                "open": {"total": {"american": "6.5"}},
                "close": {"total": {"american": "6.0"}},
            },
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 2},
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-170"},
                    },
                    "close": {
                        "pointSpread": {"american": "-1.5"},
                        "moneyLine": {"american": "-180"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+145"},
                    },
                    "close": {
                        "pointSpread": {"american": "+1.5"},
                        "moneyLine": {"american": "+155"},
                    },
                },
                "open": {"total": {"american": "6.5"}},
                "close": {"total": {"american": "6.5"}},
            },
        ],
    }


def test_nhl_core_odds_filters_live_provider_prefers_draftkings_and_ingests_job(
    tmp_path: Path,
) -> None:
    kickoff = datetime(2025, 12, 6, 3, 0, tzinfo=timezone.utc)
    payload = _nhl_999000006_payload()

    chosen = select_pregame_odds_item(payload["items"])
    assert chosen is not None
    assert chosen["provider"]["id"] == "100"

    snap = parse_espn_core_odds(
        payload,
        context=EspnOddsContext(LEAGUE_BY_CODE["nhl"], "999000006", kickoff),
    )
    assert snap is not None
    assert snap.open_line is not None and snap.close_line is not None
    assert snap.open_line.home_spread == -1.5
    assert snap.open_line.total == 6.5
    assert snap.open_line.home_moneyline == -170.0
    assert snap.open_line.away_moneyline == 145.0
    assert_allclose(snap.open_line.home_implied_prob or 0.0, devig_home_implied_prob(-170.0, 145.0))
    assert snap.close_line.home_spread == -1.5
    assert snap.close_line.total == 6.5
    assert snap.close_line.home_moneyline == -180.0
    assert snap.close_line.away_moneyline == 155.0
    assert_allclose(
        snap.close_line.home_implied_prob or 0.0, devig_home_implied_prob(-180.0, 155.0)
    )

    def nhl_get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nhl", "primaryTagId": 899}]
        if url.endswith("/events"):
            if params.get("offset", "0") != "0":
                return []
            return [
                {
                    "slug": "nhl-buf-cgy-2025-12-06",
                    "teams": [{"name": "Sabres"}, {"name": "Flames"}],
                    "endDate": "2025-12-06T03:00:00Z",
                }
            ]
        if url.endswith("/hockey/nhl/scoreboard"):
            if params.get("dates") == "20251206":
                return {
                    "events": [
                        {
                            "id": "999000006",
                            "date": "2025-12-06T03:00Z",
                            "status": {"type": {"state": "post", "completed": True}},
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"shortDisplayName": "Flames"},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"shortDisplayName": "Sabres"},
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    store = _eval_store(tmp_path)
    catalog = _catalog()
    ports = EspnCoreOddsPorts(
        get_json=nhl_get_json,
        fetch_odds=lambda _league, _eid: payload,
        fetch_summary=lambda _league, _eid: {
            "header": {
                "competitions": [
                    {
                        "date": "2025-12-06T03:00Z",
                        "status": {"type": {"state": "post", "completed": True}},
                    }
                ]
            }
        },
        now=lambda: datetime(2025, 12, 7, 12, 0, tzinfo=timezone.utc),
    )
    res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nhl", "espn:nhl:999000006"],
            start=date(2025, 12, 6),
            end=date(2025, 12, 6),
        ),
        dry_run=False,
        ports=ports,
    )
    assert set(res.games_ingested) == {
        "polymarket_sports:nhl-buf-cgy-2025-12-06",
        "espn:nhl:999000006",
    }
    assert res.observations_written == 20
    assert_allclose(
        read_full_series(store, "espn:nhl:999000006", ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, -1.5
    )


def _cbb_999000007_heavy_favorite_payload() -> EspnCoreOddsPayload:
    """Made-up CBB Core Odds payload including heavy-favorite -100000/+4000 boundary ML."""
    return {
        "count": 2,
        "items": [
            {
                "provider": {"id": "200", "name": "Draft Kings - Live Odds", "priority": 0},
                "spread": -31.5,
                "overUnder": 133.5,
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-31.5"},
                        "moneyLine": {"american": "-99999"},
                    }
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+31.5"},
                        "moneyLine": {"american": "+5000"},
                    }
                },
            },
            {
                "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                "details": "HOME -24.5",
                "spread": -24.5,
                "overUnder": 139.5,
                "homeTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "-23.5"},
                        "moneyLine": {"american": "-50000"},
                    },
                    "close": {
                        "pointSpread": {"american": "-24.5"},
                        "moneyLine": {"american": "-100000"},
                    },
                },
                "awayTeamOdds": {
                    "open": {
                        "pointSpread": {"american": "+23.5"},
                        "moneyLine": {"american": "+3500"},
                    },
                    "close": {
                        "pointSpread": {"american": "+24.5"},
                        "moneyLine": {"american": "+4000"},
                    },
                },
                "open": {"total": {"american": "138.5"}},
                "close": {"total": {"american": "139.5"}},
            },
        ],
    }


def test_cbb_core_odds_heavy_favorite_boundary_and_series_discovery_job(tmp_path: Path) -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=timezone.utc)
    payload = _cbb_999000007_heavy_favorite_payload()

    snap = parse_espn_core_odds(
        payload,
        context=EspnOddsContext(LEAGUE_BY_CODE["cbb"], "999000007", kickoff),
    )
    assert snap is not None
    assert snap.provider_id == "100"
    assert snap.open_line is not None and snap.close_line is not None
    assert_allclose(snap.open_line.home_spread or 0.0, -23.5)
    assert_allclose(snap.open_line.total or 0.0, 138.5)
    assert_allclose(snap.close_line.home_spread or 0.0, -24.5)
    assert_allclose(snap.close_line.total or 0.0, 139.5)
    assert_allclose(snap.close_line.home_moneyline or 0.0, -100000.0)
    assert_allclose(snap.close_line.away_moneyline or 0.0, 4000.0)
    assert_allclose(
        snap.close_line.home_implied_prob or 0.0,
        devig_home_implied_prob(-100000.0, 4000.0),
    )

    def cbb_get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470", "primaryTagId": 101178}]
        if url.endswith("/events"):
            assert params.get("series_id") == "10470"
            if params.get("offset", "0") != "0":
                return []
            return [
                {
                    "slug": "cbb-alder-birch-2026-03-19",
                    "teams": [{"name": "Alder State Owls"}, {"name": "Birch Tech Bears"}],
                    "endDate": "2026-03-19T18:00:00Z",
                }
            ]
        if url.endswith("/basketball/mens-college-basketball/scoreboard"):
            assert params.get("groups") == "50"
            assert params.get("limit") == "500"
            if params.get("dates") == "20260319":
                return {
                    "events": [
                        {
                            "id": "999000007",
                            "date": "2026-03-19T18:00Z",
                            "status": {"type": {"state": "post", "completed": True}},
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"displayName": "Birch Tech Bears"},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"displayName": "Alder State Owls"},
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    store = _eval_store(tmp_path)
    catalog = _catalog()
    ports = EspnCoreOddsPorts(
        get_json=cbb_get_json,
        fetch_odds=lambda _league, _eid: payload,
        fetch_summary=lambda _league, _eid: {
            "header": {
                "competitions": [
                    {
                        "date": "2026-03-19T18:00Z",
                        "status": {"type": {"state": "post", "completed": True}},
                    }
                ]
            }
        },
        now=lambda: datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc),
    )
    res = run_espn_core_odds_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["cbb", "espn:cbb:999000007"],
            start=date(2026, 3, 19),
            end=date(2026, 3, 19),
        ),
        dry_run=False,
        ports=ports,
    )
    assert set(res.games_ingested) == {
        "polymarket_sports:cbb-alder-birch-2026-03-19",
        "espn:cbb:999000007",
    }
    assert res.observations_written == 20
    assert_allclose(
        read_full_series(store, "espn:cbb:999000007", ESPN_ODDS_CLOSE_HOME_SPREAD)[0].value, -24.5
    )
