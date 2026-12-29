"""Tests for sanitized CBB summary cache, polite fetcher, and sliceable gamestate backfill."""

from __future__ import annotations

import gzip
import io
import json
import math
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
import requests

from rivus.adapters.espn.cbb_summary_cache import (
    ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE,
    PoliteEspnCbbSummaryFetcher,
    cbb_summary_cache_key,
    decode_cbb_summary_gz,
    encode_cbb_summary_gz,
    load_cached_cbb_summary,
    sanitize_cbb_summary,
    slug_from_summary_cache_key,
    store_cached_cbb_summary,
    summary_cache_key,
    summary_cache_prefix,
)
from rivus.adapters.espn.descriptor import ESPN_SPORTS_PBP_FEED
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.nba_pbp_features_job import EspnPoliteFetchConfig
from rivus.adapters.espn.play_row_frame import (
    BASKETBALL_BOXSCORE_PARQUET_COLUMNS,
    frame_to_rows,
    parquet_has_columns,
)
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import sports_backtest_gamestate_seed
from rivus.adapters.polymarket.game_markets.cbb_gamestate_backfill import (
    CbbGamestateBackfillConfig,
    CbbGamestateBackfillPorts,
    run_cbb_gamestate_backfill,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import parquet_bytes
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.closure.object import (
    sports_object_requirements,
    stage_closure_objects,
    stored_object_keys,
)
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.game_market import gamestate_fields as sg
from rivus.core.prediction_markets.game_market.league_table import (
    LEAGUE_SPECS,
    UnknownLeagueError,
    league_spec,
)
from rivus.core.research.features.bar.grid import BarGrid

_UTC = timezone.utc
_SLUG_IS = "cbb-tx-duke-2025-11-04"
_SLUG_MM = "cbb-scu-uk-2026-03-20"
_ID_IS = f"polymarket_sports:{_SLUG_IS}"


def _raw_cbb_summary(wallclock_1: str, wallclock_2: str) -> dict[str, object]:
    return {
        "header": {
            "competitions": [
                {
                    "status": {"type": {"state": "post", "completed": True}},
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "150"}},
                        {"homeAway": "away", "team": {"id": "251"}},
                    ],
                }
            ]
        },
        "boxscore": {"teams": [{"statistics": [{"name": "assists", "displayValue": "99"}]}]},
        "injuries": [{"team": {"id": "150"}, "injuries": [{"status": "Out"}]}],
        "plays": [
            {
                "sequenceNumber": "1",
                "wallclock": wallclock_1,
                "period": {"number": 1},
                "clock": {"displayValue": "19:20"},
                "homeScore": 3,
                "awayScore": 0,
                "team": {"id": "150"},
                "type": {"text": "JumpShot"},
                "text": "Dame Sarr made Three Point Jumper. Assisted by Maliq Brown.",
                "shootingPlay": True,
                "scoringPlay": True,
                "pointsAttempted": 3,
                "scoreValue": 3,
                "participants": [{"athlete": {"id": "p1"}}, {"athlete": {"id": "p2"}}],
            },
            {
                "sequenceNumber": "2",
                "wallclock": wallclock_2,
                "period": {"number": 2},
                "clock": {"displayValue": "0:00"},
                "homeScore": 75,
                "awayScore": 60,
                "team": {"id": "251"},
                "type": {"text": "Lost Ball Turnover"},
                "text": "Texas Turnover.",
                "participants": [],
            },
        ],
    }


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: bytes = b"{}",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.closed = False

    def iter_content(self, chunk_size: int = 65536) -> list[bytes]:
        return [self._payload[i : i + chunk_size] for i in range(0, len(self._payload), chunk_size)]

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.headers: dict[str, str] = {}
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, str], bool]] = []

    def get(self, url: str, **kwargs: object) -> _FakeResponse:
        params = cast(dict[str, str], kwargs["params"])
        allow_redirects = bool(kwargs["allow_redirects"])
        self.calls.append((url, dict(params), allow_redirects))
        return self._responses.pop(0)


def test_summary_cache_prefix_and_key_helpers_are_driven_by_league_specs() -> None:
    expected_codes = {spec.code for spec in LEAGUE_SPECS}
    assert set(ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE) == expected_codes
    for spec in LEAGUE_SPECS:
        expected_prefix = f"espn/{spec.code}/summary/"
        assert ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE[spec.code] == expected_prefix
        assert summary_cache_prefix(spec) == expected_prefix
        assert summary_cache_prefix(spec.code) == expected_prefix

        slug = f"{spec.code}-away-home-2025-11-04"
        key = summary_cache_key(spec, slug)
        assert key == f"{expected_prefix}{slug}.json.gz"
        assert summary_cache_key(spec.code, slug) == key
        assert slug_from_summary_cache_key(spec, key) == slug
        assert slug_from_summary_cache_key(spec.code, key) == slug

    assert cbb_summary_cache_key(_SLUG_IS) == summary_cache_key("cbb", _SLUG_IS)
    assert slug_from_summary_cache_key("cbb", cbb_summary_cache_key(_SLUG_IS)) == _SLUG_IS
    assert slug_from_summary_cache_key("nba", cbb_summary_cache_key(_SLUG_IS)) is None
    assert slug_from_summary_cache_key("cbb", "espn/cbb/summary/../escape.json.gz") is None
    assert slug_from_summary_cache_key("cbb", f"espn/cbb/summary/{_SLUG_IS}.json") is None

    with pytest.raises(UnknownLeagueError):
        summary_cache_prefix("unknown")
    with pytest.raises(UnknownLeagueError):
        summary_cache_prefix("atp")
    with pytest.raises(UnknownLeagueError):
        summary_cache_key("unknown", _SLUG_IS)
    with pytest.raises(ValueError, match="invalid NFL slug"):
        summary_cache_key("nfl", "../escape")


def test_cbb_summary_sanitization_strips_injuries_and_boxscore_and_roundtrips_gz(
    tmp_path: Path,
) -> None:
    raw = _raw_cbb_summary("2025-11-04T23:05:00Z", "2025-11-05T01:05:00Z")
    cleaned = sanitize_cbb_summary(raw)
    assert set(cleaned.keys()) == {"header", "plays"}
    assert "injuries" not in cleaned
    assert "boxscore" not in cleaned

    gz_bytes = encode_cbb_summary_gz(raw)
    plain = json.loads(gzip.decompress(gz_bytes))
    assert set(plain.keys()) == {"header", "plays"}
    assert "injuries" not in plain
    assert "boxscore" not in plain

    backend = LocalStorageBackend(tmp_path / "cold")
    key = store_cached_cbb_summary(_SLUG_IS, raw, backend)
    assert key == f"espn/cbb/summary/{_SLUG_IS}.json.gz"
    loaded = load_cached_cbb_summary(_SLUG_IS, backend)
    assert loaded is not None
    assert set(loaded.keys()) == {"header", "plays"}
    assert len(loaded["plays"]) == 2

    with pytest.raises(ValueError, match="invalid CBB slug"):
        cbb_summary_cache_key("../escape")

    with pytest.raises(ValueError, match="corrupt gzip"):
        decode_cbb_summary_gz(b"not-gzip")

    # Truncated gzip (missing CRC32/ISIZE trailer) or trailing garbage must fail loudly.
    with pytest.raises(ValueError, match="truncated or trailing-garbage"):
        decode_cbb_summary_gz(gz_bytes[:-8])
    with pytest.raises(ValueError, match="truncated or trailing-garbage"):
        decode_cbb_summary_gz(gz_bytes + b"extra")


def test_polite_cbb_fetcher_paces_backs_off_sanitizes_and_trips_3_throttle_breaker() -> None:
    cbb = league_spec("cbb")
    raw_bytes = json.dumps(_raw_cbb_summary("2025-11-04T23:05:00Z", "2025-11-05T01:05:00Z")).encode(
        "utf-8"
    )
    now = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    session = _FakeSession(
        [
            _FakeResponse(503),
            _FakeResponse(200, raw_bytes),
            _FakeResponse(200, raw_bytes),
        ]
    )
    fetcher = PoliteEspnCbbSummaryFetcher(
        session=cast(requests.Session, session),
        sleep=fake_sleep,
        monotonic=fake_monotonic,
        config=EspnPoliteFetchConfig(
            min_interval_seconds=0.8,
            max_attempts=5,
            backoff_base_seconds=5.0,
            max_consecutive_throttles=3,
        ),
    )
    first = fetcher.fetch(cbb, "401817228")
    assert set(first.keys()) == {"header", "plays"}
    assert "injuries" not in first
    assert sleeps == [5.0]
    assert all(allow_redirects is False for _, _, allow_redirects in session.calls)

    # Second immediate request must sleep the 0.8s min interval.
    fetcher.fetch(cbb, "401817229")
    assert sleeps[-1] == pytest.approx(0.8)

    # Hard 3-consecutive 403/429 circuit breaker trips immediately on the 3rd throttle.
    throttle_session = _FakeSession(
        [_FakeResponse(429), _FakeResponse(403), _FakeResponse(429), _FakeResponse(200, raw_bytes)]
    )
    breaker_fetcher = PoliteEspnCbbSummaryFetcher(
        session=cast(requests.Session, throttle_session),
        sleep=fake_sleep,
        monotonic=fake_monotonic,
        config=EspnPoliteFetchConfig(
            min_interval_seconds=0.8,
            max_attempts=5,
            backoff_base_seconds=5.0,
            max_consecutive_throttles=3,
        ),
    )
    with pytest.raises(EspnRequestError) as exc_info:
        breaker_fetcher.fetch(cbb, "401817230")
    assert exc_info.value.throttled is True
    assert exc_info.value.status_code == 429
    assert len(throttle_session.calls) == 3


def _seed_legacy_parquets(backend: LocalStorageBackend) -> tuple[str, str, bytes]:
    legacy_is_key = f"bar/polymarket_sports_{_SLUG_IS}_1m_20251104_20251105_sg_gamestate.parquet"
    legacy_mm_key = f"bar/polymarket_sports_{_SLUG_MM}_1m_20260320_20260320_sg_gamestate.parquet"
    for key, stamp, score in (
        (legacy_is_key, "2025-11-04T23:05:00Z", 3),
        (legacy_mm_key, "2026-03-20T20:05:00Z", 2),
    ):
        frame = pd.DataFrame(
            {
                "sequence": [1],
                "timestamp": pd.to_datetime([stamp], utc=True),
                "home_score": [score],
                "away_score": [0],
                "period": [1],
                "period_seconds_remaining": [1160],
                "ended": [True],
            }
        )
        backend.write_bytes(key, parquet_bytes(frame))
    return legacy_is_key, legacy_mm_key, backend.read_bytes(legacy_mm_key)


def _assert_45s_feed_delay_seeding(
    backend: LocalStorageBackend,
    legacy_is_key: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gs_req = sports_object_requirements(_ID_IS, "1m")[1]
    assert stored_object_keys(backend, gs_req) == [legacy_is_key]
    scratch = tmp_path / "scratch"
    cfg = RivusConfig(
        instruments=[_ID_IS],
        feed_delay_seconds={ESPN_SPORTS_PBP_FEED: 45},
    )
    assert stage_closure_objects((gs_req,), backend, scratch, config=cfg) == {}
    monkeypatch.setattr(sports_backtest_gamestate_seed, "closure_object_root", lambda: scratch)
    store = FieldStore(
        {d.name: d for d in sg.sports_gamestate_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    sports_backtest_gamestate_seed.seed_sports_game(
        store, _ID_IS, "1m", sg.SPORTS_GAMESTATE_FIELD_NAMES
    )
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    assert math.isnan(
        store.read_aligned(
            _ID_IS, sg.SG_HOME_AST, 1, grid, datetime(2025, 11, 4, 23, 5, tzinfo=_UTC)
        )[0]
    )
    assert (
        store.read_aligned(
            _ID_IS, sg.SG_HOME_AST, 1, grid, datetime(2025, 11, 4, 23, 6, tzinfo=_UTC)
        )[0]
        == 1.0
    )
    assert store.read_aligned(
        _ID_IS, sg.SG_HOME_FG_PCT, 1, grid, datetime(2025, 11, 4, 23, 6, tzinfo=_UTC)
    )[0] == pytest.approx(1.0)
    assert (
        store.read_aligned(
            _ID_IS, sg.SG_AWAY_TOV, 1, grid, datetime(2025, 11, 5, 1, 6, tzinfo=_UTC)
        )[0]
        == 1.0
    )


def test_cbb_gamestate_backfill_slice_isolation_dry_run_apply_resume_and_45s_feed_delay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify date-slice isolation, dry-run zero writes, apply write-through cache + parquet
    upgrade, idempotent resume, and 45s feed delay."""
    backend = LocalStorageBackend(tmp_path / "cold")
    legacy_is_key, legacy_mm_key, mm_bytes_before = _seed_legacy_parquets(backend)

    http_calls: list[str] = []

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        http_calls.append(url)
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470", "primaryTagId": 101178}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            if params["end_date_min"] <= "2025-11-11T23:00:00Z" <= params["end_date_max"]:
                return [
                    {
                        "id": "99001",
                        "slug": _SLUG_IS,
                        "endDate": "2025-11-11T23:00:00Z",
                        "closed": True,
                        "teams": [
                            {"name": "Texas Longhorns", "alias": None, "ordering": "away"},
                            {"name": "Duke Blue Devils", "alias": None, "ordering": "home"},
                        ],
                        "markets": [],
                    }
                ]
            return []
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20251104":
                return {
                    "events": [
                        {
                            "id": "401817228",
                            "date": "2025-11-04T23:00Z",
                            "status": {"type": {"state": "post", "completed": True}},
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"displayName": "Duke Blue Devils"},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"displayName": "Texas Longhorns"},
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    summary_fetches: list[str] = []

    def fetch_summary(_league: object, event_id: str) -> EspnSummary:
        summary_fetches.append(event_id)
        return cast(EspnSummary, _raw_cbb_summary("2025-11-04T23:05:00Z", "2025-11-05T01:05:00Z"))

    ports = CbbGamestateBackfillPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_summary=fetch_summary,
        sleep=lambda _s: None,
    )

    dry = run_cbb_gamestate_backfill(
        CbbGamestateBackfillConfig(start=date(2025, 11, 3), end=date(2025, 11, 6), dry_run=True),
        ports=ports,
    )
    assert (dry.dry_run, dry.discovered, dry.produced) == (True, 1, 0)
    assert http_calls == [] and summary_fetches == []
    assert not backend.exists(cbb_summary_cache_key(_SLUG_IS))

    applied = run_cbb_gamestate_backfill(
        CbbGamestateBackfillConfig(start=date(2025, 11, 3), end=date(2025, 11, 6), dry_run=False),
        ports=ports,
    )
    assert (applied.produced, applied.http_fetched, applied.cache_hits) == (1, 1, 0)
    assert summary_fetches == ["401817228"]
    assert backend.exists(cbb_summary_cache_key(_SLUG_IS))
    assert not backend.exists(cbb_summary_cache_key(_SLUG_MM))
    assert backend.read_bytes(legacy_mm_key) == mm_bytes_before

    upgraded_bytes = backend.read_bytes(legacy_is_key)
    assert parquet_has_columns(upgraded_bytes, BASKETBALL_BOXSCORE_PARQUET_COLUMNS)
    rows = frame_to_rows(pd.read_parquet(io.BytesIO(upgraded_bytes)))
    assert (rows[-1].home_3pm, rows[-1].home_ast, rows[-1].away_tov) == (1, 1, 1)

    resumed = run_cbb_gamestate_backfill(
        CbbGamestateBackfillConfig(start=date(2025, 11, 3), end=date(2025, 11, 6), dry_run=False),
        ports=ports,
    )
    assert (resumed.skipped_already_upgraded, resumed.http_fetched, resumed.produced) == (1, 0, 0)
    assert summary_fetches == ["401817228"]

    _assert_45s_feed_delay_seeding(backend, legacy_is_key, tmp_path, monkeypatch)


def test_cbb_gamestate_backfill_multi_chunk_boundary_day_not_double_processed(
    tmp_path: Path,
) -> None:
    """A boundary-day game returned in adjacent 14-day discovery chunks is processed once."""
    backend = LocalStorageBackend(tmp_path / "cold")
    boundary_slug = "cbb-tx-duke-2025-11-14"

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470", "primaryTagId": 101178}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            if params["end_date_min"] <= "2025-11-21T23:00:00Z" <= params["end_date_max"]:
                return [
                    {
                        "id": "99002",
                        "slug": boundary_slug,
                        "endDate": "2025-11-21T23:00:00Z",
                        "closed": True,
                        "teams": [
                            {"name": "Texas Longhorns", "alias": None, "ordering": "away"},
                            {"name": "Duke Blue Devils", "alias": None, "ordering": "home"},
                        ],
                        "markets": [],
                    }
                ]
            return []
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20251114":
                return {
                    "events": [
                        {
                            "id": "401817299",
                            "date": "2025-11-14T23:00Z",
                            "status": {"type": {"state": "post", "completed": True}},
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"displayName": "Duke Blue Devils"},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"displayName": "Texas Longhorns"},
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    fetches: list[str] = []

    def fetch_summary(_league: object, event_id: str) -> EspnSummary:
        fetches.append(event_id)
        return cast(EspnSummary, _raw_cbb_summary("2025-11-14T23:05:00Z", "2025-11-15T01:05:00Z"))

    result = run_cbb_gamestate_backfill(
        CbbGamestateBackfillConfig(
            start=date(2025, 11, 1),
            end=date(2025, 11, 28),
            dry_run=False,
            force_refresh=True,
            chunk_days=14,
        ),
        ports=CbbGamestateBackfillPorts(
            get_json=get_json,
            backend=lambda: backend,
            fetch_summary=fetch_summary,
            sleep=lambda _s: None,
        ),
    )
    assert (result.discovered, result.produced, result.http_fetched, result.cache_hits) == (
        1,
        1,
        1,
        0,
    )
    assert fetches == ["401817299"]
