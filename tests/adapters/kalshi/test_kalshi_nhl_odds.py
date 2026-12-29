"""Unit, PIT, orientation, 1m BarGrid, coexistence, and FieldStore job tests for Kalshi NHL."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NBA_ODDS,
    CLIENT_KALSHI_NFL_ODDS,
    CLIENT_KALSHI_NHL_ODDS,
    ESPN_NHL_TEAM_NAME_TO_CODE,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_NHL_BAR_FIELD_NAMES,
    KALSHI_NHL_EVENT_FIELD_NAMES,
    KALSHI_NHL_GAME_SERIES,
    KALSHI_NHL_ODDS_CLI_NAME,
    KALSHI_NHL_ODDS_FIELD_NAMES,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
    KALSHI_TO_POLYMARKET_NHL_TEAM,
    POLYMARKET_NHL_TEAM_CODES,
)
from rivus.adapters.kalshi.market_data.errors import KalshiOrientationError
from rivus.adapters.kalshi.market_data.nba_odds_source import SOURCE as NBA_SOURCE
from rivus.adapters.kalshi.market_data.nfl_odds_source import SOURCE as NFL_SOURCE
from rivus.adapters.kalshi.market_data.nhl_odds_job import run_kalshi_nhl_odds_job
from rivus.adapters.kalshi.market_data.nhl_odds_source import (
    SOURCE as NHL_SOURCE,
)
from rivus.adapters.kalshi.market_data.nhl_odds_source import (
    kalshi_nhl_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    NHL_MATCH_SPEC,
    match_nhl_game,
    normalize_kalshi_nhl_team,
    parse_polymarket_nhl_slug,
    verify_espn_home_team,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import KalshiSportsOddsPorts
from rivus.adapters.kalshi.market_data.sports_odds_parser import build_kalshi_sports_game_series
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCutoff,
    KalshiMarketStatus,
    KalshiMarketSummary,
    KalshiSportsSeriesContext,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
    UnrecordableCoverageError,
    ensure_recordable,
    merge_interval,
)
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.catalog_writer import register_definitions
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_instruments_by_source,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import SchedulePolicy
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.research.features.bar.grid import BarGrid, MarketCalendar
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
_CUTOFF = KalshiCutoff(market_settled_ts=datetime(2026, 10, 30, 0, 0, tzinfo=UTC))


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
    monkeypatch.setattr(
        source_registry,
        "_sources",
        {
            **existing,
            NFL_SOURCE.client: NFL_SOURCE,
            NBA_SOURCE.client: NBA_SOURCE,
            NHL_SOURCE.client: NHL_SOURCE,
        },
    )
    yield


def _market(
    ticker: str,
    event_ticker: str,
    *,
    series_ticker: str = KALSHI_NHL_GAME_SERIES,
    volume: float = 1_000_000.0,
    close_time: datetime | None = None,
) -> KalshiMarketSummary:
    return KalshiMarketSummary(
        ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        status=(
            KalshiMarketStatus.FINALIZED if close_time is not None else KalshiMarketStatus.ACTIVE
        ),
        volume=volume,
        open_time=None,
        close_time=close_time,
        expected_expiration_time=None,
        settlement_ts=None,
        yes_sub_title="",
        title="",
        is_historical=close_time is not None,
    )


def _candle(
    ts: datetime,
    bid: float | None,
    ask: float | None,
    *,
    volume: float | None = 100.0,
    open_interest: float | None = 5000.0,
) -> KalshiCandlestick:
    return KalshiCandlestick(
        end_period_ts=ts,
        yes_bid_close=bid,
        yes_ask_close=ask,
        volume=volume,
        open_interest=open_interest,
    )


def test_nhl_32_team_bijection_aliases_4char_utah_slug_and_orientation() -> None:
    assert len(POLYMARKET_NHL_TEAM_CODES) == 32
    assert set(ESPN_NHL_TEAM_NAME_TO_CODE.values()) == POLYMARKET_NHL_TEAM_CODES
    assert set(KALSHI_TO_POLYMARKET_NHL_TEAM.values()) <= POLYMARKET_NHL_TEAM_CODES
    assert len(KALSHI_TO_POLYMARKET_NHL_TEAM) == 7

    for kalshi_code, poly_code in (
        ("CGY", "cal"),
        ("LA", "lak"),
        ("LAK", "lak"),
        ("MTL", "mon"),
        ("NJD", "nj"),
        ("NJ", "nj"),
        ("TBL", "tb"),
        ("TB", "tb"),
        ("UTA", "utah"),
        ("VGK", "las"),
    ):
        assert normalize_kalshi_nhl_team(kalshi_code) == poly_code

    parsed = parse_polymarket_nhl_slug("polymarket_sports:nhl-utah-van-2025-12-06")
    assert parsed.slug == "nhl-utah-van-2025-12-06"
    assert parsed.away_team == "utah"
    assert parsed.home_team == "van"
    assert parsed.game_date == date(2025, 12, 6)

    parsed_home_utah = parse_polymarket_nhl_slug("nhl-pit-utah-2026-03-14")
    assert parsed_home_utah.home_team == "utah"
    for utah_label in ("Mammoth", "Utah Mammoth", "Utah Hockey Club", "Utah"):
        verify_espn_home_team(
            "utah",
            utah_label,
            parsed_home_utah.slug,
            team_name_to_code=ESPN_NHL_TEAM_NAME_TO_CODE,
            league_label="NHL",
        )
    verify_espn_home_team(
        "stl",
        "St. Louis Blues",
        "nhl-chi-stl-2026-01-10",
        team_name_to_code=ESPN_NHL_TEAM_NAME_TO_CODE,
        league_label="NHL",
    )
    with pytest.raises(KalshiOrientationError, match="home-team orientation mismatch"):
        verify_espn_home_team(
            "utah",
            "Penguins",
            parsed_home_utah.slug,
            team_name_to_code=ESPN_NHL_TEAM_NAME_TO_CODE,
            league_label="NHL",
        )


def test_nhl_matcher_uses_kxnhlgame_and_never_binds_season_long_kxnhl_futures() -> None:
    assert NHL_MATCH_SPEC.game_series == KALSHI_NHL_GAME_SERIES == "KXNHLGAME"
    assert NHL_MATCH_SPEC.championship_series == ()

    finals_kickoff = datetime(2026, 6, 14, 0, 0, tzinfo=UTC)
    finals_close = datetime(2026, 6, 14, 3, 5, tzinfo=UTC)
    # Season-long Stanley Cup futures contract (KXNHL) MUST NOT match a single Finals game.
    futures_only = (
        _market("KXNHL-26-CAR", "KXNHL-26", series_ticker="KXNHL", close_time=finals_close),
        _market("KXNHL-26-VGK", "KXNHL-26", series_ticker="KXNHL", close_time=finals_close),
    )
    assert (
        match_nhl_game(
            "nhl-las-car-2026-06-14",
            futures_only,
            _CUTOFF,
            espn_home_name="Hurricanes",
            kickoff_utc=finals_kickoff,
        )
        is None
    )

    # Individual Finals game under KXNHLGAME matches with VGK -> las alias.
    game_markets = (
        *futures_only,
        _market("KXNHLGAME-26JUN14VGKCAR-CAR", "KXNHLGAME-26JUN14VGKCAR", close_time=finals_close),
        _market("KXNHLGAME-26JUN14VGKCAR-VGK", "KXNHLGAME-26JUN14VGKCAR", close_time=finals_close),
    )
    matched = match_nhl_game(
        "nhl-las-car-2026-06-14",
        game_markets,
        _CUTOFF,
        espn_home_name="Hurricanes",
        kickoff_utc=finals_kickoff,
    )
    assert matched is not None
    assert matched.series_ticker == KALSHI_NHL_GAME_SERIES
    assert matched.home_ticker == "KXNHLGAME-26JUN14VGKCAR-CAR"
    assert matched.away_ticker == "KXNHLGAME-26JUN14VGKCAR-VGK"
    assert matched.away_team == "las"
    assert matched.home_team == "car"


def test_nhl_source_manifest_coexistence_and_1m_pit_snapshots(tmp_path: Path) -> None:
    indexed = source_registry.index_ingestion_sources((NFL_SOURCE, NBA_SOURCE, NHL_SOURCE))
    assert set(indexed) == {
        CLIENT_KALSHI_NFL_ODDS,
        CLIENT_KALSHI_NBA_ODDS,
        CLIENT_KALSHI_NHL_ODDS,
    }
    assert NHL_SOURCE.client == CLIENT_KALSHI_NHL_ODDS
    assert NHL_SOURCE.cli_name == KALSHI_NHL_ODDS_CLI_NAME
    assert NHL_SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert NHL_SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert NHL_SOURCE.owned_scope == ("nhl",)
    assert NHL_SOURCE.credentials == ()
    assert NHL_SOURCE.dry_run_backfill is True
    assert NHL_SOURCE.lists_own_instruments is True

    defs = kalshi_nhl_odds_field_definitions()
    assert tuple(d.name for d in defs) == KALSHI_NHL_ODDS_FIELD_NAMES
    defs_by_name = {d.name: d for d in defs}
    for name in KALSHI_NHL_BAR_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.BAR
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
    assert defs_by_name[KALSHI_HOME_VOLUME].alignment_policy is AlignmentPolicy.LAST_IN_GRID
    for name in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK, KALSHI_HOME_OPEN_INTEREST):
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
    for name in KALSHI_NHL_EVENT_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.EVENT
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
        assert name in EVENT_FIELD_MAX_AGE_DAYS

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    register_definitions(catalog, list(defs))
    resolved = resolve_instruments_by_source(
        (NFL_SOURCE, NBA_SOURCE, NHL_SOURCE),
        CoverageDeclaration(
            asset_classes=frozenset({AssetClass.US_EQUITY}), as_of=date(2026, 12, 14)
        ),
        CatalogInstrumentSnapshot(lister=lambda _ac: (), mark_lister=lambda: ()),
    )
    assert resolved == {
        CLIENT_KALSHI_NFL_ODDS: ("nfl",),
        CLIENT_KALSHI_NBA_ODDS: ("nba",),
        CLIENT_KALSHI_NHL_ODDS: ("nhl",),
    }

    puck_drop = datetime(2026, 12, 1, 2, 0, tzinfo=UTC)
    home_candles = (
        _candle(puck_drop - timedelta(minutes=30), 0.56, 0.58, volume=200.0, open_interest=1000.0),
        _candle(puck_drop - timedelta(minutes=10), 0.58, 0.60, volume=300.0, open_interest=1100.0),
        _candle(puck_drop - timedelta(minutes=2), 0.59, 0.61, volume=400.0, open_interest=1200.0),
        _candle(puck_drop + timedelta(minutes=1), 0.63, 0.65, volume=500.0, open_interest=1300.0),
    )
    away_candles = (
        _candle(puck_drop - timedelta(minutes=30), 0.42, 0.44),
        _candle(puck_drop - timedelta(minutes=10), 0.40, 0.42),
        _candle(puck_drop - timedelta(minutes=2), 0.39, 0.41),
        _candle(puck_drop + timedelta(minutes=1), 0.35, 0.37),
    )
    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nhl-buf-edm-2026-12-01",
            home_ticker="KXNHLGAME-26DEC01BUFEDM-EDM",
            away_ticker="KXNHLGAME-26DEC01BUFEDM-BUF",
            kickoff_utc=puck_drop,
            now_utc=puck_drop + timedelta(hours=3),
        ),
        home_candles=home_candles,
        away_candles=away_candles,
    )
    assert_allclose(series.observations_by_field[KALSHI_PREGAME_T30M_HOME_PROB][0].value, 0.57)
    assert_allclose(series.observations_by_field[KALSHI_PREGAME_T10M_HOME_PROB][0].value, 0.59)
    assert_allclose(series.observations_by_field[KALSHI_PREGAME_T2M_HOME_PROB][0].value, 0.60)
    assert series.observations_by_field[KALSHI_PREGAME_T2M_HOME_PROB][
        0
    ].timestamp == puck_drop - timedelta(minutes=2)

    store = FieldStore(
        defs_by_name,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nhl-buf-edm-2026-12-01"
    for field_name, obs in series.observations_by_field.items():
        store.append_many(inst, field_name, list(obs))
    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    assert math.isnan(
        store.read_aligned(
            inst, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid_1m, puck_drop - timedelta(minutes=3)
        )[0]
    )
    assert_allclose(
        store.read_aligned(
            inst, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid_1m, puck_drop - timedelta(minutes=2)
        )[0],
        0.60,
    )


def _make_nhl_discovery_get(games: list[dict[str, str]]) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nhl", "primaryTagId": 899, "tags": "100,899"}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            return [
                {
                    "slug": g["slug"],
                    "teams": [{"name": g["away_name"]}, {"name": g["home_name"]}],
                    "endDate": g["kickoff_iso"],
                }
                for g in games
            ]
        if url.endswith("/hockey/nhl/scoreboard"):
            dates_param = params.get("dates", "")
            events: list[JsonValue] = []
            for g in games:
                g_day = g.get("scoreboard_day", str(g["kickoff_iso"])[:10].replace("-", ""))
                if g_day == dates_param:
                    events.append(
                        {
                            "id": g["event_id"],
                            "date": g["kickoff_iso"],
                            "status": {
                                "type": {
                                    "state": g["state"],
                                    "completed": g["state"] == "post",
                                }
                            },
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {"shortDisplayName": g["home_name"]},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"shortDisplayName": g["away_name"]},
                                        },
                                    ]
                                }
                            ],
                        }
                    )
            return {"events": events}
        raise AssertionError(f"unexpected URL {url}")

    return get_json


def test_nhl_job_dry_run_execute_idempotent_non_nhl_rejection_and_offseason(
    tmp_path: Path,
) -> None:
    puck_drop = datetime(2026, 12, 1, 2, 0, tzinfo=UTC)
    now_after = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    games = [
        {
            "slug": "nhl-utah-van-2026-12-01",
            "event_id": "999200003",
            "home_name": "Canucks",
            "away_name": "Mammoth",
            "kickoff_iso": "2026-12-01T02:00:00Z",
            "state": "post",
        }
    ]
    game_markets = (
        _market(
            "KXNHLGAME-26DEC01UTAVAN-VAN",
            "KXNHLGAME-26DEC01UTAVAN",
            volume=1_500_000.0,
            close_time=datetime(2026, 12, 1, 4, 50, tzinfo=UTC),
        ),
        _market(
            "KXNHLGAME-26DEC01UTAVAN-UTA",
            "KXNHLGAME-26DEC01UTAVAN",
            volume=1_200_000.0,
            close_time=datetime(2026, 12, 1, 4, 50, tzinfo=UTC),
        ),
    )
    candles_by_ticker = {
        "KXNHLGAME-26DEC01UTAVAN-VAN": (
            _candle(puck_drop - timedelta(minutes=30), 0.52, 0.54),
            _candle(puck_drop - timedelta(minutes=10), 0.53, 0.55),
            _candle(puck_drop - timedelta(minutes=2), 0.54, 0.56),
        ),
        "KXNHLGAME-26DEC01UTAVAN-UTA": (
            _candle(puck_drop - timedelta(minutes=30), 0.46, 0.48),
            _candle(puck_drop - timedelta(minutes=10), 0.45, 0.47),
            _candle(puck_drop - timedelta(minutes=2), 0.44, 0.46),
        ),
    }

    ports = KalshiSportsOddsPorts(
        get_json=_make_nhl_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: game_markets if s == KALSHI_NHL_GAME_SERIES else (),
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: now_after,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nhl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nhl"],
        start=date(2026, 12, 1),
        end=date(2026, 12, 1),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry_events: list[dict[str, object]] = []
    dry_res = run_kalshi_nhl_odds_job(scope=scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 1
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "kalshi_nhl_odds_dry_run"

    exec_res = run_kalshi_nhl_odds_job(scope=scope, dry_run=False, ports=ports)
    inst = "polymarket_sports:nhl-utah-van-2026-12-01"
    assert exec_res.games_ingested == (inst,)
    assert exec_res.observations_written == 3 * 5 + 3
    for field_name in KALSHI_NHL_ODDS_FIELD_NAMES:
        row = catalog.get_availability(field_name, inst, CLIENT_KALSHI_NHL_ODDS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
    assert_allclose(
        [o.value for o in store.read_stored(inst, KALSHI_PREGAME_T2M_HOME_PROB)], [0.55]
    )

    rerun_res = run_kalshi_nhl_odds_job(scope=scope, dry_run=False, ports=ports)
    assert rerun_res.games_ingested == (inst,)
    assert len(store.read_stored(inst, KALSHI_HOME_MID)) == 3

    bad_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2026, 12, 1),
        end=date(2026, 12, 1),
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_kalshi_nhl_odds_job(scope=bad_scope, dry_run=False, ports=ports)

    # Offseason zero-game window writes zero UNAVAILABLE rows.
    empty_ports = KalshiSportsOddsPorts(
        get_json=_make_nhl_discovery_get([]),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda _s: (),
        fetch_candlesticks=lambda _q: (),
        now=lambda: datetime(2026, 8, 15, 12, 0, tzinfo=UTC),
    )
    empty_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nhl"],
        start=date(2026, 8, 8),
        end=date(2026, 8, 15),
    )
    empty_res = run_kalshi_nhl_odds_job(scope=empty_scope, dry_run=False, ports=empty_ports)
    assert empty_res.targets_discovered == 0
    assert empty_res.observations_written == 0
    for field_name in KALSHI_NHL_ODDS_FIELD_NAMES:
        assert catalog.get_availability(field_name, "nhl", CLIENT_KALSHI_NHL_ODDS) is None
