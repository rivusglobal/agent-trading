"""Unit, school-matcher, PIT, orientation, and FieldStore job tests for Kalshi KXNCAAMBGAME."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.kalshi.market_data.cbb_odds_job import run_kalshi_cbb_odds_job
from rivus.adapters.kalshi.market_data.cbb_odds_source import (
    SOURCE as CBB_SOURCE,
)
from rivus.adapters.kalshi.market_data.cbb_odds_source import (
    kalshi_cbb_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_CBB_ODDS,
    CLIENT_KALSHI_NBA_ODDS,
    CLIENT_KALSHI_NFL_ODDS,
    CLIENT_KALSHI_NHL_ODDS,
    CLIENT_KALSHI_TENNIS_ODDS,
    KALSHI_CBB_BAR_FIELD_NAMES,
    KALSHI_CBB_EVENT_FIELD_NAMES,
    KALSHI_CBB_GAME_SERIES,
    KALSHI_CBB_ODDS_CLI_NAME,
    KALSHI_CBB_ODDS_FIELD_NAMES,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
)
from rivus.adapters.kalshi.market_data.nba_odds_source import SOURCE as NBA_SOURCE
from rivus.adapters.kalshi.market_data.nfl_odds_source import SOURCE as NFL_SOURCE
from rivus.adapters.kalshi.market_data.nhl_odds_source import SOURCE as NHL_SOURCE
from rivus.adapters.kalshi.market_data.sports_matcher import (
    index_cbb_events,
    match_cbb_game,
    match_cbb_game_in_events,
    parse_polymarket_cbb_slug,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import KalshiSportsOddsPorts
from rivus.adapters.kalshi.market_data.tennis_odds_source import SOURCE as TENNIS_SOURCE
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCbbMatchQuery,
    KalshiCutoff,
    KalshiMarketStatus,
    KalshiMarketSummary,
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
_CUTOFF = KalshiCutoff(market_settled_ts=datetime(2026, 11, 2, 0, 0, tzinfo=UTC))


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
            CBB_SOURCE.client: CBB_SOURCE,
            TENNIS_SOURCE.client: TENNIS_SOURCE,
        },
    )
    yield


def _market(
    ticker: str,
    event_ticker: str,
    yes_sub_title: str,
    *,
    series_ticker: str = KALSHI_CBB_GAME_SERIES,
    close_time: datetime | None = None,
) -> KalshiMarketSummary:
    return KalshiMarketSummary(
        ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        status=(
            KalshiMarketStatus.FINALIZED if close_time is not None else KalshiMarketStatus.ACTIVE
        ),
        volume=1_000_000.0,
        open_time=None,
        close_time=close_time,
        expected_expiration_time=None,
        settlement_ts=close_time,
        yes_sub_title=yes_sub_title,
        title=f"{yes_sub_title} wins",
        is_historical=close_time is not None and close_time < _CUTOFF.market_settled_ts,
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


def test_cbb_slug_parser_handles_2_to_7_char_tokens_and_rejects_invalid() -> None:
    parsed = parse_polymarket_cbb_slug("polymarket_sports:cbb-sc-sflorid-2026-11-24")
    assert parsed.slug == "cbb-sc-sflorid-2026-11-24"
    assert parsed.away_slug_token == "sc"
    assert parsed.home_slug_token == "sflorid"
    assert parsed.game_date == date(2026, 11, 24)

    for bad in ("nba-bos-nyk-2026-03-19", "cbb-duke-duke-2026-03-19", "cbb-bad-slug"):
        with pytest.raises(ValueError):
            parse_polymarket_cbb_slug(bad)


def test_cbb_matcher_hyphenated_tickers_13_collision_codes_and_excluded_series() -> None:
    # Hyphenated Kalshi event tickers: L-IL, L-MD, NVU-J.
    hyphen_markets = (
        _market(
            "KXNCAAMBGAME-25NOV03CLEVL-IL-L-IL",
            "KXNCAAMBGAME-25NOV03CLEVL-IL",
            "Loyola Chicago",
            close_time=datetime(2025, 11, 4, 3, 0, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-25NOV03CLEVL-IL-CLEV",
            "KXNCAAMBGAME-25NOV03CLEVL-IL",
            "Cleveland St.",
            close_time=datetime(2025, 11, 4, 3, 0, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-25NOV19L-MDDUQ-L-MD",
            "KXNCAAMBGAME-25NOV19L-MDDUQ",
            "Loyola Maryland",
            close_time=datetime(2025, 11, 20, 2, 0, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-25NOV19L-MDDUQ-DUQ",
            "KXNCAAMBGAME-25NOV19L-MDDUQ",
            "Duquesne",
            close_time=datetime(2025, 11, 20, 2, 0, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-25DEC12NVU-JSTNH-NVU-J",
            "KXNCAAMBGAME-25DEC12NVU-JSTNH",
            "Vermont State Johnson",
            close_time=datetime(2025, 12, 13, 2, 0, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-25DEC12NVU-JSTNH-STNH",
            "KXNCAAMBGAME-25DEC12NVU-JSTNH",
            "Stonehill",
            close_time=datetime(2025, 12, 13, 2, 0, tzinfo=UTC),
        ),
    )
    m_lchi = match_cbb_game(
        KalshiCbbMatchQuery(
            slug="cbb-clevst-loychi-2025-11-03",
            home_school="Loyola Chicago",
            away_school="Cleveland State",
            kickoff_utc=datetime(2025, 11, 4, 0, 0, tzinfo=UTC),
        ),
        hyphen_markets,
        _CUTOFF,
    )
    assert m_lchi is not None
    assert m_lchi.home_ticker == "KXNCAAMBGAME-25NOV03CLEVL-IL-L-IL"
    assert m_lchi.is_historical is True

    m_lmd = match_cbb_game(
        KalshiCbbMatchQuery(
            slug="cbb-loymd-duq-2025-11-19",
            home_school="Duquesne",
            away_school="Loyola Maryland",
            kickoff_utc=datetime(2025, 11, 19, 23, 0, tzinfo=UTC),
        ),
        hyphen_markets,
        _CUTOFF,
    )
    assert m_lmd is not None
    assert m_lmd.away_ticker == "KXNCAAMBGAME-25NOV19L-MDDUQ-L-MD"

    m_nvuj = match_cbb_game(
        KalshiCbbMatchQuery(
            slug="cbb-nvuj-stonehl-2025-12-12",
            home_school="Stonehill",
            away_school="Vermont State Johnson",
            kickoff_utc=datetime(2025, 12, 12, 23, 0, tzinfo=UTC),
        ),
        hyphen_markets,
        _CUTOFF,
    )
    assert m_nvuj is not None
    assert m_nvuj.home_ticker == "KXNCAAMBGAME-25DEC12NVU-JSTNH-STNH"

    # All 13 colliding Kalshi team codes + Miami/Loyola/Texas A&M disambiguation.
    collision_pairs = (
        ("CSU", "Colorado St.", "San Jose St."),
        ("CSU", "Cleveland St.", "Oakland"),
        ("EWU", "Eastern Washington", "Montana"),
        ("LAS", "La Salle", "Saint Joseph's"),
        ("MONT", "Montana", "Weber St."),
        ("OAK", "Oakland", "Detroit Mercy"),
        ("SJU", "St. John's", "UConn"),
        ("SJU", "Saint John's (MN)", "St. Thomas (MN)"),
        ("SLU", "Saint Louis", "Dayton"),
        ("SLU", "Saint Leo", "South Florida"),
        ("WCU", "Western Carolina", "Furman"),
        ("CC", "Coastal Carolina", "Appalachian St."),
        ("MC", "Manhattan", "Iona"),
        ("TC", "Texas Christian", "Texas"),
        ("NCST", "NC State", "North Carolina"),
        ("BRST", "Bryant", "UAlbany"),
        ("MIA", "Miami (FL)", "Duke"),
        ("MIAOH", "Miami (OH)", "Kent St."),
        ("TAMU", "Texas A&M", "Texas A&M-Corpus Christi"),
    )
    slate_close = datetime(2026, 2, 14, 22, 0, tzinfo=UTC)
    slate_kickoff = datetime(2026, 2, 14, 19, 0, tzinfo=UTC)
    collision_markets: list[KalshiMarketSummary] = []
    for idx, (code, home, away) in enumerate(collision_pairs):
        ev = f"KXNCAAMBGAME-26FEB14{code}OPP{idx}"
        collision_markets.append(_market(f"{ev}-{code}", ev, home, close_time=slate_close))
        collision_markets.append(_market(f"{ev}-OPP{idx}", ev, away, close_time=slate_close))

    events = index_cbb_events(collision_markets)
    # St. John's vs UConn resolves strictly to the SJU St. John's event, never Saint John's (MN).
    sju_match = match_cbb_game_in_events(
        KalshiCbbMatchQuery(
            "cbb-uconn-stjns-2026-02-14", "St. John's", "Connecticut", slate_kickoff
        ),
        events,
        _CUTOFF,
    )
    assert sju_match is not None and sju_match.event_ticker == "KXNCAAMBGAME-26FEB14SJUOPP6"
    # Saint Louis vs Dayton never collides with Saint Leo.
    slu_match = match_cbb_game_in_events(
        KalshiCbbMatchQuery("cbb-day-slu-2026-02-14", "Saint Louis", "Dayton", slate_kickoff),
        events,
        _CUTOFF,
    )
    assert slu_match is not None and slu_match.event_ticker == "KXNCAAMBGAME-26FEB14SLUOPP8"
    # Miami (ESPN "Miami") binds strictly to Miami (FL), never Miami (OH).
    mia_fl = match_cbb_game_in_events(
        KalshiCbbMatchQuery("cbb-duke-mia-2026-02-14", "Miami", "Duke", slate_kickoff),
        events,
        _CUTOFF,
    )
    assert mia_fl is not None and mia_fl.event_ticker == "KXNCAAMBGAME-26FEB14MIAOPP16"
    mia_oh = match_cbb_game_in_events(
        KalshiCbbMatchQuery("cbb-kent-miaoh-2026-02-14", "Miami (OH)", "Kent State", slate_kickoff),
        events,
        _CUTOFF,
    )
    assert mia_oh is not None and mia_oh.event_ticker == "KXNCAAMBGAME-26FEB14MIAOHOPP17"
    # Texas A&M vs Texas A&M-Corpus Christi kept distinct.
    tamu = match_cbb_game_in_events(
        KalshiCbbMatchQuery(
            "cbb-tamcc-tamu-2026-02-14", "Texas A&M", "Texas A&M-Corpus Christi", slate_kickoff
        ),
        events,
        _CUTOFF,
    )
    assert tamu is not None and tamu.home_ticker == "KXNCAAMBGAME-26FEB14TAMUOPP18-TAMU"

    # Excluded non-game/other series (KXMARMAD, KXNCAAMBSPREAD, KXNCAAMBTOTAL, KXNCAAWBGAME).
    excluded_markets = tuple(
        m
        for series in ("KXMARMAD", "KXNCAAMBSPREAD", "KXNCAAMBTOTAL", "KXNCAAWBGAME")
        for m in (
            _market(
                f"{series}-26MAR19SIEDUK-DUK",
                f"{series}-26MAR19SIEDUK",
                "Duke",
                series_ticker=series,
                close_time=datetime(2026, 3, 19, 21, 0, tzinfo=UTC),
            ),
            _market(
                f"{series}-26MAR19SIEDUK-SIE",
                f"{series}-26MAR19SIEDUK",
                "Siena",
                series_ticker=series,
                close_time=datetime(2026, 3, 19, 21, 0, tzinfo=UTC),
            ),
        )
    )
    assert index_cbb_events(excluded_markets) == {}
    assert (
        match_cbb_game(
            KalshiCbbMatchQuery(
                "cbb-siena-duke-2026-03-19",
                "Duke",
                "Siena",
                datetime(2026, 3, 19, 18, 0, tzinfo=UTC),
            ),
            excluded_markets,
            _CUTOFF,
        )
        is None
    )

    # Ambiguous duplicate events on same date + same close time strictly return None.
    tied_close = datetime(2026, 3, 19, 21, 0, tzinfo=UTC)
    tied = (
        _market(
            "KXNCAAMBGAME-26MAR19SIEDUK-DUK",
            "KXNCAAMBGAME-26MAR19SIEDUK",
            "Duke",
            close_time=tied_close,
        ),
        _market(
            "KXNCAAMBGAME-26MAR19SIEDUK-SIE",
            "KXNCAAMBGAME-26MAR19SIEDUK",
            "Siena",
            close_time=tied_close,
        ),
        _market(
            "KXNCAAMBGAME-26MAR19DUKSIE-DUK",
            "KXNCAAMBGAME-26MAR19DUKSIE",
            "Duke",
            close_time=tied_close,
        ),
        _market(
            "KXNCAAMBGAME-26MAR19DUKSIE-SIE",
            "KXNCAAMBGAME-26MAR19DUKSIE",
            "Siena",
            close_time=tied_close,
        ),
    )
    assert (
        match_cbb_game(
            KalshiCbbMatchQuery(
                "cbb-siena-duke-2026-03-19",
                "Duke",
                "Siena",
                datetime(2026, 3, 19, 18, 0, tzinfo=UTC),
            ),
            tied,
            _CUTOFF,
        )
        is None
    )


def test_cbb_source_manifest_5sport_coexistence_and_field_parity() -> None:
    all_sources = (NFL_SOURCE, NBA_SOURCE, NHL_SOURCE, CBB_SOURCE, TENNIS_SOURCE)
    indexed = source_registry.index_ingestion_sources(all_sources)
    assert set(indexed) == {
        CLIENT_KALSHI_NFL_ODDS,
        CLIENT_KALSHI_NBA_ODDS,
        CLIENT_KALSHI_NHL_ODDS,
        CLIENT_KALSHI_CBB_ODDS,
        CLIENT_KALSHI_TENNIS_ODDS,
    }
    assert CBB_SOURCE.client == CLIENT_KALSHI_CBB_ODDS
    assert CBB_SOURCE.cli_name == KALSHI_CBB_ODDS_CLI_NAME
    assert CBB_SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert CBB_SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert CBB_SOURCE.owned_scope == ("cbb",)
    assert CBB_SOURCE.credentials == ()
    assert CBB_SOURCE.dry_run_backfill is True
    assert CBB_SOURCE.always_dry_run_manual is True
    assert CBB_SOURCE.lists_own_instruments is True

    defs = kalshi_cbb_odds_field_definitions()
    assert tuple(d.name for d in defs) == KALSHI_CBB_ODDS_FIELD_NAMES
    assert len(defs) == 8
    defs_by_name = {d.name: d for d in defs}
    for name in KALSHI_CBB_BAR_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.BAR
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
    assert defs_by_name[KALSHI_HOME_VOLUME].alignment_policy is AlignmentPolicy.LAST_IN_GRID
    for name in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK, KALSHI_HOME_OPEN_INTEREST):
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
    for name in KALSHI_CBB_EVENT_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.EVENT
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
        assert name in EVENT_FIELD_MAX_AGE_DAYS

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    register_definitions(catalog, list(defs))
    resolved = resolve_instruments_by_source(
        all_sources,
        CoverageDeclaration(
            asset_classes=frozenset({AssetClass.US_EQUITY}), as_of=date(2026, 12, 22)
        ),
        CatalogInstrumentSnapshot(lister=lambda _ac: (), mark_lister=lambda: ()),
    )
    assert resolved[CLIENT_KALSHI_CBB_ODDS] == ("cbb",)


def _make_cbb_discovery_get(games: list[dict[str, str]]) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470", "primaryTagId": 101178}]
        if url.endswith("/events"):
            assert params.get("series_id") == "10470"
            if int(params.get("offset", "0")) > 0:
                return []
            return [
                {
                    "slug": g["slug"],
                    "teams": [{"name": g["gamma_away"]}, {"name": g["gamma_home"]}],
                    "endDate": g["kickoff_iso"],
                }
                for g in games
            ]
        if url.endswith("/basketball/mens-college-basketball/scoreboard"):
            assert params.get("groups") == "50"
            assert params.get("limit") == "500"
            dates_param = params.get("dates", "")
            events: list[JsonValue] = []
            for g in games:
                g_day = g["kickoff_iso"][:10].replace("-", "")
                if g_day == dates_param:
                    events.append(
                        {
                            "id": g["event_id"],
                            "date": g["kickoff_iso"],
                            "status": {
                                "type": {"state": g["state"], "completed": g["state"] == "post"}
                            },
                            "competitions": [
                                {
                                    "competitors": [
                                        {
                                            "homeAway": "home",
                                            "team": {
                                                "displayName": g["espn_home"],
                                                "location": g["home_school"],
                                            },
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {
                                                "displayName": g["espn_away"],
                                                "location": g["away_school"],
                                            },
                                        },
                                    ]
                                }
                            ],
                        }
                    )
            return {"events": events}
        raise AssertionError(f"unexpected URL {url}")

    return get_json


def test_cbb_job_dry_run_execute_idempotent_orientation_rejection_and_offseason(
    tmp_path: Path,
) -> None:
    tipoff = datetime(2026, 3, 19, 18, 0, tzinfo=UTC)
    now_after = datetime(2026, 3, 20, 12, 0, tzinfo=UTC)
    games = [
        {
            "slug": "cbb-siena-duke-2026-03-19",
            "event_id": "999100009",
            "gamma_home": "Duke Blue Devils",
            "gamma_away": "Siena Saints",
            "espn_home": "Duke Blue Devils",
            "espn_away": "Siena Saints",
            "home_school": "Duke",
            "away_school": "Siena",
            "kickoff_iso": "2026-03-19T18:00:00Z",
            "state": "post",
        },
        {
            "slug": "cbb-albany-uconn-2026-03-19",
            "event_id": "999200001",
            "gamma_home": "Connecticut Huskies",
            "gamma_away": "Albany Great Danes",
            "espn_home": "UConn Huskies",
            "espn_away": "UAlbany Great Danes",
            "home_school": "UConn",
            "away_school": "University at Albany",
            "kickoff_iso": "2026-03-19T19:00:00Z",
            "state": "post",
        },
    ]
    markets = (
        _market(
            "KXNCAAMBGAME-26MAR19SIEDUK-DUK",
            "KXNCAAMBGAME-26MAR19SIEDUK",
            "Duke",
            close_time=datetime(2026, 3, 19, 20, 30, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-26MAR19SIEDUK-SIE",
            "KXNCAAMBGAME-26MAR19SIEDUK",
            "Siena",
            close_time=datetime(2026, 3, 19, 20, 30, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-26MAR19ALBUCO-UCO",
            "KXNCAAMBGAME-26MAR19ALBUCO",
            "UConn",
            close_time=datetime(2026, 3, 19, 21, 30, tzinfo=UTC),
        ),
        _market(
            "KXNCAAMBGAME-26MAR19ALBUCO-ALB",
            "KXNCAAMBGAME-26MAR19ALBUCO",
            "UAlbany",
            close_time=datetime(2026, 3, 19, 21, 30, tzinfo=UTC),
        ),
    )
    candles_by_ticker = {
        "KXNCAAMBGAME-26MAR19SIEDUK-DUK": (
            _candle(tipoff - timedelta(minutes=30), 0.91, 0.93),
            _candle(tipoff - timedelta(minutes=10), 0.92, 0.94),
            _candle(tipoff - timedelta(minutes=2), 0.93, 0.95),
        ),
        "KXNCAAMBGAME-26MAR19SIEDUK-SIE": (
            _candle(tipoff - timedelta(minutes=30), 0.07, 0.09),
            _candle(tipoff - timedelta(minutes=10), 0.06, 0.08),
            _candle(tipoff - timedelta(minutes=2), 0.05, 0.07),
        ),
        # Corrupt pair_sum (~1.40, exceeding KALSHI_PAIR_SUM_TOLERANCE=0.08) -> orientation reject.
        "KXNCAAMBGAME-26MAR19ALBUCO-UCO": (
            _candle(tipoff + timedelta(minutes=30), 0.70, 0.72),
            _candle(tipoff + timedelta(minutes=40), 0.70, 0.72),
            _candle(tipoff + timedelta(minutes=50), 0.70, 0.72),
        ),
        "KXNCAAMBGAME-26MAR19ALBUCO-ALB": (
            _candle(tipoff + timedelta(minutes=30), 0.68, 0.70),
            _candle(tipoff + timedelta(minutes=40), 0.68, 0.70),
            _candle(tipoff + timedelta(minutes=50), 0.68, 0.70),
        ),
    }

    ports = KalshiSportsOddsPorts(
        get_json=_make_cbb_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: markets if s == KALSHI_CBB_GAME_SERIES else (),
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: now_after,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_cbb_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["cbb"],
        start=date(2026, 3, 19),
        end=date(2026, 3, 19),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry_events: list[dict[str, object]] = []
    dry_res = run_kalshi_cbb_odds_job(scope=scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 2
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "kalshi_cbb_odds_dry_run"

    exec_res = run_kalshi_cbb_odds_job(scope=scope, dry_run=False, ports=ports)
    inst_duke = "polymarket_sports:cbb-siena-duke-2026-03-19"
    inst_uconn = "polymarket_sports:cbb-albany-uconn-2026-03-19"
    assert exec_res.games_ingested == (inst_duke,)
    assert exec_res.games_orientation_rejected == (inst_uconn,)
    assert exec_res.observations_written == 3 * 5 + 3
    for field_name in KALSHI_CBB_ODDS_FIELD_NAMES:
        row = catalog.get_availability(field_name, inst_duke, CLIENT_KALSHI_CBB_ODDS)
        assert row is not None and row.status is AvailabilityStatus.CACHED
    assert_allclose(
        [o.value for o in store.read_stored(inst_duke, KALSHI_PREGAME_T30M_HOME_PROB)], [0.92]
    )
    assert_allclose(
        [o.value for o in store.read_stored(inst_duke, KALSHI_PREGAME_T10M_HOME_PROB)], [0.93]
    )
    assert_allclose(
        [o.value for o in store.read_stored(inst_duke, KALSHI_PREGAME_T2M_HOME_PROB)], [0.94]
    )

    # 1m BarGrid PIT alignment check.
    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    assert math.isnan(
        store.read_aligned(
            inst_duke, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid_1m, tipoff - timedelta(minutes=3)
        )[0]
    )
    assert_allclose(
        store.read_aligned(
            inst_duke, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid_1m, tipoff - timedelta(minutes=2)
        )[0],
        0.94,
    )

    # Idempotent re-run does not duplicate stored observations.
    rerun = run_kalshi_cbb_odds_job(scope=scope, dry_run=False, ports=ports)
    assert rerun.games_ingested == (inst_duke,)
    assert len(store.read_stored(inst_duke, KALSHI_HOME_MID)) == 3

    # Non-CBB instrument fails loudly.
    bad_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["cwbb"],
        start=date(2026, 3, 19),
        end=date(2026, 3, 19),
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_kalshi_cbb_odds_job(scope=bad_scope, dry_run=False, ports=ports)

    # Offseason zero-game blackout immunity: writes zero UNAVAILABLE rows.
    empty_ports = KalshiSportsOddsPorts(
        get_json=_make_cbb_discovery_get([]),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda _s: (),
        fetch_candlesticks=lambda _q: (),
        now=lambda: datetime(2026, 7, 15, 12, 0, tzinfo=UTC),
    )
    empty_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["cbb"],
        start=date(2026, 7, 8),
        end=date(2026, 7, 15),
    )
    empty_res = run_kalshi_cbb_odds_job(scope=empty_scope, dry_run=False, ports=empty_ports)
    assert empty_res.targets_discovered == 0
    assert empty_res.observations_written == 0
    for field_name in KALSHI_CBB_ODDS_FIELD_NAMES:
        assert catalog.get_availability(field_name, "cbb", CLIENT_KALSHI_CBB_ODDS) is None
