"""Unit, PIT, orientation, 15s BarGrid, coexistence, and FieldStore job tests for Kalshi NBA."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NBA_ODDS,
    CLIENT_KALSHI_NFL_ODDS,
    ESPN_NBA_TEAM_NAME_TO_CODE,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_NBA_BAR_FIELD_NAMES,
    KALSHI_NBA_CUP_SERIES,
    KALSHI_NBA_EVENT_FIELD_NAMES,
    KALSHI_NBA_GAME_SERIES,
    KALSHI_NBA_ODDS_CLI_NAME,
    KALSHI_NBA_ODDS_FIELD_NAMES,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
    POLYMARKET_NBA_TEAM_CODES,
)
from rivus.adapters.kalshi.market_data.errors import KalshiOrientationError
from rivus.adapters.kalshi.market_data.nba_odds_job import run_kalshi_nba_odds_job
from rivus.adapters.kalshi.market_data.nba_odds_source import (
    SOURCE as NBA_SOURCE,
)
from rivus.adapters.kalshi.market_data.nba_odds_source import (
    kalshi_nba_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.nfl_odds_source import (
    SOURCE as NFL_SOURCE,
)
from rivus.adapters.kalshi.market_data.nfl_odds_source import (
    kalshi_nfl_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    match_nba_game,
    normalize_kalshi_nba_team,
    parse_polymarket_nba_slug,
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
from rivus.adapters.polymarket.game_markets.nba_teams import match_tricode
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
_CUTOFF = KalshiCutoff(market_settled_ts=datetime(2026, 10, 15, 0, 0, tzinfo=UTC))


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
        {**existing, NFL_SOURCE.client: NFL_SOURCE, NBA_SOURCE.client: NBA_SOURCE},
    )
    yield


def _market(
    ticker: str,
    event_ticker: str,
    *,
    series_ticker: str = KALSHI_NBA_GAME_SERIES,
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


def test_nba_30_team_codes_aliases_and_espn_name_cross_check() -> None:
    assert len(POLYMARKET_NBA_TEAM_CODES) == 30
    assert set(ESPN_NBA_TEAM_NAME_TO_CODE.values()) == POLYMARKET_NBA_TEAM_CODES
    for raw_name, expected_code in ESPN_NBA_TEAM_NAME_TO_CODE.items():
        matched = match_tricode(raw_name)
        assert matched.team_id is not None
        assert matched.team_id.lower() == expected_code

    assert normalize_kalshi_nba_team("GS") == "gsw"
    assert normalize_kalshi_nba_team("NO") == "nop"
    assert normalize_kalshi_nba_team("NY") == "nyk"
    assert normalize_kalshi_nba_team("SA") == "sas"
    assert normalize_kalshi_nba_team("UTAH") == "uta"
    assert normalize_kalshi_nba_team("WSH") == "was"
    assert normalize_kalshi_nba_team("PHO") == "phx"
    assert normalize_kalshi_nba_team("BRK") == "bkn"
    assert normalize_kalshi_nba_team("GSW") == "gsw"

    parsed = parse_polymarket_nba_slug("polymarket_sports:nba-gsw-por-2025-12-14")
    assert parsed.slug == "nba-gsw-por-2025-12-14"
    assert parsed.away_team == "gsw"
    assert parsed.home_team == "por"
    assert parsed.game_date == date(2025, 12, 14)

    verify_espn_home_team(
        "por",
        "Trail Blazers",
        parsed.slug,
        team_name_to_code=ESPN_NBA_TEAM_NAME_TO_CODE,
        league_label="NBA",
    )
    with pytest.raises(KalshiOrientationError, match="home-team orientation mismatch"):
        verify_espn_home_team(
            "por",
            "Warriors",
            parsed.slug,
            team_name_to_code=ESPN_NBA_TEAM_NAME_TO_CODE,
            league_label="NBA",
        )


def test_nba_matcher_date_lag_back_to_back_postponed_and_exhibition_guard() -> None:
    markets = (
        # Collision 1: postponed GSW@MIN Jan 24 -> played Jan 25, plus Jan 26 rematch
        replace(
            _market(
                "KXNBAGAME-26JAN24GSWMIN-GSW",
                "KXNBAGAME-26JAN24GSWMIN",
                volume=3_600_000.0,
                close_time=datetime(2026, 1, 26, 1, 1, tzinfo=UTC),
            ),
            expected_expiration_time=datetime(2026, 1, 25, 1, 30, tzinfo=UTC),
        ),
        replace(
            _market(
                "KXNBAGAME-26JAN24GSWMIN-MIN",
                "KXNBAGAME-26JAN24GSWMIN",
                volume=4_000_000.0,
                close_time=datetime(2026, 1, 26, 1, 1, tzinfo=UTC),
            ),
            expected_expiration_time=datetime(2026, 1, 25, 1, 30, tzinfo=UTC),
        ),
        replace(
            _market(
                "KXNBAGAME-26JAN26GSWMIN-GSW",
                "KXNBAGAME-26JAN26GSWMIN",
                volume=6_900_000.0,
                close_time=datetime(2026, 1, 27, 5, 5, tzinfo=UTC),
            ),
            expected_expiration_time=datetime(2026, 1, 27, 5, 30, tzinfo=UTC),
        ),
        replace(
            _market(
                "KXNBAGAME-26JAN26GSWMIN-MIN",
                "KXNBAGAME-26JAN26GSWMIN",
                volume=3_500_000.0,
                close_time=datetime(2026, 1, 27, 5, 5, tzinfo=UTC),
            ),
            expected_expiration_time=datetime(2026, 1, 27, 5, 30, tzinfo=UTC),
        ),
        # Collision 2: Oct 31 ET NYK@CHI (UTC slug 2025-11-01) vs Nov 2 ET CHI@NYK
        _market(
            "KXNBAGAME-25OCT31NYKCHI-CHI",
            "KXNBAGAME-25OCT31NYKCHI",
            volume=3_400_000.0,
            close_time=datetime(2025, 11, 1, 2, 50, tzinfo=UTC),
        ),
        _market(
            "KXNBAGAME-25OCT31NYKCHI-NYK",
            "KXNBAGAME-25OCT31NYKCHI",
            volume=3_000_000.0,
            close_time=datetime(2025, 11, 1, 2, 50, tzinfo=UTC),
        ),
        _market(
            "KXNBAGAME-25NOV02CHINYK-CHI",
            "KXNBAGAME-25NOV02CHINYK",
            volume=3_600_000.0,
            close_time=datetime(2025, 11, 3, 2, 40, tzinfo=UTC),
        ),
        _market(
            "KXNBAGAME-25NOV02CHINYK-NYK",
            "KXNBAGAME-25NOV02CHINYK",
            volume=1_300_000.0,
            close_time=datetime(2025, 11, 3, 2, 40, tzinfo=UTC),
        ),
        # Active upcoming market: close_time is +2d buffer, expected_expiration_time is tip+3h
        replace(
            _market(
                "KXNBAGAME-26DEC16CLEORL-ORL",
                "KXNBAGAME-26DEC16CLEORL",
                volume=250.0,
                close_time=datetime(2026, 12, 19, 0, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 17, 3, 0, tzinfo=UTC),
            is_historical=False,
        ),
        replace(
            _market(
                "KXNBAGAME-26DEC16CLEORL-CLE",
                "KXNBAGAME-26DEC16CLEORL",
                volume=150.0,
                close_time=datetime(2026, 12, 19, 0, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 17, 3, 0, tzinfo=UTC),
            is_historical=False,
        ),
        # Non-NBA exhibition opponent suffix (GUA/LIO) ignored cleanly
        _market(
            "KXNBAGAME-25OCT06GUASAS-GUA",
            "KXNBAGAME-25OCT06GUASAS",
            volume=10_000.0,
        ),
        _market(
            "KXNBAGAME-25OCT06GUASAS-SAS",
            "KXNBAGAME-25OCT06GUASAS",
            volume=10_000.0,
        ),
    )

    # Postponed Jan 25 game MUST pick 26JAN24GSWMIN (close +2.5h), NOT higher-vol 26JAN26GSWMIN
    postponed = match_nba_game(
        "nba-gsw-min-2026-01-25",
        markets,
        _CUTOFF,
        espn_home_name="Timberwolves",
        kickoff_utc=datetime(2026, 1, 25, 22, 30, tzinfo=UTC),
    )
    assert postponed is not None
    assert postponed.event_ticker == "KXNBAGAME-26JAN24GSWMIN"
    assert postponed.home_ticker == "KXNBAGAME-26JAN24GSWMIN-MIN"
    assert postponed.away_ticker == "KXNBAGAME-26JAN24GSWMIN-GSW"

    # UTC-shifted slug 2025-11-01 MUST pick 25OCT31NYKCHI, NOT 25NOV02CHINYK
    utc_lag = match_nba_game(
        "nba-nyk-chi-2025-11-01",
        markets,
        _CUTOFF,
        espn_home_name="Bulls",
        kickoff_utc=datetime(2025, 11, 1, 0, 0, tzinfo=UTC),
    )
    assert utc_lag is not None
    assert utc_lag.event_ticker == "KXNBAGAME-25OCT31NYKCHI"
    assert utc_lag.home_ticker == "KXNBAGAME-25OCT31NYKCHI-CHI"
    assert utc_lag.away_ticker == "KXNBAGAME-25OCT31NYKCHI-NYK"

    # Active upcoming game uses expected_expiration_time (not +2d buffer close_time)
    upcoming = match_nba_game(
        "nba-cle-orl-2026-12-16",
        markets,
        _CUTOFF,
        espn_home_name="Magic",
        kickoff_utc=datetime(2026, 12, 17, 0, 0, tzinfo=UTC),
    )
    assert upcoming is not None
    assert upcoming.event_ticker == "KXNBAGAME-26DEC16CLEORL"
    assert upcoming.home_ticker == "KXNBAGAME-26DEC16CLEORL-ORL"
    assert upcoming.is_historical is False

    # Active back-to-back guard: out-of-bounds expected_expiration_time MUST reject even when
    # the active contract's multi-day buffer close_time falls inside the next day's window.
    b2b_active = (
        replace(
            _market(
                "KXNBAGAME-26DEC16CLEORL-ORL",
                "KXNBAGAME-26DEC16CLEORL",
                volume=500_000.0,
                close_time=datetime(2026, 12, 18, 15, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 17, 3, 0, tzinfo=UTC),
            is_historical=False,
        ),
        replace(
            _market(
                "KXNBAGAME-26DEC16CLEORL-CLE",
                "KXNBAGAME-26DEC16CLEORL",
                volume=400_000.0,
                close_time=datetime(2026, 12, 18, 15, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 17, 3, 0, tzinfo=UTC),
            is_historical=False,
        ),
    )
    assert (
        match_nba_game(
            "nba-cle-orl-2026-12-17",
            b2b_active,
            _CUTOFF,
            espn_home_name="Magic",
            kickoff_utc=datetime(2026, 12, 18, 0, 0, tzinfo=UTC),
        )
        is None
    )


def test_nba_cup_fallback_matches_final_and_rejects_eliminated_pairs() -> None:
    cup_close = datetime(2025, 12, 17, 4, 0, tzinfo=UTC)
    cup_markets = (
        # Cup finalists: both markets close at the same instant
        _market(
            "KXNBACUP-25-NYK",
            "KXNBACUP-25",
            series_ticker=KALSHI_NBA_CUP_SERIES[0],
            volume=9_000_000.0,
            close_time=cup_close,
        ),
        _market(
            "KXNBACUP-25-SAS",
            "KXNBACUP-25",
            series_ticker=KALSHI_NBA_CUP_SERIES[0],
            volume=13_000_000.0,
            close_time=cup_close,
        ),
        # 2026 Cup where NYK & SAS were eliminated 14 days apart -> MUST NOT match!
        replace(
            _market(
                "KXNBACUP-26-NYK",
                "KXNBACUP-26",
                series_ticker=KALSHI_NBA_CUP_SERIES[0],
                volume=50_000.0,
                close_time=datetime(2026, 11, 28, 5, 0, tzinfo=UTC),
            ),
            is_historical=False,
        ),
        replace(
            _market(
                "KXNBACUP-26-SAS",
                "KXNBACUP-26",
                series_ticker=KALSHI_NBA_CUP_SERIES[0],
                volume=350_000.0,
                close_time=datetime(2026, 12, 12, 3, 0, tzinfo=UTC),
            ),
            is_historical=False,
        ),
    )

    cup_final = match_nba_game(
        "nba-sas-nyk-2025-12-16",
        cup_markets,
        _CUTOFF,
        espn_home_name="Knicks",
        kickoff_utc=datetime(2025, 12, 17, 1, 30, tzinfo=UTC),
    )
    assert cup_final is not None
    assert cup_final.series_ticker == "KXNBACUP"
    assert cup_final.event_ticker == "KXNBACUP-25"
    assert cup_final.home_ticker == "KXNBACUP-25-NYK"
    assert cup_final.away_ticker == "KXNBACUP-25-SAS"
    assert cup_final.is_historical is True

    # Regular-season game in Nov 2025 or mismatched 2026 elimination closes MUST NOT match KXNBACUP
    assert match_nba_game("nba-sas-nyk-2025-11-10", cup_markets, _CUTOFF) is None
    assert match_nba_game("nba-sas-nyk-2026-12-12", cup_markets, _CUTOFF) is None


def test_nba_15s_bar_grid_alignment_strict_pit_and_zero_4x_volume_duplication(
    tmp_path: Path,
) -> None:
    """Prove 1m Kalshi NBA BAR + pre-tipoff EVENT series align onto 15s nba-gm-15s-verify bars
    with strict PIT (zero lookahead), NaN break on missing/crossed minutes, FFILL quote/OI carry
    across :00/:15/:30/:45, and zero 4x volume duplication via LAST_IN_GRID."""
    tipoff = datetime(2025, 12, 17, 1, 30, tzinfo=UTC)
    t30 = tipoff - timedelta(minutes=30)
    t10 = tipoff - timedelta(minutes=10)
    t2 = tipoff - timedelta(minutes=2)
    m0 = tipoff + timedelta(minutes=1)  # 01:31:00Z valid quote
    m1 = tipoff + timedelta(minutes=2)  # 01:32:00Z missing ask -> NaN break
    m2 = tipoff + timedelta(minutes=3)  # 01:33:00Z crossed quote -> NaN break
    m3 = tipoff + timedelta(minutes=4)  # 01:34:00Z valid quote resumes

    home_candles = (
        _candle(t30, 0.55, 0.56, volume=327.0, open_interest=540_100.0),
        _candle(t30 + timedelta(seconds=1), 0.70, 0.72, volume=10.0, open_interest=540_110.0),
        _candle(t10, 0.57, 0.59, volume=410.0, open_interest=545_000.0),
        _candle(t2, 0.58, 0.60, volume=520.0, open_interest=550_000.0),
        _candle(m0, 0.60, 0.62, volume=800.0, open_interest=560_000.0),
        _candle(m1, 0.61, None, volume=120.0, open_interest=560_100.0),
        _candle(m2, 0.65, 0.63, volume=90.0, open_interest=560_200.0),
        _candle(m3, 0.64, 0.66, volume=950.0, open_interest=565_000.0),
    )
    away_candles = (
        _candle(t30, 0.44, 0.45),
        _candle(t10, 0.41, 0.43),
        _candle(t2, 0.40, 0.42),
        _candle(m0, 0.38, 0.40),
        _candle(m3, 0.34, 0.36),
    )

    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nba-sas-nyk-2025-12-16",
            home_ticker="KXNBACUP-25-NYK",
            away_ticker="KXNBACUP-25-SAS",
            kickoff_utc=tipoff,
            now_utc=tipoff + timedelta(hours=4),
        ),
        home_candles=home_candles,
        away_candles=away_candles,
    )
    assert series.bars_skipped_invalid_quote == 2
    assert series.pair_sum_median_error is not None
    assert_allclose(series.pair_sum_median_error, 0.0, atol=1e-9)

    store = FieldStore(
        {d.name: d for d in kalshi_nba_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nba-sas-nyk-2025-12-16"
    for field_name, rows in series.observations_by_field.items():
        if rows:
            store.append_many(inst, field_name, rows)

    grid_15s = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)

    # Pre-tipoff EVENT snapshots: strict PIT (NaN at snapshot_ts - 15s, exact value at snapshot_ts)
    for field_name, snap_ts, expected in (
        (KALSHI_PREGAME_T30M_HOME_PROB, t30, 0.555),
        (KALSHI_PREGAME_T10M_HOME_PROB, t10, 0.58),
        (KALSHI_PREGAME_T2M_HOME_PROB, t2, 0.59),
    ):
        assert math.isnan(
            store.read_aligned(inst, field_name, 1, grid_15s, snap_ts - timedelta(seconds=15))[0]
        )
        assert_allclose(store.read_aligned(inst, field_name, 1, grid_15s, snap_ts)[0], expected)

    # 1m BAR at m0=01:31:00Z across four 15s slots [01:31:00, :15, :30, :45]:
    # - Before m0 (01:30:45Z) sees t2 quote (0.59), NOT m0 (0.61) -> zero lookahead!
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_MID, 1, grid_15s, m0 - timedelta(seconds=15))[0],
        0.59,
    )
    asof_m0_45 = m0 + timedelta(seconds=45)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_MID, 4, grid_15s, asof_m0_45), [0.61] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_BID, 4, grid_15s, asof_m0_45), [0.60] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_ASK, 4, grid_15s, asof_m0_45), [0.62] * 4)
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_OPEN_INTEREST, 4, grid_15s, asof_m0_45),
        [560_000.0] * 4,
    )
    vols_m0 = store.read_aligned(inst, KALSHI_HOME_VOLUME, 4, grid_15s, asof_m0_45)
    assert_allclose(vols_m0[0], 800.0)
    assert all(math.isnan(v) for v in vols_m0[1:])

    # Missing-ask minute m1 & crossed minute m2 emit NaN across all four 15s slots; m3 resumes 0.65
    for bad_ts in (m1, m2):
        asof_bad = bad_ts + timedelta(seconds=45)
        for quote_field in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK):
            assert all(
                math.isnan(v) for v in store.read_aligned(inst, quote_field, 4, grid_15s, asof_bad)
            )
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_MID, 1, grid_15s, m3)[0], 0.65)
    vols_m3 = store.read_aligned(inst, KALSHI_HOME_VOLUME, 4, grid_15s, m3 + timedelta(seconds=45))
    assert_allclose(vols_m3[0], 950.0)
    assert all(math.isnan(v) for v in vols_m3[1:])


def test_nba_and_nfl_sources_coexist_in_source_registry_and_field_store(tmp_path: Path) -> None:
    indexed = source_registry.index_ingestion_sources((NFL_SOURCE, NBA_SOURCE))
    assert set(indexed) == {CLIENT_KALSHI_NFL_ODDS, CLIENT_KALSHI_NBA_ODDS}

    nfl_defs = kalshi_nfl_odds_field_definitions()
    nba_defs = kalshi_nba_odds_field_definitions()
    assert nfl_defs == nba_defs
    assert tuple(d.name for d in nba_defs) == KALSHI_NBA_ODDS_FIELD_NAMES

    assert NBA_SOURCE.client == CLIENT_KALSHI_NBA_ODDS
    assert NBA_SOURCE.cli_name == KALSHI_NBA_ODDS_CLI_NAME
    assert NBA_SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert NBA_SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert NBA_SOURCE.owned_scope == ("nba",)
    assert NBA_SOURCE.credentials == ()
    assert NBA_SOURCE.intraday is False
    assert NBA_SOURCE.dry_run_backfill is True
    assert NBA_SOURCE.lists_own_instruments is True
    assert NBA_SOURCE.refresh is not None

    defs_by_name = {d.name: d for d in NBA_SOURCE.field_definitions}
    for name in KALSHI_NBA_BAR_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.BAR
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
    assert defs_by_name[KALSHI_HOME_VOLUME].alignment_policy is AlignmentPolicy.LAST_IN_GRID
    for name in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK, KALSHI_HOME_OPEN_INTEREST):
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
    for name in KALSHI_NBA_EVENT_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.EVENT
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
        assert name in EVENT_FIELD_MAX_AGE_DAYS

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    register_definitions(catalog, list(nfl_defs))
    register_definitions(catalog, list(nba_defs))

    resolved = resolve_instruments_by_source(
        (NFL_SOURCE, NBA_SOURCE),
        CoverageDeclaration(
            asset_classes=frozenset({AssetClass.US_EQUITY}), as_of=date(2026, 12, 14)
        ),
        CatalogInstrumentSnapshot(lister=lambda _ac: (), mark_lister=lambda: ()),
    )
    assert resolved == {
        CLIENT_KALSHI_NFL_ODDS: ("nfl",),
        CLIENT_KALSHI_NBA_ODDS: ("nba",),
    }

    store = FieldStore(
        defs_by_name,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    assert store is not None


def _make_nba_discovery_get(games: list[dict[str, str]]) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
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
        if url.endswith("/scoreboard"):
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


def test_nba_job_dry_run_execute_cup_fallback_idempotent_and_non_nba_rejection(
    tmp_path: Path,
) -> None:
    tipoff_reg = datetime(2025, 12, 15, 0, 30, tzinfo=UTC)
    tipoff_cup = datetime(2025, 12, 17, 1, 30, tzinfo=UTC)
    now_after = datetime(2025, 12, 17, 12, 0, tzinfo=UTC)

    games: list[dict[str, str]] = [
        {
            "slug": "nba-det-bos-2025-12-15",
            "event_id": "999100008",
            "home_name": "Celtics",
            "away_name": "Pistons",
            "kickoff_iso": "2025-12-15T00:30:00Z",
            "state": "post",
        },
        {
            "slug": "nba-sas-nyk-2025-12-16",
            "event_id": "999100007",
            "home_name": "Knicks",
            "away_name": "Spurs",
            "kickoff_iso": "2025-12-17T01:30:00Z",
            "scoreboard_day": "20251216",
            "state": "post",
        },
    ]
    game_markets = (
        _market(
            "KXNBAGAME-25DEC15DETBOS-BOS",
            "KXNBAGAME-25DEC15DETBOS",
            volume=4_000_000.0,
            close_time=datetime(2025, 12, 15, 3, 15, tzinfo=UTC),
        ),
        _market(
            "KXNBAGAME-25DEC15DETBOS-DET",
            "KXNBAGAME-25DEC15DETBOS",
            volume=3_000_000.0,
            close_time=datetime(2025, 12, 15, 3, 15, tzinfo=UTC),
        ),
    )
    cup_close = datetime(2025, 12, 17, 4, 0, tzinfo=UTC)
    cup_markets = (
        _market(
            "KXNBACUP-25-NYK",
            "KXNBACUP-25",
            series_ticker=KALSHI_NBA_CUP_SERIES[0],
            volume=9_000_000.0,
            close_time=cup_close,
        ),
        _market(
            "KXNBACUP-25-SAS",
            "KXNBACUP-25",
            series_ticker=KALSHI_NBA_CUP_SERIES[0],
            volume=13_000_000.0,
            close_time=cup_close,
        ),
    )
    candles_by_ticker = {
        "KXNBAGAME-25DEC15DETBOS-BOS": (
            _candle(
                tipoff_reg - timedelta(minutes=30), 0.62, 0.64, volume=100.0, open_interest=2000.0
            ),
            _candle(
                tipoff_reg - timedelta(minutes=10), 0.64, 0.66, volume=110.0, open_interest=2100.0
            ),
            _candle(
                tipoff_reg - timedelta(minutes=2), 0.65, 0.67, volume=120.0, open_interest=2200.0
            ),
        ),
        "KXNBAGAME-25DEC15DETBOS-DET": (
            _candle(tipoff_reg - timedelta(minutes=30), 0.36, 0.38),
            _candle(tipoff_reg - timedelta(minutes=10), 0.34, 0.36),
            _candle(tipoff_reg - timedelta(minutes=2), 0.33, 0.35),
        ),
        "KXNBACUP-25-NYK": (
            _candle(
                tipoff_cup - timedelta(minutes=30),
                0.55,
                0.56,
                volume=327.0,
                open_interest=540_000.0,
            ),
            _candle(
                tipoff_cup - timedelta(minutes=10),
                0.56,
                0.58,
                volume=400.0,
                open_interest=545_000.0,
            ),
            _candle(
                tipoff_cup - timedelta(minutes=2), 0.57, 0.59, volume=500.0, open_interest=550_000.0
            ),
        ),
        "KXNBACUP-25-SAS": (
            _candle(tipoff_cup - timedelta(minutes=30), 0.44, 0.45),
            _candle(tipoff_cup - timedelta(minutes=10), 0.42, 0.44),
            _candle(tipoff_cup - timedelta(minutes=2), 0.41, 0.43),
        ),
    }

    def list_series(series: str) -> tuple[KalshiMarketSummary, ...]:
        if series == KALSHI_NBA_GAME_SERIES:
            return game_markets
        if series == KALSHI_NBA_CUP_SERIES[0]:
            return cup_markets
        return ()

    ports = KalshiSportsOddsPorts(
        get_json=_make_nba_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=list_series,
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: now_after,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nba_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2025, 12, 15),
        end=date(2025, 12, 16),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry_events: list[dict[str, object]] = []
    dry_res = run_kalshi_nba_odds_job(scope=scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 2
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "kalshi_nba_odds_dry_run"

    exec_res = run_kalshi_nba_odds_job(scope=scope, dry_run=False, ports=ports)
    assert exec_res.games_ingested == (
        "polymarket_sports:nba-det-bos-2025-12-15",
        "polymarket_sports:nba-sas-nyk-2025-12-16",
    )
    assert exec_res.games_unmatched == ()
    assert exec_res.observations_written == 2 * (3 * 5 + 3)

    cup_inst = "polymarket_sports:nba-sas-nyk-2025-12-16"
    for field_name in KALSHI_NBA_ODDS_FIELD_NAMES:
        row = catalog.get_availability(field_name, cup_inst, CLIENT_KALSHI_NBA_ODDS)
        assert row is not None
        assert row.status is AvailabilityStatus.CACHED
    assert_allclose(
        [o.value for o in store.read_stored(cup_inst, KALSHI_PREGAME_T30M_HOME_PROB)], [0.555]
    )
    assert_allclose(
        [o.value for o in store.read_stored(cup_inst, KALSHI_PREGAME_T10M_HOME_PROB)], [0.57]
    )
    assert_allclose(
        [o.value for o in store.read_stored(cup_inst, KALSHI_PREGAME_T2M_HOME_PROB)], [0.58]
    )

    # Idempotent re-run adds zero duplicate rows
    rerun_res = run_kalshi_nba_odds_job(scope=scope, dry_run=False, ports=ports)
    assert len(rerun_res.games_ingested) == 2
    assert len(store.read_stored(cup_inst, KALSHI_HOME_MID)) == 3

    # Non-NBA instruments rejected loudly
    bad_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 12, 15),
        end=date(2025, 12, 16),
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_kalshi_nba_odds_job(scope=bad_scope, dry_run=False, ports=ports)


def test_nba_orientation_pair_sum_guard_and_zero_game_window(tmp_path: Path) -> None:
    tipoff = datetime(2025, 12, 17, 1, 30, tzinfo=UTC)
    times = [tipoff - timedelta(minutes=m) for m in (30, 20, 10, 5)]
    # Inverted/duplicated NBA pair (both ~0.68 -> sum ~1.36) MUST fail loudly
    home = tuple(_candle(ts, 0.67, 0.69) for ts in times)
    bad_away = tuple(_candle(ts, 0.67, 0.69) for ts in times)
    with pytest.raises(KalshiOrientationError, match="pair-sum orientation check failed"):
        build_kalshi_sports_game_series(
            KalshiSportsSeriesContext(
                slug="nba-sas-nyk-2025-12-16",
                home_ticker="KXNBACUP-25-NYK",
                away_ticker="KXNBACUP-25-SAS",
                kickoff_utc=tipoff,
                now_utc=tipoff + timedelta(hours=3),
            ),
            home_candles=home,
            away_candles=bad_away,
        )

    # Zero-game window (e.g. off-season / quiet break) writes zero UNAVAILABLE rows
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nba_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    ports = KalshiSportsOddsPorts(
        get_json=_make_nba_discovery_get([]),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda _s: (),
        fetch_candlesticks=lambda _q: (),
        now=lambda: datetime(2026, 7, 20, 12, 0, tzinfo=UTC),
    )
    empty_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2026, 7, 13),
        end=date(2026, 7, 20),
    )
    res = run_kalshi_nba_odds_job(scope=empty_scope, dry_run=False, ports=ports)
    assert res.targets_discovered == 0
    assert res.observations_written == 0
    for field_name in KALSHI_NBA_ODDS_FIELD_NAMES:
        assert catalog.get_availability(field_name, "nba", CLIENT_KALSHI_NBA_ODDS) is None
