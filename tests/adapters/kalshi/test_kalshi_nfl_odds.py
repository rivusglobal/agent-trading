"""Unit, PIT-leakage, orientation, HTTP-safety, and FieldStore job tests for Kalshi NFL odds."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.kalshi.market_data.client import (
    KalshiPublicMarketDataClient,
    parse_kalshi_candlestick,
    parse_kalshi_market_summary,
)
from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NFL_ODDS,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_NFL_BAR_FIELD_NAMES,
    KALSHI_NFL_EVENT_FIELD_NAMES,
    KALSHI_NFL_GAME_SERIES,
    KALSHI_NFL_ODDS_FIELD_NAMES,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
)
from rivus.adapters.kalshi.market_data.errors import (
    KalshiMarketDataFetchError,
    KalshiMarketDataParseError,
    KalshiOrientationError,
)
from rivus.adapters.kalshi.market_data.nfl_odds_job import run_kalshi_nfl_odds_job
from rivus.adapters.kalshi.market_data.nfl_odds_source import (
    SOURCE,
    kalshi_nfl_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    _market_reference_end_time,
    match_nfl_game,
    normalize_kalshi_nfl_team,
    parse_polymarket_nfl_slug,
    verify_espn_home_team,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import (
    KalshiSportsOddsPorts,
    KalshiSportsOddsRunResult,
    build_sports_ingestion_outcome,
)
from rivus.adapters.kalshi.market_data.sports_odds_parser import (
    build_kalshi_sports_game_series,
    valid_quote_mid,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCandlestickQuery,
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
from rivus.core.market_data.fetch.errors import VenueRateLimitError
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    FieldSeriesStampPolicy,
    register_definitions,
    write_and_stamp_field_series,
)
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_instruments_by_source,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.research.features.bar.grid import BarGrid, MarketCalendar
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
_CUTOFF = KalshiCutoff(market_settled_ts=datetime(2026, 10, 15, 0, 0, tzinfo=UTC))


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


def _market(
    ticker: str,
    event_ticker: str,
    *,
    series_ticker: str = KALSHI_NFL_GAME_SERIES,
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


class _FakeRawFp:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read1(self, size: int) -> bytes:
        return self._buf.read(size)


class _FakeRaw:
    def __init__(self, payload: bytes) -> None:
        self._fp = _FakeRawFp(payload)


class _FakeResponse:
    def __init__(
        self,
        body: object,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        raw_bytes = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.raw = _FakeRaw(raw_bytes)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Matcher, team aliases, ±1d date tolerance, max-volume tiebreak, orientation
# ---------------------------------------------------------------------------


def test_team_normalization_and_slug_parsing() -> None:
    assert normalize_kalshi_nfl_team("JAC") == "jax"
    assert normalize_kalshi_nfl_team("LAR") == "la"
    assert normalize_kalshi_nfl_team("LA") == "la"
    assert normalize_kalshi_nfl_team("SEA") == "sea"

    parsed = parse_polymarket_nfl_slug("polymarket_sports:nfl-pit-jax-2026-12-14")
    assert parsed.slug == "nfl-pit-jax-2026-12-14"
    assert parsed.away_team == "pit"
    assert parsed.home_team == "jax"
    assert parsed.game_date == date(2026, 12, 14)

    verify_espn_home_team("jax", "Jacksonville Jaguars", parsed.slug)
    with pytest.raises(KalshiOrientationError, match="home-team orientation mismatch"):
        verify_espn_home_team("jax", "Pittsburgh Steelers", parsed.slug)


def test_matcher_handles_aliases_date_tolerance_and_max_volume_stub_tiebreak() -> None:
    markets = (
        # 0-volume stub on exact date vs $70M main event on +1 day (UTC/ET shift)
        _market("KXNFLGAME-26JAN17SFSEA-SF", "KXNFLGAME-26JAN17SFSEA", volume=0.0),
        _market("KXNFLGAME-26JAN17SFSEA-SEA", "KXNFLGAME-26JAN17SFSEA", volume=0.0),
        _market(
            "KXNFLGAME-26JAN18SFSEA-SF",
            "KXNFLGAME-26JAN18SFSEA",
            volume=30_000_000.0,
            close_time=datetime(2026, 1, 18, 4, 30, tzinfo=UTC),
        ),
        _market(
            "KXNFLGAME-26JAN18SFSEA-SEA",
            "KXNFLGAME-26JAN18SFSEA",
            volume=40_000_000.0,
            close_time=datetime(2026, 1, 18, 4, 30, tzinfo=UTC),
        ),
        # JAC -> jax & LAR -> la aliases, with reversed team order in event ticker (neutral site)
        _market("KXNFLGAME-25NOV09LARJAC-JAC", "KXNFLGAME-25NOV09LARJAC", volume=5_000_000.0),
        _market("KXNFLGAME-25NOV09LARJAC-LAR", "KXNFLGAME-25NOV09LARJAC", volume=4_000_000.0),
        # Out-of-window (+2d) must NOT match
        _market("KXNFLGAME-25NOV12DALPHI-DAL", "KXNFLGAME-25NOV12DALPHI", volume=9_000_000.0),
        _market("KXNFLGAME-25NOV12DALPHI-PHI", "KXNFLGAME-25NOV12DALPHI", volume=9_000_000.0),
    )

    playoff = match_nfl_game(
        "nfl-sf-sea-2026-01-17", markets, _CUTOFF, espn_home_name="Seattle Seahawks"
    )
    assert playoff is not None
    assert playoff.event_ticker == "KXNFLGAME-26JAN18SFSEA"
    assert playoff.home_ticker == "KXNFLGAME-26JAN18SFSEA-SEA"
    assert playoff.away_ticker == "KXNFLGAME-26JAN18SFSEA-SF"
    assert playoff.is_historical is True

    # Slug home is "la" (Rams); even though Kalshi put LAR before JAC, home_ticker MUST be -LAR.
    aliased = match_nfl_game(
        "nfl-jax-la-2025-11-09", markets, _CUTOFF, espn_home_name="Los Angeles Rams"
    )
    assert aliased is not None
    assert aliased.home_ticker == "KXNFLGAME-25NOV09LARJAC-LAR"
    assert aliased.away_ticker == "KXNFLGAME-25NOV09LARJAC-JAC"

    assert match_nfl_game("nfl-dal-phi-2025-11-10", markets, _CUTOFF) is None


def test_matcher_championship_series_fallback_and_regular_season_guard() -> None:
    sb_close = datetime(2026, 2, 9, 3, 0, tzinfo=UTC)
    afc_close = datetime(2026, 1, 25, 23, 0, tzinfo=UTC)
    nfc_close = datetime(2026, 1, 26, 3, 0, tzinfo=UTC)
    markets = (
        _market(
            "KXSB-26-SEA",
            "KXSB-26",
            series_ticker="KXSB",
            volume=85_000_000.0,
            close_time=sb_close,
        ),
        _market(
            "KXSB-26-NE",
            "KXSB-26",
            series_ticker="KXSB",
            volume=71_000_000.0,
            close_time=sb_close,
        ),
        _market(
            "KXNFLAFCCHAMP-25-NE",
            "KXNFLAFCCHAMP-25",
            series_ticker="KXNFLAFCCHAMP",
            volume=36_000_000.0,
            close_time=afc_close,
        ),
        _market(
            "KXNFLAFCCHAMP-25-DEN",
            "KXNFLAFCCHAMP-25",
            series_ticker="KXNFLAFCCHAMP",
            volume=28_000_000.0,
            close_time=afc_close,
        ),
        _market(
            "KXNFLNFCCHAMP-25-SEA",
            "KXNFLNFCCHAMP-25",
            series_ticker="KXNFLNFCCHAMP",
            volume=45_000_000.0,
            close_time=nfc_close,
        ),
        _market(
            "KXNFLNFCCHAMP-25-LAR",
            "KXNFLNFCCHAMP-25",
            series_ticker="KXNFLNFCCHAMP",
            volume=39_000_000.0,
            close_time=nfc_close,
        ),
    )

    sb = match_nfl_game(
        "nfl-sea-ne-2026-02-08", markets, _CUTOFF, espn_home_name="New England Patriots"
    )
    assert sb is not None
    assert sb.series_ticker == "KXSB"
    assert sb.home_ticker == "KXSB-26-NE"
    assert sb.away_ticker == "KXSB-26-SEA"

    afc = match_nfl_game("nfl-ne-den-2026-01-25", markets, _CUTOFF, espn_home_name="Denver Broncos")
    assert afc is not None
    assert afc.series_ticker == "KXNFLAFCCHAMP"
    assert afc.home_ticker == "KXNFLAFCCHAMP-25-DEN"
    assert afc.away_ticker == "KXNFLAFCCHAMP-25-NE"

    nfc = match_nfl_game(
        "nfl-la-sea-2026-01-25", markets, _CUTOFF, espn_home_name="Seattle Seahawks"
    )
    assert nfc is not None
    assert nfc.series_ticker == "KXNFLNFCCHAMP"
    assert nfc.home_ticker == "KXNFLNFCCHAMP-25-SEA"
    assert nfc.away_ticker == "KXNFLNFCCHAMP-25-LAR"

    # Regular-season game in Nov 2025 between SEA and NE must NEVER match KXSB-26!
    assert match_nfl_game("nfl-sea-ne-2025-11-16", markets, _CUTOFF) is None


# ---------------------------------------------------------------------------
# 2. Schema variants, no fabricated midpoints, orientation pair-sum, PIT leakage
# ---------------------------------------------------------------------------


def test_parse_both_kalshi_candlestick_schemas_without_price_fallback() -> None:
    # Historical schema (plain strings + null price.close while bid/ask present)
    hist_raw = {
        "end_period_ts": 1762686000,
        "open_interest": "1000000.00",
        "price": {"close": None, "previous": "0.7200"},
        "volume": "0.00",
        "yes_bid": {"close": "0.7100"},
        "yes_ask": {"close": "0.7200"},
    }
    hist = parse_kalshi_candlestick(hist_raw, "hist")
    assert hist.end_period_ts == datetime.fromtimestamp(1762686000, tz=UTC)
    assert hist.yes_bid_close is not None and hist.yes_ask_close is not None
    assert hist.volume is not None and hist.open_interest is not None
    assert_allclose([hist.yes_bid_close, hist.yes_ask_close], [0.71, 0.72])
    assert_allclose([hist.volume, hist.open_interest], [0.0, 1000000.0])

    # Live schema (*_dollars + *_fp)
    live_raw = {
        "end_period_ts": 1794137460,
        "open_interest_fp": "250000.50",
        "price": {"close_dollars": "0.3900"},
        "volume_fp": "60.50",
        "yes_bid": {"close_dollars": "0.3800"},
        "yes_ask": {"close_dollars": "0.3900"},
    }
    live = parse_kalshi_candlestick(live_raw, "live")
    assert live.end_period_ts == datetime.fromtimestamp(1794137460, tz=UTC)
    assert live.yes_bid_close is not None and live.yes_ask_close is not None
    assert live.volume is not None and live.open_interest is not None
    assert_allclose([live.yes_bid_close, live.yes_ask_close], [0.38, 0.39])
    assert_allclose([live.volume, live.open_interest], [60.50, 250000.50])

    # Missing bid with non-null price.close MUST stay None (never fabricate from price.close!)
    missing_bid_raw = {
        "end_period_ts": 1794137520,
        "price": {"close_dollars": "0.5500", "previous_dollars": "0.5400"},
        "yes_bid": {"close_dollars": None},
        "yes_ask": {"close_dollars": "0.5600"},
    }
    missing = parse_kalshi_candlestick(missing_bid_raw, "missing")
    assert missing.yes_bid_close is None
    assert valid_quote_mid(missing) is None


def test_valid_quote_mid_rejects_crossed_null_and_out_of_bounds() -> None:
    ts = datetime(2025, 11, 9, 14, 0, tzinfo=UTC)
    assert valid_quote_mid(_candle(ts, 0.62, 0.60)) is None  # crossed
    assert valid_quote_mid(_candle(ts, None, 0.60)) is None
    assert valid_quote_mid(_candle(ts, 0.59, None)) is None
    assert valid_quote_mid(_candle(ts, -0.01, 0.50)) is None
    assert valid_quote_mid(_candle(ts, 0.50, 1.01)) is None
    assert valid_quote_mid(_candle(ts, math.nan, 0.50)) is None
    assert valid_quote_mid(_candle(ts, 0.0, 1.0)) is None  # empty book
    for bid, ask in ((0.0, 0.01), (0.99, 1.0), (0.0, 0.99), (0.01, 1.0)):
        one_sided = valid_quote_mid(_candle(ts, bid, ask))
        assert one_sided is not None
        assert_allclose(one_sided, [bid, ask, (bid + ask) / 2])
    quote = valid_quote_mid(_candle(ts, 0.61, 0.62))
    assert quote is not None
    assert_allclose(quote, [0.61, 0.62, 0.615])


def test_strict_pit_snapshot_boundaries_and_field_store_alignment(tmp_path: Path) -> None:
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    t30 = kickoff - timedelta(minutes=30)  # 17:30Z
    t10 = kickoff - timedelta(minutes=10)  # 17:50Z
    t2 = kickoff - timedelta(minutes=2)  # 17:58Z

    home_candles = (
        # Too old for T-30m (> 180m lookback: 14:29Z < 17:30Z - 180m = 14:30Z)
        _candle(t30 - timedelta(minutes=181), 0.10, 0.12),
        # Exactly at T-30m: MUST be included in T-30m
        _candle(t30, 0.60, 0.62),  # mid = 0.61
        # 1 second AFTER T-30m: MUST be strictly excluded from T-30m!
        _candle(t30 + timedelta(seconds=1), 0.70, 0.72),  # mid = 0.71
        # Crossed quote at T-10m: MUST NOT fabricate mid -> T-10m falls back to prior valid bar
        _candle(t10 - timedelta(minutes=1), 0.64, 0.66),  # mid = 0.65 (17:49Z)
        _candle(t10, 0.80, 0.75),  # CROSSED!
        # 60s AFTER T-10m: MUST be strictly excluded from T-10m
        _candle(t10 + timedelta(seconds=60), 0.74, 0.76),  # mid = 0.75 (17:51Z)
        # Exactly at T-2m: included in T-2m
        _candle(t2, 0.66, 0.68),  # mid = 0.67
        # 1s AFTER T-2m & kickoff bar: strictly excluded from T-2m
        _candle(t2 + timedelta(seconds=1), 0.90, 0.92),
        _candle(kickoff, 0.94, 0.96),
    )
    away_candles = (
        _candle(t30, 0.38, 0.40),  # mid = 0.39 -> sum 1.00
        _candle(t10 - timedelta(minutes=1), 0.34, 0.36),  # mid = 0.35 -> sum 1.00
        _candle(t2, 0.32, 0.34),  # mid = 0.33 -> sum 1.00
    )

    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-atl-ind-2025-11-09",
            home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
            away_ticker="KXNFLGAME-25NOV09ATLIND-ATL",
            kickoff_utc=kickoff,
            now_utc=kickoff + timedelta(hours=4),
        ),
        home_candles=home_candles,
        away_candles=away_candles,
    )
    assert series.bars_skipped_invalid_quote == 1
    assert series.pair_sum_median_error is not None
    assert_allclose(series.pair_sum_median_error, 0.0, atol=1e-9)

    obs = series.observations_by_field
    assert obs[KALSHI_PREGAME_T30M_HOME_PROB][0].timestamp == t30
    assert_allclose(obs[KALSHI_PREGAME_T30M_HOME_PROB][0].value, 0.61)
    assert obs[KALSHI_PREGAME_T10M_HOME_PROB][0].timestamp == t10
    assert_allclose(obs[KALSHI_PREGAME_T10M_HOME_PROB][0].value, 0.65)
    assert obs[KALSHI_PREGAME_T2M_HOME_PROB][0].timestamp == t2
    assert_allclose(obs[KALSHI_PREGAME_T2M_HOME_PROB][0].value, 0.67)

    # Verify strict FieldStore PIT grid alignment (1m grid): zero lookahead + crossed minute = NaN
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    inst = "polymarket_sports:nfl-atl-ind-2025-11-09"
    for field_name, rows in obs.items():
        if rows:
            store.append_many(inst, field_name, rows)

    assert math.isnan(
        store.read_aligned(
            inst, KALSHI_PREGAME_T30M_HOME_PROB, 1, grid, t30 - timedelta(minutes=1)
        )[0]
    )
    assert_allclose(
        store.read_aligned(inst, KALSHI_PREGAME_T30M_HOME_PROB, 1, grid, t30)[0],
        0.61,
    )
    assert math.isnan(store.read_aligned(inst, KALSHI_PREGAME_T10M_HOME_PROB, 1, grid, t30)[0])
    assert_allclose(
        store.read_aligned(inst, KALSHI_PREGAME_T10M_HOME_PROB, 1, grid, t10)[0],
        0.65,
    )
    assert math.isnan(store.read_aligned(inst, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid, t10)[0])
    assert_allclose(
        store.read_aligned(inst, KALSHI_PREGAME_T2M_HOME_PROB, 1, grid, t2)[0],
        0.67,
    )
    # Crossed quote minute at t10 MUST read NaN for kalshi_home_mid (not carried from t10 - 1m!)
    assert math.isnan(store.read_aligned(inst, KALSHI_HOME_MID, 1, grid, t10)[0])
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_MID, 1, grid, t10 - timedelta(minutes=1))[0],
        0.65,
    )


def test_15s_bar_grid_pit_cut_and_ffill_vs_last_in_grid_semantics(tmp_path: Path) -> None:
    """Confirm 15s BarGrid (NBA compatibility): FFILL quotes/OI carry across :15/:30/:45,
    LAST_IN_GRID volume does NOT duplicate across :15/:30/:45, and crossed minutes break FFILL."""
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    t_m0 = kickoff + timedelta(minutes=1)  # 18:01:00Z (valid quote)
    t_m1 = kickoff + timedelta(minutes=2)  # 18:02:00Z (crossed quote -> explicit NaN break)
    t_m2 = kickoff + timedelta(minutes=3)  # 18:03:00Z (valid quote)

    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-atl-ind-2025-11-09",
            home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
            away_ticker=None,
            kickoff_utc=kickoff,
            now_utc=kickoff + timedelta(hours=4),
        ),
        home_candles=(
            _candle(t_m0, 0.60, 0.62, volume=240.0, open_interest=12_000.0),
            _candle(t_m1, 0.70, 0.65, volume=50.0, open_interest=12_050.0),  # crossed!
            _candle(t_m2, 0.64, 0.66, volume=180.0, open_interest=12_100.0),
        ),
    )

    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nfl-atl-ind-2025-11-09"
    for field_name, rows in series.observations_by_field.items():
        if rows:
            store.append_many(inst, field_name, rows)

    grid_15s = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)

    # Strict PIT: 18:00:45Z is strictly before end_period_ts=18:01:00Z -> every field is NaN
    before = t_m0 - timedelta(seconds=15)
    for field_name in KALSHI_NFL_BAR_FIELD_NAMES:
        assert math.isnan(store.read_aligned(inst, field_name, 1, grid_15s, before)[0])

    # Across [18:01:00, 18:01:15, 18:01:30, 18:01:45]:
    # - FFILL quote/OI fields carry across all 4 slots (no BAR_EVAL_CARRY_MAX_GAP_BARS=1 expiry)
    # - LAST_IN_GRID volume is populated ONLY at 18:01:00 and NaN on :15/:30/:45 (no 4x dupe)
    asof_m0_45 = t_m0 + timedelta(seconds=45)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_MID, 4, grid_15s, asof_m0_45), [0.61] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_BID, 4, grid_15s, asof_m0_45), [0.60] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_ASK, 4, grid_15s, asof_m0_45), [0.62] * 4)
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_OPEN_INTEREST, 4, grid_15s, asof_m0_45),
        [12_000.0] * 4,
    )
    vols_m0 = store.read_aligned(inst, KALSHI_HOME_VOLUME, 4, grid_15s, asof_m0_45)
    assert_allclose(vols_m0[0], 240.0)
    assert all(math.isnan(v) for v in vols_m0[1:])

    # At crossed minute [18:02:00..18:02:45]: quotes read NaN (never carry stale 0.61!),
    # while OI & volume still reflect the bar's own valid OI/volume; 18:03:00 resumes 0.65.
    asof_m1_45 = t_m1 + timedelta(seconds=45)
    for quote_field in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK):
        vals = store.read_aligned(inst, quote_field, 4, grid_15s, asof_m1_45)
        assert all(math.isnan(v) for v in vals)
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_OPEN_INTEREST, 4, grid_15s, asof_m1_45),
        [12_050.0] * 4,
    )
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_MID, 1, grid_15s, t_m2)[0], 0.65)


def test_pregame_snapshot_respects_180m_lookback_and_now_utc_horizon() -> None:
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    t30 = kickoff - timedelta(minutes=30)
    # Only bar is 181 minutes before T-30m -> outside 180m lookback, so T-30m is empty (NaN).
    stale_bar = _candle(t30 - timedelta(minutes=181), 0.50, 0.52)
    series_stale = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-atl-ind-2025-11-09",
            home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
            away_ticker=None,
            kickoff_utc=kickoff,
            now_utc=kickoff,
        ),
        home_candles=(stale_bar,),
    )
    assert series_stale.observations_by_field[KALSHI_PREGAME_T30M_HOME_PROB] == ()

    # Bar exactly at T-30m - 180m IS included, and snapshots after now_utc are omitted.
    edge_bar = _candle(t30 - timedelta(minutes=180), 0.54, 0.56)
    series_mid = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-atl-ind-2025-11-09",
            home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
            away_ticker=None,
            kickoff_utc=kickoff,
            now_utc=kickoff - timedelta(minutes=15),
        ),
        home_candles=(edge_bar,),
    )
    assert_allclose(series_mid.observations_by_field[KALSHI_PREGAME_T30M_HOME_PROB][0].value, 0.55)
    assert series_mid.observations_by_field[KALSHI_PREGAME_T10M_HOME_PROB] == ()
    assert series_mid.observations_by_field[KALSHI_PREGAME_T2M_HOME_PROB] == ()


def test_empty_book_breaks_the_series_and_snapshots_keep_the_last_real_quote() -> None:
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-atl-ind-2025-11-09",
            home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
            away_ticker=None,
            kickoff_utc=kickoff,
            now_utc=kickoff + timedelta(hours=4),
        ),
        home_candles=(
            _candle(kickoff - timedelta(minutes=31), 0.60, 0.62),
            _candle(kickoff - timedelta(minutes=2), 0.0, 1.0),
            _candle(kickoff + timedelta(hours=3), 0.99, 1.0),
            _candle(kickoff + timedelta(hours=3, minutes=1), 0.0, 1.0),
        ),
    )
    for field_name, expected in (
        (KALSHI_HOME_MID, [0.61, math.nan, 0.995, math.nan]),
        (KALSHI_HOME_BID, [0.60, math.nan, 0.99, math.nan]),
        (KALSHI_HOME_ASK, [0.62, math.nan, 1.0, math.nan]),
    ):
        assert_allclose([o.value for o in series.observations_by_field[field_name]], expected)
    for field_name in (
        KALSHI_PREGAME_T30M_HOME_PROB,
        KALSHI_PREGAME_T10M_HOME_PROB,
        KALSHI_PREGAME_T2M_HOME_PROB,
    ):
        assert_allclose([o.value for o in series.observations_by_field[field_name]], [0.61])


def test_orientation_pair_sum_guard_fails_loudly_on_inverted_or_mismatched_pair() -> None:
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    times = [kickoff - timedelta(minutes=m) for m in (30, 20, 10, 5)]
    # Both contracts priced ~0.70 -> sum ~1.40 (inverted/duplicated side or wrong game!)
    home = tuple(_candle(ts, 0.69, 0.71) for ts in times)
    bad_away = tuple(_candle(ts, 0.69, 0.71) for ts in times)
    with pytest.raises(KalshiOrientationError, match="pair-sum orientation check failed"):
        build_kalshi_sports_game_series(
            KalshiSportsSeriesContext(
                slug="nfl-atl-ind-2025-11-09",
                home_ticker="KXNFLGAME-25NOV09ATLIND-IND",
                away_ticker="KXNFLGAME-25NOV09ATLIND-ATL",
                kickoff_utc=kickoff,
                now_utc=kickoff + timedelta(hours=4),
            ),
            home_candles=home,
            away_candles=bad_away,
        )


# ---------------------------------------------------------------------------
# 3. HTTP client hardening, pagination, 429 retry, and live/historical routing
# ---------------------------------------------------------------------------


def test_client_routes_historical_vs_live_and_handles_pagination_and_429() -> None:
    seen_calls: list[tuple[str, Mapping[str, str] | None]] = []
    sleeps: list[float] = []
    clock = [100.0]

    def monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    responses = [
        _FakeResponse({"market_settled_ts": "2026-10-15T00:00:00Z"}),
        # Page 1 of /historical/markets
        _FakeResponse(
            {
                "cursor": "cur1",
                "markets": [
                    {
                        "ticker": "KXNFLGAME-25NOV09ATLIND-IND",
                        "event_ticker": "KXNFLGAME-25NOV09ATLIND",
                        "status": "finalized",
                        "volume_fp": "1000.00",
                    }
                ],
            }
        ),
        # Page 2 of /historical/markets
        _FakeResponse(
            {
                "cursor": "",
                "markets": [
                    {
                        "ticker": "KXNFLGAME-25NOV09ATLIND-ATL",
                        "event_ticker": "KXNFLGAME-25NOV09ATLIND",
                        "status": "finalized",
                        "volume_fp": "900.00",
                    }
                ],
            }
        ),
        # 429 then 200 on live candlesticks
        _FakeResponse({}, status_code=429, headers={"Retry-After": "0.5"}),
        _FakeResponse(
            {
                "candlesticks": [
                    {
                        "end_period_ts": 1794137460,
                        "yes_bid": {"close_dollars": "0.4100"},
                        "yes_ask": {"close_dollars": "0.4200"},
                        "volume_fp": "12.00",
                        "open_interest_fp": "500.00",
                    }
                ]
            },
            headers={"x-ratelimit-remaining": "50", "x-ratelimit-reset": "0.25"},
        ),
        # Historical candlesticks
        _FakeResponse(
            {
                "candlesticks": [
                    {
                        "end_period_ts": 1762686000,
                        "yes_bid": {"close": "0.7100"},
                        "yes_ask": {"close": "0.7200"},
                        "volume": "5.00",
                        "open_interest": "100.00",
                    }
                ]
            }
        ),
    ]

    def fake_get(url: str, **kwargs: object) -> requests.Response:
        assert kwargs.get("allow_redirects") is False
        raw_params = kwargs.get("params")
        params_map = cast(Mapping[str, str] | None, raw_params)
        seen_calls.append((url, params_map))
        return cast(requests.Response, responses.pop(0))

    client = KalshiPublicMarketDataClient(
        http_get=fake_get,
        min_interval_seconds=0.25,
        monotonic=monotonic,
        sleep=fake_sleep,
    )

    cutoff = client.get_historical_cutoff()
    assert cutoff.market_settled_ts == datetime(2026, 10, 15, 0, 0, tzinfo=UTC)
    assert client.get_historical_cutoff() == cutoff  # memoized

    markets = client.list_series_markets("KXNFLGAME", include_historical=True, include_live=False)
    assert [m.ticker for m in markets] == [
        "KXNFLGAME-25NOV09ATLIND-ATL",
        "KXNFLGAME-25NOV09ATLIND-IND",
    ]

    live_candles = client.fetch_candlesticks(
        KalshiCandlestickQuery(
            series_ticker="KXNFLGAME",
            ticker="KXNFLGAME-26NOV08CINATL-ATL",
            start_ts=1794137400,
            end_ts=1794137500,
            is_historical=False,
        )
    )
    assert len(live_candles) == 1
    assert live_candles[0].yes_bid_close is not None
    assert_allclose(live_candles[0].yes_bid_close, 0.41)
    assert 0.5 in sleeps  # Retry-After honored

    hist_candles = client.fetch_candlesticks(
        KalshiCandlestickQuery(
            series_ticker="KXNFLGAME",
            ticker="KXNFLGAME-25NOV09ATLIND-IND",
            start_ts=1762686000,
            end_ts=1762686060,
            is_historical=True,
        )
    )
    assert len(hist_candles) == 1
    assert hist_candles[0].yes_ask_close is not None
    assert_allclose(hist_candles[0].yes_ask_close, 0.72)

    assert seen_calls[3][0].endswith(
        "/series/KXNFLGAME/markets/KXNFLGAME-26NOV08CINATL-ATL/candlesticks"
    )
    assert seen_calls[5][0].endswith("/historical/markets/KXNFLGAME-25NOV09ATLIND-IND/candlesticks")


def test_client_rejects_bad_tickers_and_non_identity_encoding() -> None:
    def bad_enc_get(url: str, **kwargs: object) -> requests.Response:
        del url, kwargs
        return cast(
            requests.Response,
            _FakeResponse(
                {"market_settled_ts": "2026-10-15T00:00:00Z"},
                headers={"Content-Encoding": "gzip"},
            ),
        )

    client = KalshiPublicMarketDataClient(http_get=bad_enc_get, min_interval_seconds=0.0)
    with pytest.raises(KalshiMarketDataFetchError, match="Content-Encoding"):
        client.get_historical_cutoff()

    with pytest.raises(KalshiMarketDataFetchError, match="invalid format"):
        client.fetch_candlesticks(
            KalshiCandlestickQuery("KXNFLGAME", "../etc/passwd", 100, 200, is_historical=True)
        )

    with pytest.raises(KalshiMarketDataParseError, match="missing market ticker"):
        parse_kalshi_market_summary(
            {"event_ticker": "E", "status": "active"}, series_ticker="S", is_historical=True
        )


def test_client_handles_mixed_case_http_headers() -> None:
    """Mixed-case CDN/HTTP2 headers must be handled case-insensitively."""

    # 1. Lowercase content-encoding: gzip must still be rejected
    def lower_enc_get(url: str, **kwargs: object) -> requests.Response:
        del url, kwargs
        return cast(
            requests.Response,
            _FakeResponse(
                {"market_settled_ts": "2026-10-15T00:00:00Z"},
                headers={"content-encoding": "gzip"},
            ),
        )

    enc_client = KalshiPublicMarketDataClient(http_get=lower_enc_get, min_interval_seconds=0.0)
    with pytest.raises(KalshiMarketDataFetchError, match="Content-Encoding"):
        enc_client.get_historical_cutoff()

    # 2. Lowercase retry-after, mixed-case X-RateLimit-Reset & X-RateLimit-Remaining honored
    sleeps: list[float] = []
    clock = [100.0]

    def monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    responses = [
        _FakeResponse({}, status_code=429, headers={"retry-after": "0.75"}),
        _FakeResponse({}, status_code=429, headers={"X-RateLimit-Reset": "1.25"}),
        _FakeResponse(
            {"market_settled_ts": "2026-10-15T00:00:00Z"},
            headers={
                "Content-Encoding": "IDENTITY",
                "X-RateLimit-Remaining": "25",
                "X-RateLimit-Reset": "0.60",
            },
        ),
        _FakeResponse({"markets": [], "cursor": ""}, headers={"content-encoding": "identity"}),
    ]

    def mixed_get(url: str, **kwargs: object) -> requests.Response:
        del url, kwargs
        return cast(requests.Response, responses.pop(0))

    client = KalshiPublicMarketDataClient(
        http_get=mixed_get,
        min_interval_seconds=0.25,
        monotonic=monotonic,
        sleep=fake_sleep,
    )
    cutoff = client.get_historical_cutoff()
    assert cutoff.market_settled_ts == datetime(2026, 10, 15, 0, 0, tzinfo=UTC)
    assert (
        client.list_series_markets("KXNFLGAME", include_historical=True, include_live=False) == ()
    )
    # Exact delays observed: 0.75 (lowercase retry-after), 1.25 (mixed-case X-RateLimit-Reset),
    # and 0.60 (extended pace from X-RateLimit-Remaining=25 + X-RateLimit-Reset=0.60).
    assert_allclose([0.75, 1.25, 0.60], [s for s in sleeps if s >= 0.5])


# ---------------------------------------------------------------------------
# 4. Source manifest, core coverage, and end-to-end FieldStore ingestion job
# ---------------------------------------------------------------------------


def test_source_manifest_and_daily_owned_scope_resolution() -> None:
    assert SOURCE.client == CLIENT_KALSHI_NFL_ODDS
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.owned_scope == ("nfl",)
    assert SOURCE.credentials == ()
    assert SOURCE.intraday is False
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.lists_own_instruments is True
    assert SOURCE.refresh is not None

    defs = {d.name: d for d in SOURCE.field_definitions}
    assert tuple(defs) == KALSHI_NFL_ODDS_FIELD_NAMES
    expected_bar_alignment = {
        KALSHI_HOME_MID: AlignmentPolicy.FFILL,
        KALSHI_HOME_BID: AlignmentPolicy.FFILL,
        KALSHI_HOME_ASK: AlignmentPolicy.FFILL,
        KALSHI_HOME_VOLUME: AlignmentPolicy.LAST_IN_GRID,
        KALSHI_HOME_OPEN_INTEREST: AlignmentPolicy.FFILL,
    }
    for name in KALSHI_NFL_BAR_FIELD_NAMES:
        assert defs[name].cadence is FieldCadence.BAR
        assert defs[name].alignment_policy is expected_bar_alignment[name]
        assert defs[name].carry == UNBOUNDED_CARRY
    for name in KALSHI_NFL_EVENT_FIELD_NAMES:
        assert defs[name].cadence is FieldCadence.EVENT
        assert defs[name].alignment_policy is AlignmentPolicy.FFILL
        assert defs[name].carry == UNBOUNDED_CARRY
        assert name in EVENT_FIELD_MAX_AGE_DAYS

    resolved = resolve_instruments_by_source(
        (SOURCE,),
        CoverageDeclaration(
            asset_classes=frozenset({AssetClass.US_EQUITY}), as_of=date(2026, 12, 14)
        ),
        CatalogInstrumentSnapshot(lister=lambda _ac: (), mark_lister=lambda: ()),
    )
    assert resolved == {CLIENT_KALSHI_NFL_ODDS: ("nfl",)}


def _make_discovery_get(games: list[dict[str, str]]) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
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
                g_day = str(g["kickoff_iso"])[:10].replace("-", "")
                s_day = str(g["slug"])[-10:].replace("-", "")
                if dates_param in (g_day, s_day):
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
                                            "team": {"displayName": g["home_name"]},
                                        },
                                        {
                                            "homeAway": "away",
                                            "team": {"displayName": g["away_name"]},
                                        },
                                    ]
                                }
                            ],
                        }
                    )
            return {"events": events}
        raise AssertionError(f"unexpected URL {url}")

    return get_json


def test_job_dry_run_execute_idempotent_and_future_game_handling(tmp_path: Path) -> None:
    kickoff_past = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    kickoff_future = datetime(2025, 11, 10, 23, 0, tzinfo=UTC)
    now_mid = datetime(2025, 11, 10, 12, 0, tzinfo=UTC)  # > 4h before future game

    games: list[dict[str, str]] = [
        {
            "slug": "nfl-atl-ind-2025-11-09",
            "event_id": "999100001",
            "home_name": "Indianapolis Colts",
            "away_name": "Atlanta Falcons",
            "kickoff_iso": "2025-11-09T18:00:00Z",
            "state": "post",
        },
        {
            "slug": "nfl-dal-phi-2025-11-10",
            "event_id": "999100002",
            "home_name": "Philadelphia Eagles",
            "away_name": "Dallas Cowboys",
            "kickoff_iso": "2025-11-10T23:00:00Z",
            "state": "pre",
        },
    ]
    kalshi_markets = (
        _market(
            "KXNFLGAME-25NOV09ATLIND-IND",
            "KXNFLGAME-25NOV09ATLIND",
            volume=15_000_000.0,
            close_time=datetime(2025, 11, 9, 21, 15, tzinfo=UTC),
        ),
        _market(
            "KXNFLGAME-25NOV09ATLIND-ATL",
            "KXNFLGAME-25NOV09ATLIND",
            volume=12_000_000.0,
            close_time=datetime(2025, 11, 9, 21, 15, tzinfo=UTC),
        ),
        _market(
            "KXNFLGAME-25NOV10DALPHI-PHI",
            "KXNFLGAME-25NOV10DALPHI",
            volume=5_000_000.0,
        ),
        _market(
            "KXNFLGAME-25NOV10DALPHI-DAL",
            "KXNFLGAME-25NOV10DALPHI",
            volume=4_000_000.0,
        ),
    )

    candles_by_ticker = {
        "KXNFLGAME-25NOV09ATLIND-IND": (
            _candle(
                kickoff_past - timedelta(minutes=30), 0.70, 0.72, volume=50.0, open_interest=1000.0
            ),
            _candle(
                kickoff_past - timedelta(minutes=10), 0.72, 0.74, volume=60.0, open_interest=1100.0
            ),
            _candle(
                kickoff_past - timedelta(minutes=2), 0.74, 0.76, volume=80.0, open_interest=1200.0
            ),
            _candle(
                kickoff_past + timedelta(minutes=10), 0.78, 0.80, volume=200.0, open_interest=1500.0
            ),
        ),
        "KXNFLGAME-25NOV09ATLIND-ATL": (
            _candle(kickoff_past - timedelta(minutes=30), 0.28, 0.30),
            _candle(kickoff_past - timedelta(minutes=10), 0.26, 0.28),
            _candle(kickoff_past - timedelta(minutes=2), 0.24, 0.26),
            _candle(kickoff_past + timedelta(minutes=10), 0.20, 0.22),
        ),
    }

    ports = KalshiSportsOddsPorts(
        get_json=_make_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: kalshi_markets if s == KALSHI_NFL_GAME_SERIES else (),
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: now_mid,
    )

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 11, 9),
        end=date(2025, 11, 10),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    # Dry-run writes nothing
    dry_events: list[dict[str, object]] = []
    dry_res = run_kalshi_nfl_odds_job(scope=scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 2
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "kalshi_nfl_odds_dry_run"
    assert (
        catalog.get_availability(
            KALSHI_HOME_MID, "polymarket_sports:nfl-atl-ind-2025-11-09", CLIENT_KALSHI_NFL_ODDS
        )
        is None
    )

    # Execute writes past game & skips future game cleanly without marking UNAVAILABLE
    exec_res = run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)
    assert exec_res.dry_run is False
    assert exec_res.games_ingested == ("polymarket_sports:nfl-atl-ind-2025-11-09",)
    assert exec_res.games_future_skipped == ("polymarket_sports:nfl-dal-phi-2025-11-10",)
    assert exec_res.observations_written == 4 * 5 + 3  # 4 bars x 5 BAR fields + 3 EVENT snapshots

    past_id = "polymarket_sports:nfl-atl-ind-2025-11-09"
    future_id = "polymarket_sports:nfl-dal-phi-2025-11-10"
    for field_name in KALSHI_NFL_ODDS_FIELD_NAMES:
        row = catalog.get_availability(field_name, past_id, CLIENT_KALSHI_NFL_ODDS)
        assert row is not None
        assert row.status is AvailabilityStatus.CACHED
        assert catalog.get_availability(field_name, future_id, CLIENT_KALSHI_NFL_ODDS) is None

    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_HOME_MID)], [0.71, 0.73, 0.75, 0.79]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_HOME_BID)], [0.70, 0.72, 0.74, 0.78]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_HOME_ASK)], [0.72, 0.74, 0.76, 0.80]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_HOME_VOLUME)], [50.0, 60.0, 80.0, 200.0]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_HOME_OPEN_INTEREST)],
        [1000.0, 1100.0, 1200.0, 1500.0],
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_PREGAME_T30M_HOME_PROB)], [0.71]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_PREGAME_T10M_HOME_PROB)], [0.73]
    )
    assert_allclose(
        [o.value for o in store.read_stored(past_id, KALSHI_PREGAME_T2M_HOME_PROB)], [0.75]
    )

    # Idempotent re-run with INSERT_MISSING adds zero duplicate rows
    rerun_res = run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)
    assert rerun_res.games_ingested == (past_id,)
    assert len(store.read_stored(past_id, KALSHI_HOME_MID)) == 4
    assert len(store.read_stored(past_id, KALSHI_PREGAME_T2M_HOME_PROB)) == 1

    # Non-NFL instruments rejected loudly
    bad_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2025, 11, 9),
        end=date(2025, 11, 10),
    )
    with pytest.raises(SourceCannotServeInstrumentError):
        run_kalshi_nfl_odds_job(scope=bad_scope, dry_run=False, ports=ports)
    del kickoff_future


def test_job_incremental_prekickoff_then_post_settlement_append(tmp_path: Path) -> None:
    kickoff = datetime(2026, 11, 8, 18, 0, tzinfo=UTC)
    t30 = kickoff - timedelta(minutes=30)
    t10 = kickoff - timedelta(minutes=10)
    t2 = kickoff - timedelta(minutes=2)
    game_state = ["pre"]
    now_box = [kickoff - timedelta(minutes=20)]  # Between T-30m and T-10m

    def dynamic_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        games = [
            {
                "slug": "nfl-cin-atl-2026-11-08",
                "event_id": "999200002",
                "home_name": "Atlanta Falcons",
                "away_name": "Cincinnati Bengals",
                "kickoff_iso": "2026-11-08T18:00:00Z",
                "state": game_state[0],
            }
        ]
        return _make_discovery_get(games)(url, params)

    live_markets = (
        _market("KXNFLGAME-26NOV08CINATL-ATL", "KXNFLGAME-26NOV08CINATL", volume=9_000_000.0),
        _market("KXNFLGAME-26NOV08CINATL-CIN", "KXNFLGAME-26NOV08CINATL", volume=8_000_000.0),
    )
    all_home = (
        _candle(t30, 0.37, 0.38),
        _candle(t10, 0.39, 0.40),
        _candle(t2, 0.40, 0.41),
        _candle(kickoff + timedelta(minutes=15), 0.50, 0.51),
    )
    all_away = (
        _candle(t30, 0.62, 0.63),
        _candle(t10, 0.60, 0.61),
        _candle(t2, 0.59, 0.60),
        _candle(kickoff + timedelta(minutes=15), 0.49, 0.50),
    )

    def fetch_candles(query: KalshiCandlestickQuery) -> tuple[KalshiCandlestick, ...]:
        src = all_home if query.ticker.endswith("-ATL") else all_away
        return tuple(
            c for c in src if query.start_ts <= int(c.end_period_ts.timestamp()) <= query.end_ts
        )

    ports = KalshiSportsOddsPorts(
        get_json=dynamic_get,
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: live_markets if s == KALSHI_NFL_GAME_SERIES else (),
        fetch_candlesticks=fetch_candles,
        now=lambda: now_box[0],
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2026, 11, 8),
        end=date(2026, 11, 8),
        write_mode=FieldSeriesWriteMode.APPEND_NEWER,
    )
    inst = "polymarket_sports:nfl-cin-atl-2026-11-08"

    # Pass 1 (T-20m): T-30m & early bar written; T-10m & T-2m NOT stamped UNAVAILABLE yet
    run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)
    assert (
        catalog.get_availability(KALSHI_PREGAME_T30M_HOME_PROB, inst, CLIENT_KALSHI_NFL_ODDS)
        is not None
    )
    assert (
        catalog.get_availability(KALSHI_PREGAME_T10M_HOME_PROB, inst, CLIENT_KALSHI_NFL_ODDS)
        is None
    )
    assert (
        catalog.get_availability(KALSHI_PREGAME_T2M_HOME_PROB, inst, CLIENT_KALSHI_NFL_ODDS) is None
    )
    assert_allclose([o.value for o in store.read_stored(inst, KALSHI_HOME_MID)], [0.375])

    # Pass 2 (post-settlement): remaining bars + T-10m + T-2m appended cleanly
    game_state[0] = "post"
    now_box[0] = kickoff + timedelta(hours=5)
    run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)
    assert_allclose(
        [o.value for o in store.read_stored(inst, KALSHI_HOME_MID)],
        [0.375, 0.395, 0.405, 0.505],
    )
    assert_allclose(
        [o.value for o in store.read_stored(inst, KALSHI_PREGAME_T30M_HOME_PROB)], [0.375]
    )
    assert_allclose(
        [o.value for o in store.read_stored(inst, KALSHI_PREGAME_T10M_HOME_PROB)], [0.395]
    )
    assert_allclose(
        [o.value for o in store.read_stored(inst, KALSHI_PREGAME_T2M_HOME_PROB)], [0.405]
    )


def test_anomalous_pre_kickoff_and_late_close_time_ingest_full_window(tmp_path: Path) -> None:
    """Anomalous pre-kickoff (-8h20m) or +14d close_time uses full [kickoff-4h, kickoff+6h]."""
    kickoff_tie = datetime(2025, 9, 29, 0, 20, tzinfo=UTC)
    kickoff_late = datetime(2026, 1, 18, 1, 0, tzinfo=UTC)
    now_after = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)

    games: list[dict[str, str]] = [
        {
            "slug": "nfl-gb-dal-2025-09-28",
            "event_id": "999100005",
            "home_name": "Dallas Cowboys",
            "away_name": "Green Bay Packers",
            "kickoff_iso": "2025-09-29T00:20:00Z",
            "state": "post",
        },
        {
            "slug": "nfl-sf-sea-2026-01-17",
            "event_id": "999100006",
            "home_name": "Seattle Seahawks",
            "away_name": "San Francisco 49ers",
            "kickoff_iso": "2026-01-18T01:00:00Z",
            "state": "post",
        },
    ]
    tie_close = datetime(2025, 9, 28, 16, 0, tzinfo=UTC)  # 8h20m before kickoff!
    tie_exp = datetime(2025, 9, 29, 3, 20, tzinfo=UTC)
    tie_settle = datetime(2025, 9, 29, 4, 31, 58, tzinfo=UTC)
    late_close = datetime(2026, 1, 31, 18, 0, tzinfo=UTC)  # 14 days post-game!
    late_exp = datetime(2026, 1, 18, 4, 0, tzinfo=UTC)

    markets = (
        replace(
            _market(
                "KXNFLGAME-25SEP28GBDAL-DAL",
                "KXNFLGAME-25SEP28GBDAL",
                volume=34_000_000.0,
                close_time=tie_close,
            ),
            expected_expiration_time=tie_exp,
            settlement_ts=tie_settle,
        ),
        replace(
            _market(
                "KXNFLGAME-25SEP28GBDAL-GB",
                "KXNFLGAME-25SEP28GBDAL",
                volume=34_000_000.0,
                close_time=tie_close,
            ),
            expected_expiration_time=tie_exp,
            settlement_ts=tie_settle,
        ),
        replace(
            _market(
                "KXNFLGAME-26JAN17SFSEA-SEA",
                "KXNFLGAME-26JAN17SFSEA",
                volume=40_000_000.0,
                close_time=late_close,
            ),
            expected_expiration_time=late_exp,
        ),
        replace(
            _market(
                "KXNFLGAME-26JAN17SFSEA-SF",
                "KXNFLGAME-26JAN17SFSEA",
                volume=30_000_000.0,
                close_time=late_close,
            ),
            expected_expiration_time=late_exp,
        ),
    )

    tie_bars_home = (
        _candle(
            kickoff_tie - timedelta(minutes=30), 0.26, 0.27, volume=500.0, open_interest=10_000.0
        ),
        _candle(
            kickoff_tie - timedelta(minutes=10), 0.25, 0.26, volume=600.0, open_interest=10_500.0
        ),
        _candle(
            kickoff_tie - timedelta(minutes=2), 0.25, 0.26, volume=700.0, open_interest=11_000.0
        ),
        _candle(
            kickoff_tie + timedelta(hours=3, minutes=56),
            0.49,
            0.51,
            volume=900.0,
            open_interest=12_000.0,
        ),
    )
    tie_bars_away = (
        _candle(kickoff_tie - timedelta(minutes=30), 0.73, 0.74),
        _candle(kickoff_tie - timedelta(minutes=10), 0.74, 0.75),
        _candle(kickoff_tie - timedelta(minutes=2), 0.74, 0.75),
        _candle(kickoff_tie + timedelta(hours=3, minutes=56), 0.49, 0.51),
    )
    late_bars_home = (
        _candle(kickoff_late - timedelta(minutes=30), 0.58, 0.60),
        _candle(kickoff_late - timedelta(minutes=10), 0.59, 0.61),
        _candle(kickoff_late - timedelta(minutes=2), 0.60, 0.62),
    )
    late_bars_away = (
        _candle(kickoff_late - timedelta(minutes=30), 0.40, 0.42),
        _candle(kickoff_late - timedelta(minutes=10), 0.39, 0.41),
        _candle(kickoff_late - timedelta(minutes=2), 0.38, 0.40),
    )
    candles_by_ticker = {
        "KXNFLGAME-25SEP28GBDAL-DAL": tie_bars_home,
        "KXNFLGAME-25SEP28GBDAL-GB": tie_bars_away,
        "KXNFLGAME-26JAN17SFSEA-SEA": late_bars_home,
        "KXNFLGAME-26JAN17SFSEA-SF": late_bars_away,
    }
    observed_queries: dict[str, tuple[int, int]] = {}

    def fetch_candles(query: KalshiCandlestickQuery) -> tuple[KalshiCandlestick, ...]:
        observed_queries[query.ticker] = (query.start_ts, query.end_ts)
        return tuple(
            c
            for c in candles_by_ticker.get(query.ticker, ())
            if query.start_ts <= int(c.end_period_ts.timestamp()) <= query.end_ts
        )

    ports = KalshiSportsOddsPorts(
        get_json=_make_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: markets if s == KALSHI_NFL_GAME_SERIES else (),
        fetch_candlesticks=fetch_candles,
        now=lambda: now_after,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    tie_inst = "polymarket_sports:nfl-gb-dal-2025-09-28"
    late_inst = "polymarket_sports:nfl-sf-sea-2026-01-17"
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=[tie_inst, late_inst],
        start=date(2025, 9, 28),
        end=date(2026, 1, 17),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    res = run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)

    assert res.games_ingested == (tie_inst, late_inst)
    assert res.games_unmatched == ()
    assert res.games_future_skipped == ()

    # Both games receive exact [kickoff - 4h, kickoff + 6h] windows (neither inverted nor +14d).
    assert observed_queries["KXNFLGAME-25SEP28GBDAL-DAL"] == (
        int((kickoff_tie - timedelta(hours=4)).timestamp()),
        int((kickoff_tie + timedelta(hours=6)).timestamp()),
    )
    assert observed_queries["KXNFLGAME-26JAN17SFSEA-SEA"] == (
        int((kickoff_late - timedelta(hours=4)).timestamp()),
        int((kickoff_late + timedelta(hours=6)).timestamp()),
    )

    for inst in (tie_inst, late_inst):
        for field_name in KALSHI_NFL_ODDS_FIELD_NAMES:
            row = catalog.get_availability(field_name, inst, CLIENT_KALSHI_NFL_ODDS)
            assert row is not None
            assert row.status is AvailabilityStatus.CACHED

    assert_allclose(
        [o.value for o in store.read_stored(tie_inst, KALSHI_HOME_MID)],
        [0.265, 0.255, 0.255, 0.50],
    )
    assert_allclose(
        [o.value for o in store.read_stored(tie_inst, KALSHI_PREGAME_T30M_HOME_PROB)], [0.265]
    )
    assert_allclose(
        [o.value for o in store.read_stored(tie_inst, KALSHI_PREGAME_T10M_HOME_PROB)], [0.255]
    )
    assert_allclose(
        [o.value for o in store.read_stored(tie_inst, KALSHI_PREGAME_T2M_HOME_PROB)], [0.255]
    )


def test_settled_empty_candle_window_marks_unavailable_while_future_stays_skipped(
    tmp_path: Path,
) -> None:
    """Settled target with candle_window=None stamps UNAVAILABLE; future pre-game stays skipped."""
    now_early = datetime(2025, 11, 10, 12, 0, tzinfo=UTC)  # > 4h before both 23:00Z kickoffs
    games: list[dict[str, str]] = [
        {
            "slug": "nfl-buf-kc-2025-11-10",
            "event_id": "999100003",
            "home_name": "Kansas City Chiefs",
            "away_name": "Buffalo Bills",
            "kickoff_iso": "2025-11-10T23:00:00Z",
            "state": "post",  # cancelled/settled before kickoff - 4h -> candle_window is None
        },
        {
            "slug": "nfl-dal-phi-2025-11-10",
            "event_id": "999100004",
            "home_name": "Philadelphia Eagles",
            "away_name": "Dallas Cowboys",
            "kickoff_iso": "2025-11-10T23:00:00Z",
            "state": "pre",  # normal future game -> must remain future_skipped
        },
    ]
    markets = (
        _market(
            "KXNFLGAME-25NOV10BUFKC-KC",
            "KXNFLGAME-25NOV10BUFKC",
            volume=2_000_000.0,
            close_time=datetime(2025, 11, 10, 11, 0, tzinfo=UTC),
        ),
        _market(
            "KXNFLGAME-25NOV10BUFKC-BUF",
            "KXNFLGAME-25NOV10BUFKC",
            volume=2_000_000.0,
            close_time=datetime(2025, 11, 10, 11, 0, tzinfo=UTC),
        ),
        _market("KXNFLGAME-25NOV10DALPHI-PHI", "KXNFLGAME-25NOV10DALPHI", volume=5_000_000.0),
        _market("KXNFLGAME-25NOV10DALPHI-DAL", "KXNFLGAME-25NOV10DALPHI", volume=4_000_000.0),
    )

    ports = KalshiSportsOddsPorts(
        get_json=_make_discovery_get(games),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: markets if s == KALSHI_NFL_GAME_SERIES else (),
        fetch_candlesticks=lambda _q: (),
        now=lambda: now_early,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    cancelled_id = "polymarket_sports:nfl-buf-kc-2025-11-10"
    future_id = "polymarket_sports:nfl-dal-phi-2025-11-10"
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 11, 10),
        end=date(2025, 11, 10),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    res = run_kalshi_nfl_odds_job(scope=scope, dry_run=False, ports=ports)

    assert res.games_ingested == ()
    assert res.games_unmatched == (cancelled_id,)
    assert res.games_future_skipped == (future_id,)
    for field_name in KALSHI_NFL_ODDS_FIELD_NAMES:
        cancelled_row = catalog.get_availability(field_name, cancelled_id, CLIENT_KALSHI_NFL_ODDS)
        assert cancelled_row is not None
        assert cancelled_row.status is AvailabilityStatus.UNAVAILABLE
        assert catalog.get_availability(field_name, future_id, CLIENT_KALSHI_NFL_ODDS) is None


def test_build_sports_ingestion_outcome_includes_orientation_rejected(tmp_path: Path) -> None:
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_nfl_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    rejected_cached = "polymarket_sports:nfl-gb-dal-2025-09-28"
    rejected_unavail = "polymarket_sports:nfl-atl-ind-2025-11-09"
    # Seed cached rows on one orientation-rejected instrument so build_ingestion_outcome reports it
    # if and only if games_orientation_rejected is included in all_targets.
    kickoff = datetime(2025, 9, 29, 0, 20, tzinfo=UTC)
    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="nfl-gb-dal-2025-09-28",
            home_ticker="KXNFLGAME-25SEP28GBDAL-DAL",
            away_ticker=None,
            kickoff_utc=kickoff,
            now_utc=kickoff + timedelta(hours=4),
        ),
        home_candles=(_candle(kickoff - timedelta(minutes=30), 0.26, 0.27),),
    )
    register_definitions(catalog, list(kalshi_nfl_odds_field_definitions()))
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=[rejected_cached, rejected_unavail],
        start=date(2025, 9, 28),
        end=date(2025, 11, 9),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    write_and_stamp_field_series(
        scope,
        instrument_id=rejected_cached,
        field_names=KALSHI_NFL_ODDS_FIELD_NAMES,
        observations_by_field=series.observations_by_field,
        policy=FieldSeriesStampPolicy(
            client=CLIENT_KALSHI_NFL_ODDS, mark_empty_unavailable=True, skip_empty=False
        ),
    )
    write_and_stamp_field_series(
        scope,
        instrument_id=rejected_unavail,
        field_names=KALSHI_NFL_ODDS_FIELD_NAMES,
        observations_by_field={name: () for name in KALSHI_NFL_ODDS_FIELD_NAMES},
        policy=FieldSeriesStampPolicy(
            client=CLIENT_KALSHI_NFL_ODDS, mark_empty_unavailable=True, skip_empty=False
        ),
    )

    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=cast(IngestionPorts, object()),
    )
    run_result = KalshiSportsOddsRunResult(
        targets_discovered=2,
        games_ingested=(),
        games_unmatched=(),
        games_future_skipped=(),
        observations_written=0,
        dry_run=False,
        games_orientation_rejected=(rejected_cached, rejected_unavail),
    )
    outcome = build_sports_ingestion_outcome(CLIENT_KALSHI_NFL_ODDS, run_result, ctx)
    assert outcome.instruments_ingested == (rejected_cached,)
    assert outcome.observations_written == 8


def test_market_reference_end_time_falls_back_when_close_time_out_of_bounds() -> None:
    kickoff = datetime(2025, 9, 29, 0, 20, tzinfo=UTC)
    expected_end = kickoff + timedelta(hours=3)
    min_end = expected_end - timedelta(hours=16)
    max_end = expected_end + timedelta(hours=16)
    settle_ts = datetime(2025, 9, 29, 4, 31, 58, tzinfo=UTC)

    # 1. Terminal market with >16h pre-kickoff bogus close_time falls back to settlement_ts.
    early_with_settle = replace(
        _market(
            "KXNFLGAME-25SEP28GBDAL-DAL",
            "KXNFLGAME-25SEP28GBDAL",
            volume=34_000_000.0,
            close_time=kickoff - timedelta(hours=20),
        ),
        expected_expiration_time=expected_end,
        settlement_ts=settle_ts,
    )
    assert (
        _market_reference_end_time(early_with_settle, min_end=min_end, max_end=max_end) == settle_ts
    )

    # 2. Without settlement_ts, falls back to expected_expiration_time (and matches NFL game).
    early_with_exp_only = replace(early_with_settle, settlement_ts=None)
    early_away = replace(
        _market(
            "KXNFLGAME-25SEP28GBDAL-GB",
            "KXNFLGAME-25SEP28GBDAL",
            volume=34_000_000.0,
            close_time=kickoff - timedelta(hours=20),
        ),
        expected_expiration_time=expected_end,
    )
    assert (
        _market_reference_end_time(early_with_exp_only, min_end=min_end, max_end=max_end)
        == expected_end
    )
    matched_early = match_nfl_game(
        "nfl-gb-dal-2025-09-28",
        (early_with_exp_only, early_away),
        _CUTOFF,
        espn_home_name="Dallas Cowboys",
        kickoff_utc=kickoff,
    )
    assert matched_early is not None
    assert matched_early.home_ticker == "KXNFLGAME-25SEP28GBDAL-DAL"

    # 3. Terminal market with +14d late close_time (e.g. 26JAN17SFSEA) falls back and matches.
    late_home = replace(early_with_exp_only, close_time=kickoff + timedelta(days=14))
    late_away = replace(early_away, close_time=kickoff + timedelta(days=14))
    assert _market_reference_end_time(late_home, min_end=min_end, max_end=max_end) == expected_end
    matched_late = match_nfl_game(
        "nfl-gb-dal-2025-09-28",
        (late_home, late_away),
        _CUTOFF,
        espn_home_name="Dallas Cowboys",
        kickoff_utc=kickoff,
    )
    assert matched_late is not None
    assert matched_late.event_ticker == "KXNFLGAME-25SEP28GBDAL"

    # 4. When ALL timestamps are out of bounds (wrong rematch game), matcher still rejects!
    wrong_game_ts = kickoff + timedelta(hours=30)
    wrong_home = replace(
        early_with_settle,
        close_time=wrong_game_ts,
        settlement_ts=wrong_game_ts + timedelta(hours=1),
        expected_expiration_time=wrong_game_ts,
    )
    wrong_away = replace(
        early_away,
        close_time=wrong_game_ts,
        expected_expiration_time=wrong_game_ts,
    )
    assert (
        match_nfl_game(
            "nfl-gb-dal-2025-09-28",
            (wrong_home, wrong_away),
            _CUTOFF,
            espn_home_name="Dallas Cowboys",
            kickoff_utc=kickoff,
        )
        is None
    )

    # 5. Non-terminal ACTIVE market must NEVER fall back from out-of-bounds expected_expiration_time
    #    to a multi-day buffer close_time that happens to land in the queried window.
    active_exp = kickoff - timedelta(hours=24)
    active_buffer_close = expected_end + timedelta(hours=1)
    active_market = replace(
        early_with_settle,
        status=KalshiMarketStatus.ACTIVE,
        expected_expiration_time=active_exp,
        close_time=active_buffer_close,
        settlement_ts=None,
        is_historical=False,
    )
    assert _market_reference_end_time(active_market, min_end=min_end, max_end=max_end) == active_exp


def test_an_exhausted_429_is_a_typed_rate_limit_so_ingestion_defers() -> None:
    client = KalshiPublicMarketDataClient(
        http_get=lambda _url, **_kw: cast(
            requests.Response, _FakeResponse({}, status_code=429, headers={"Retry-After": "0"})
        ),
        min_interval_seconds=0.0,
        sleep=lambda _s: None,
    )

    with pytest.raises(VenueRateLimitError) as caught:
        client.get_historical_cutoff()

    assert caught.value.http_status == 429
