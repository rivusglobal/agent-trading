"""Unit, player-matching, PIT, BarGrid, coexistence, and job tests for Kalshi Tennis."""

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
    CLIENT_KALSHI_TENNIS_ODDS,
    KALSHI_ATP_CHALLENGER_SERIES,
    KALSHI_ATP_MATCH_SERIES,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
    KALSHI_TENNIS_BAR_FIELD_NAMES,
    KALSHI_TENNIS_EVENT_FIELD_NAMES,
    KALSHI_TENNIS_ODDS_CLI_NAME,
    KALSHI_TENNIS_ODDS_FIELD_NAMES,
    KALSHI_TENNIS_OWNED_SCOPE,
    KALSHI_WTA_CHALLENGER_SERIES,
    KALSHI_WTA_MATCH_SERIES,
)
from rivus.adapters.kalshi.market_data.errors import KalshiOrientationError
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
    is_doubles_player_name,
    match_tennis_game,
    normalize_tennis_player_name,
    parse_polymarket_tennis_slug,
    tennis_player_match_score,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import (
    KalshiOddsTarget,
    KalshiSportsOddsPorts,
    _candlestick_window,
)
from rivus.adapters.kalshi.market_data.sports_odds_parser import build_kalshi_sports_game_series
from rivus.adapters.kalshi.market_data.tennis_odds_job import run_kalshi_tennis_odds_job
from rivus.adapters.kalshi.market_data.tennis_odds_source import (
    SOURCE as TENNIS_SOURCE,
)
from rivus.adapters.kalshi.market_data.tennis_odds_source import (
    kalshi_tennis_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCandlestickQuery,
    KalshiCutoff,
    KalshiMarketStatus,
    KalshiMarketSummary,
    KalshiSportsMatch,
    KalshiSportsSeriesContext,
    KalshiTennisMatchQuery,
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
        {
            **existing,
            NFL_SOURCE.client: NFL_SOURCE,
            NBA_SOURCE.client: NBA_SOURCE,
            TENNIS_SOURCE.client: TENNIS_SOURCE,
        },
    )
    yield


def _market(
    ticker: str,
    event_ticker: str,
    player_name: str,
    *,
    series_ticker: str = KALSHI_ATP_MATCH_SERIES,
    close_time: datetime | None = None,
) -> KalshiMarketSummary:
    return KalshiMarketSummary(
        ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        status=(
            KalshiMarketStatus.FINALIZED if close_time is not None else KalshiMarketStatus.ACTIVE
        ),
        volume=500_000.0,
        open_time=None,
        close_time=close_time,
        expected_expiration_time=None,
        settlement_ts=None,
        yes_sub_title=player_name,
        title=f"{player_name} wins" if player_name else "",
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


def test_tennis_slug_parsing_and_player_name_normalization() -> None:
    parsed_atp = parse_polymarket_tennis_slug("polymarket_sports:atp-medvede-tsitsip-2026-10-14")
    assert parsed_atp.slug == "atp-medvede-tsitsip-2026-10-14"
    assert parsed_atp.tour_code == "atp"
    assert parsed_atp.match_date == date(2026, 10, 14)

    # Shared-surname singles matchups (e.g. Andreeva vs Andreeva) stay valid slugs.
    parsed_sisters = parse_polymarket_tennis_slug("wta-andreev-andreev-2026-05-01")
    assert parsed_sisters.tour_code == "wta"
    assert parsed_sisters.first_slug_token == "andreev"
    assert parsed_sisters.second_slug_token == "andreev"

    for bad_slug in (
        "nba-sas-nyk-2025-12-16",
        "nfl-kc-buf-2026-01-18",
        "atp-doubles-sinner-sonego-2026-10-14",
        "atp-onlyone-2026-10-14",
        "atp-a-b-2026-02-30",
    ):
        with pytest.raises(ValueError):
            parse_polymarket_tennis_slug(bad_slug)

    # Diacritics, Polish/Nordic/Balkan letters, apostrophes, hyphens, initials, multi-word surnames.
    assert normalize_tennis_player_name("Iga Świątek") == "iga swiatek"
    assert normalize_tennis_player_name("Łukasz Kubot") == "lukasz kubot"
    assert normalize_tennis_player_name("Novak Đoković") == "novak dokovic"
    assert normalize_tennis_player_name("Félix Auger-Aliassime") == "felix auger aliassime"
    assert normalize_tennis_player_name("Christopher O'Connell") == "christopher oconnell"
    assert normalize_tennis_player_name("Botic Van de Zandschulp") == "botic van de zandschulp"
    assert is_doubles_player_name("Sinner / Sonego") is True
    assert is_doubles_player_name("Errani & Paolini") is True
    assert normalize_tennis_player_name("Sinner / Sonego") == ""

    # Tier 4: exact / diacritic / hyphen / apostrophe / East-Asian reversed order.
    assert tennis_player_match_score("Iga Swiatek", "Iga Świątek") == 4
    assert tennis_player_match_score("Félix Auger-Aliassime", "Felix Auger Aliassime") == 4
    assert tennis_player_match_score("Qinwen Zheng", "Zheng Qinwen") == 4
    assert tennis_player_match_score("Christopher O'Connell", "Christopher Oconnell") == 4

    # Tier 3: middle names, compound Hispanic/Brazilian/Dutch surnames, initials.
    assert tennis_player_match_score("Tomas Etcheverry", "Tomas Martin Etcheverry") == 3
    assert tennis_player_match_score("Facundo Acosta", "Facundo Diaz Acosta") == 3
    assert tennis_player_match_score("Diego Dedura-Palomero", "Diego Dedura") == 3
    assert tennis_player_match_score("Joao Lucas Da Silva", "Joao Lucas Reis Da Silva") == 3
    assert tennis_player_match_score("Guiomar Maristany", "Guiomar Maristany Zuleta de Reales") == 3
    assert tennis_player_match_score("Mayar Sherif", "Mayar Sherif Ahmed Abdelaziz") == 3
    assert tennis_player_match_score("J.J. Wolf", "Jeffrey John Wolf") == 3
    assert tennis_player_match_score("JJ Wolf", "J.J. Wolf") == 3
    assert tennis_player_match_score("C. Alcaraz", "Carlos Alcaraz") == 3

    # Tier 2: German/Danish digraphs & Cyrillic/Arabic transliterations (with first-name guard).
    assert tennis_player_match_score("Elmer Moeller", "Elmer Moller") == 2
    assert tennis_player_match_score("Petr Nesterov", "Pyotr Nesterov") == 2
    assert tennis_player_match_score("Abedallah Shelbayh", "Abdullah Shelbayh") == 2
    assert tennis_player_match_score("Alexander Shevchenko", "Aleksandr Shevchenko") == 2
    assert tennis_player_match_score("Yulia Starodubtseva", "Yuliia Starodubtseva") == 2

    # Strict false-positive rejections: siblings, same surname different first name, doubles.
    assert tennis_player_match_score("Elmer Moeller", "Marvin Moeller") == 0
    assert tennis_player_match_score("Stefanos Sakellaridis", "Dimitris Sakellaridis") == 0
    assert tennis_player_match_score("Mirra Andreeva", "Erika Andreeva") == 0
    assert tennis_player_match_score("Laura Samson", "Liudmila Samsonova") == 0
    assert tennis_player_match_score("Tessa Brockmann", "Lucia Bronzetti") == 0
    assert tennis_player_match_score("Jannik Sinner / Lorenzo Sonego", "Jannik Sinner") == 0


def test_tennis_matcher_all_4_series_date_lag_rematch_walkover_and_orientation_safety() -> None:
    markets = (
        # 1. KXATPMATCH (main tour)
        replace(
            _market(
                "KXATPMATCH-26OCT14MEDTSI-MED",
                "KXATPMATCH-26OCT14MEDTSI",
                "Daniil Medvedev",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 11, 30, tzinfo=UTC),
            ),
            volume=350_000.0,
        ),
        replace(
            _market(
                "KXATPMATCH-26OCT14MEDTSI-TSI",
                "KXATPMATCH-26OCT14MEDTSI",
                "Stefanos Tsitsipas",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 11, 30, tzinfo=UTC),
            ),
            volume=840_000.0,
        ),
        # 2. KXATPCHALLENGERMATCH (rain-delayed slug Oct 11 -> kickoff Oct 13, transliteration)
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT13KECSHE-KEC",
                "KXATPCHALLENGERMATCH-26OCT13KECSHE",
                "Miomir Kecmanovic",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 13, 13, 25, tzinfo=UTC),
            ),
            volume=410_000.0,
        ),
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT13KECSHE-SHE",
                "KXATPCHALLENGERMATCH-26OCT13KECSHE",
                "Aleksandr Shevchenko",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 13, 13, 25, tzinfo=UTC),
            ),
            volume=390_000.0,
        ),
        # 3. KXWTAMATCH (slug Oct 14, Kalshi event Oct 13, Ann Li uses 3-letter first name ANN)
        replace(
            _market(
                "KXWTAMATCH-26OCT13SABANN-SAB",
                "KXWTAMATCH-26OCT13SABANN",
                "Aryna Sabalenka",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 13, 30, tzinfo=UTC),
            ),
            volume=4_000_000.0,
        ),
        replace(
            _market(
                "KXWTAMATCH-26OCT13SABANN-ANN",
                "KXWTAMATCH-26OCT13SABANN",
                "Ann Li",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 13, 30, tzinfo=UTC),
            ),
            volume=2_900_000.0,
        ),
        # 4. KXWTACHALLENGERMATCH (active upcoming match + 2-letter surname particle DE)
        replace(
            _market(
                "KXWTACHALLENGERMATCH-26DEC15DEGOR-DE",
                "KXWTACHALLENGERMATCH-26DEC15DEGOR",
                "Samira de Stefano",
                series_ticker=KALSHI_WTA_CHALLENGER_SERIES,
                close_time=datetime(2026, 12, 22, 10, 10, tzinfo=UTC),
            ),
            volume=1_250.0,
            expected_expiration_time=datetime(2026, 12, 15, 13, 10, tzinfo=UTC),
            status=KalshiMarketStatus.ACTIVE,
            is_historical=False,
        ),
        replace(
            _market(
                "KXWTACHALLENGERMATCH-26DEC15DEGOR-GOR",
                "KXWTACHALLENGERMATCH-26DEC15DEGOR",
                "Ekaterine Gorgodze",
                series_ticker=KALSHI_WTA_CHALLENGER_SERIES,
                close_time=datetime(2026, 12, 22, 10, 10, tzinfo=UTC),
            ),
            volume=980.0,
            expected_expiration_time=datetime(2026, 12, 15, 13, 10, tzinfo=UTC),
            status=KalshiMarketStatus.ACTIVE,
            is_historical=False,
        ),
        # 5. Zero-volume walkover event (MUST be skipped cleanly)
        replace(
            _market(
                "KXATPMATCH-26OCT14WALKOV-SIN",
                "KXATPMATCH-26OCT14WALKOV",
                "Jannik Sinner",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 10, 0, tzinfo=UTC),
            ),
            volume=0.0,
        ),
        replace(
            _market(
                "KXATPMATCH-26OCT14WALKOV-ALC",
                "KXATPMATCH-26OCT14WALKOV",
                "Carlos Alcaraz",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 10, 0, tzinfo=UTC),
            ),
            volume=0.0,
        ),
        # 6. Prior-day vs next-day rematch disambiguation (same two players)
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT10HARKAC-HAR",
                "KXATPCHALLENGERMATCH-26OCT10HARKAC",
                "Jay Friend",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 11, 5, 15, tzinfo=UTC),
            ),
            volume=150_000.0,
        ),
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT10HARKAC-KAC",
                "KXATPCHALLENGERMATCH-26OCT10HARKAC",
                "Alibek Kachmazov",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 11, 5, 15, tzinfo=UTC),
            ),
            volume=140_000.0,
        ),
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT13KACHAR-HAR",
                "KXATPCHALLENGERMATCH-26OCT13KACHAR",
                "Jay Friend",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 14, 5, 15, tzinfo=UTC),
            ),
            volume=900_000.0,
        ),
        replace(
            _market(
                "KXATPCHALLENGERMATCH-26OCT13KACHAR-KAC",
                "KXATPCHALLENGERMATCH-26OCT13KACHAR",
                "Alibek Kachmazov",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=datetime(2026, 10, 14, 5, 15, tzinfo=UTC),
            ),
            volume=850_000.0,
        ),
    )

    # Strict Home-YES orientation: Tsitsipas is Polymarket home -> home_ticker MUST be TSI!
    atp_match = match_tennis_game(
        KalshiTennisMatchQuery(
            slug="atp-tsitsip-medvede-2026-10-14",
            home_player="Stefanos Tsitsipas",
            away_player="Daniil Medvedev",
            kickoff_utc=datetime(2026, 10, 14, 9, 30, tzinfo=UTC),
        ),
        markets,
        _CUTOFF,
    )
    assert atp_match is not None
    assert atp_match.series_ticker == KALSHI_ATP_MATCH_SERIES
    assert atp_match.home_ticker == "KXATPMATCH-26OCT14MEDTSI-TSI"
    assert atp_match.away_ticker == "KXATPMATCH-26OCT14MEDTSI-MED"
    assert atp_match.is_historical is True

    # Challenger + rain-delayed slug Oct 11 -> kickoff Oct 13 + Cyrillic transliteration
    chal_match = match_tennis_game(
        KalshiTennisMatchQuery(
            slug="atp-kecmano-shevche-2026-10-11",
            home_player="Miomir Kecmanovic",
            away_player="Alexander Shevchenko",
            kickoff_utc=datetime(2026, 10, 13, 11, 5, tzinfo=UTC),
        ),
        markets,
        _CUTOFF,
    )
    assert chal_match is not None
    assert chal_match.series_ticker == KALSHI_ATP_CHALLENGER_SERIES
    assert chal_match.home_ticker == "KXATPCHALLENGERMATCH-26OCT13KECSHE-KEC"
    assert chal_match.away_ticker == "KXATPCHALLENGERMATCH-26OCT13KECSHE-SHE"

    # WTA main tour with +/- 1 day slug lag & Ann Li -> ANN suffix
    wta_match = match_tennis_game(
        KalshiTennisMatchQuery(
            slug="wta-li-sabalen-2026-10-14",
            home_player="Ann Li",
            away_player="Aryna Sabalenka",
            kickoff_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
        ),
        markets,
        _CUTOFF,
    )
    assert wta_match is not None
    assert wta_match.series_ticker == KALSHI_WTA_MATCH_SERIES
    assert wta_match.home_ticker == "KXWTAMATCH-26OCT13SABANN-ANN"
    assert wta_match.away_ticker == "KXWTAMATCH-26OCT13SABANN-SAB"

    # WTA Challenger active upcoming match uses expected_expiration_time (not +7d close_time)
    wta_chal = match_tennis_game(
        KalshiTennisMatchQuery(
            slug="wta-destefa-gorgodz-2026-12-15",
            home_player="Samira de Stefano",
            away_player="Ekaterine Gorgodze",
            kickoff_utc=datetime(2026, 12, 15, 11, 0, tzinfo=UTC),
        ),
        markets,
        _CUTOFF,
    )
    assert wta_chal is not None
    assert wta_chal.series_ticker == KALSHI_WTA_CHALLENGER_SERIES
    assert wta_chal.home_ticker == "KXWTACHALLENGERMATCH-26DEC15DEGOR-DE"
    assert wta_chal.away_ticker == "KXWTACHALLENGERMATCH-26DEC15DEGOR-GOR"
    assert wta_chal.is_historical is False

    # Active rematch guard: out-of-bounds expected_expiration_time MUST reject even when the
    # active contract's multi-day buffer close_time falls inside the next day's match window.
    active_rematch = (
        replace(
            _market(
                "KXWTAMATCH-26DEC15SABANN-ANN",
                "KXWTAMATCH-26DEC15SABANN",
                "Ann Li",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=datetime(2026, 12, 17, 13, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 15, 13, 0, tzinfo=UTC),
            is_historical=False,
        ),
        replace(
            _market(
                "KXWTAMATCH-26DEC15SABANN-SAB",
                "KXWTAMATCH-26DEC15SABANN",
                "Aryna Sabalenka",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=datetime(2026, 12, 17, 13, 0, tzinfo=UTC),
            ),
            status=KalshiMarketStatus.ACTIVE,
            expected_expiration_time=datetime(2026, 12, 15, 13, 0, tzinfo=UTC),
            is_historical=False,
        ),
    )
    assert (
        match_tennis_game(
            KalshiTennisMatchQuery(
                slug="wta-li-sabalen-2026-12-16",
                home_player="Ann Li",
                away_player="Aryna Sabalenka",
                kickoff_utc=datetime(2026, 12, 16, 16, 0, tzinfo=UTC),
            ),
            active_rematch,
            _CUTOFF,
        )
        is None
    )

    # Rematch disambiguation: Oct 11 match picks 26OCT10HARKAC, NOT higher-volume 26OCT13KACHAR!
    rematch_first = match_tennis_game(
        KalshiTennisMatchQuery(
            slug="atp-friend-kachmaz-2026-10-11",
            home_player="Jay Dylan Friend",
            away_player="Alibek Kachmazov",
            kickoff_utc=datetime(2026, 10, 11, 3, 5, tzinfo=UTC),
        ),
        markets,
        _CUTOFF,
    )
    assert rematch_first is not None
    assert rematch_first.event_ticker == "KXATPCHALLENGERMATCH-26OCT10HARKAC"
    assert rematch_first.home_ticker == "KXATPCHALLENGERMATCH-26OCT10HARKAC-HAR"

    # Zero-volume walkover skipped cleanly; doubles skipped cleanly; cross-tour never matches.
    assert (
        match_tennis_game(
            KalshiTennisMatchQuery(
                slug="atp-sinner-alcaraz-2026-10-14",
                home_player="Jannik Sinner",
                away_player="Carlos Alcaraz",
                kickoff_utc=datetime(2026, 10, 14, 8, 0, tzinfo=UTC),
            ),
            markets,
            _CUTOFF,
        )
        is None
    )
    assert (
        match_tennis_game(
            KalshiTennisMatchQuery(
                slug="atp-sinner-alcaraz-2026-10-14",
                home_player="Jannik Sinner / Lorenzo Sonego",
                away_player="Carlos Alcaraz / Rafael Nadal",
            ),
            markets,
            _CUTOFF,
        )
        is None
    )
    assert (
        match_tennis_game(
            KalshiTennisMatchQuery(
                slug="wta-medvede-tsitsip-2026-10-14",
                home_player="Daniil Medvedev",
                away_player="Stefanos Tsitsipas",
            ),
            markets,
            _CUTOFF,
        )
        is None
    )

    # Ambiguous orientation guard: identical-score two-way tie MUST return None, never flip.
    ambiguous_markets = (
        replace(
            _market(
                "KXATPMATCH-26OCT14SMISMI-SM1",
                "KXATPMATCH-26OCT14SMISMI",
                "J. Smith",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
            ),
            volume=50_000.0,
        ),
        replace(
            _market(
                "KXATPMATCH-26OCT14SMISMI-SM2",
                "KXATPMATCH-26OCT14SMISMI",
                "J. Smith",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
            ),
            volume=50_000.0,
        ),
    )
    assert (
        match_tennis_game(
            KalshiTennisMatchQuery(
                slug="atp-smith-smith-2026-10-14",
                home_player="John Smith",
                away_player="James Smith",
            ),
            ambiguous_markets,
            _CUTOFF,
        )
        is None
    )


def test_tennis_pit_pair_sum_and_1m_and_15s_bar_grid_alignment(tmp_path: Path) -> None:
    """Prove strict PIT pre-match snapshots (T-30m/T-10m/T-2m), NaN on missing/crossed quotes,
    home + away YES mid ~ 1.0 cross-check, and 1m + 15s BarGrid alignment (FFILL quotes/OI,
    LAST_IN_GRID volume with zero 4x duplication)."""
    match_start = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)
    t30 = match_start - timedelta(minutes=30)
    t10 = match_start - timedelta(minutes=10)
    t2 = match_start - timedelta(minutes=2)
    m0 = match_start + timedelta(minutes=1)  # 12:01:00Z valid quote
    m1 = match_start + timedelta(minutes=2)  # 12:02:00Z missing ask -> NaN break
    m2 = match_start + timedelta(minutes=3)  # 12:03:00Z crossed quote -> NaN break
    m3 = match_start + timedelta(minutes=4)  # 12:04:00Z valid quote resumes

    # Made-up quotes.
    home_candles = (
        _candle(t30, 0.80, 0.81, volume=420.0, open_interest=810_000.0),
        _candle(t30 + timedelta(seconds=1), 0.99, 1.00, volume=5.0, open_interest=810_005.0),
        _candle(t10, 0.94, 0.95, volume=615.0, open_interest=820_000.0),
        _candle(t2, 0.91, 0.92, volume=710.0, open_interest=830_000.0),
        _candle(m0, 0.88, 0.90, volume=920.0, open_interest=845_000.0),
        _candle(m1, 0.89, None, volume=130.0, open_interest=845_100.0),
        _candle(m2, 0.92, 0.90, volume=110.0, open_interest=845_200.0),
        _candle(m3, 0.86, 0.88, volume=980.0, open_interest=850_000.0),
    )
    away_candles = (
        _candle(t30, 0.19, 0.20),
        _candle(t10, 0.05, 0.06),
        _candle(t2, 0.08, 0.09),
        _candle(m0, 0.10, 0.12),
        _candle(m3, 0.12, 0.14),
    )

    series = build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug="wta-sabalen-li-2026-10-14",
            home_ticker="KXWTAMATCH-26OCT13SABANN-SAB",
            away_ticker="KXWTAMATCH-26OCT13SABANN-ANN",
            kickoff_utc=match_start,
            now_utc=match_start + timedelta(hours=3),
        ),
        home_candles=home_candles,
        away_candles=away_candles,
    )
    assert series.bars_skipped_invalid_quote == 2
    assert series.pair_sum_median_error is not None
    assert_allclose(series.pair_sum_median_error, 0.0, atol=1e-9)

    store = FieldStore(
        {d.name: d for d in kalshi_tennis_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:wta-sabalen-li-2026-10-14"
    for field_name, rows in series.observations_by_field.items():
        if rows:
            store.append_many(inst, field_name, rows)

    # 1. Native 1m BarGrid compatibility (ATP/WTA native bar frequency)
    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    for field_name, snap_ts, expected in (
        (KALSHI_PREGAME_T30M_HOME_PROB, t30, 0.805),
        (KALSHI_PREGAME_T10M_HOME_PROB, t10, 0.945),
        (KALSHI_PREGAME_T2M_HOME_PROB, t2, 0.915),
    ):
        assert math.isnan(
            store.read_aligned(inst, field_name, 1, grid_1m, snap_ts - timedelta(minutes=1))[0]
        )
        assert_allclose(store.read_aligned(inst, field_name, 1, grid_1m, snap_ts)[0], expected)

    mids_1m = store.read_aligned(inst, KALSHI_HOME_MID, 4, grid_1m, m3)
    assert_allclose(mids_1m[0], 0.89)
    assert math.isnan(mids_1m[1])
    assert math.isnan(mids_1m[2])
    assert_allclose(mids_1m[3], 0.87)
    vols_1m = store.read_aligned(inst, KALSHI_HOME_VOLUME, 4, grid_1m, m3)
    assert_allclose(vols_1m, [920.0, 130.0, 110.0, 980.0])

    # 2. 15s BarGrid compatibility: FFILL quotes/OI carry across 4 slots, LAST_IN_GRID volume emits
    #    once per 1m bar (zero 4x duplication), NaN breaks FFILL on missing/crossed minutes.
    grid_15s = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_MID, 1, grid_15s, m0 - timedelta(seconds=15))[0],
        0.915,
    )
    asof_m0_45 = m0 + timedelta(seconds=45)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_MID, 4, grid_15s, asof_m0_45), [0.89] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_BID, 4, grid_15s, asof_m0_45), [0.88] * 4)
    assert_allclose(store.read_aligned(inst, KALSHI_HOME_ASK, 4, grid_15s, asof_m0_45), [0.90] * 4)
    assert_allclose(
        store.read_aligned(inst, KALSHI_HOME_OPEN_INTEREST, 4, grid_15s, asof_m0_45),
        [845_000.0] * 4,
    )
    vols_15s = store.read_aligned(inst, KALSHI_HOME_VOLUME, 4, grid_15s, asof_m0_45)
    assert_allclose(vols_15s[0], 920.0)
    assert all(math.isnan(v) for v in vols_15s[1:])

    for bad_ts in (m1, m2):
        for quote_field in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK):
            assert all(
                math.isnan(v)
                for v in store.read_aligned(
                    inst, quote_field, 4, grid_15s, bad_ts + timedelta(seconds=45)
                )
            )

    # Inverted/duplicated pair (both ~0.81 -> sum ~1.62) MUST fail loudly
    with pytest.raises(KalshiOrientationError, match="pair-sum orientation check failed"):
        build_kalshi_sports_game_series(
            KalshiSportsSeriesContext(
                slug="wta-sabalen-li-2026-10-14",
                home_ticker="KXWTAMATCH-26OCT13SABANN-SAB",
                away_ticker="KXWTAMATCH-26OCT13SABANN-ANN",
                kickoff_utc=match_start,
                now_utc=match_start + timedelta(hours=3),
            ),
            home_candles=home_candles,
            away_candles=home_candles,
        )


def test_three_sport_source_registry_coexistence_and_manifest_contract(tmp_path: Path) -> None:
    indexed = source_registry.index_ingestion_sources((NFL_SOURCE, NBA_SOURCE, TENNIS_SOURCE))
    assert set(indexed) == {
        CLIENT_KALSHI_NFL_ODDS,
        CLIENT_KALSHI_NBA_ODDS,
        CLIENT_KALSHI_TENNIS_ODDS,
    }

    nfl_defs = kalshi_nfl_odds_field_definitions()
    nba_defs = kalshi_nba_odds_field_definitions()
    tennis_defs = kalshi_tennis_odds_field_definitions()
    assert nfl_defs == nba_defs == tennis_defs
    assert tuple(d.name for d in tennis_defs) == KALSHI_TENNIS_ODDS_FIELD_NAMES

    assert TENNIS_SOURCE.client == CLIENT_KALSHI_TENNIS_ODDS
    assert TENNIS_SOURCE.cli_name == KALSHI_TENNIS_ODDS_CLI_NAME
    assert TENNIS_SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert TENNIS_SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert TENNIS_SOURCE.owned_scope == KALSHI_TENNIS_OWNED_SCOPE == ("atp", "wta")
    assert TENNIS_SOURCE.credentials == ()
    assert TENNIS_SOURCE.intraday is False
    assert TENNIS_SOURCE.dry_run_backfill is True
    assert TENNIS_SOURCE.lists_own_instruments is True
    assert TENNIS_SOURCE.refresh is not None

    defs_by_name = {d.name: d for d in TENNIS_SOURCE.field_definitions}
    for name in KALSHI_TENNIS_BAR_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.BAR
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
    assert defs_by_name[KALSHI_HOME_VOLUME].alignment_policy is AlignmentPolicy.LAST_IN_GRID
    for name in (KALSHI_HOME_MID, KALSHI_HOME_BID, KALSHI_HOME_ASK, KALSHI_HOME_OPEN_INTEREST):
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
    for name in KALSHI_TENNIS_EVENT_FIELD_NAMES:
        assert defs_by_name[name].cadence is FieldCadence.EVENT
        assert defs_by_name[name].alignment_policy is AlignmentPolicy.FFILL
        assert defs_by_name[name].carry == UNBOUNDED_CARRY
        assert name in EVENT_FIELD_MAX_AGE_DAYS

    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    register_definitions(catalog, list(nfl_defs))
    register_definitions(catalog, list(nba_defs))
    register_definitions(catalog, list(tennis_defs))

    resolved = resolve_instruments_by_source(
        (NFL_SOURCE, NBA_SOURCE, TENNIS_SOURCE),
        CoverageDeclaration(
            asset_classes=frozenset({AssetClass.US_EQUITY}), as_of=date(2026, 12, 14)
        ),
        CatalogInstrumentSnapshot(lister=lambda _ac: (), mark_lister=lambda: ()),
    )
    assert resolved == {
        CLIENT_KALSHI_NFL_ODDS: ("nfl",),
        CLIENT_KALSHI_NBA_ODDS: ("nba",),
        CLIENT_KALSHI_TENNIS_ODDS: ("atp", "wta"),
    }

    store = FieldStore(
        defs_by_name,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    assert store is not None


def _make_tennis_gamma_get(events: list[dict[str, JsonValue]]) -> JsonGet:
    by_slug = {str(e["slug"]): e for e in events}
    series_by_tour = {"atp": "10365", "wta": "10366"}

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [
                {"sport": "atp", "series": series_by_tour["atp"]},
                {"sport": "wta", "series": series_by_tour["wta"]},
            ]
        if url.endswith("/events"):
            slug = params.get("slug")
            if slug is not None:
                ev = by_slug.get(slug)
                return [ev] if ev is not None else []
            if int(params.get("offset", "0")) > 0:
                return []
            series_id = params.get("series_id")
            tour = "atp" if series_id == series_by_tour["atp"] else "wta"
            return [e for e in events if str(e["slug"]).startswith(f"{tour}-")]
        raise AssertionError(f"unexpected URL {url}")

    return get_json


def _gamma_tennis_event(
    *,
    slug: str,
    home_player: str,
    away_player: str,
    start_iso: str,
    home_second_in_teams: bool = False,
) -> dict[str, JsonValue]:
    home_team: dict[str, JsonValue] = {"name": home_player, "ordering": "home"}
    away_team: dict[str, JsonValue] = {"name": away_player, "ordering": "away"}
    teams: list[JsonValue] = (
        [away_team, home_team] if home_second_in_teams else [home_team, away_team]
    )
    return {
        "id": slug,
        "slug": slug,
        "endDate": start_iso,
        "teams": teams,
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "gameStartTime": start_iso,
                "closed": True,
            }
        ],
    }


def _pair_candles(
    start_dt: datetime,
    home_mid: float,
) -> tuple[tuple[KalshiCandlestick, ...], tuple[KalshiCandlestick, ...]]:
    h_bid = round(home_mid - 0.005, 4)
    h_ask = round(home_mid + 0.005, 4)
    a_bid = round(1.0 - h_ask, 4)
    a_ask = round(1.0 - h_bid, 4)
    offsets = (30, 10, 2)
    home = tuple(
        _candle(start_dt - timedelta(minutes=m), h_bid, h_ask, volume=100.0 + m) for m in offsets
    )
    away = tuple(_candle(start_dt - timedelta(minutes=m), a_bid, a_ask) for m in offsets)
    return home, away


def _build_four_series_fixture() -> tuple[
    list[dict[str, JsonValue]],
    dict[str, tuple[KalshiMarketSummary, ...]],
    dict[str, tuple[KalshiCandlestick, ...]],
]:
    t_atp = datetime(2026, 10, 14, 9, 30, tzinfo=UTC)
    t_atp_chal = datetime(2026, 10, 14, 20, 0, tzinfo=UTC)
    t_wta = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)
    t_wta_chal = datetime(2026, 10, 14, 15, 0, tzinfo=UTC)

    gamma_events = [
        # ATP main tour (ordering=="home" placed SECOND in teams list: non-positional pick)
        _gamma_tennis_event(
            slug="atp-medvede-tsitsip-2026-10-14",
            home_player="Daniil Medvedev",
            away_player="Stefanos Tsitsipas",
            start_iso="2026-10-14 09:30:00+00",
            home_second_in_teams=True,
        ),
        _gamma_tennis_event(
            slug="atp-pacheco-dellien-2026-10-14",
            home_player="Rodrigo Pacheco Mendez",
            away_player="Hugo Dellien",
            start_iso="2026-10-14 20:00:00+00",
        ),
        _gamma_tennis_event(
            slug="wta-sabalen-li-2026-10-14",
            home_player="Aryna Sabalenka",
            away_player="Ann Li",
            start_iso="2026-10-14 12:00:00+00",
        ),
        _gamma_tennis_event(
            slug="wta-tan-stefani-2026-10-14",
            home_player="Harmony Tan",
            away_player="Lucrezia Stefanini",
            start_iso="2026-10-14 15:00:00+00",
        ),
        # Malformed doubles event during discovery -> skipped cleanly without aborting run
        _gamma_tennis_event(
            slug="atp-doub-pair-2026-10-14",
            home_player="Jannik Sinner / Lorenzo Sonego",
            away_player="Carlos Alcaraz / Rafael Nadal",
            start_iso="2026-10-14 11:00:00+00",
        ),
    ]
    markets_by_series: dict[str, tuple[KalshiMarketSummary, ...]] = {
        KALSHI_ATP_MATCH_SERIES: (
            _market(
                "KXATPMATCH-26OCT14MEDTSI-MED",
                "KXATPMATCH-26OCT14MEDTSI",
                "Daniil Medvedev",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=t_atp + timedelta(hours=2),
            ),
            _market(
                "KXATPMATCH-26OCT14MEDTSI-TSI",
                "KXATPMATCH-26OCT14MEDTSI",
                "Stefanos Tsitsipas",
                series_ticker=KALSHI_ATP_MATCH_SERIES,
                close_time=t_atp + timedelta(hours=2),
            ),
        ),
        KALSHI_ATP_CHALLENGER_SERIES: (
            _market(
                "KXATPCHALLENGERMATCH-26OCT14PACDEL-PAC",
                "KXATPCHALLENGERMATCH-26OCT14PACDEL",
                "Rodrigo Pacheco Mendez",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=t_atp_chal + timedelta(hours=2),
            ),
            _market(
                "KXATPCHALLENGERMATCH-26OCT14PACDEL-DEL",
                "KXATPCHALLENGERMATCH-26OCT14PACDEL",
                "Hugo Dellien",
                series_ticker=KALSHI_ATP_CHALLENGER_SERIES,
                close_time=t_atp_chal + timedelta(hours=2),
            ),
        ),
        KALSHI_WTA_MATCH_SERIES: (
            _market(
                "KXWTAMATCH-26OCT13SABANN-SAB",
                "KXWTAMATCH-26OCT13SABANN",
                "Aryna Sabalenka",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=t_wta + timedelta(hours=2),
            ),
            _market(
                "KXWTAMATCH-26OCT13SABANN-ANN",
                "KXWTAMATCH-26OCT13SABANN",
                "Ann Li",
                series_ticker=KALSHI_WTA_MATCH_SERIES,
                close_time=t_wta + timedelta(hours=2),
            ),
        ),
        KALSHI_WTA_CHALLENGER_SERIES: (
            _market(
                "KXWTACHALLENGERMATCH-26OCT14TANSTE-TAN",
                "KXWTACHALLENGERMATCH-26OCT14TANSTE",
                "Harmony Tan",
                series_ticker=KALSHI_WTA_CHALLENGER_SERIES,
                close_time=t_wta_chal + timedelta(hours=2),
            ),
            _market(
                "KXWTACHALLENGERMATCH-26OCT14TANSTE-STE",
                "KXWTACHALLENGERMATCH-26OCT14TANSTE",
                "Lucrezia Stefanini",
                series_ticker=KALSHI_WTA_CHALLENGER_SERIES,
                close_time=t_wta_chal + timedelta(hours=2),
            ),
        ),
    }
    h_med, a_tsi = _pair_candles(t_atp, 0.675)
    h_pac, a_del = _pair_candles(t_atp_chal, 0.425)
    h_sab, a_ann = _pair_candles(t_wta, 0.805)
    h_tan, a_ste = _pair_candles(t_wta_chal, 0.545)
    candles_by_ticker = {
        "KXATPMATCH-26OCT14MEDTSI-MED": h_med,
        "KXATPMATCH-26OCT14MEDTSI-TSI": a_tsi,
        "KXATPCHALLENGERMATCH-26OCT14PACDEL-PAC": h_pac,
        "KXATPCHALLENGERMATCH-26OCT14PACDEL-DEL": a_del,
        "KXWTAMATCH-26OCT13SABANN-SAB": h_sab,
        "KXWTAMATCH-26OCT13SABANN-ANN": a_ann,
        "KXWTACHALLENGERMATCH-26OCT14TANSTE-TAN": h_tan,
        "KXWTACHALLENGERMATCH-26OCT14TANSTE-STE": a_ste,
    }
    return gamma_events, markets_by_series, candles_by_ticker


def test_tennis_job_dry_run_execute_all_4_series_and_idempotent_rerun(
    tmp_path: Path,
) -> None:
    now_after = datetime(2026, 10, 15, 6, 0, tzinfo=UTC)
    gamma_events, markets_by_series, candles_by_ticker = _build_four_series_fixture()
    listed_series: list[str] = []

    def list_series(series: str) -> tuple[KalshiMarketSummary, ...]:
        listed_series.append(series)
        return markets_by_series.get(series, ())

    ports = KalshiSportsOddsPorts(
        get_json=_make_tennis_gamma_get(gamma_events),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=list_series,
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: now_after,
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_tennis_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["atp", "wta"],
        start=date(2026, 10, 14),
        end=date(2026, 10, 14),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry_events: list[dict[str, object]] = []
    dry_res = run_kalshi_tennis_odds_job(scope=scope, dry_run=True, events=dry_events, ports=ports)
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 4
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "kalshi_tennis_odds_dry_run"
    assert dry_events[0]["matched"] == 4

    exec_res = run_kalshi_tennis_odds_job(scope=scope, dry_run=False, ports=ports)
    assert exec_res.games_ingested == (
        "polymarket_sports:atp-medvede-tsitsip-2026-10-14",
        "polymarket_sports:atp-pacheco-dellien-2026-10-14",
        "polymarket_sports:wta-sabalen-li-2026-10-14",
        "polymarket_sports:wta-tan-stefani-2026-10-14",
    )
    assert exec_res.games_unmatched == ()
    assert exec_res.observations_written == 4 * (3 * 5 + 3)

    expected_probs = {
        "polymarket_sports:atp-medvede-tsitsip-2026-10-14": 0.675,
        "polymarket_sports:atp-pacheco-dellien-2026-10-14": 0.425,
        "polymarket_sports:wta-sabalen-li-2026-10-14": 0.805,
        "polymarket_sports:wta-tan-stefani-2026-10-14": 0.545,
    }
    for inst, expected_prob in expected_probs.items():
        for field_name in KALSHI_TENNIS_ODDS_FIELD_NAMES:
            row = catalog.get_availability(field_name, inst, CLIENT_KALSHI_TENNIS_ODDS)
            assert row is not None
            assert row.status is AvailabilityStatus.CACHED
        assert_allclose(
            [o.value for o in store.read_stored(inst, KALSHI_PREGAME_T30M_HOME_PROB)],
            [expected_prob],
        )

    rerun_res = run_kalshi_tennis_odds_job(scope=scope, dry_run=False, ports=ports)
    assert len(rerun_res.games_ingested) == 4
    wta_inst = "polymarket_sports:wta-sabalen-li-2026-10-14"
    assert len(store.read_stored(wta_inst, KALSHI_HOME_MID)) == 3

    listed_series.clear()
    wta_res = run_kalshi_tennis_odds_job(
        scope=replace(scope, instruments=["wta"]),
        dry_run=True,
        ports=ports,
    )
    assert wta_res.targets_discovered == 2
    assert set(listed_series) == {KALSHI_WTA_MATCH_SERIES, KALSHI_WTA_CHALLENGER_SERIES}

    explicit_inst = "polymarket_sports:atp-medvede-tsitsip-2026-10-14"
    explicit_res = run_kalshi_tennis_odds_job(
        scope=replace(scope, instruments=[explicit_inst]),
        dry_run=True,
        ports=ports,
    )
    assert explicit_res.targets_discovered == 1
    assert explicit_res.games_unmatched == ()


def test_tennis_job_fetches_a_delayed_match_through_its_close(tmp_path: Path) -> None:
    kickoff = datetime(2026, 10, 14, 9, 30, tzinfo=UTC)
    close = kickoff + timedelta(hours=26)
    gamma_events, markets_by_series, _ = _build_four_series_fixture()
    atp = tuple(replace(m, close_time=close) for m in markets_by_series[KALSHI_ATP_MATCH_SERIES])
    queried: list[KalshiCandlestickQuery] = []

    def fetch(query: KalshiCandlestickQuery) -> tuple[KalshiCandlestick, ...]:
        queried.append(query)
        return ()

    ports = KalshiSportsOddsPorts(
        get_json=_make_tennis_gamma_get(gamma_events),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda s: atp if s == KALSHI_ATP_MATCH_SERIES else (),
        fetch_candlesticks=fetch,
        now=lambda: kickoff + timedelta(days=5),
    )
    scope = FieldJobScope(
        store=FieldStore(
            {d.name: d for d in kalshi_tennis_odds_field_definitions()},
            location=FieldStoreLocation(root=tmp_path / "fields"),
            policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
        ),
        catalog=FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend())),
        instruments=["polymarket_sports:atp-medvede-tsitsip-2026-10-14"],
        start=date(2026, 10, 14),
        end=date(2026, 10, 14),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    run_kalshi_tennis_odds_job(scope=scope, ports=ports)

    assert {q.end_ts for q in queried} == {int((close + timedelta(minutes=5)).timestamp())}


@pytest.mark.parametrize(
    ("state", "close_after", "now_after", "end_after"),
    [
        ("post", timedelta(hours=48), timedelta(days=5), timedelta(hours=48, minutes=5)),
        ("post", timedelta(hours=48, seconds=1), timedelta(days=5), timedelta(hours=6)),
        ("post", timedelta(0), timedelta(days=5), timedelta(minutes=5)),
        ("post", timedelta(seconds=-1), timedelta(days=5), timedelta(hours=6)),
        ("post", timedelta(hours=2, seconds=30), timedelta(days=5), timedelta(hours=2, minutes=5)),
        ("post", timedelta(hours=3), timedelta(hours=3), timedelta(hours=3)),
        ("post", timedelta(hours=10), timedelta(hours=9), timedelta(hours=6)),
        ("pre", timedelta(hours=26), timedelta(days=5), timedelta(hours=6)),
        ("post", None, timedelta(days=5), timedelta(hours=6)),
        ("post", None, timedelta(hours=2, seconds=59), timedelta(hours=2)),
        ("pre", None, timedelta(hours=-4), timedelta(hours=-4)),
        ("pre", None, timedelta(hours=-4, seconds=-1), None),
    ],
)
def test_candlestick_window_end(
    state: str,
    close_after: timedelta | None,
    now_after: timedelta,
    end_after: timedelta | None,
) -> None:
    kickoff = datetime(2026, 10, 14, 9, 30, tzinfo=UTC)
    target = KalshiOddsTarget(instrument_id="x", slug="x", kickoff_utc=kickoff, state=state)
    match = KalshiSportsMatch(
        slug="x",
        instrument_id="x",
        series_ticker="S",
        event_ticker="E",
        home_ticker="H",
        away_ticker=None,
        home_team="h",
        away_team="a",
        is_historical=False,
        event_volume=1.0,
        close_time=None if close_after is None else kickoff + close_after,
    )

    window = _candlestick_window(target, match, kickoff + now_after)

    expected = (
        None
        if end_after is None
        else (
            int((kickoff - timedelta(hours=4)).timestamp()),
            int((kickoff + end_after).timestamp()),
        )
    )
    assert window == expected


def test_tennis_job_rejects_non_tennis_and_offseason_empty_window(tmp_path: Path) -> None:
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_tennis_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    listed_series: list[str] = []

    def list_series(series: str) -> tuple[KalshiMarketSummary, ...]:
        listed_series.append(series)
        return ()

    ports = KalshiSportsOddsPorts(
        get_json=_make_tennis_gamma_get([]),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=list_series,
        fetch_candlesticks=lambda _q: (),
        now=lambda: datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
    )
    base_scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["atp", "wta"],
        start=date(2026, 12, 17),
        end=date(2026, 12, 24),
    )

    for bad_inst in ("nba", "nfl", "polymarket_sports:atp-doubles-a-b-2026-12-20", "us_equity:SPY"):
        with pytest.raises(SourceCannotServeInstrumentError):
            run_kalshi_tennis_odds_job(
                scope=replace(base_scope, instruments=[bad_inst]),
                dry_run=False,
                ports=ports,
            )

    # Multi-day 0-match off-season window: zero Kalshi calls, zero bogus UNAVAILABLE rows.
    empty_res = run_kalshi_tennis_odds_job(scope=base_scope, dry_run=False, ports=ports)
    assert empty_res.targets_discovered == 0
    assert empty_res.observations_written == 0
    assert listed_series == []
    for scope_token in ("atp", "wta"):
        for field_name in KALSHI_TENNIS_ODDS_FIELD_NAMES:
            row = catalog.get_availability(field_name, scope_token, CLIENT_KALSHI_TENNIS_ODDS)
            assert row is None


def test_wide_spread_pair_passes_orientation_but_inverted_tight_pair_still_fails() -> None:
    start = datetime(2026, 3, 4, 10, 0, tzinfo=UTC)
    minutes = (30, 10, 2)

    def context(slug: str) -> KalshiSportsSeriesContext:
        return KalshiSportsSeriesContext(
            slug=slug,
            home_ticker="KXATPCHALLENGERMATCH-26MAR04KOPCEC-KOP",
            away_ticker="KXATPCHALLENGERMATCH-26MAR04KOPCEC-CEC",
            kickoff_utc=start,
            now_utc=start + timedelta(hours=3),
        )

    wide_home = tuple(_candle(start - timedelta(minutes=m), 0.04, 0.96) for m in minutes)
    away = tuple(_candle(start - timedelta(minutes=m), 0.80, 0.86) for m in minutes)
    series = build_kalshi_sports_game_series(
        context("atp-kopp-cecchin-2026-03-04"), home_candles=wide_home, away_candles=away
    )
    assert series.pair_sum_median_error == 0.0

    tight_home = tuple(_candle(start - timedelta(minutes=m), 0.88, 0.90) for m in minutes)
    with pytest.raises(KalshiOrientationError, match="pair-sum orientation check failed"):
        build_kalshi_sports_game_series(
            context("atp-kopp-cecchin-2026-03-04"), home_candles=tight_home, away_candles=tight_home
        )


def test_tennis_job_isolates_one_orientation_failure_and_keeps_ingesting(tmp_path: Path) -> None:
    gamma_events, markets_by_series, candles_by_ticker = _build_four_series_fixture()
    bad_home = "KXATPCHALLENGERMATCH-26OCT14PACDEL-PAC"
    candles_by_ticker["KXATPCHALLENGERMATCH-26OCT14PACDEL-DEL"] = candles_by_ticker[bad_home]
    ports = KalshiSportsOddsPorts(
        get_json=_make_tennis_gamma_get(gamma_events),
        get_cutoff=lambda: _CUTOFF,
        list_series_markets=lambda series: markets_by_series.get(series, ()),
        fetch_candlesticks=lambda q: candles_by_ticker.get(q.ticker, ()),
        now=lambda: datetime(2026, 10, 15, 6, 0, tzinfo=UTC),
    )
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in kalshi_tennis_odds_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["atp", "wta"],
        start=date(2026, 10, 14),
        end=date(2026, 10, 14),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    res = run_kalshi_tennis_odds_job(scope=scope, dry_run=False, ports=ports)
    rejected = "polymarket_sports:atp-pacheco-dellien-2026-10-14"
    assert res.games_orientation_rejected == (rejected,)
    assert rejected not in res.games_ingested
    assert len(res.games_ingested) == 3
    row = catalog.get_availability(KALSHI_HOME_MID, rejected, CLIENT_KALSHI_TENNIS_ODDS)
    assert row is not None
    assert row.status is AvailabilityStatus.UNAVAILABLE
