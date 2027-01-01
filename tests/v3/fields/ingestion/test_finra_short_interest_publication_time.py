"""FINRA short interest is stamped at 18:00 ET (converted to UTC) on publication day."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import pytest
import requests

from rivus.adapters.finra import short_interest_job, symbol_history
from rivus.adapters.finra.constant import (
    FINRA_SHORT_INTEREST_HISTORY_FLOOR,
    SHORT_INTEREST_SHARES,
)
from rivus.adapters.finra.short_interest_client import (
    FinraShortInterestClient,
    FinraShortInterestRecord,
    FinraSnapshotRow,
    HttpFinraShortInterestClient,
)
from rivus.adapters.finra.short_interest_job import (
    run_finra_short_interest_job,
    settlement_dates_in_window,
    settlement_timestamp,
)
from rivus.adapters.finra.source import SOURCE as FINRA_SOURCE
from rivus.adapters.finra.source import finra_short_interest_field_definition
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.catalog_writer import AvailabilityWrite
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.publication_calendar import finra_publication_date
from rivus.core.market_data.fields.split_adjustment import read_finra_split_metadata
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid

_EASTERN = ZoneInfo("America/New_York")
_DAILY_XNYS = BarGrid(Frequency.D_1, MarketCalendar.XNYS)
_HOURLY = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)


class _FlatDailyBars:
    def __init__(self, instrument_id: str, start: date, end: date) -> None:
        self._id = instrument_id
        self._bars = [
            Bar(
                instrument_id=instrument_id,
                timestamp=datetime(day.year, day.month, day.day, tzinfo=timezone.utc),
                frequency=Frequency.D_1,
                open=100.0,
                high=100.0,
                low=100.0,
                close=100.0,
                volume=1000.0,
                split_factor=1.0,
            )
            for offset in range((end - start).days + 1)
            for day in (start + timedelta(days=offset),)
        ]

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        del lookback, frequency
        return self._bars if instrument_id == self._id else []


class _StubFinraClient:
    def __init__(self, snapshots: dict[date, dict[str, FinraSnapshotRow]]) -> None:
        self._snapshots = snapshots

    def fetch_settlement_snapshot(
        self, settlement_date: date
    ) -> dict[str, FinraSnapshotRow] | None:
        return self._snapshots.get(settlement_date)


@pytest.mark.parametrize(
    ("settlement_date", "expected_utc"),
    [
        # Winter EST (UTC-5): 18:00 EST -> 23:00 UTC (MLK Day skipped).
        (date(2026, 1, 15), datetime(2026, 1, 27, 23, 0, tzinfo=timezone.utc)),
        # Crosses spring-forward (2026-03-08): settles in EST, publishes in EDT -> 22:00 UTC.
        (date(2026, 2, 27), datetime(2026, 3, 10, 22, 0, tzinfo=timezone.utc)),
        # Summer EDT (UTC-4): 18:00 EDT -> 22:00 UTC (Juneteenth skipped).
        (date(2026, 6, 15), datetime(2026, 6, 25, 22, 0, tzinfo=timezone.utc)),
        # Crosses fall-back (2026-11-01): settles in EDT, publishes in EST -> 23:00 UTC.
        (date(2026, 10, 30), datetime(2026, 11, 10, 23, 0, tzinfo=timezone.utc)),
    ],
)
def test_settlement_timestamp_respects_us_eastern_dst(
    settlement_date: date, expected_utc: datetime
) -> None:
    stamp = settlement_timestamp(settlement_date)
    assert stamp == expected_utc
    assert stamp.tzinfo == timezone.utc


def test_every_annual_settlement_timestamp_is_post_release_and_before_next_utc_day() -> None:
    settlement_dates = settlement_dates_in_window(date(2026, 1, 1), date(2026, 12, 31))
    assert len(settlement_dates) == 24

    stamps: list[datetime] = []
    for settled in settlement_dates:
        pub = finra_publication_date(settled)
        stamp = settlement_timestamp(settled)
        stamps.append(stamp)

        finra_api_release_utc = datetime.combine(pub, time(16, 40), tzinfo=_EASTERN).astimezone(
            timezone.utc
        )
        next_utc_day = datetime.combine(pub + timedelta(days=1), time(0, 0), tzinfo=timezone.utc)

        assert stamp.tzinfo == timezone.utc
        assert stamp.astimezone(_EASTERN) == datetime.combine(pub, time(18, 0), tzinfo=_EASTERN)
        assert finra_api_release_utc < stamp < next_utc_day
        assert stamp.date() == pub

    assert {stamp.hour for stamp in stamps} == {22, 23}


def test_finra_job_prevents_pre_release_lookahead_and_is_visible_next_daily_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: FieldCatalogStore,
) -> None:
    history_csv = tmp_path / "finra_symbol_history.csv"
    history_csv.write_text("ticker,finra_symbol,settled_from,settled_to\n", encoding="utf-8")
    monkeypatch.setattr(symbol_history, "HISTORY_PATH", history_csv)
    recorded_writes: list[AvailabilityWrite] = []
    monkeypatch.setattr(
        short_interest_job,
        "write_availability",
        lambda _catalog, write: recorded_writes.append(write),
    )
    symbol_history._holds.cache_clear()
    try:
        winter_settlement = date(2026, 1, 15)
        summer_settlement = date(2026, 6, 15)
        client = _StubFinraClient(
            {
                winter_settlement: {
                    "AAPL": FinraShortInterestRecord("AAPL", winter_settlement, Decimal("1200000"))
                },
                summer_settlement: {
                    "AAPL": FinraShortInterestRecord("AAPL", summer_settlement, Decimal("1500000"))
                },
            }
        )
        store = FieldStore(
            {SHORT_INTEREST_SHARES: finra_short_interest_field_definition()},
            location=FieldStoreLocation(root=tmp_path / "fields"),
            policy=FieldSeriesPolicy(
                bar_provider=_FlatDailyBars("us_equity:AAPL", date(2026, 1, 1), date(2026, 6, 30)),
                carry_route=CarryRoute.EVAL,
            ),
        )
        run_finra_short_interest_job(
            client=cast(FinraShortInterestClient, client),
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["us_equity:AAPL"],
                start=winter_settlement,
                end=summer_settlement,
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )

        stored = store.read_stored("us_equity:AAPL", SHORT_INTEREST_SHARES)
        assert [(obs.timestamp, obs.value) for obs in stored] == [
            (datetime(2026, 1, 27, 23, 0, tzinfo=timezone.utc), 1_200_000.0),
            (datetime(2026, 6, 25, 22, 0, tzinfo=timezone.utc), 1_500_000.0),
        ]
        assert len(recorded_writes) == 1
        assert (recorded_writes[0].earliest_obs, recorded_writes[0].latest_obs) == (
            date(2026, 1, 27),
            date(2026, 6, 25),
        )

        # EST publication day (2026-01-27): hidden at 15:00 EST (20:00Z) and 16:40 EST (21:40Z).
        assert math.isnan(
            store.read_aligned_on_daily_basis(
                "us_equity:AAPL",
                SHORT_INTEREST_SHARES,
                1,
                _HOURLY,
                asof=datetime(2026, 1, 27, 20, 0, tzinfo=timezone.utc),
            )[-1]
        )
        assert math.isnan(
            store.read_aligned_on_daily_basis(
                "us_equity:AAPL",
                SHORT_INTEREST_SHARES,
                1,
                _HOURLY,
                asof=datetime(2026, 1, 27, 21, 40, tzinfo=timezone.utc),
            )[-1]
        )
        assert store.read_aligned_on_daily_basis(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _HOURLY,
            asof=datetime(2026, 1, 27, 23, 0, tzinfo=timezone.utc),
        ) == [1_200_000.0]

        # EDT publication day (2026-06-25): still carries winter value at 16:40 EDT (20:40Z).
        assert store.read_aligned_on_daily_basis(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _HOURLY,
            asof=datetime(2026, 6, 25, 20, 40, tzinfo=timezone.utc),
        ) == [1_200_000.0]
        assert store.read_aligned_on_daily_basis(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _HOURLY,
            asof=datetime(2026, 6, 25, 22, 0, tzinfo=timezone.utc),
        ) == [1_500_000.0]

        # Daily XNYS grid: hidden on publication day 00:00Z, visible on next NYSE session 00:00Z.
        assert math.isnan(
            store.read_aligned(
                "us_equity:AAPL",
                SHORT_INTEREST_SHARES,
                1,
                _DAILY_XNYS,
                asof=datetime(2026, 1, 27, 0, 0, tzinfo=timezone.utc),
            )[-1]
        )
        assert store.read_aligned(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _DAILY_XNYS,
            asof=datetime(2026, 1, 28, 0, 0, tzinfo=timezone.utc),
        ) == [1_200_000.0]
        assert store.read_aligned(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _DAILY_XNYS,
            asof=datetime(2026, 6, 25, 0, 0, tzinfo=timezone.utc),
        ) == [1_200_000.0]
        assert store.read_aligned(
            "us_equity:AAPL",
            SHORT_INTEREST_SHARES,
            1,
            _DAILY_XNYS,
            asof=datetime(2026, 6, 26, 0, 0, tzinfo=timezone.utc),
        ) == [1_500_000.0]
    finally:
        symbol_history._holds.cache_clear()


def test_finra_source_declares_history_floor() -> None:
    assert FINRA_SOURCE.history_floor == FINRA_SHORT_INTEREST_HISTORY_FLOOR == date(2017, 12, 29)


def test_finra_client_parses_stock_split_flag_and_job_persists_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: FieldCatalogStore,
) -> None:
    csv_by_settlement = {
        "2024-04-15": (
            "symbolCode,currentShortPositionQuantity,stockSplitFlag\nMMM,8000000,\nNVDA,28000000,\n"
        ),
        "2024-06-14": (
            "symbolCode,currentShortPositionQuantity,stockSplitFlag\n"
            "MMM,7900000,\n"
            "NVDA,280000000,S\n"
        ),
    }

    class _CsvResponse:
        def __init__(self, status_code: int, text: str) -> None:
            self.status_code = status_code
            self.text = text
            self.headers: dict[str, str] = {}

    class _CsvSession:
        def post(self, _url: str, *, json: dict[str, object], timeout: float) -> _CsvResponse:
            del timeout
            filters = cast(list[dict[str, str]], json["compareFilters"])
            settlement = filters[0]["fieldValue"]
            if settlement in csv_by_settlement:
                return _CsvResponse(200, csv_by_settlement[settlement])
            return _CsvResponse(204, "")

    http_client = HttpFinraShortInterestClient(
        session=cast(requests.Session, _CsvSession()),
        sleep=lambda _s: None,
    )
    snap_spinoff = http_client.fetch_settlement_snapshot(date(2024, 4, 15))
    snap_split = http_client.fetch_settlement_snapshot(date(2024, 6, 14))
    assert snap_spinoff is not None and snap_split is not None
    mmm_rec = snap_spinoff["MMM"]
    nvda_rec = snap_split["NVDA"]
    assert isinstance(mmm_rec, FinraShortInterestRecord) and mmm_rec.stock_split is False
    assert isinstance(nvda_rec, FinraShortInterestRecord) and nvda_rec.stock_split is True

    history_csv = tmp_path / "finra_symbol_history.csv"
    history_csv.write_text("ticker,finra_symbol,settled_from,settled_to\n", encoding="utf-8")
    monkeypatch.setattr(symbol_history, "HISTORY_PATH", history_csv)
    monkeypatch.setattr(short_interest_job, "write_availability", lambda _c, _w: None)
    symbol_history._holds.cache_clear()
    try:
        store = FieldStore(
            {SHORT_INTEREST_SHARES: finra_short_interest_field_definition()},
            location=FieldStoreLocation(root=tmp_path / "fields"),
            policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
        )
        run_finra_short_interest_job(
            client=http_client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["us_equity:MMM", "us_equity:NVDA"],
                start=date(2024, 4, 15),
                end=date(2024, 6, 15),
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )
        mmm_meta = read_finra_split_metadata(store.root, "us_equity:MMM")
        nvda_meta = read_finra_split_metadata(store.root, "us_equity:NVDA")
        assert mmm_meta is not None
        assert mmm_meta.settlement_dates == (date(2024, 4, 15), date(2024, 6, 14))
        assert mmm_meta.split_settlement_dates == frozenset()
        assert nvda_meta is not None
        assert nvda_meta.settlement_dates == (date(2024, 4, 15), date(2024, 6, 14))
        assert nvda_meta.split_settlement_dates == frozenset({date(2024, 6, 14)})
    finally:
        symbol_history._holds.cache_clear()
