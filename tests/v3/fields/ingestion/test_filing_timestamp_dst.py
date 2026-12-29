"""DST-aware PIT filing timestamps across EST, EDT, and DST transitions."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.polygon import fundamentals_job as polygon_fundamentals_job
from rivus.adapters.polygon.financials_client import PolygonFinancialsClient
from rivus.adapters.polygon.fundamentals_job import run_polygon_fundamentals_job
from rivus.adapters.polygon.fundamentals_source import polygon_field_definitions
from rivus.adapters.polygon.types import PolygonFundamentalRecord
from rivus.adapters.sec.sec_13f_job import _observation_timestamp
from rivus.adapters.tiingo import job as tiingo_job
from rivus.adapters.tiingo import statements_job as tiingo_statements_job
from rivus.adapters.tiingo.client import TiingoClient
from rivus.adapters.tiingo.job import run_tiingo_job
from rivus.adapters.tiingo.source import tiingo_field_definitions
from rivus.adapters.tiingo.statements_job import run_tiingo_statements_job
from rivus.adapters.tiingo.statements_source import tiingo_statement_field_definitions
from rivus.adapters.tiingo.types import TiingoFundamentalRecord
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.catalog_writer import AvailabilityWrite
from rivus.core.market_data.fields.ingestion.constant import ROE
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    end_of_filing_day_timestamp,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid, Frequency
from tests.v3.fields.ingestion.conftest import (
    FixturePolygonFinancialsClient,
    FixtureTiingoClient,
)

_EASTERN = ZoneInfo("America/New_York")
_HOURLY = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)
_DAILY_XNYS = BarGrid(Frequency.D_1, MarketCalendar.XNYS)


@pytest.mark.parametrize(
    ("filing_date", "expected_utc"),
    [
        # Winter EST (UTC-5): 23:59 EST -> 04:59Z next day.
        (date(2026, 1, 15), datetime(2026, 1, 16, 4, 59, tzinfo=timezone.utc)),
        (date(2026, 2, 10), datetime(2026, 2, 11, 4, 59, tzinfo=timezone.utc)),
        # Spring-forward DST transition day (2026-03-08): 23:59 is EDT -> 03:59Z next day.
        (date(2026, 3, 8), datetime(2026, 3, 9, 3, 59, tzinfo=timezone.utc)),
        # Summer EDT (UTC-4): 23:59 EDT -> 03:59Z next day.
        (date(2026, 5, 1), datetime(2026, 5, 2, 3, 59, tzinfo=timezone.utc)),
        (date(2026, 7, 15), datetime(2026, 7, 16, 3, 59, tzinfo=timezone.utc)),
        # Fall-back DST transition day (2026-11-01): 23:59 is EST -> 04:59Z next day.
        (date(2026, 11, 1), datetime(2026, 11, 2, 4, 59, tzinfo=timezone.utc)),
    ],
)
def test_end_of_filing_day_timestamp_respects_eastern_dst(
    filing_date: date, expected_utc: datetime
) -> None:
    stamp = end_of_filing_day_timestamp(filing_date)
    assert stamp == expected_utc
    assert stamp.tzinfo == timezone.utc
    assert stamp.astimezone(_EASTERN) == datetime.combine(
        filing_date, time(23, 59), tzinfo=_EASTERN
    )


def test_end_of_filing_day_timestamp_strictly_monotonic_across_dst_boundaries() -> None:
    days = [
        date(2026, 3, 7),
        date(2026, 3, 8),
        date(2026, 3, 9),
        date(2026, 10, 31),
        date(2026, 11, 1),
        date(2026, 11, 2),
    ]
    stamps = [end_of_filing_day_timestamp(day) for day in days]
    assert all(left < right for left, right in zip(stamps, stamps[1:], strict=False))


@pytest.mark.parametrize(
    ("max_filing_date", "quarter_end", "expected_utc"),
    [
        # Winter EST: floor = 2025-12-31 + 45d = 2026-02-14 (EST -> 2026-02-15 04:59Z).
        (date(2026, 2, 10), date(2025, 12, 31), datetime(2026, 2, 15, 4, 59, tzinfo=timezone.utc)),
        # Winter EST late filing after 45d floor: 2026-02-18 EST -> 2026-02-19 04:59Z.
        (date(2026, 2, 18), date(2025, 12, 31), datetime(2026, 2, 19, 4, 59, tzinfo=timezone.utc)),
        # Summer EDT: floor = 2026-03-31 + 45d = 2026-05-15 (EDT -> 2026-05-16 03:59Z).
        (date(2026, 5, 10), date(2026, 3, 31), datetime(2026, 5, 16, 3, 59, tzinfo=timezone.utc)),
        # Autumn EST after fall-back: floor = 2026-09-30 + 45d = 2026-11-14 (EST -> 11-15 04:59Z).
        (date(2026, 11, 12), date(2026, 9, 30), datetime(2026, 11, 15, 4, 59, tzinfo=timezone.utc)),
    ],
)
def test_sec_13f_observation_timestamp_uses_dst_aware_end_of_filing_day(
    max_filing_date: date, quarter_end: date, expected_utc: datetime
) -> None:
    stamp = _observation_timestamp(max_filing_date, quarter_end)
    assert stamp == expected_utc
    assert stamp.tzinfo == timezone.utc


def test_tiingo_and_polygon_jobs_stamp_dst_aware_and_prevent_winter_intraday_lookahead(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: FieldCatalogStore,
) -> None:
    recorded_writes: list[AvailabilityWrite] = []
    for mod in (tiingo_job, tiingo_statements_job, polygon_fundamentals_job):
        monkeypatch.setattr(
            mod, "write_availability", lambda _catalog, write: recorded_writes.append(write)
        )
    winter_filing = date(2026, 2, 10)
    summer_filing = date(2026, 5, 1)
    tiingo_records = [
        TiingoFundamentalRecord(
            instrument_id="AAPL",
            fiscal_period_end=date(2025, 12, 31),
            filing_date=winter_filing,
            roe=0.25,
            book_value_ps=4.0,
            cfo_ps=2.0,
            sales_ps=8.0,
            div_ttm_ps=1.0,
            statement_values=(("tiingo_revenue", 100.0),),
        ),
        TiingoFundamentalRecord(
            instrument_id="AAPL",
            fiscal_period_end=date(2026, 3, 31),
            filing_date=summer_filing,
            roe=0.30,
            book_value_ps=4.5,
            cfo_ps=2.5,
            sales_ps=9.0,
            div_ttm_ps=1.0,
            statement_values=(("tiingo_revenue", 120.0),),
        ),
    ]
    tiingo_client = cast(TiingoClient, FixtureTiingoClient({"AAPL": tiingo_records}))

    tiingo_store = FieldStore(
        {d.name: d for d in (*tiingo_field_definitions(), *tiingo_statement_field_definitions())},
        location=FieldStoreLocation(root=tmp_path / "tiingo_fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    tiingo_scope = FieldJobScope(
        store=tiingo_store,
        catalog=catalog,
        instruments=["AAPL"],
        start=date(2026, 1, 1),
        end=date(2026, 6, 1),
    )
    run_tiingo_job(client=tiingo_client, scope=tiingo_scope)
    run_tiingo_statements_job(client=tiingo_client, scope=tiingo_scope)

    expected_stamps = [
        datetime(2026, 2, 11, 4, 59, tzinfo=timezone.utc),
        datetime(2026, 5, 2, 3, 59, tzinfo=timezone.utc),
    ]
    roe_stored = tiingo_store.read_stored("AAPL", ROE)
    assert [obs.timestamp for obs in roe_stored] == expected_stamps
    assert_allclose([obs.value for obs in roe_stored], [0.25, 0.30])

    rev_stored = tiingo_store.read_stored("AAPL", "tiingo_revenue")
    assert [obs.timestamp for obs in rev_stored] == expected_stamps
    assert_allclose([obs.value for obs in rev_stored], [100.0, 120.0])

    # Winter EST filing day (2026-02-10): hidden at 15:00 EST (20:00Z), 16:00 EST (21:00Z),
    # and daily bar close 2026-02-11 00:00Z; visible before 2026-02-11 market open (14:30Z).
    for blocked_asof in (
        datetime(2026, 2, 10, 20, 0, tzinfo=timezone.utc),
        datetime(2026, 2, 10, 21, 0, tzinfo=timezone.utc),
        datetime(2026, 2, 11, 0, 0, tzinfo=timezone.utc),
    ):
        assert math.isnan(tiingo_store.read_aligned("AAPL", ROE, 1, _HOURLY, asof=blocked_asof)[-1])
    assert math.isnan(
        tiingo_store.read_aligned(
            "AAPL", ROE, 1, _DAILY_XNYS, asof=datetime(2026, 2, 11, 0, 0, tzinfo=timezone.utc)
        )[-1]
    )
    assert_allclose(
        tiingo_store.read_aligned(
            "AAPL", ROE, 1, _HOURLY, asof=datetime(2026, 2, 11, 14, 0, tzinfo=timezone.utc)
        ),
        [0.25],
    )

    # Polygon fundamentals uses the exact same DST-aware end-of-filing-day stamp.
    polygon_records = [
        PolygonFundamentalRecord(
            instrument_id="AAPL",
            fiscal_period_end=date(2025, 12, 31),
            filing_date=winter_filing,
            roe=0.25,
            book_value_ps=4.0,
            cfo_ps=2.0,
            sales_ps=8.0,
            div_ttm_ps=1.0,
        ),
        PolygonFundamentalRecord(
            instrument_id="AAPL",
            fiscal_period_end=date(2026, 3, 31),
            filing_date=summer_filing,
            roe=0.30,
            book_value_ps=4.5,
            cfo_ps=2.5,
            sales_ps=9.0,
            div_ttm_ps=1.0,
        ),
    ]
    polygon_store = FieldStore(
        {d.name: d for d in polygon_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "polygon_fields"),
    )
    run_polygon_fundamentals_job(
        client=cast(
            PolygonFinancialsClient, FixturePolygonFinancialsClient({"AAPL": polygon_records})
        ),
        scope=FieldJobScope(
            store=polygon_store,
            catalog=catalog,
            instruments=["AAPL"],
            start=date(2026, 1, 1),
            end=date(2026, 6, 1),
        ),
    )
    poly_roe = polygon_store.read_stored("AAPL", ROE)
    assert [obs.timestamp for obs in poly_roe] == expected_stamps
    assert_allclose([obs.value for obs in poly_roe], [0.25, 0.30])
