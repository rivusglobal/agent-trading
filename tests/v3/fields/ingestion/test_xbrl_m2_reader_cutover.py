"""Release B reader-cutover regression tests for ``_m2`` SEC XBRL series."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from rivus.adapters.aws.transfer import upload_fields_to_s3
from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.sec import xbrl_job, xbrl_new_build
from rivus.adapters.sec.constant import (
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_FETCH_FIELD_ID,
    XBRL_NEW_FETCH_FIELD_ID,
    XBRL_NEW_SERIES,
    XBRL_ROE,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_new_build import (
    XbrlBuildStatus,
    build_new_series,
    new_series_store,
)
from rivus.adapters.sec.xbrl_new_compare import CompareOptions, compare_new_series
from rivus.adapters.sec.xbrl_source import SOURCE as XBRL_SOURCE
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
    PitExclusionReason,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
    field_check_key,
    field_series_key,
)
from rivus.core.market_data.fields.field.load_plan import resolve_field_load_plan
from rivus.core.market_data.fields.field.row_coverage import read_row_coverage, record_field_days
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_XBRL,
    FIELD_READ_STORAGE_NAMES,
    SPLIT_ADJUSTED_FIELD_NAMES,
    SPLIT_MULTIPLIED_FIELD_NAMES,
    read_storage_field_name,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid

UTC = timezone.utc
_PROD_V2_FETCH_FIELD_IDS: dict[str, str] = {
    XBRL_ROE: (
        "consolidated,first-filed,filing-fallback,accepted-at:"
        "ttm-10k-quarters+restated-year:"
        "us-gaap:NetIncomeLoss|ProfitLoss/us-gaap:StockholdersEquity:period-nci:v2"
    ),
    XBRL_CFO_PS: (
        "consolidated,first-filed,filing-fallback,accepted-at:"
        "ttm-10k-quarters+restated-year:"
        "us-gaap:NetCashProvidedByUsedInOperatingActivities/"
        "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim:v2"
    ),
    XBRL_SALES_PS: (
        "consolidated,first-filed,filing-fallback,accepted-at:"
        "ttm-10k-quarters+restated-year:net-of-excise:per-tag:"
        "us-gaap:Revenues|RevenueFromContractWithCustomer|RegulatedAndUnregulated/"
        "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim:v2"
    ),
}


class _MemoryLedger:
    def __init__(self) -> None:
        self._coverage: dict[str, list[CoverageInterval]] = {}
        self._content: dict[str, SeriesContent] = {}
        self._pins: dict[str, SeriesPin] = {}

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> None:
        del now
        self._pins.setdefault(series_key, SeriesPin(interval.vendor or "sec", convention, 0))
        self._coverage.setdefault(series_key, []).append(interval)

    def coverage_of(self, series_keys: list[str]) -> dict[str, tuple[CoverageInterval, ...]]:
        return {k: tuple(self._coverage[k]) for k in series_keys if k in self._coverage}

    def content_of(self, series_keys: list[str]) -> dict[str, SeriesContent]:
        return {k: self._content[k] for k in series_keys if k in self._content}

    def all_content(self) -> dict[str, SeriesContent]:
        return dict(self._content)

    def record_content(self, series_key: str, content: SeriesContent) -> None:
        self._content[series_key] = content

    def swap_content(
        self, series_key: str, expected: SeriesContent | None, new: SeriesContent
    ) -> bool:
        if self._content.get(series_key) != expected:
            return False
        self._content[series_key] = new
        return True

    def forget_content(self, series_key: str) -> None:
        self._content.pop(series_key, None)

    def series(self, series_key: str) -> SeriesPin | None:
        return self._pins.get(series_key)

    def bump_epoch(self, series_key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        pin = SeriesPin(vendor, convention, 1)
        self._pins[series_key] = pin
        self._coverage.pop(series_key, None)
        return pin


class _StaticBarProvider:
    def __init__(self, bars_by_instrument: dict[str, list[Bar]]) -> None:
        self._bars = bars_by_instrument

    def get_bars(
        self,
        instrument_id: str,
        count: int,
        frequency: str = "1d",
    ) -> list[Bar]:
        del count, frequency
        return list(self._bars.get(instrument_id, []))


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> _MemoryLedger:
    mem = _MemoryLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: mem)
    return mem


def test_source_current_fetch_field_ids_match_prod_v2_and_keep_split_keys_public() -> None:
    current = dict(XBRL_SOURCE.current_fetch_field_ids)
    for field_name, expected in _PROD_V2_FETCH_FIELD_IDS.items():
        assert current[field_name] == expected
        assert XBRL_NEW_FETCH_FIELD_ID[field_name] == expected
        assert FIELD_READ_STORAGE_NAMES[field_name] == XBRL_NEW_SERIES[field_name]
    assert current[XBRL_BOOK_VALUE_PS] == XBRL_FETCH_FIELD_ID[XBRL_BOOK_VALUE_PS]
    assert current[XBRL_SHARES_OUTSTANDING] == XBRL_FETCH_FIELD_ID[XBRL_SHARES_OUTSTANDING]
    assert {XBRL_CFO_PS, XBRL_SALES_PS} <= SPLIT_ADJUSTED_FIELD_NAMES
    assert XBRL_SHARES_OUTSTANDING in SPLIT_MULTIPLIED_FIELD_NAMES
    assert all(not name.endswith("_m2") for name in SPLIT_ADJUSTED_FIELD_NAMES)


def test_public_xbrl_reads_serve_m2_not_legacy_with_split_adjustment(tmp_path: Path) -> None:
    defs = {d.name: d for d in xbrl_field_definitions()}
    filing_ts = datetime(2024, 5, 10, 21, 5, tzinfo=UTC)
    bars = [
        Bar(
            instrument_id="us_equity:AAPL",
            frequency=Frequency.D_1,
            timestamp=datetime(2024, 5, 10, 0, 0, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1000.0,
            split_factor=4.0,
        ),
        Bar(
            instrument_id="us_equity:AAPL",
            frequency=Frequency.D_1,
            timestamp=datetime(2024, 5, 13, 0, 0, tzinfo=UTC),
            open=25.0,
            high=26.0,
            low=24.0,
            close=25.0,
            volume=4000.0,
            split_factor=1.0,
        ),
    ]
    provider = _StaticBarProvider({"us_equity:AAPL": bars})
    reader_store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=provider, carry_route=CarryRoute.ENGINE),
    )
    legacy_store = reader_store.with_literal_storage_names()
    m2_store = new_series_store(reader_store)

    # Write distinct old vs _m2 values on disk for all 3 cutover fields.
    legacy_store.append("AAPL", XBRL_ROE, FieldObservation(filing_ts, 0.11))
    legacy_store.append("AAPL", XBRL_CFO_PS, FieldObservation(filing_ts, 4.0))
    legacy_store.append("AAPL", XBRL_SALES_PS, FieldObservation(filing_ts, 40.0))
    legacy_store.append("AAPL", XBRL_BOOK_VALUE_PS, FieldObservation(filing_ts, 20.0))

    m2_store.append("AAPL", XBRL_NEW_SERIES[XBRL_ROE], FieldObservation(filing_ts, 0.25))
    m2_store.append("AAPL", XBRL_NEW_SERIES[XBRL_CFO_PS], FieldObservation(filing_ts, 12.0))
    m2_store.append("AAPL", XBRL_NEW_SERIES[XBRL_SALES_PS], FieldObservation(filing_ts, 80.0))

    asof = datetime(2024, 5, 14, 0, 0, tzinfo=UTC)
    grid = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)

    # Unadjusted stored reads return _m2 values (never old values).
    assert [o.value for o in reader_store.read_stored("AAPL", XBRL_ROE)] == pytest.approx([0.25])
    assert [o.value for o in reader_store.read_stored("AAPL", XBRL_CFO_PS)] == pytest.approx([12.0])
    assert [o.value for o in reader_store.read_stored("AAPL", XBRL_SALES_PS)] == pytest.approx(
        [80.0]
    )
    assert [o.value for o in reader_store.read_stored("AAPL", XBRL_BOOK_VALUE_PS)] == pytest.approx(
        [20.0]
    )

    # Aligned & raw reads apply 4:1 split adjustment on public per-share names using _m2 raw values.
    np.testing.assert_allclose(
        reader_store.read_aligned("us_equity:AAPL", XBRL_ROE, 2, grid, asof=asof),
        [0.25, 0.25],
    )
    np.testing.assert_allclose(
        reader_store.read_aligned("us_equity:AAPL", XBRL_CFO_PS, 2, grid, asof=asof),
        [3.0, 3.0],
    )
    np.testing.assert_allclose(
        reader_store.read_aligned("us_equity:AAPL", XBRL_SALES_PS, 2, grid, asof=asof),
        [20.0, 20.0],
    )
    np.testing.assert_allclose(
        reader_store.read_aligned("us_equity:AAPL", XBRL_BOOK_VALUE_PS, 2, grid, asof=asof),
        [5.0, 5.0],
    )
    assert [o.value for o in reader_store.read_raw("us_equity:AAPL", XBRL_CFO_PS, 1, asof)] == (
        pytest.approx([3.0])
    )
    assert [o.value for o in reader_store.read_raw("us_equity:AAPL", XBRL_SALES_PS, 1, asof)] == (
        pytest.approx([20.0])
    )


def test_load_plan_and_row_coverage_resolve_m2_rows_and_ledger_days(
    tmp_path: Path, ledger: _MemoryLedger
) -> None:
    del ledger
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))
    # Seed legacy row (old method, 2020..2024) AND _m2 row (v2 method, 2021..2026).
    catalog.put_availability(
        FieldClientAvailability(
            field_name=XBRL_ROE,
            instrument_id="AAPL",
            client=CLIENT_SEC_XBRL,
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_field_id=XBRL_FETCH_FIELD_ID[XBRL_ROE],
        )
    )
    record_field_days(field_series_key(XBRL_ROE, "AAPL"), "sec", date(2020, 1, 1), date(2024, 1, 1))

    m2_name = read_storage_field_name(XBRL_ROE)
    pit = FieldPitExclusion(
        latest_filing_date=date(2026, 11, 12),
        latest_filing_checked_at=datetime(2026, 12, 28, 18, 0, tzinfo=UTC),
        latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
    )
    catalog.put_availability(
        FieldClientAvailability(
            field_name=m2_name,
            instrument_id="AAPL",
            client=CLIENT_SEC_XBRL,
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_field_id=XBRL_NEW_FETCH_FIELD_ID[XBRL_ROE],
            pit_exclusion=pit,
        )
    )
    record_field_days(field_series_key(m2_name, "AAPL"), "sec", date(2021, 2, 1), date(2026, 8, 13))
    record_field_days(
        field_check_key(CLIENT_SEC_XBRL, m2_name, "AAPL"),
        CLIENT_SEC_XBRL,
        date(2026, 12, 28),
        date(2026, 12, 28),
    )

    plan = resolve_field_load_plan([XBRL_ROE], ["us_equity:AAPL"], catalog)
    (selection,) = plan.selections
    assert selection.field_name == XBRL_ROE
    assert selection.instrument_id == "AAPL"
    assert selection.fetch_field_id == _PROD_V2_FETCH_FIELD_IDS[XBRL_ROE]
    assert selection.pit_exclusion == pit

    (covered,) = read_row_coverage(plan.selections)
    assert covered.earliest_obs == date(2021, 2, 1)
    assert covered.latest_obs == date(2026, 8, 13)
    assert covered.checked_at == date(2026, 12, 28)


def test_compare_and_writers_keep_legacy_and_m2_isolated(
    tmp_path: Path, ledger: _MemoryLedger
) -> None:
    del ledger
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
    )

    def _entry(val: float, end: str, filed: str, *, start: str | None = None) -> dict[str, object]:
        row: dict[str, object] = {
            "val": val,
            "end": end,
            "filed": filed,
            "form": "10-K",
            "accn": f"0000000001-{filed[:4]}-000001",
        }
        if start is not None:
            row["start"] = start
        return row

    facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [_entry(100.0, "2024-12-31", "2025-02-10", start="2024-01-01")]
                    }
                },
                "StockholdersEquity": {
                    "units": {"USD": [_entry(400.0, "2024-12-31", "2025-02-10")]}
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [_entry(80.0, "2024-12-31", "2025-02-10", start="2024-01-01")]}
                },
                "Revenues": {
                    "units": {
                        "USD": [_entry(500.0, "2024-12-31", "2025-02-10", start="2024-01-01")]
                    }
                },
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {
                        "shares": [_entry(10.0, "2024-12-31", "2025-02-10", start="2024-01-01")]
                    }
                },
            }
        }
    }
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "filingDate": ["2025-02-10"],
                "acceptanceDateTime": ["2025-02-10T21:15:00.000Z"],
                "items": [""],
                "accessionNumber": ["0000000001-2025-000001"],
                "primaryDocument": ["xyz-20241231.htm"],
            },
            "files": [],
        }
    }
    client = cast(
        SecXbrlClient,
        SimpleNamespace(
            ticker_cik_map=lambda: {"XYZ": 1},
            filers=lambda _: (FilerWindow(1, (), None, None),),
            fetch_companyfacts=lambda _: facts,
            fetch_submissions=lambda _: submissions,
            fetch_submissions_page=lambda name: (_ for _ in ()).throw(AssertionError(name)),
            fetch_filing_directory=lambda *_: None,
            fetch_filing_document=lambda *_: None,
        ),
    )
    feed = SimpleNamespace(events_between=lambda _s, _e: ())

    # 1. Legacy sec_xbrl writer writes ONLY literal xbrl_* files (never _m2).
    xbrl_job.run_sec_xbrl_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["XYZ"],
            start=date(2025, 1, 1),
            end=date(2026, 12, 28),
            write_mode=FieldSeriesWriteMode.APPEND_NEWER,
        ),
    )
    old_store = store.with_literal_storage_names()
    m2_store = new_series_store(store)
    assert read_full_series(old_store, "XYZ", XBRL_ROE)
    assert not read_full_series(m2_store, "XYZ", XBRL_NEW_SERIES[XBRL_ROE])

    # 2. x2- writer writes _m2 beside legacy without clobbering legacy files.
    run = build_new_series(client, store, catalog, feed)
    assert [b.status for b in run.builds] == [XbrlBuildStatus.BUILT]
    assert read_full_series(m2_store, "XYZ", XBRL_NEW_SERIES[XBRL_ROE])

    # 3. Diverge old vs _m2 on disk and confirm compare_new_series detects the exact diff.
    extra_ts = datetime(2026, 2, 10, 21, 15, tzinfo=UTC)
    old_store.append("XYZ", XBRL_ROE, FieldObservation(extra_ts, 0.99))
    comparison = compare_new_series(
        store, catalog, CompareOptions(as_of=date(2026, 12, 28), rank_limit=10)
    )
    (roe_diff,) = [d for d in comparison.differences if d.field_name == XBRL_ROE]
    assert roe_diff.dropped == [("2026-02-10", 0.99)]


def test_xbrl_new_build_does_not_stamp_checked_at_for_unbuilt_cannot_build_fields(
    tmp_path: Path, ledger: _MemoryLedger
) -> None:
    del ledger
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
    )

    # Seed an old availability row so stored_names includes BTBD.
    write_availability(
        catalog,
        AvailabilityWrite(
            field_name=XBRL_ROE,
            instrument_id="BTBD",
            client=CLIENT_SEC_XBRL,
            earliest_obs=date(2025, 2, 10),
            latest_obs=date(2025, 2, 10),
            status=AvailabilityStatus.CACHED,
            fetch_field_id=XBRL_FETCH_FIELD_ID[XBRL_ROE],
        ),
    )

    # 2025 filing builds all 3 fields; 2026 filing lacks Revenues so xbrl_sales_ps is cannot_build.
    def _entry(val: float, end: str, filed: str, *, start: str | None = None) -> dict[str, object]:
        row: dict[str, object] = {
            "val": val,
            "end": end,
            "filed": filed,
            "form": "10-K",
            "accn": f"0000000001-{filed[:4]}-000001",
        }
        if start is not None:
            row["start"] = start
        return row

    facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            _entry(100.0, "2024-12-31", "2025-02-10", start="2024-01-01"),
                            _entry(120.0, "2025-12-31", "2026-02-10", start="2025-01-01"),
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            _entry(400.0, "2024-12-31", "2025-02-10"),
                            _entry(480.0, "2025-12-31", "2026-02-10"),
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            _entry(80.0, "2024-12-31", "2025-02-10", start="2024-01-01"),
                            _entry(90.0, "2025-12-31", "2026-02-10", start="2025-01-01"),
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            _entry(500.0, "2024-12-31", "2025-02-10", start="2024-01-01"),
                        ]
                    }
                },
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {
                        "shares": [
                            _entry(10.0, "2024-12-31", "2025-02-10", start="2024-01-01"),
                            _entry(10.0, "2025-12-31", "2026-02-10", start="2025-01-01"),
                        ]
                    }
                },
            }
        }
    }
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-K", "10-K"],
                "filingDate": ["2025-02-10", "2026-02-10"],
                "acceptanceDateTime": [
                    "2025-02-10T21:15:00.000Z",
                    "2026-02-10T21:15:00.000Z",
                ],
                "items": ["", ""],
                "accessionNumber": ["0000000001-2025-000001", "0000000001-2026-000001"],
                "primaryDocument": ["btbd-20241231.htm", "btbd-20251231.htm"],
            },
            "files": [],
        }
    }
    client = cast(
        SecXbrlClient,
        SimpleNamespace(
            ticker_cik_map=lambda: {"BTBD": 1},
            filers=lambda _: (FilerWindow(1, (), None, None),),
            fetch_companyfacts=lambda _: facts,
            fetch_submissions=lambda _: submissions,
            fetch_submissions_page=lambda name: (_ for _ in ()).throw(AssertionError(name)),
            fetch_filing_directory=lambda *_: None,
            fetch_filing_document=lambda *_: None,
        ),
    )
    feed = SimpleNamespace(events_between=lambda _s, _e: ())

    # Initial build: xbrl_roe & xbrl_cfo_ps built through 2026-02-10; xbrl_sales_ps cannot_build.
    first_run = build_new_series(client, store, catalog, feed)
    assert [b.status for b in first_run.builds] == [XbrlBuildStatus.BLOCKED]

    # Quiet night: BTBD is not due; xbrl_sales_ps must STILL have checked_at=None.
    second_run = build_new_series(client, store, catalog, feed)
    assert second_run.builds == []
    assert second_run.not_due == 1

    roe_row = catalog.get_availability(XBRL_NEW_SERIES[XBRL_ROE], "BTBD", CLIENT_SEC_XBRL)
    sales_row = catalog.get_availability(XBRL_NEW_SERIES[XBRL_SALES_PS], "BTBD", CLIENT_SEC_XBRL)
    assert roe_row is not None and sales_row is not None
    roe_cov, sales_cov = read_row_coverage([roe_row, sales_row])
    assert roe_cov.checked_at is not None
    assert sales_cov.latest_obs == date(2025, 2, 10)
    assert sales_cov.checked_at is None
    assert xbrl_new_build.read_company_state(store, "BTBD") is not None


def test_upload_fields_to_s3_includes_active_m2_and_skips_unmapped_m2(tmp_path: Path) -> None:
    for name in (
        XBRL_ROE,
        XBRL_NEW_SERIES[XBRL_ROE],
        XBRL_NEW_SERIES[XBRL_CFO_PS],
        XBRL_NEW_SERIES[XBRL_SALES_PS],
        "experimental_m2",
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "AAPL.parquet").write_bytes(b"parquet")
    keys: list[str] = []
    s3 = SimpleNamespace(put_object=lambda **kw: keys.append(kw["Key"]))

    count = upload_fields_to_s3(fields_root=tmp_path, bucket="b", prefix="p", s3_client=s3)

    assert count == 4
    assert keys == sorted(
        [
            f"p/{XBRL_ROE}/AAPL.parquet",
            f"p/{XBRL_NEW_SERIES[XBRL_ROE]}/AAPL.parquet",
            f"p/{XBRL_NEW_SERIES[XBRL_CFO_PS]}/AAPL.parquet",
            f"p/{XBRL_NEW_SERIES[XBRL_SALES_PS]}/AAPL.parquet",
        ]
    )


def test_with_literal_storage_names_preserves_series_policy(tmp_path: Path) -> None:
    defs = {d.name: d for d in xbrl_field_definitions()}
    filing_ts = datetime(2024, 5, 10, 21, 5, tzinfo=UTC)
    bars = [
        Bar(
            instrument_id="us_equity:AAPL",
            frequency=Frequency.D_1,
            timestamp=datetime(2024, 5, 10, 0, 0, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1000.0,
            split_factor=2.0,
        ),
        Bar(
            instrument_id="us_equity:AAPL",
            frequency=Frequency.D_1,
            timestamp=datetime(2024, 5, 13, 0, 0, tzinfo=UTC),
            open=50.0,
            high=51.0,
            low=49.0,
            close=50.0,
            volume=2000.0,
            split_factor=1.0,
        ),
    ]
    provider = _StaticBarProvider({"us_equity:AAPL": bars})
    policy = FieldSeriesPolicy(
        bar_provider=provider,
        carry_route=CarryRoute.ENGINE,
        retention=1,
    )
    store = FieldStore(defs, location=FieldStoreLocation(root=tmp_path), policy=policy)
    literal = store.with_literal_storage_names()

    literal.append("AAPL", XBRL_CFO_PS, FieldObservation(filing_ts, 4.0))
    literal.append(
        "AAPL",
        XBRL_CFO_PS,
        FieldObservation(datetime(2024, 5, 11, 21, 5, tzinfo=UTC), 10.0),
    )
    # Retention=1 kept only the newest literal observation.
    assert [o.value for o in literal.read_stored("AAPL", XBRL_CFO_PS)] == pytest.approx([10.0])
    # Bar provider + carry route preserved: split adjustment still divides by 2.0.
    asof = datetime(2024, 5, 14, 0, 0, tzinfo=UTC)
    assert [o.value for o in literal.read_raw("us_equity:AAPL", XBRL_CFO_PS, 1, asof)] == (
        pytest.approx([5.0])
    )


def test_xbrl_new_build_checked_stamps_verified_newest_pit_exclusion_only(
    tmp_path: Path, ledger: _MemoryLedger
) -> None:
    del ledger
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))
    newest_filing = date(2026, 2, 10)
    checked_day = date(2026, 12, 27)
    # xbrl_roe_m2: verified newest-filing PIT refusal -> checked_at SHOULD be stamped.
    catalog.put_availability(
        FieldClientAvailability(
            field_name=XBRL_NEW_SERIES[XBRL_ROE],
            instrument_id="MIDD",
            client=CLIENT_SEC_XBRL,
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_field_id=XBRL_NEW_FETCH_FIELD_ID[XBRL_ROE],
            pit_exclusion=FieldPitExclusion(
                latest_filing_date=newest_filing,
                latest_filing_checked_at=datetime(2026, 12, 28, 18, 0, tzinfo=UTC),
                latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
            ),
        )
    )
    # xbrl_cfo_ps_m2: older-filing PIT refusal (< newest_filing) -> checked_at MUST NOT stamp.
    catalog.put_availability(
        FieldClientAvailability(
            field_name=XBRL_NEW_SERIES[XBRL_CFO_PS],
            instrument_id="MIDD",
            client=CLIENT_SEC_XBRL,
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_field_id=XBRL_NEW_FETCH_FIELD_ID[XBRL_CFO_PS],
            pit_exclusion=FieldPitExclusion(
                latest_filing_date=date(2025, 2, 10),
                latest_filing_checked_at=datetime(2026, 12, 28, 18, 0, tzinfo=UTC),
                latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
            ),
        )
    )
    # xbrl_sales_ps_m2: built (not in unbuilt) -> checked_at SHOULD be stamped.
    catalog.put_availability(
        FieldClientAvailability(
            field_name=XBRL_NEW_SERIES[XBRL_SALES_PS],
            instrument_id="MIDD",
            client=CLIENT_SEC_XBRL,
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_field_id=XBRL_NEW_FETCH_FIELD_ID[XBRL_SALES_PS],
        )
    )
    for field_name in (XBRL_ROE, XBRL_CFO_PS, XBRL_SALES_PS):
        record_field_days(
            field_series_key(XBRL_NEW_SERIES[field_name], "MIDD"),
            "sec",
            date(2024, 2, 10),
            date(2025, 2, 10),
        )

    xbrl_new_build._checked(
        catalog,
        "MIDD",
        checked_day,
        unbuilt=(XBRL_ROE, XBRL_CFO_PS),
        newest_filing=newest_filing,
    )

    rows = [
        catalog.get_availability(XBRL_NEW_SERIES[f], "MIDD", CLIENT_SEC_XBRL)
        for f in (XBRL_ROE, XBRL_CFO_PS, XBRL_SALES_PS)
    ]
    assert all(r is not None for r in rows)
    roe_cov, cfo_cov, sales_cov = read_row_coverage([r for r in rows if r is not None])
    assert roe_cov.checked_at == checked_day
    assert cfo_cov.checked_at is None
    assert sales_cov.checked_at == checked_day
