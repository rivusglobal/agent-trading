"""Prioritization and soft runtime budget tests for ``xbrl_new_build.build_new_series``."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.sec import xbrl_new_build
from rivus.adapters.sec.constant import (
    XBRL_FETCH_FIELD_ID,
    XBRL_NEW_INDEX_STATE_FILE,
    XBRL_NEW_STATE_DIRNAME,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_new_build import (
    CompanyState,
    XbrlBuild,
    XbrlBuildOptions,
    XbrlBuildStatus,
    XbrlRun,
    build_new_series,
    read_company_state,
)
from rivus.adapters.sec.xbrl_outcomes import sec_xbrl_outcomes_dir
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
)
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_XBRL, XBRL_ROE
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType
from rivus.core.market_data.paths import instrument_file_name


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
        self._pins.setdefault(series_key, SeriesPin(interval.vendor or "sec", 0, convention))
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
        pin = SeriesPin(vendor, 1, convention)
        self._pins[series_key] = pin
        self._coverage.pop(series_key, None)
        return pin


@pytest.fixture(autouse=True)
def _memory_ledger(monkeypatch: pytest.MonkeyPatch) -> _MemoryLedger:
    mem = _MemoryLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: mem)
    return mem


@dataclass(frozen=True)
class _Event:
    cik: int
    form: SecFormType
    filed: date


class _Feed:
    def __init__(self, events: tuple[_Event, ...] = ()) -> None:
        self._events = events

    def events_between(self, start: date, end: date) -> tuple[_Event, ...]:
        return tuple(e for e in self._events if start <= e.filed <= end)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _fact_entry(val: float, end: str, filed: str, *, start: str | None = None) -> dict[str, object]:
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


def _companyfacts_payload(filed: str) -> dict[str, object]:
    return {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {"USD": [_fact_entry(100.0, "2024-12-31", filed, start="2024-01-01")]}
                },
                "StockholdersEquity": {"units": {"USD": [_fact_entry(400.0, "2024-12-31", filed)]}},
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [_fact_entry(80.0, "2024-12-31", filed, start="2024-01-01")]}
                },
                "Revenues": {
                    "units": {"USD": [_fact_entry(500.0, "2024-12-31", filed, start="2024-01-01")]}
                },
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {
                        "shares": [_fact_entry(10.0, "2024-12-31", filed, start="2024-01-01")]
                    }
                },
            }
        }
    }


def _submissions_payload(filed: str) -> dict[str, object]:
    return {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "filingDate": [filed],
                "acceptanceDateTime": [f"{filed}T21:15:00.000Z"],
                "items": [""],
                "accessionNumber": [f"0000000001-{filed[:4]}-000001"],
                "primaryDocument": ["filing.htm"],
            },
            "files": [],
        }
    }


class _RecordingClient:
    def __init__(
        self,
        cik_by_symbol: dict[str, int],
        filed_by_symbol: dict[str, str],
        *,
        clock: _FakeClock | None = None,
        seconds_per_build: float = 0.0,
        failing_symbols: set[str] | None = None,
    ) -> None:
        self._cik_by_symbol = cik_by_symbol
        self._symbol_by_cik = {cik: sym for sym, cik in cik_by_symbol.items()}
        self._filed_by_symbol = filed_by_symbol
        self._clock = clock
        self._seconds_per_build = seconds_per_build
        self._failing_symbols = failing_symbols or set()
        self.built_order: list[str] = []

    def ticker_cik_map(self) -> dict[str, int]:
        return dict(self._cik_by_symbol)

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        return (FilerWindow(self._cik_by_symbol[symbol], (), None, None),)

    def fetch_submissions(self, cik: int) -> dict[str, object]:
        symbol = self._symbol_by_cik[cik]
        return _submissions_payload(self._filed_by_symbol[symbol])

    def fetch_submissions_page(self, document_name: str) -> dict[str, object]:
        raise AssertionError(f"unexpected overflow page request: {document_name}")

    def fetch_companyfacts(self, cik: int) -> dict[str, object]:
        symbol = self._symbol_by_cik[cik]
        self.built_order.append(symbol)
        if self._clock is not None and self._seconds_per_build:
            self._clock.advance(self._seconds_per_build)
        if symbol in self._failing_symbols:
            raise TypeError(f"simulated build failure for {symbol}")
        return _companyfacts_payload(self._filed_by_symbol[symbol])

    def fetch_filing_directory(self, cik: int, accn: str) -> None:
        del cik, accn

    def fetch_filing_document(self, cik: int, accn: str, name: str) -> None:
        del cik, accn, name


def _make_store_and_catalog(
    tmp_path: Path, symbols: list[str]
) -> tuple[FieldStore, FieldCatalogStore]:
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
    )
    for symbol in symbols:
        write_availability(
            catalog,
            AvailabilityWrite(
                field_name=XBRL_ROE,
                instrument_id=symbol,
                client=CLIENT_SEC_XBRL,
                earliest_obs=date(2025, 2, 10),
                latest_obs=date(2025, 2, 10),
                status=AvailabilityStatus.CACHED,
                fetch_field_id=XBRL_FETCH_FIELD_ID[XBRL_ROE],
            ),
        )
    return store, catalog


def _write_company_state(store: FieldStore, state: CompanyState) -> None:
    state_dir = sec_xbrl_outcomes_dir(store.root).parent / XBRL_NEW_STATE_DIRNAME
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / f"{instrument_file_name(state.instrument_id)}.json"
    newest = None if state.newest_filing is None else state.newest_filing.isoformat()
    payload = {
        "instrument_id": state.instrument_id,
        "status": state.status.value,
        "newest_filing": newest,
        "reasons": dict(state.reasons),
        "method": state.method,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _index_state_path(store: FieldStore) -> Path:
    return (
        sec_xbrl_outcomes_dir(store.root).parent
        / XBRL_NEW_STATE_DIRNAME
        / XBRL_NEW_INDEX_STATE_FILE
    )


def test_new_filings_and_never_built_run_before_method_bump_rebuilds(tmp_path: Path) -> None:
    symbols = ["AAA", "BBB", "CCC", "DDD", "MMM", "NNN", "WWW", "ZZZ"]
    ciks = {sym: idx for idx, sym in enumerate(symbols, start=1)}
    today = datetime.now(timezone.utc).date()
    older_filing = date(2025, 2, 10)
    recent_older = today - timedelta(days=2)
    recent_newer = today - timedelta(days=1)

    filed_by_symbol = {sym: older_filing.isoformat() for sym in symbols}
    filed_by_symbol["WWW"] = recent_older.isoformat()
    filed_by_symbol["ZZZ"] = recent_newer.isoformat()

    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    _write_company_state(
        store,
        CompanyState("AAA", XbrlBuildStatus.BUILT, older_filing, {}, method="old_method:v1"),
    )
    _write_company_state(
        store,
        CompanyState("CCC", XbrlBuildStatus.BUILT, older_filing, {}, method="old_method:v1"),
    )
    _write_company_state(
        store,
        CompanyState("BBB", XbrlBuildStatus.FAILED, older_filing, {XBRL_ROE: "TypeError"}),
    )
    _write_company_state(store, CompanyState("DDD", XbrlBuildStatus.BUILT, older_filing, {}))
    _write_company_state(
        store,
        CompanyState("NNN", XbrlBuildStatus.BEHIND, older_filing, {XBRL_ROE: "not in figures"}),
    )
    _write_company_state(store, CompanyState("WWW", XbrlBuildStatus.BUILT, older_filing, {}))
    _write_company_state(store, CompanyState("ZZZ", XbrlBuildStatus.BUILT, older_filing, {}))

    feed = _Feed(
        (
            _Event(ciks["WWW"], SecFormType.ANNUAL_REPORT, recent_older),
            _Event(ciks["ZZZ"], SecFormType.QUARTERLY_REPORT, recent_newer),
        )
    )
    client = _RecordingClient(ciks, filed_by_symbol)

    run = build_new_series(cast(SecXbrlClient, client), store, catalog, feed)

    assert client.built_order == ["ZZZ", "WWW", "MMM", "NNN", "AAA", "CCC", "BBB"]
    assert [b.instrument_id for b in run.builds] == [
        "ZZZ",
        "WWW",
        "MMM",
        "NNN",
        "AAA",
        "CCC",
        "BBB",
    ]
    assert run.not_due == 1
    assert run.deferred == ()
    assert run.stopped_early is False


def test_soft_deadline_defers_remaining_untouched_and_drains_monotonically(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    symbols = ["AAA", "BBB", "CCC", "ZZZ"]
    ciks = {sym: idx for idx, sym in enumerate(symbols, start=1)}
    today = datetime.now(timezone.utc).date()
    older_filing = date(2025, 2, 10)
    new_filing = today - timedelta(days=1)

    filed_by_symbol = {
        "AAA": older_filing.isoformat(),
        "BBB": older_filing.isoformat(),
        "CCC": older_filing.isoformat(),
        "ZZZ": new_filing.isoformat(),
    }
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    for sym in ("AAA", "BBB", "CCC"):
        _write_company_state(
            store,
            CompanyState(sym, XbrlBuildStatus.BUILT, older_filing, {}, method="legacy_method:v1"),
        )
    _write_company_state(store, CompanyState("ZZZ", XbrlBuildStatus.BUILT, older_filing, {}))

    feed = _Feed((_Event(ciks["ZZZ"], SecFormType.ANNUAL_REPORT, new_filing),))
    clock1 = _FakeClock(100.0)
    client1 = _RecordingClient(ciks, filed_by_symbol, clock=clock1, seconds_per_build=10.0)

    with caplog.at_level(logging.WARNING, logger=xbrl_new_build.__name__):
        run1 = build_new_series(
            cast(SecXbrlClient, client1),
            store,
            catalog,
            feed,
            XbrlBuildOptions(max_runtime_seconds=15.0, clock=clock1),
        )

    assert [b.instrument_id for b in run1.builds] == ["ZZZ", "AAA"]
    assert all(b.status is XbrlBuildStatus.BUILT for b in run1.builds)
    assert run1.failed == []
    assert run1.not_due == 0
    assert run1.deferred == ("BBB", "CCC")
    assert run1.stopped_early is True

    zzz_state = read_company_state(store, "ZZZ")
    aaa_state = read_company_state(store, "AAA")
    bbb_state = read_company_state(store, "BBB")
    ccc_state = read_company_state(store, "CCC")
    assert zzz_state is not None and zzz_state.method == CompanyState.method
    assert aaa_state is not None and aaa_state.method == CompanyState.method
    assert bbb_state == CompanyState(
        "BBB", XbrlBuildStatus.BUILT, older_filing, {}, method="legacy_method:v1"
    )
    assert ccc_state == CompanyState(
        "CCC", XbrlBuildStatus.BUILT, older_filing, {}, method="legacy_method:v1"
    )

    budget_logs = [r for r in caplog.records if r.msg == "xbrl_new_build_budget_reached"]
    assert len(budget_logs) == 1
    assert budget_logs[0].__dict__["processed"] == 2
    assert budget_logs[0].__dict__["deferred"] == 2
    assert budget_logs[0].__dict__["elapsed_seconds"] == 20.0
    assert budget_logs[0].__dict__["max_runtime_seconds"] == 15.0

    assert _index_state_path(store).is_file()

    clock2 = _FakeClock(500.0)
    client2 = _RecordingClient(ciks, filed_by_symbol, clock=clock2, seconds_per_build=10.0)
    run2 = build_new_series(
        cast(SecXbrlClient, client2),
        store,
        catalog,
        feed,
        XbrlBuildOptions(max_runtime_seconds=25.0, clock=clock2),
    )

    assert [b.instrument_id for b in run2.builds] == ["BBB", "CCC"]
    assert run2.not_due == 2
    assert run2.deferred == ()
    assert run2.stopped_early is False

    client3 = _RecordingClient(ciks, filed_by_symbol)
    run3 = build_new_series(cast(SecXbrlClient, client3), store, catalog, feed)
    assert run3.builds == []
    assert run3.not_due == 4
    assert run3.deferred == ()


def test_deferring_new_filing_preserves_index_cursor(tmp_path: Path) -> None:
    symbols = ["YYY", "ZZZ"]
    ciks = {"YYY": 1, "ZZZ": 2}
    today = datetime.now(timezone.utc).date()
    older_filing = date(2025, 2, 10)
    newer_yyy = today - timedelta(days=2)
    newer_zzz = today - timedelta(days=1)
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    _write_company_state(store, CompanyState("YYY", XbrlBuildStatus.BUILT, older_filing, {}))
    _write_company_state(store, CompanyState("ZZZ", XbrlBuildStatus.BUILT, older_filing, {}))
    prior_index = (today - timedelta(days=3)).isoformat()
    index_path = _index_state_path(store)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(prior_index), encoding="utf-8")

    feed = _Feed(
        (
            _Event(1, SecFormType.ANNUAL_REPORT, newer_yyy),
            _Event(2, SecFormType.ANNUAL_REPORT, newer_zzz),
        )
    )
    clock = _FakeClock(0.0)
    client = _RecordingClient(
        ciks,
        {"YYY": newer_yyy.isoformat(), "ZZZ": newer_zzz.isoformat()},
        clock=clock,
        seconds_per_build=10.0,
    )

    run = build_new_series(
        cast(SecXbrlClient, client),
        store,
        catalog,
        feed,
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock),
    )

    assert [b.instrument_id for b in run.builds] == ["ZZZ"]
    assert run.deferred == ("YYY",)
    assert json.loads(index_path.read_text(encoding="utf-8")) == prior_index


def test_failed_method_rebuild_does_not_starve_healthy_rebuilds(tmp_path: Path) -> None:
    symbols = ["AAA", "BBB"]
    ciks = {"AAA": 1, "BBB": 2}
    older_filing = date(2025, 2, 10)
    filed_by_symbol = {"AAA": older_filing.isoformat(), "BBB": older_filing.isoformat()}
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    for sym in symbols:
        _write_company_state(
            store,
            CompanyState(sym, XbrlBuildStatus.BUILT, older_filing, {}, method="legacy_method:v1"),
        )

    clock1 = _FakeClock(0.0)
    client1 = _RecordingClient(
        ciks, filed_by_symbol, clock=clock1, seconds_per_build=10.0, failing_symbols={"AAA"}
    )
    run1 = build_new_series(
        cast(SecXbrlClient, client1),
        store,
        catalog,
        _Feed(),
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock1),
    )
    assert [(b.instrument_id, b.status) for b in run1.builds] == [("AAA", XbrlBuildStatus.FAILED)]
    assert run1.deferred == ("BBB",)

    clock2 = _FakeClock(0.0)
    client2 = _RecordingClient(
        ciks, filed_by_symbol, clock=clock2, seconds_per_build=10.0, failing_symbols={"AAA"}
    )
    run2 = build_new_series(
        cast(SecXbrlClient, client2),
        store,
        catalog,
        _Feed(),
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock2),
    )
    assert [(b.instrument_id, b.status) for b in run2.builds] == [("BBB", XbrlBuildStatus.BUILT)]
    assert run2.deferred == ("AAA",)


@pytest.mark.parametrize("bad_value", [True, False, "10", object()])
def test_max_runtime_seconds_rejects_non_numeric_and_bool(bad_value: object) -> None:
    with pytest.raises(TypeError, match="max_runtime_seconds"):
        XbrlBuildOptions(max_runtime_seconds=cast(float, bad_value))


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), 0, 0.0, -0.0, -1, -0.5],
)
def test_max_runtime_seconds_rejects_non_finite_and_non_positive(bad_value: float) -> None:
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        XbrlBuildOptions(max_runtime_seconds=bad_value)


def test_call_shapes_and_xbrl_run_contract(tmp_path: Path) -> None:
    symbols = ["AAA", "BBB"]
    ciks = {"AAA": 1, "BBB": 2}
    filed_by_symbol = {"AAA": "2025-02-10", "BBB": "2025-02-10"}
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    client = _RecordingClient(ciks, filed_by_symbol)

    positional_scope = build_new_series(
        cast(SecXbrlClient, client), store, catalog, _Feed(), ["AAA"]
    )
    assert [b.instrument_id for b in positional_scope.builds] == ["AAA"]
    assert positional_scope.deferred == ()
    assert positional_scope.stopped_early is False

    keyword_scope = build_new_series(
        cast(SecXbrlClient, client), store, catalog, _Feed(), instruments=["BBB"]
    )
    assert [b.instrument_id for b in keyword_scope.builds] == ["BBB"]
    assert keyword_scope.deferred == ()

    default_unbounded = build_new_series(cast(SecXbrlClient, client), store, catalog, _Feed())
    assert default_unbounded.builds == []
    assert default_unbounded.not_due == 2
    assert default_unbounded.deferred == ()
    assert default_unbounded.stopped_early is False

    two_arg_run = XbrlRun([XbrlBuild("AAA", XbrlBuildStatus.BUILT)], not_due=3)
    assert two_arg_run.not_due == 3
    assert two_arg_run.deferred == ()
    assert two_arg_run.stopped_early is False
    assert two_arg_run.failed == []


def test_failing_new_filing_does_not_livelock_other_new_filings_or_rebuilds(
    tmp_path: Path,
) -> None:
    symbols = ["BAD_NEW", "GOOD_NEW", "HEALTHY_REBUILD"]
    ciks = {"BAD_NEW": 1, "GOOD_NEW": 2, "HEALTHY_REBUILD": 3}
    today = datetime.now(timezone.utc).date()
    older_filing = date(2025, 2, 10)
    filed_t_minus_2 = today - timedelta(days=2)
    filed_t_minus_1 = today - timedelta(days=1)
    filed_t = today

    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    _write_company_state(store, CompanyState("BAD_NEW", XbrlBuildStatus.BUILT, older_filing, {}))
    _write_company_state(store, CompanyState("GOOD_NEW", XbrlBuildStatus.BUILT, older_filing, {}))
    _write_company_state(
        store,
        CompanyState(
            "HEALTHY_REBUILD",
            XbrlBuildStatus.BUILT,
            older_filing,
            {},
            method="legacy_method:v1",
        ),
    )
    prior_index = (today - timedelta(days=3)).isoformat()
    index_path = _index_state_path(store)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(prior_index), encoding="utf-8")

    filed_by_symbol = {
        "BAD_NEW": filed_t_minus_1.isoformat(),
        "GOOD_NEW": filed_t_minus_2.isoformat(),
        "HEALTHY_REBUILD": older_filing.isoformat(),
    }
    feed = _Feed(
        (
            _Event(1, SecFormType.ANNUAL_REPORT, filed_t_minus_1),
            _Event(2, SecFormType.ANNUAL_REPORT, filed_t_minus_2),
        )
    )

    clock1 = _FakeClock(0.0)
    client1 = _RecordingClient(
        ciks,
        filed_by_symbol,
        clock=clock1,
        seconds_per_build=10.0,
        failing_symbols={"BAD_NEW"},
    )
    run1 = build_new_series(
        cast(SecXbrlClient, client1),
        store,
        catalog,
        feed,
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock1),
    )
    assert [(b.instrument_id, b.status) for b in run1.builds] == [
        ("BAD_NEW", XbrlBuildStatus.FAILED)
    ]
    assert run1.deferred == ("GOOD_NEW", "HEALTHY_REBUILD")
    bad_state = read_company_state(store, "BAD_NEW")
    assert bad_state is not None
    assert bad_state.status is XbrlBuildStatus.FAILED
    assert bad_state.newest_filing == filed_t_minus_1
    assert json.loads(index_path.read_text(encoding="utf-8")) == prior_index

    clock2 = _FakeClock(0.0)
    client2 = _RecordingClient(
        ciks,
        filed_by_symbol,
        clock=clock2,
        seconds_per_build=10.0,
        failing_symbols={"BAD_NEW"},
    )
    run2 = build_new_series(
        cast(SecXbrlClient, client2),
        store,
        catalog,
        feed,
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock2),
    )
    assert [(b.instrument_id, b.status) for b in run2.builds] == [
        ("GOOD_NEW", XbrlBuildStatus.BUILT)
    ]
    assert run2.deferred == ("HEALTHY_REBUILD", "BAD_NEW")
    assert json.loads(index_path.read_text(encoding="utf-8")) == today.isoformat()

    clock3 = _FakeClock(0.0)
    client3 = _RecordingClient(
        ciks,
        filed_by_symbol,
        clock=clock3,
        seconds_per_build=10.0,
        failing_symbols={"BAD_NEW"},
    )
    run3 = build_new_series(
        cast(SecXbrlClient, client3),
        store,
        catalog,
        feed,
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock3),
    )
    assert [(b.instrument_id, b.status) for b in run3.builds] == [
        ("HEALTHY_REBUILD", XbrlBuildStatus.BUILT)
    ]
    assert run3.deferred == ("BAD_NEW",)

    # An even newer filing re-promotes BAD_NEW back to NEW_FILING ahead of method rebuilds.
    _write_company_state(
        store,
        CompanyState(
            "HEALTHY_REBUILD",
            XbrlBuildStatus.BUILT,
            older_filing,
            {},
            method="legacy_method:v1",
        ),
    )
    filed_by_symbol_next = {**filed_by_symbol, "BAD_NEW": filed_t.isoformat()}
    newer_feed = _Feed((_Event(1, SecFormType.QUARTERLY_REPORT, filed_t),))
    clock4 = _FakeClock(0.0)
    client4 = _RecordingClient(ciks, filed_by_symbol_next, clock=clock4, seconds_per_build=10.0)
    run4 = build_new_series(
        cast(SecXbrlClient, client4),
        store,
        catalog,
        newer_feed,
        XbrlBuildOptions(max_runtime_seconds=5.0, clock=clock4),
    )
    assert [(b.instrument_id, b.status) for b in run4.builds] == [
        ("BAD_NEW", XbrlBuildStatus.BUILT)
    ]
    assert run4.deferred == ("HEALTHY_REBUILD",)


def test_instruments_rejects_bare_str_and_bytes(tmp_path: Path) -> None:
    symbols = ["A", "L", "AAPL"]
    ciks = {"A": 1, "L": 2, "AAPL": 3}
    filed_by_symbol = {sym: "2025-02-10" for sym in symbols}
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    client = _RecordingClient(ciks, filed_by_symbol)

    with pytest.raises(TypeError, match="instruments"):
        XbrlBuildOptions(instruments="us_equity:AAPL")
    with pytest.raises(TypeError, match="instruments"):
        build_new_series(cast(SecXbrlClient, client), store, catalog, _Feed(), "us_equity:AAPL")
    with pytest.raises(TypeError, match="instruments"):
        XbrlBuildOptions(instruments=cast(list[str], b"AAPL"))
    with pytest.raises(TypeError, match="instruments"):
        build_new_series(
            cast(SecXbrlClient, client), store, catalog, _Feed(), cast(list[str], b"AAPL")
        )
    assert client.built_order == []


def test_instruments_normalizes_empty_and_non_empty_generators(tmp_path: Path) -> None:
    symbols = ["AAA", "BBB"]
    ciks = {"AAA": 1, "BBB": 2}
    filed_by_symbol = {"AAA": "2025-02-10", "BBB": "2025-02-10"}
    store, catalog = _make_store_and_catalog(tmp_path, symbols)
    client = _RecordingClient(ciks, filed_by_symbol)

    non_empty = build_new_series(
        cast(SecXbrlClient, client),
        store,
        catalog,
        _Feed(),
        (sym for sym in ("AAA",)),
    )
    assert [b.instrument_id for b in non_empty.builds] == ["AAA"]
    assert not _index_state_path(store).is_file()

    empty: tuple[str, ...] = ()
    empty_gen = build_new_series(
        cast(SecXbrlClient, client),
        store,
        catalog,
        _Feed(),
        (sym for sym in empty),
    )
    assert [b.instrument_id for b in empty_gen.builds] == ["BBB"]
    assert empty_gen.not_due == 1
    assert _index_state_path(store).is_file()
