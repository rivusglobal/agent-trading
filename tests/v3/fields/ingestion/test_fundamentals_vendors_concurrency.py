"""Thread-safety, empty-write fast-path, and sweep-policy tests for fundamentals_vendors."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import cast

import pytest
import requests

from rivus.adapters.polygon.financials_client import HttpPolygonFinancialsClient
from rivus.adapters.tencent.statements import SinaStatementClient
from rivus.adapters.tushare.client import HttpTushareClient, TushareClientConfig
from rivus.adapters.tushare.sources import STOCK_BASIC_SOURCE
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import FIELD_CLOSE, UNBOUNDED_CARRY
from rivus.core.market_data.fields.errors import UnknownFieldError
from rivus.core.market_data.fields.field.errors import FieldSeriesDivergedError
from rivus.core.market_data.fields.field.series_writer import DeriveFrame
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_ASHARE_STATEMENTS,
    CLIENT_FINRA_SHORT_INTEREST,
    CLIENT_POLYGON_FUNDAMENTALS,
    CLIENT_TUSHARE_DAILY_BASIC,
    CLIENT_TUSHARE_HK_HOLD,
    CLIENT_TUSHARE_MARGIN_DETAIL,
    CLIENT_TUSHARE_STOCK_BASIC,
    FIELD_INGESTION_CONCURRENT_CLIENTS,
    REFRESH_SWEEP_QUARTERLY_DAYS,
)
from rivus.core.market_data.fields.types import AlignmentPolicy


class _JsonResponse:
    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, object]:
        return self._payload


def test_fundamentals_vendors_clients_audited_concurrent_and_stock_basic_quarterly_sweep() -> None:
    expected_clients = {
        CLIENT_ASHARE_STATEMENTS,
        CLIENT_FINRA_SHORT_INTEREST,
        CLIENT_POLYGON_FUNDAMENTALS,
        CLIENT_TUSHARE_DAILY_BASIC,
        CLIENT_TUSHARE_MARGIN_DETAIL,
        CLIENT_TUSHARE_STOCK_BASIC,
        CLIENT_TUSHARE_HK_HOLD,
    }
    assert expected_clients <= FIELD_INGESTION_CONCURRENT_CLIENTS
    assert STOCK_BASIC_SOURCE.refresh is not None
    assert STOCK_BASIC_SOURCE.refresh.safety_sweep_days == REFRESH_SWEEP_QUARTERLY_DAYS


def test_tushare_cache_hits_bypass_per_code_http_lock_while_http_stays_serial() -> None:
    seed_entered = threading.Event()
    release_seed = threading.Event()
    active_http = 0
    max_concurrent_http = 0
    counter_lock = threading.Lock()

    class _Session:
        def post(self, _url: str, *, json: dict[str, object], timeout: float) -> _JsonResponse:
            del timeout
            nonlocal active_http, max_concurrent_http
            api_name = json["api_name"]
            params = cast(dict[str, str], json["params"])
            with counter_lock:
                active_http += 1
                max_concurrent_http = max(max_concurrent_http, active_http)
            try:
                if api_name == "stock_basic":
                    status = params["list_status"]
                    row = [
                        "600519.SH",
                        "600519",
                        "Moutai",
                        "GZ",
                        "白酒",
                        "主板",
                        "L",
                        "20010827",
                        None,
                    ]
                    return _JsonResponse(
                        200,
                        {
                            "code": 0,
                            "msg": "",
                            "data": {
                                "fields": [
                                    "ts_code",
                                    "symbol",
                                    "name",
                                    "area",
                                    "industry",
                                    "market",
                                    "list_status",
                                    "list_date",
                                    "delist_date",
                                ],
                                "items": [row] if status == "L" else [],
                                "has_more": False,
                            },
                        },
                    )
                if params.get("ts_code") == "000001.SZ":
                    seed_entered.set()
                    assert release_seed.wait(timeout=5.0)
                return _JsonResponse(
                    200,
                    {
                        "code": 0,
                        "msg": "",
                        "data": {
                            "fields": [
                                "ts_code",
                                "trade_date",
                                "circ_mv",
                                "float_share",
                                "turnover_rate_f",
                                "pe_ttm",
                                "pb",
                            ],
                            "items": [[params["ts_code"], "20261225", 100.0, 10.0, 1.5, 12.0, 1.8]],
                            "has_more": False,
                        },
                    },
                )
            finally:
                with counter_lock:
                    active_http -= 1

    client = HttpTushareClient(
        api_token="test-token-value",
        session=cast(requests.Session, _Session()),
        config=TushareClientConfig(pause_seconds=0.0, bulk_trade_date_max_sessions=0),
        sleep=lambda _s: None,
    )
    assert "600519.SH" in client.fetch_stock_basic_catalog()

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(
            client.fetch_daily_basic, "000001.SZ", date(2026, 12, 24), date(2026, 12, 25)
        )
        assert seed_entered.wait(timeout=5.0)
        f2 = pool.submit(
            client.fetch_daily_basic, "000002.SZ", date(2026, 12, 24), date(2026, 12, 25)
        )
        f_cache = pool.submit(client.fetch_stock_basic_catalog)
        # Cached stock_basic read must finish while f1 still holds _http_lock.
        assert "600519.SH" in f_cache.result(timeout=2.0)
        release_seed.set()
        assert len(f1.result(timeout=5.0)) == 1
        assert len(f2.result(timeout=5.0)) == 1

    assert max_concurrent_http == 1


def test_polygon_financials_client_serializes_concurrent_fetches_and_shares_403_cache() -> None:
    active_calls = 0
    max_active_calls = 0
    statement_probes = 0
    counter_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    class _Session:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del timeout
            nonlocal active_calls, max_active_calls, statement_probes
            with counter_lock:
                active_calls += 1
                max_active_calls = max(max_active_calls, active_calls)
            try:
                if "dividends" in url:
                    if params.get("ticker") == "AAPL":
                        first_entered.set()
                        assert release_first.wait(timeout=5.0)
                    return _JsonResponse(
                        200,
                        {"results": [{"ex_dividend_date": "2026-11-10", "cash_amount": 0.25}]},
                    )
                if "splits" in url:
                    return _JsonResponse(200, {"results": []})
                with counter_lock:
                    statement_probes += 1
                return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})
            finally:
                with counter_lock:
                    active_calls -= 1

    client = HttpPolygonFinancialsClient(
        api_key="test-polygon-key",
        session=cast(requests.Session, _Session()),
        sleep=lambda _s: None,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_aapl = pool.submit(
            client.fetch_fundamentals, "us_equity:AAPL", date(2026, 1, 1), date(2026, 12, 31)
        )
        assert first_entered.wait(timeout=5.0)
        f_msft = pool.submit(
            client.fetch_fundamentals, "us_equity:MSFT", date(2026, 1, 1), date(2026, 12, 31)
        )
        release_first.set()
        assert len(f_aapl.result(timeout=5.0)) == 1
        assert len(f_msft.result(timeout=5.0)) == 1

    assert max_active_calls == 1
    assert statement_probes == 1
    assert client.statements_entitled is False


def test_sina_statement_clients_serialize_concurrent_fetches_across_instances() -> None:
    active_calls = 0
    max_active_calls = 0
    counter_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    class _Session:
        def __init__(self, hold: bool) -> None:
            self._hold = hold

        def get(self, _url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            nonlocal active_calls, max_active_calls
            with counter_lock:
                active_calls += 1
                max_active_calls = max(max_active_calls, active_calls)
            try:
                if self._hold:
                    first_entered.set()
                    assert release_first.wait(timeout=5.0)
                return _JsonResponse(
                    200,
                    {"result": {"status": {"code": 0, "msg": ""}, "data": {"report_list": []}}},
                )
            finally:
                with counter_lock:
                    active_calls -= 1

    def _run_fetch(hold: bool, fetch_symbol: str) -> None:
        client = SinaStatementClient(
            session=cast(requests.Session, _Session(hold)), pause_seconds=0.0
        )
        client.fetch(fetch_symbol)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_fetch, True, "600519.SH")
        assert first_entered.wait(timeout=5.0)
        f2 = pool.submit(_run_fetch, False, "000001.SZ")
        release_first.set()
        f1.result(timeout=5.0)
        f2.result(timeout=5.0)

    assert max_active_calls == 1


def test_field_store_empty_observations_skip_commit_while_keeping_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defn = FieldDefinition(
        name="ashare_pe_ttm",
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="test field",
    )
    bar_defn = FieldDefinition(
        name=FIELD_CLOSE,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="built-in bar close",
    )
    store = FieldStore(
        {defn.name: defn, bar_defn.name: bar_defn},
        location=FieldStoreLocation(root=tmp_path / "fields"),
    )
    commit_calls: list[tuple[str, str]] = []
    orig_commit = store._commit

    def _spy_commit(name: str, instrument_id: str, derive: DeriveFrame) -> None:
        commit_calls.append((name, instrument_id))
        orig_commit(name, instrument_id, derive)

    monkeypatch.setattr(store, "_commit", _spy_commit)

    assert store.append_newer_many("600519", defn.name, []) == 0
    assert store.insert_missing_many("600519", defn.name, []) == 0
    assert commit_calls == []

    with pytest.raises(UnknownFieldError):
        store.append_newer_many("600519", "unregistered_field", [])
    with pytest.raises(ValueError, match="built-in BAR field"):
        store.append_newer_many("600519", FIELD_CLOSE, [])
    with pytest.raises(ValueError, match="built-in BAR field"):
        store.insert_missing_many("600519", FIELD_CLOSE, [])

    obs = [FieldObservation(datetime(2026, 12, 25, 8, tzinfo=timezone.utc), 25.0)]
    assert store.append_newer_many("600519", defn.name, obs) == 1
    assert commit_calls == [(defn.name, "600519")]


def test_canonical_empty_observations_skip_claim_when_healthy_but_raise_on_lost_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Sequence

    from rivus.core.market_data import backend_hook, coverage_ledger_hook
    from rivus.core.market_data.coverage_ledger import SeriesContent

    class _ContentLedger:
        def __init__(self) -> None:
            self._content: dict[str, SeriesContent] = {}

        def content_of(self, series_keys: Sequence[str]) -> dict[str, SeriesContent]:
            return {k: self._content[k] for k in series_keys if k in self._content}

        def swap_content(
            self, series_key: str, expected: SeriesContent | None, content: SeriesContent
        ) -> bool:
            if self._content.get(series_key) != expected:
                return False
            self._content[series_key] = content
            return True

    ledger = _ContentLedger()
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)

    defn = FieldDefinition(
        name="ashare_pe_ttm",
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="test field",
    )
    canonical_root = tmp_path / "fields"
    monkeypatch.setattr(
        "rivus.core.market_data.fields.field.store.canonical_field_root",
        lambda: canonical_root,
    )
    claimed: list[str] = []

    class _Claims:
        def backend_for(self, _partition: str) -> _Claims:
            return self

        def try_claim(self, key: str, *, owner: str, ttl_seconds: int) -> bool:
            del owner, ttl_seconds
            claimed.append(key)
            return True

        def release_claim(self, key: str, *, owner: str) -> None:
            del key, owner

    monkeypatch.setattr(backend_hook, "_factory", _Claims().backend_for)
    store = FieldStore({defn.name: defn}, location=FieldStoreLocation(root=canonical_root))

    # Absent series: empty write skips fetch_claim completely.
    assert store.append_newer_many("600519", defn.name, []) == 0
    assert claimed == []

    # Populate a canonical series (takes 1 claim).
    obs = [FieldObservation(datetime(2026, 12, 25, 8, tzinfo=timezone.utc), 25.0)]
    assert store.append_newer_many("600519", defn.name, obs) == 1
    assert len(claimed) == 1

    # Matching on-disk file: empty write verifies content without taking a claim.
    assert store.append_newer_many("600519", defn.name, []) == 0
    assert store.insert_missing_many("600519", defn.name, []) == 0
    assert len(claimed) == 1

    # Deleted file: empty write falls through under claim and raises FieldSeriesDivergedError.
    (canonical_root / defn.name / "600519.parquet").unlink()
    with pytest.raises(FieldSeriesDivergedError):
        store.append_newer_many("600519", defn.name, [])
    assert len(claimed) == 2
