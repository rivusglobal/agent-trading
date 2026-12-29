"""Standalone Private unit, PIT, HTTP-boundary, and FieldStore tests for Deribit DVOL."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.deribit import dvol_job
from rivus.adapters.deribit.constant import (
    CLIENT_DERIBIT_DVOL,
    DERIBIT_DVOL_30D,
    DERIBIT_DVOL_CLI_NAME,
    DERIBIT_DVOL_FETCH_FIELD_ID,
    DERIBIT_DVOL_HISTORY_FLOOR,
    DERIBIT_DVOL_RESOLUTION_SECONDS,
)
from rivus.adapters.deribit.dvol_client import (
    DERIBIT_DVOL_URL,
    DeribitDvolBar,
    DeribitDvolRateLimitError,
    HttpDeribitDvolClient,
)
from rivus.adapters.deribit.dvol_job import run_deribit_dvol_job, run_source
from rivus.adapters.deribit.dvol_source import SOURCE, deribit_dvol_field_definition
from rivus.adapters.orats.constant import IV_ATM_30D
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import (
    FieldCatalogStore,
    builtin_bar_field_definitions,
)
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
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.row_coverage import read_row_coverage
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    IngestionShape,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc
_HOUR_MS = DERIBIT_DVOL_RESOLUTION_SECONDS * 1000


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


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _us(dt: datetime) -> int:
    return int(dt.timestamp() * 1_000_000)


def _json_response(
    payload: object, *, status_code: int = 200, url: str = DERIBIT_DVOL_URL
) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = url
    response._content = json.dumps(payload).encode("utf-8")
    return response


class _ScriptedSession:
    def __init__(self, responses: Sequence[requests.Response | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def get(
        self, url: str, *, params: Mapping[str, str], timeout: int | float
    ) -> requests.Response:
        assert url == DERIBIT_DVOL_URL
        assert timeout > 0
        self.calls.append(dict(params))
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _bar(open_dt: datetime, close_pct: str) -> DeribitDvolBar:
    val = Decimal(close_pct)
    return DeribitDvolBar(
        open_time=open_dt,
        close_time=open_dt + timedelta(hours=1),
        open_pct=val,
        high_pct=val,
        low_pct=val,
        close_pct=val,
    )


class _FixtureDvolClient:
    def __init__(self, bars_by_currency: Mapping[str, Sequence[DeribitDvolBar]]) -> None:
        self._bars = {k: list(v) for k, v in bars_by_currency.items()}
        self.calls: list[tuple[str, datetime, datetime]] = []

    def fetch_bars(self, currency: str, start: datetime, end: datetime) -> list[DeribitDvolBar]:
        self.calls.append((currency, start, end))
        return [b for b in self._bars.get(currency, ()) if start <= b.open_time <= end]


def _make_store(tmp_path: Path, *, carry_route: CarryRoute | None = None) -> FieldStore:
    definitions = {d.name: d for d in builtin_bar_field_definitions()}
    defn = deribit_dvol_field_definition()
    definitions[defn.name] = defn
    return FieldStore(
        definitions,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=carry_route),
    )


def _make_catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


# ---------------------------------------------------------------------------
# Manifest & field definition invariants
# ---------------------------------------------------------------------------


def test_source_manifest_and_field_definition_contracts() -> None:
    defn = deribit_dvol_field_definition()
    assert defn.name == DERIBIT_DVOL_30D
    assert defn.name != IV_ATM_30D
    assert defn.cadence is FieldCadence.DAILY
    assert defn.alignment_policy is AlignmentPolicy.FFILL
    assert "decimal" in defn.description.lower()
    assert "iv_atm_30d" in defn.description

    policy = freshness_policy_for(defn)
    assert policy.live_capable is True
    assert policy.max_age_days is not None and policy.max_age_days > 0

    assert SOURCE.client == CLIENT_DERIBIT_DVOL
    assert SOURCE.cli_name == DERIBIT_DVOL_CLI_NAME
    assert SOURCE.shape is IngestionShape.WINDOW
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.CATALOG_INSTRUMENT
    assert SOURCE.coverage.asset_classes == frozenset({AssetClass.CRYPTO_PERP})
    assert SOURCE.credentials == ()
    assert SOURCE.history_floor == DERIBIT_DVOL_HISTORY_FLOOR == date(2021, 3, 24)
    assert SOURCE.seed_start == DERIBIT_DVOL_HISTORY_FLOOR
    assert SOURCE.seed_lookback_days is None
    assert SOURCE.intraday is True
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.stores_older_rows is True
    assert SOURCE.refresh is not None


# ---------------------------------------------------------------------------
# HttpDeribitDvolClient pagination, PIT sealing, error handling
# ---------------------------------------------------------------------------


def test_http_client_paginates_backwards_via_continuation_and_excludes_unsealed_bar() -> None:
    t0 = datetime(2021, 3, 24, 0, 0, tzinfo=UTC)
    t1 = datetime(2021, 3, 24, 1, 0, tzinfo=UTC)
    t2 = datetime(2021, 3, 24, 2, 0, tzinfo=UTC)
    t3 = datetime(2021, 3, 24, 3, 0, tzinfo=UTC)
    # usOut is 03:45Z: t0..t2 are sealed (close <= 03:00Z), t3 (close 04:00Z) is NOT sealed.
    us_out = _us(datetime(2021, 3, 24, 3, 45, tzinfo=UTC))

    page1 = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {
                "data": [
                    [_ms(t2), 85.0, 86.0, 84.5, 85.5],
                    [_ms(t3), 85.5, 86.2, 85.1, 86.0],
                ],
                "continuation": _ms(t1),
            },
        }
    )
    page2 = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {
                "data": [
                    [_ms(t0), 80.1, 80.6, 79.9, 80.0],
                    [_ms(t1), 80.0, 81.5, 79.8, 81.0],
                ],
                "continuation": None,
            },
        }
    )
    session = _ScriptedSession([page1, page2])
    client = HttpDeribitDvolClient(session=cast(requests.Session, session))

    bars = client.fetch_bars("BTC", t0, t3)

    assert len(session.calls) == 2
    assert session.calls[0]["end_timestamp"] == str(_ms(t3))
    assert session.calls[1]["end_timestamp"] == str(_ms(t1))
    assert session.calls[0]["resolution"] == str(DERIBIT_DVOL_RESOLUTION_SECONDS)

    assert [b.open_time for b in bars] == [t0, t1, t2]
    assert [b.close_time for b in bars] == [t1, t2, t3]
    assert [b.close_pct for b in bars] == [Decimal("80.0"), Decimal("81.0"), Decimal("85.5")]


def test_http_client_rejects_non_advancing_continuation() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    t1 = datetime(2024, 1, 1, 1, 0, tzinfo=UTC)
    us_out = _us(datetime(2024, 1, 2, 0, 0, tzinfo=UTC))
    stuck_page = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {"data": [[_ms(t1), 50.0, 51.0, 49.0, 50.5]], "continuation": _ms(t1)},
        }
    )
    client = HttpDeribitDvolClient(session=cast(requests.Session, _ScriptedSession([stuck_page])))
    with pytest.raises(ValueError, match="did not advance"):
        client.fetch_bars("BTC", t0, t1)


def test_http_client_retries_429_and_raises_on_exhaustion() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    us_out = _us(datetime(2024, 1, 2, 0, 0, tzinfo=UTC))
    sleeps: list[float] = []

    ok_page = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {"data": [[_ms(t0), 40.0, 41.0, 39.5, 40.15]], "continuation": None},
        }
    )
    session_recover = _ScriptedSession([_json_response({}, status_code=429), ok_page])
    client_recover = HttpDeribitDvolClient(
        session=cast(requests.Session, session_recover),
        max_attempts=3,
        backoff_base_seconds=0.5,
        sleep=sleeps.append,
    )
    bars = client_recover.fetch_bars("ETH", t0, t0)
    assert len(bars) == 1
    assert bars[0].close_pct == Decimal("40.15")
    assert sleeps == [0.5]

    sleeps_exhaust: list[float] = []
    session_exhaust = _ScriptedSession(
        [_json_response({}, status_code=429), _json_response({}, status_code=429)]
    )
    client_exhaust = HttpDeribitDvolClient(
        session=cast(requests.Session, session_exhaust),
        max_attempts=2,
        backoff_base_seconds=0.25,
        sleep=sleeps_exhaust.append,
    )
    with pytest.raises(DeribitDvolRateLimitError) as exc_info:
        client_exhaust.fetch_bars("ETH", t0, t0)
    assert exc_info.value.attempts == 2
    assert sleeps_exhaust == [0.25]


def test_http_client_raises_on_jsonrpc_error_in_http_200_body() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    err_page = _json_response(
        {"jsonrpc": "2.0", "error": {"code": 10028, "message": "too_many_requests"}}
    )
    client = HttpDeribitDvolClient(session=cast(requests.Session, _ScriptedSession([err_page])))
    with pytest.raises(ConnectionError, match="JSON-RPC error"):
        client.fetch_bars("BTC", t0, t0)


def test_http_client_fails_closed_on_http_400_and_retries_bounded_http_500() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    sleeps_400: list[float] = []
    session_400 = _ScriptedSession([_json_response({"error": "bad"}, status_code=400)])
    client_400 = HttpDeribitDvolClient(
        session=cast(requests.Session, session_400),
        max_attempts=3,
        backoff_base_seconds=0.5,
        sleep=sleeps_400.append,
    )
    with pytest.raises(ConnectionError, match="HTTP 400"):
        client_400.fetch_bars("BTC", t0, t0)
    assert len(session_400.calls) == 1
    assert sleeps_400 == []

    sleeps_500: list[float] = []
    session_500 = _ScriptedSession(
        [_json_response({"error": "internal"}, status_code=500) for _ in range(3)]
    )
    client_500 = HttpDeribitDvolClient(
        session=cast(requests.Session, session_500),
        max_attempts=3,
        backoff_base_seconds=0.5,
        sleep=sleeps_500.append,
    )
    with pytest.raises(ConnectionError, match="HTTP 500"):
        client_500.fetch_bars("BTC", t0, t0)
    assert len(session_500.calls) == 3
    assert sleeps_500 == [0.5, 1.0]


def test_http_client_rejects_conflicting_duplicate_bars_across_pages() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    t1 = datetime(2024, 1, 1, 1, 0, tzinfo=UTC)
    us_out = _us(datetime(2024, 1, 2, 0, 0, tzinfo=UTC))
    page1 = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {"data": [[_ms(t0), 50.0, 51.0, 49.0, 50.5]], "continuation": _ms(t0)},
        }
    )
    page2 = _json_response(
        {
            "jsonrpc": "2.0",
            "usOut": us_out,
            "result": {"data": [[_ms(t0), 50.0, 51.0, 49.0, 55.0]], "continuation": None},
        }
    )
    client = HttpDeribitDvolClient(session=cast(requests.Session, _ScriptedSession([page1, page2])))
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        client.fetch_bars("BTC", t0, t1)


@pytest.mark.parametrize(
    "bad_row",
    [
        [_ms(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)), 50.0, 51.0, 49.0],
        [_ms(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)), 50.0, 51.0, 49.0, 0.0],
        [_ms(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)), 50.0, 51.0, 49.0, -5.0],
        [_ms(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)), 50.0, 51.0, 49.0, "NaN"],
        [_ms(datetime(2024, 1, 1, 0, 0, tzinfo=UTC)), 50.0, 51.0, 49.0, None],
        ["not-an-int", 50.0, 51.0, 49.0, 50.5],
    ],
)
def test_http_client_rejects_corrupt_or_non_positive_dvol_rows(bad_row: list[object]) -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    us_out = _us(datetime(2024, 1, 2, 0, 0, tzinfo=UTC))
    page = _json_response(
        {"jsonrpc": "2.0", "usOut": us_out, "result": {"data": [bad_row], "continuation": None}}
    )
    client = HttpDeribitDvolClient(session=cast(requests.Session, _ScriptedSession([page])))
    with pytest.raises((ValueError, TypeError)):
        client.fetch_bars("BTC", t0, t0)


# ---------------------------------------------------------------------------
# Job semantics: unit scaling, PIT bounds, cannot-serve, write modes, dry_run
# ---------------------------------------------------------------------------


def test_job_scales_percent_to_decimal_stamps_bar_close_and_records_coverage(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    # The 23:00 bar closes at 2021-03-25 00:00Z.
    client = _FixtureDvolClient(
        {
            "BTC": [
                _bar(datetime(2021, 3, 24, 0, 0, tzinfo=UTC), "80.00"),
                _bar(datetime(2021, 3, 24, 23, 0, tzinfo=UTC), "90.00"),
                _bar(datetime(2021, 3, 25, 0, 0, tzinfo=UTC), "91.00"),
            ],
            "ETH": [
                _bar(datetime(2021, 3, 24, 0, 0, tzinfo=UTC), "70.00"),
                _bar(datetime(2021, 3, 24, 23, 0, tzinfo=UTC), "75.00"),
            ],
        }
    )

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BTC", "ETH"],
            start=date(2021, 3, 24),
            end=date(2021, 3, 25),
        ),
    )

    btc_series = read_full_series(store, "BTC", DERIBIT_DVOL_30D)
    assert [o.timestamp for o in btc_series] == [
        datetime(2021, 3, 24, 1, 0, tzinfo=UTC),
        datetime(2021, 3, 25, 0, 0, tzinfo=UTC),
        datetime(2021, 3, 25, 1, 0, tzinfo=UTC),
    ]
    assert_allclose([o.value for o in btc_series], [0.80, 0.90, 0.91], rtol=0, atol=1e-12)

    eth_series = read_full_series(store, "ETH", DERIBIT_DVOL_30D)
    assert_allclose([o.value for o in eth_series], [0.70, 0.75], rtol=0, atol=1e-12)

    btc_avail = catalog.get_availability(DERIBIT_DVOL_30D, "BTC", CLIENT_DERIBIT_DVOL)
    assert btc_avail is not None
    assert btc_avail.status is AvailabilityStatus.CACHED
    assert btc_avail.fetch_field_id == DERIBIT_DVOL_FETCH_FIELD_ID
    (btc_cov,) = read_row_coverage([btc_avail])
    assert (btc_cov.earliest_obs, btc_cov.latest_obs) == (date(2021, 3, 24), date(2021, 3, 25))


def test_job_rejects_non_btc_eth_before_any_vendor_call(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    client = _FixtureDvolClient({})

    with pytest.raises(SourceCannotServeInstrumentError) as exc_info:
        run_deribit_dvol_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["BTC", "SOL"],
                start=date(2024, 1, 1),
                end=date(2024, 1, 2),
            ),
        )
    assert exc_info.value.client == CLIENT_DERIBIT_DVOL
    assert exc_info.value.instrument_id == "SOL"
    assert client.calls == []


def test_job_canonicalizes_venue_prefixed_crypto_id_and_insert_missing_updates_earliest_obs(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    head_ts = datetime(2026, 3, 10, 0, 0, tzinfo=UTC)
    write_field_series(store, "BTC", DERIBIT_DVOL_30D, [FieldObservation(head_ts, 0.55)])

    older_bar = _bar(datetime(2021, 3, 24, 0, 0, tzinfo=UTC), "80.00")
    client = _FixtureDvolClient({"BTC": [older_bar]})

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["okx_perp:BTC-USDT-SWAP"],
            start=date(2021, 3, 24),
            end=date(2021, 3, 24),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
    )

    series = read_full_series(store, "BTC", DERIBIT_DVOL_30D)
    assert [o.timestamp for o in series] == [
        datetime(2021, 3, 24, 1, 0, tzinfo=UTC),
        head_ts,
    ]
    assert_allclose([o.value for o in series], [0.80, 0.55], rtol=0, atol=1e-12)

    avail = catalog.get_availability(DERIBIT_DVOL_30D, "BTC", CLIENT_DERIBIT_DVOL)
    assert avail is not None
    (cov,) = read_row_coverage([avail])
    assert (cov.earliest_obs, cov.latest_obs) == (date(2021, 3, 24), date(2026, 3, 10))


def test_job_dry_run_fetches_without_writing_store_or_catalog(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    client = _FixtureDvolClient({"BTC": [_bar(datetime(2024, 5, 1, 0, 0, tzinfo=UTC), "52.40")]})

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BTC"],
            start=date(2024, 5, 1),
            end=date(2024, 5, 1),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        dry_run=True,
    )

    assert len(client.calls) == 1
    assert read_full_series(store, "BTC", DERIBIT_DVOL_30D) == []
    assert catalog.get_definition(DERIBIT_DVOL_30D) is None
    assert catalog.get_availability(DERIBIT_DVOL_30D, "BTC", CLIENT_DERIBIT_DVOL) is None


def test_job_writes_unavailable_when_empty_and_no_prior_series(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    client = _FixtureDvolClient({"BTC": []})

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BTC"],
            start=date(2020, 1, 1),
            end=date(2020, 1, 5),
        ),
    )

    avail = catalog.get_availability(DERIBIT_DVOL_30D, "BTC", CLIENT_DERIBIT_DVOL)
    assert avail is not None
    assert avail.status is AvailabilityStatus.UNAVAILABLE
    (cov,) = read_row_coverage([avail])
    assert (cov.earliest_obs, cov.latest_obs) == (None, None)


def test_job_preserves_cached_status_when_empty_window_follows_existing_series(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    existing_ts = datetime(2024, 6, 1, 1, 0, tzinfo=UTC)
    write_field_series(store, "ETH", DERIBIT_DVOL_30D, [FieldObservation(existing_ts, 0.62)])
    client = _FixtureDvolClient({"ETH": []})

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["ETH"],
            start=date(2020, 1, 1),
            end=date(2020, 1, 5),
        ),
    )

    avail = catalog.get_availability(DERIBIT_DVOL_30D, "ETH", CLIENT_DERIBIT_DVOL)
    assert avail is not None
    assert avail.status is AvailabilityStatus.CACHED
    (cov,) = read_row_coverage([avail])
    assert (cov.earliest_obs, cov.latest_obs) == (date(2024, 6, 1), date(2024, 6, 1))


def test_job_prepend_older_only_adds_rows_strictly_before_stored_head(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = _make_catalog()
    head_ts = datetime(2024, 6, 2, 0, 0, tzinfo=UTC)
    write_field_series(store, "BTC", DERIBIT_DVOL_30D, [FieldObservation(head_ts, 0.55)])
    client = _FixtureDvolClient(
        {
            "BTC": [
                _bar(datetime(2024, 6, 1, 0, 0, tzinfo=UTC), "51.00"),
                _bar(datetime(2024, 6, 2, 0, 0, tzinfo=UTC), "99.00"),
            ]
        }
    )

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BTC"],
            start=date(2024, 6, 1),
            end=date(2024, 6, 2),
            write_mode=FieldSeriesWriteMode.PREPEND_OLDER,
        ),
    )

    series = read_full_series(store, "BTC", DERIBIT_DVOL_30D)
    assert [o.timestamp for o in series] == [
        datetime(2024, 6, 1, 1, 0, tzinfo=UTC),
        head_ts,
    ]
    assert_allclose([o.value for o in series], [0.51, 0.55], rtol=0, atol=1e-12)


def test_field_store_aligns_dvol_cleanly_onto_both_1h_and_1d_grids_without_lookahead(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path, carry_route=CarryRoute.EVAL)
    catalog = _make_catalog()
    client = _FixtureDvolClient(
        {
            "BTC": [
                _bar(datetime(2021, 3, 24, 22, 0, tzinfo=UTC), "88.00"),
                _bar(datetime(2021, 3, 24, 23, 0, tzinfo=UTC), "90.00"),
                _bar(datetime(2021, 3, 25, 0, 0, tzinfo=UTC), "91.00"),
                _bar(datetime(2021, 3, 25, 23, 0, tzinfo=UTC), "86.00"),
            ]
        }
    )

    run_deribit_dvol_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BTC"],
            start=date(2021, 3, 24),
            end=date(2021, 3, 26),
        ),
    )

    # 1h grid: at 2021-03-24 23:00Z only the 22:00..23:00 bar (0.88) is visible;
    # 23:00..00:00 (0.90) is NOT visible until 2021-03-25 00:00Z (zero intrabar lookahead).
    grid_1h = BarGrid(bar_frequency=Frequency.H_1, market_calendar=MarketCalendar.CONTINUOUS)
    vals_1h = store.read_aligned(
        "BTC", DERIBIT_DVOL_30D, 3, grid_1h, datetime(2021, 3, 25, 1, 0, tzinfo=UTC)
    )
    assert_allclose(vals_1h, [0.88, 0.90, 0.91], rtol=0, atol=1e-12)

    # 1d grid: 2021-03-24 00:00Z is leading NaN; 2021-03-25 00:00Z gets the 2021-03-24 23:00Z bar
    # close (0.90, matching Deribit's daily close); 2021-03-26 00:00Z gets 0.86.
    grid_1d = BarGrid(bar_frequency=Frequency.D_1, market_calendar=MarketCalendar.CONTINUOUS)
    vals_1d = store.read_aligned(
        "BTC", DERIBIT_DVOL_30D, 3, grid_1d, datetime(2021, 3, 26, 0, 0, tzinfo=UTC)
    )
    assert math.isnan(vals_1d[0])
    assert_allclose(vals_1d[1:], [0.90, 0.86], rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", list(FieldSeriesWriteMode))
def test_run_source_forwards_write_mode_and_dry_run_to_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: FieldSeriesWriteMode
) -> None:
    captured: list[tuple[FieldJobScope, bool]] = []
    monkeypatch.setattr(
        dvol_job,
        "run_deribit_dvol_job",
        lambda *, client, scope, dry_run: captured.append((scope, dry_run)),
    )
    monkeypatch.setattr(dvol_job, "HttpDeribitDvolClient", lambda: object())
    ctx = IngestionContext(
        store=_make_store(tmp_path),
        catalog=_make_catalog(),
        clients=SharedClientPool(),
        ports=cast(IngestionPorts, object()),
        dry_run=True,
        write_mode=mode,
    )

    outcome = run_source(
        IngestionRequest(
            instruments=("BTC",),
            window=(date(2024, 1, 1), date(2024, 1, 2)),
            as_of=None,
        ),
        ctx,
    )

    assert len(captured) == 1
    assert captured[0][0].write_mode is mode
    assert captured[0][1] is True
    assert outcome.client == CLIENT_DERIBIT_DVOL
    assert outcome.field_names == (DERIBIT_DVOL_30D,)
