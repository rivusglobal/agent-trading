"""Unit and FieldStore-alignment tests for OKX 24/7 1h ``index_price`` pipeline."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.okx.constant import (
    OKX_CODE_INDEX_NOT_FOUND,
    OKX_CODE_INVALID_INSTRUMENT,
    OKX_CODE_RATE_LIMIT,
    OKX_HISTORY_INDEX_CANDLES_URL,
    OKX_INDEX_CANDLES_URL,
    OKX_INST_CATEGORY_COMMODITY,
    OKX_INST_CATEGORY_EQUITY,
    OKX_PUBLIC_INSTRUMENTS_URL,
)
from rivus.adapters.okx.derivatives_client import (
    OkxInstrumentNotFoundError,
    OkxRateLimitError,
)
from rivus.adapters.okx.index_price_client import (
    HttpOkxIndexPriceClient,
    OkxIndexCandle,
    OkxIndexClientConfig,
    build_swap_uly_map,
    parse_index_candle_row,
)
from rivus.adapters.okx.market_data import index_price_job
from rivus.adapters.okx.market_data.index_price_job import (
    OkxIndexPriceNothingUsableError,
    run_okx_index_price_job,
    run_source,
)
from rivus.adapters.okx.market_data.index_price_source import (
    CLIENT_OKX_INDEX_PRICE,
    OKX_INDEX_PRICE_CLI_NAME,
    OKX_INDEX_PRICE_SEED_START,
    SOURCE,
    VENUE_INDEX_PRICE_FETCH_FIELD_ID,
    index_price_field_definition,
)
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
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
from rivus.core.market_data.fields.constant import FIELD_CLOSE, INDEX_PRICE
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
    ClientKey,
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
_HOUR = timedelta(hours=1)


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


@pytest.fixture
def catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


class _FakeResponse:
    def __init__(
        self,
        payload: object,
        *,
        status_code: int = 200,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def json(self) -> object:
        return self._payload


class _FakeOkxSession:
    """In-memory stub for OKX /public/instruments, /index-candles, and /history-index-candles."""

    def __init__(
        self,
        *,
        instruments: list[dict[str, object]] | None = None,
        recent_by_uly: dict[str, list[list[str]]] | None = None,
        history_by_uly: dict[str, list[list[str]]] | None = None,
        error_by_uly: dict[str, tuple[str, str]] | None = None,
        rate_limit_sequence: list[tuple[int, dict[str, object]]] | None = None,
    ) -> None:
        self._instruments = instruments if instruments is not None else _sample_swap_instruments()
        self._recent_by_uly = recent_by_uly or {}
        self._history_by_uly = history_by_uly or {}
        self._error_by_uly = error_by_uly or {}
        self._rate_limit_sequence = list(rate_limit_sequence or [])
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(self, url: str, params: dict[str, str], timeout: float) -> _FakeResponse:
        self.calls.append((url, dict(params)))
        if url == OKX_PUBLIC_INSTRUMENTS_URL:
            return _FakeResponse({"code": "0", "data": self._instruments, "msg": ""})

        if self._rate_limit_sequence:
            status, payload = self._rate_limit_sequence.pop(0)
            return _FakeResponse(payload, status_code=status, text=str(payload))

        uly = params["instId"]
        if uly in self._error_by_uly:
            code, msg = self._error_by_uly[uly]
            return _FakeResponse({"code": code, "data": [], "msg": msg})

        after_ms = int(params["after"])
        limit = int(params["limit"])
        source = (
            self._recent_by_uly.get(uly, [])
            if url == OKX_INDEX_CANDLES_URL
            else self._history_by_uly.get(uly, [])
        )
        eligible = [row for row in source if int(row[0]) < after_ms]
        eligible.sort(key=lambda r: int(r[0]), reverse=True)
        return _FakeResponse({"code": "0", "data": eligible[:limit], "msg": ""})


def _sample_swap_instruments() -> list[dict[str, object]]:
    return [
        {
            "instId": "NVDA-USDT-SWAP",
            "uly": "NVDA-USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "AAPL-USDT-SWAP",
            "uly": "AAPL-USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "BYD-USDT-SWAP",
            "uly": "BYD-USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "GIGADEV-USDT-SWAP",
            "uly": "GIGADEV-USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "XAU-USDT-SWAP",
            "uly": "XAU-USDT",
            "instCategory": OKX_INST_CATEGORY_COMMODITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "CL-USDT-SWAP",
            "uly": "CL-USDT",
            "instCategory": OKX_INST_CATEGORY_COMMODITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "H100-USDT-SWAP",
            "uly": "H100-USDT",
            "instCategory": OKX_INST_CATEGORY_COMMODITY,
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "BTC-USDT-SWAP",
            "uly": "BTC-USDT",
            "instCategory": "1",
            "settleCcy": "USDT",
            "state": "live",
        },
        {
            "instId": "DEAD-USDT-SWAP",
            "uly": "DEAD-USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "settleCcy": "USDT",
            "state": "suspend",
        },
    ]


def _candle_row(bar_open: datetime, close: str, *, confirm: str = "1") -> list[str]:
    ts_ms = str(int(bar_open.timestamp() * 1000))
    return [ts_ms, close, close, close, close, confirm]


def _make_store(
    tmp_path: Path,
    *,
    carry_route: CarryRoute | None = None,
    live_bars: dict[str, dict[str, list[Bar]]] | None = None,
) -> FieldStore:
    defs = {d.name: d for d in builtin_bar_field_definitions()}
    defn = index_price_field_definition()
    defs[defn.name] = defn
    return FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=carry_route, live_bars=live_bars),
    )


def _make_client(
    session: _FakeOkxSession,
    *,
    now: datetime,
    us_equity_symbols: frozenset[str] = frozenset({"NVDA", "AAPL", "BYD", "CL"}),
    max_attempts: int = 3,
) -> HttpOkxIndexPriceClient:
    return HttpOkxIndexPriceClient(
        session=cast(requests.Session, session),
        now=now,
        sleep=lambda _s: None,
        config=OkxIndexClientConfig(
            max_attempts=max_attempts,
            max_requests_per_window=10_000,
            pacing_window_seconds=0.01,
            us_equity_symbols=us_equity_symbols,
        ),
    )


def test_source_manifest_and_field_definition_contracts() -> None:
    defn = index_price_field_definition()
    assert defn.name == INDEX_PRICE == "index_price"
    assert defn.cadence is FieldCadence.BAR
    assert defn.alignment_policy is AlignmentPolicy.FFILL
    assert "bar close" in defn.description.lower()
    assert "confirm" in defn.description.lower()

    assert SOURCE.client == CLIENT_OKX_INDEX_PRICE == "okx_index_price"
    assert SOURCE.cli_name == OKX_INDEX_PRICE_CLI_NAME == "okx-index-price"
    assert SOURCE.shape is IngestionShape.WINDOW
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.CATALOG_INSTRUMENT
    assert SOURCE.coverage.asset_classes == frozenset(
        {AssetClass.TOKENIZED_EQUITY, AssetClass.COMMODITY_PERP}
    )
    assert SOURCE.coverage.listed_only is True
    assert SOURCE.credentials == ()
    assert SOURCE.shared_client is ClientKey.SWAP_INDEX_PRICE
    assert SOURCE.seed_start == OKX_INDEX_PRICE_SEED_START
    assert SOURCE.seed_lookback_days is None
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.serves_older_rows is True
    assert SOURCE.stores_older_rows is True
    assert SOURCE.intraday is True


def test_build_swap_uly_map_resolves_equity_and_commodity_swaps_and_excludes_non_swaps() -> None:
    mapping = build_swap_uly_map(
        _sample_swap_instruments(),
        us_equity_symbols=frozenset({"NVDA", "AAPL", "BYD", "CL"}),
    )

    assert mapping["NVDA-OKX"] == "NVDA-USDT"
    assert mapping["AAPL-OKX"] == "AAPL-USDT"
    assert mapping["BYD-OKX"] == "BYD-USDT"
    assert mapping["GIGADEV"] == "GIGADEV-USDT"
    assert mapping["XAU"] == "XAU-USDT"
    assert mapping["CL-OKX"] == "CL-USDT"
    assert mapping["H100"] == "H100-USDT"

    # Bare US equity tickers must never map to OKX; crypto/suspended/spot/other venues excluded.
    for excluded in ("NVDA", "AAPL", "CL", "BTC", "DEAD", "DEAD-OKX", "XAAPL", "NVDA-HL"):
        assert excluded not in mapping


def test_parse_index_candle_omits_unclosed_future_and_invalid_rows() -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    closed_open = datetime(2026, 12, 14, 17, 0, tzinfo=UTC)
    forming_open = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)

    # Valid sealed candle
    ts_ms, candle = parse_index_candle_row(
        _candle_row(closed_open, "332.87", confirm="1"), uly="AAPL-USDT", now=now
    )
    assert ts_ms == int(closed_open.timestamp() * 1000)
    assert candle == OkxIndexCandle(
        bar_open=closed_open,
        bar_close=closed_open + _HOUR,
        close=Decimal("332.87"),
    )

    # Unclosed confirm="0" omitted
    _, unclosed = parse_index_candle_row(
        _candle_row(forming_open, "333.35", confirm="0"), uly="AAPL-USDT", now=now
    )
    assert unclosed is None

    # Even if vendor mis-flags confirm="1", bar_close > now is omitted
    _, future_close = parse_index_candle_row(
        _candle_row(forming_open, "333.35", confirm="1"), uly="AAPL-USDT", now=now
    )
    assert future_close is None

    # Invalid / NaN / non-positive / short rows omitted
    for bad in (
        _candle_row(closed_open, "NaN", confirm="1"),
        _candle_row(closed_open, "", confirm="1"),
        _candle_row(closed_open, "0", confirm="1"),
        _candle_row(closed_open, "-5.2", confirm="1"),
        [str(int(closed_open.timestamp() * 1000)), "100", "100"],
        ["not-a-ts", "1", "1", "1", "1", "1"],
    ):
        _, parsed = parse_index_candle_row(bad, uly="AAPL-USDT", now=now)
        assert parsed is None


def test_http_client_combines_recent_and_history_endpoints_and_caches_uly_map() -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    t_old = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
    t_mid = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    t_last = datetime(2026, 12, 14, 17, 0, tzinfo=UTC)
    t_live = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)

    session = _FakeOkxSession(
        recent_by_uly={
            "XAU-USDT": [
                _candle_row(t_live, "3667.34", confirm="0"),
                _candle_row(t_last, "3666.16", confirm="1"),
            ]
        },
        history_by_uly={
            "XAU-USDT": [
                _candle_row(t_mid, "3665.71", confirm="1"),
                _candle_row(t_old, "3660.10", confirm="1"),
            ]
        },
    )
    client = _make_client(session, now=now)

    assert client.resolve_uly("XAU") == "XAU-USDT"
    assert client.resolve_uly("CL-OKX") == "CL-USDT"
    # Second resolve reuses cached /public/instruments response.
    assert sum(1 for url, _ in session.calls if url == OKX_PUBLIC_INSTRUMENTS_URL) == 1

    candles = client.fetch_index_candles("XAU-USDT", t_old, t_live)
    assert [(c.bar_open, c.bar_close, c.close) for c in candles] == [
        (t_old, t_old + _HOUR, Decimal("3660.10")),
        (t_mid, t_mid + _HOUR, Decimal("3665.71")),
        (t_last, t_last + _HOUR, Decimal("3666.16")),
    ]
    candle_urls = [url for url, _ in session.calls if url != OKX_PUBLIC_INSTRUMENTS_URL]
    assert candle_urls[0] == OKX_INDEX_CANDLES_URL
    assert OKX_HISTORY_INDEX_CANDLES_URL in candle_urls


def test_http_client_retries_429_and_body_50011_and_classifies_51001_51014() -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    bar_open = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)
    session = _FakeOkxSession(
        history_by_uly={"NVDA-USDT": [_candle_row(bar_open, "185.40", confirm="1")]},
        error_by_uly={
            "GONE-USDT": (OKX_CODE_INVALID_INSTRUMENT, "Instrument ID doesn't exist."),
            "NOIDX-USDT": (OKX_CODE_INDEX_NOT_FOUND, "Index doesn't exist."),
        },
        rate_limit_sequence=[
            (429, {"code": "50011", "msg": "Too Many Requests"}),
            (200, {"code": OKX_CODE_RATE_LIMIT, "data": [], "msg": "Too Many Requests"}),
        ],
    )
    client = _make_client(session, now=now, max_attempts=3)

    candles = client.fetch_index_candles("NVDA-USDT", bar_open, bar_open)
    assert len(candles) == 1
    assert candles[0].close == Decimal("185.40")
    # Old historical window went straight to history-index-candles (skipped recent endpoint).
    assert all(url == OKX_HISTORY_INDEX_CANDLES_URL for url, _ in session.calls)

    with pytest.raises(OkxInstrumentNotFoundError) as exc_51001:
        client.fetch_index_candles("GONE-USDT", bar_open, bar_open)
    assert exc_51001.value.code == OKX_CODE_INVALID_INSTRUMENT

    with pytest.raises(OkxInstrumentNotFoundError) as exc_51014:
        client.fetch_index_candles("NOIDX-USDT", bar_open, bar_open)
    assert exc_51014.value.code == OKX_CODE_INDEX_NOT_FOUND

    exhausted_session = _FakeOkxSession(
        rate_limit_sequence=[
            (200, {"code": OKX_CODE_RATE_LIMIT, "data": [], "msg": "Too Many Requests"}),
            (200, {"code": OKX_CODE_RATE_LIMIT, "data": [], "msg": "Too Many Requests"}),
        ]
    )
    exhausted_client = _make_client(exhausted_session, now=now, max_attempts=2)
    with pytest.raises(OkxRateLimitError):
        exhausted_client.fetch_index_candles("NVDA-USDT", bar_open, bar_open)


def test_job_insert_missing_dry_run_and_cannot_serve_semantics(
    catalog: FieldCatalogStore, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    store = _make_store(tmp_path)
    t_old = datetime(2026, 3, 10, 0, 0, tzinfo=UTC)
    t_existing = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    session = _FakeOkxSession(
        history_by_uly={
            "NVDA-USDT": [
                _candle_row(t_old, "170.25", confirm="1"),
                _candle_row(t_existing, "999.99", confirm="1"),
            ]
        }
    )
    client = _make_client(session, now=now)

    # Seed existing stored row at t_existing + 1h; INSERT_MISSING must preserve its value.
    write_field_series(
        store, "NVDA-OKX", INDEX_PRICE, [FieldObservation(t_existing + _HOUR, 190.50)]
    )

    events: list[dict[str, object]] = []
    # Dry-run writes nothing to store or catalog.
    run_okx_index_price_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["NVDA-OKX"],
            start=date(2026, 3, 10),
            end=date(2026, 6, 1),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        events=events,
        dry_run=True,
    )
    assert len(read_full_series(store, "NVDA-OKX", INDEX_PRICE)) == 1
    assert catalog.get_availability(INDEX_PRICE, "NVDA-OKX", CLIENT_OKX_INDEX_PRICE) is None

    # Execute INSERT_MISSING backfill: prepends older row and preserves stored value.
    run = run_okx_index_price_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["NVDA-OKX", "XAAPL", "NVDA-HL"],
            start=date(2026, 3, 10),
            end=date(2026, 6, 1),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        events=events,
        dry_run=False,
    )
    assert run.ingested == ("NVDA-OKX",)
    assert run.skipped == {}

    series = read_full_series(store, "NVDA-OKX", INDEX_PRICE)
    assert [o.timestamp for o in series] == [t_old + _HOUR, t_existing + _HOUR]
    assert_allclose([o.value for o in series], [170.25, 190.50], rtol=0, atol=1e-12)

    avail = catalog.get_availability(INDEX_PRICE, "NVDA-OKX", CLIENT_OKX_INDEX_PRICE)
    assert avail is not None
    assert avail.status is AvailabilityStatus.CACHED
    assert avail.fetch_field_id == VENUE_INDEX_PRICE_FETCH_FIELD_ID
    (cov,) = read_row_coverage([avail])
    assert (cov.earliest_obs, cov.latest_obs) == (date(2026, 3, 10), date(2026, 6, 1))

    # Single-instrument SPOT / non-OKX raises SourceCannotServeInstrumentError.
    with pytest.raises(SourceCannotServeInstrumentError) as exc_info:
        run_okx_index_price_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["XAAPL"],
                start=date(2026, 6, 1),
                end=date(2026, 6, 1),
            ),
            events=events,
        )
    assert exc_info.value.client == CLIENT_OKX_INDEX_PRICE
    assert exc_info.value.instrument_id == "XAAPL"


def test_job_isolates_real_fault_and_raises_nothing_usable_when_all_fail(
    catalog: FieldCatalogStore, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    store = _make_store(tmp_path)
    session = _FakeOkxSession(error_by_uly={"XAU-USDT": ("50013", "Systems are busy.")})
    client = _make_client(session, now=now)
    events: list[dict[str, object]] = []

    with pytest.raises(OkxIndexPriceNothingUsableError):
        run_okx_index_price_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["XAU"],
                start=date(2026, 6, 1),
                end=date(2026, 6, 1),
            ),
            events=events,
        )
    assert len(events) == 1
    assert events[0]["event"] == "okx_index_price_ingest"
    assert events[0]["skipped_instruments"] == {"XAU": "ConnectionError"}


def test_field_store_1h_bar_alignment_matches_okx_ohlcv_bars_with_zero_lookahead(
    catalog: FieldCatalogStore, tmp_path: Path
) -> None:
    """End-to-end PIT proof: OKX 1h OHLCV bar [T, T+1h) and index_price candle [T, T+1h)
    align onto the EXACT same 1h BarGrid slot at T+1h and neither leaks at T+59m."""
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)
    now = datetime(2026, 6, 1, 11, 30, tzinfo=UTC)

    # OKX OHLCV bars carry Bar.timestamp = bar OPEN (t0, t1, and an unsealed-at-11:30 t2).
    bars = [
        Bar(
            instrument_id="XAU",
            timestamp=t0,
            frequency=Frequency.H_1,
            open=3300.0,
            high=3310.0,
            low=3295.0,
            close=3305.0,
            volume=100.0,
        ),
        Bar(
            instrument_id="XAU",
            timestamp=t1,
            frequency=Frequency.H_1,
            open=3305.0,
            high=3320.0,
            low=3300.0,
            close=3318.0,
            volume=120.0,
        ),
        Bar(
            instrument_id="XAU",
            timestamp=t2,
            frequency=Frequency.H_1,
            open=3318.0,
            high=3330.0,
            low=3315.0,
            close=3325.0,
            volume=80.0,
        ),
    ]
    store = _make_store(
        tmp_path,
        carry_route=CarryRoute.EVAL,
        live_bars={"XAU": {Frequency.H_1.value: bars}},
    )
    session = _FakeOkxSession(
        recent_by_uly={
            "XAU-USDT": [
                _candle_row(t2, "3324.00", confirm="0"),  # in-progress live candle: must omit
                _candle_row(t1, "3316.00", confirm="1"),
                _candle_row(t0, "3304.00", confirm="1"),
            ]
        }
    )
    client = _make_client(session, now=now)

    run_okx_index_price_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["XAU"],
            start=date(2026, 6, 1),
            end=date(2026, 6, 1),
        ),
        events=[],
    )

    # Unclosed t2 candle was never stored.
    stored = read_full_series(store, "XAU", INDEX_PRICE)
    assert [o.timestamp for o in stored] == [t0 + _HOUR, t1 + _HOUR]

    grid_1h = BarGrid(bar_frequency=Frequency.H_1, market_calendar=MarketCalendar.CONTINUOUS)

    # At 10:59Z (1 minute before t1 bar closes): only t0 [09:00, 10:00) is visible for BOTH.
    asof_mid = datetime(2026, 6, 1, 10, 59, tzinfo=UTC)
    close_mid = store.read_aligned("XAU", FIELD_CLOSE, 1, grid_1h, asof_mid)
    idx_mid = store.read_aligned("XAU", INDEX_PRICE, 1, grid_1h, asof_mid)
    assert_allclose(close_mid, [3305.0], rtol=0, atol=1e-12)
    assert_allclose(idx_mid, [3304.0], rtol=0, atol=1e-12)

    # At 11:00Z (exact bar close of t1): lookback=3 has [09:00Z (leading NaN), 10:00Z (t0),
    # 11:00Z (t1)] matching 1-to-1 across $close and $index_price.
    asof_close = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)
    close_aligned = store.read_aligned("XAU", FIELD_CLOSE, 3, grid_1h, asof_close)
    idx_aligned = store.read_aligned("XAU", INDEX_PRICE, 3, grid_1h, asof_close)
    assert math.isnan(close_aligned[0]) and math.isnan(idx_aligned[0])
    assert_allclose(close_aligned[1:], [3305.0, 3318.0], rtol=0, atol=1e-12)
    assert_allclose(idx_aligned[1:], [3304.0, 3316.0], rtol=0, atol=1e-12)

    # At 11:30Z: t2 [11:00, 12:00) is still unsealed; neither $close nor $index_price leaks it.
    close_live = store.read_aligned("XAU", FIELD_CLOSE, 1, grid_1h, now)
    idx_live = store.read_aligned("XAU", INDEX_PRICE, 1, grid_1h, now)
    assert_allclose(close_live, [3318.0], rtol=0, atol=1e-12)
    assert_allclose(idx_live, [3316.0], rtol=0, atol=1e-12)


def test_run_source_reuses_shared_client_pool_and_forwards_write_mode(
    monkeypatch: pytest.MonkeyPatch, catalog: FieldCatalogStore, tmp_path: Path
) -> None:
    constructed: list[object] = []

    def fake_factory() -> HttpOkxIndexPriceClient:
        session = _FakeOkxSession(
            history_by_uly={
                "CL-USDT": [
                    _candle_row(datetime(2026, 4, 1, 10, 0, tzinfo=UTC), "71.50", confirm="1")
                ]
            }
        )
        client = _make_client(session, now=datetime(2026, 12, 14, 18, 0, tzinfo=UTC))
        constructed.append(client)
        return client

    monkeypatch.setattr(index_price_job, "HttpOkxIndexPriceClient", fake_factory)
    pool = SharedClientPool()
    ctx = IngestionContext(
        store=_make_store(tmp_path),
        catalog=catalog,
        clients=pool,
        ports=cast(IngestionPorts, object()),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )
    req = IngestionRequest(
        instruments=("CL-OKX",),
        window=(date(2026, 4, 1), date(2026, 4, 1)),
        as_of=None,
    )

    outcome_1 = run_source(req, ctx)
    outcome_2 = run_source(req, ctx)

    assert len(constructed) == 1
    assert outcome_1.client == CLIENT_OKX_INDEX_PRICE
    assert outcome_1.field_names == (INDEX_PRICE,)
    assert outcome_1.instruments_ingested == ("CL-OKX",)
    assert outcome_1.observations_written == 1
    assert outcome_2.observations_written == 1


def test_job_midnight_boundary_and_prepend_older(
    catalog: FieldCatalogStore, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    store = _make_store(tmp_path)
    # 2026-06-01 23:00Z closes at 2026-06-02 00:00Z (belongs to 2026-06-02).
    # 2026-06-02 23:00Z closes at 2026-06-03 00:00Z (must NOT bleed into end=2026-06-02).
    t_prev = datetime(2026, 6, 1, 23, 0, tzinfo=UTC)
    t_mid = datetime(2026, 6, 2, 12, 0, tzinfo=UTC)
    t_next_day = datetime(2026, 6, 2, 23, 0, tzinfo=UTC)
    session = _FakeOkxSession(
        history_by_uly={
            "H100-USDT": [
                _candle_row(t_prev, "2.10", confirm="1"),
                _candle_row(t_mid, "2.25", confirm="1"),
                _candle_row(t_next_day, "2.40", confirm="1"),
            ]
        }
    )
    client = _make_client(session, now=now)

    head_ts = t_mid + _HOUR
    write_field_series(store, "H100", INDEX_PRICE, [FieldObservation(head_ts, 2.25)])

    run_okx_index_price_job(
        client=client,
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["H100"],
            start=date(2026, 6, 2),
            end=date(2026, 6, 2),
            write_mode=FieldSeriesWriteMode.PREPEND_OLDER,
        ),
        events=[],
    )
    series = read_full_series(store, "H100", INDEX_PRICE)
    assert [o.timestamp for o in series] == [datetime(2026, 6, 2, 0, 0, tzinfo=UTC), head_ts]
    assert_allclose([o.value for o in series], [2.10, 2.25], rtol=0, atol=1e-12)


def test_http_client_rejects_conflicting_duplicate_and_stalled_cursor() -> None:
    now = datetime(2026, 12, 14, 18, 15, tzinfo=UTC)
    t_bar = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)

    class _ConflictSession:
        def get(self, url: str, params: dict[str, str], timeout: float) -> _FakeResponse:
            return _FakeResponse(
                {
                    "code": "0",
                    "data": [
                        _candle_row(t_bar, "3665.00", confirm="1"),
                        _candle_row(t_bar, "3665.99", confirm="1"),
                    ],
                    "msg": "",
                }
            )

    conflict_client = HttpOkxIndexPriceClient(
        session=cast(requests.Session, _ConflictSession()),
        now=now,
        sleep=lambda _s: None,
        config=OkxIndexClientConfig(max_requests_per_window=10_000, pacing_window_seconds=0.01),
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        conflict_client.fetch_index_candles("XAU-USDT", t_bar, t_bar)

    class _StalledSession:
        def get(self, url: str, params: dict[str, str], timeout: float) -> _FakeResponse:
            return _FakeResponse(
                {"code": "0", "data": [_candle_row(t_bar, "3665.00", confirm="1")], "msg": ""}
            )

    stalled_client = HttpOkxIndexPriceClient(
        session=cast(requests.Session, _StalledSession()),
        now=now,
        sleep=lambda _s: None,
        config=OkxIndexClientConfig(max_requests_per_window=10_000, pacing_window_seconds=0.01),
    )
    with pytest.raises(RuntimeError, match="cursor did not advance"):
        stalled_client.fetch_index_candles("XAU-USDT", t_bar - timedelta(hours=5), t_bar)
