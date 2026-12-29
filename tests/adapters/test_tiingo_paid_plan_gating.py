"""Paid-plan gating for US-equity intraday re-basis resync and mark-gated ``tiingo_bars``."""

from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.tiingo import bars_job
from rivus.adapters.tiingo.bars_source import SOURCE as TIINGO_BARS_SOURCE
from rivus.adapters.tiingo.constant import TIINGO_IEX_HISTORY_START
from rivus.core.market_data.bars import provider_errors
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.provider_errors import _basis_resync_applies
from rivus.core.market_data.bars.sources.us_equity_bar_source import TIINGO_PAID_PLAN_CONFIRMED
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.coverage_ledger import SeriesConvention, SeriesPin
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_instruments_by_source,
)
from rivus.core.market_data.fields.ingestion.errors import UnmarkedInstrumentsError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionRequest,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarPrewarmRequest

_AS_OF = date(2026, 12, 23)
_MARKED_AT = datetime(2026, 12, 1, tzinfo=timezone.utc)
_WINDOW = (date(2026, 12, 1), date(2026, 12, 23))


class _PinOnlyLedger:
    def __init__(self) -> None:
        self._pins: dict[str, SeriesPin] = {}

    def series(self, key: str) -> SeriesPin | None:
        return self._pins.get(key)

    def pin(self, key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        existing = self._pins.get(key)
        if existing is not None:
            return existing
        pin = SeriesPin(vendor=vendor, epoch=0, convention=convention)
        self._pins[key] = pin
        return pin


def _equity(symbol: str) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=symbol,
        asset_class=AssetClass.US_EQUITY,
        name=symbol,
        exchange="NASDAQ",
        currency="USD",
        display_name=symbol,
    )


def _mark(symbol: str, frequency: IngestFrequency = IngestFrequency.HOUR_1) -> IngestMark:
    return IngestMark(
        instrument_id=symbol,
        frequencies=frozenset({frequency}),
        marked_by="operator",
        marked_at=_MARKED_AT,
        reason="test",
    )


def _context(
    symbols: tuple[str, ...],
    marks: list[IngestMark],
) -> IngestionContext:
    catalog = [_equity(symbol) for symbol in symbols]
    ports = SimpleNamespace(
        instrument_lister=lambda ac: catalog if ac is AssetClass.US_EQUITY else [],
        mark_lister=lambda: marks,
    )
    return cast(IngestionContext, SimpleNamespace(ports=ports, dry_run=False, events=[]))


def test_paid_plan_flag_is_confirmed_by_default() -> None:
    assert TIINGO_PAID_PLAN_CONFIRMED is True


@pytest.mark.parametrize(
    ("instrument_id", "frequency", "expected"),
    [
        ("us_equity:AAPL", "1h", True),
        ("us_equity:AAPL", "15m", True),
        ("us_equity:AAPL", "1m", True),
        ("us_equity:AAPL", "1d", True),
        ("tiingo_iex:AAPL", "1h", True),
        ("tiingo_iex:AAPL", "5m", True),
        ("tiingo_iex:AAPL", "1d", True),
        ("ashare_equity:600519.SH", "1d", True),
        ("ashare_equity:600519.SH", "1h", False),
        ("binance_spot:BTCUSDT", "1h", False),
        ("okx_perp:BTC-USDT-SWAP", "1h", False),
    ],
)
def test_basis_resync_applies_to_us_equity_intraday_when_paid_plan_confirmed(
    instrument_id: str, frequency: str, expected: bool
) -> None:
    assert _basis_resync_applies(instrument_id, frequency) is expected


@pytest.mark.parametrize(
    ("instrument_id", "frequency", "expected"),
    [
        ("us_equity:AAPL", "1h", False),
        ("tiingo_iex:AAPL", "1h", False),
        ("us_equity:AAPL", "1d", True),
        ("tiingo_iex:AAPL", "1d", True),
    ],
)
def test_basis_resync_skips_us_equity_intraday_when_plan_unconfirmed(
    monkeypatch: pytest.MonkeyPatch,
    instrument_id: str,
    frequency: str,
    expected: bool,
) -> None:
    monkeypatch.setattr(provider_errors, "TIINGO_PAID_PLAN_CONFIRMED", False)
    assert _basis_resync_applies(instrument_id, frequency) is expected


def test_tiingo_bars_scheduled_scope_never_auto_backfills_without_1h_marks() -> None:
    crypto = CanonicalInstrument(
        instrument_id="BTC",
        asset_class=AssetClass.CRYPTO_PERP,
        name="BTC",
        exchange="OKX",
        currency="USDT",
        display_name="BTC",
    )
    catalog_by_class: dict[AssetClass, list[CanonicalInstrument]] = {
        AssetClass.US_EQUITY: [_equity("AAPL"), _equity("MSFT")],
        AssetClass.CRYPTO_PERP: [crypto],
    }
    marks = [_mark("AAPL", IngestFrequency.DAY_1), _mark("BTC", IngestFrequency.HOUR_1)]
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: marks,
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.US_EQUITY, AssetClass.CRYPTO_PERP}),
        as_of=_AS_OF,
    )

    assert resolve_instruments_by_source((TIINGO_BARS_SOURCE,), declaration, snapshot) == {}

    marked_snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: [*marks, _mark("AAPL", IngestFrequency.HOUR_1)],
    )
    assert resolve_instruments_by_source((TIINGO_BARS_SOURCE,), declaration, marked_snapshot) == {
        TIINGO_BARS_SOURCE.client: ("AAPL",)
    }


def test_tiingo_bars_job_refuses_unmarked_and_does_nothing_on_empty_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bars_job, "prewarm_bar_cache", pytest.fail)
    ctx = _context(("AAPL", "MSFT"), marks=[])

    empty_outcome = bars_job.run_source(IngestionRequest((), _WINDOW, None), ctx)
    assert empty_outcome.instruments_ingested == ()
    assert empty_outcome.observations_written == 0

    with pytest.raises(UnmarkedInstrumentsError):
        bars_job.run_source(IngestionRequest(("AAPL",), _WINDOW, None), ctx)


def test_tiingo_bars_job_ensures_marked_names_from_2016_12_12_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ensured: list[tuple[str, str, date]] = []

    def _prewarm(request: BarPrewarmRequest, **_options: object) -> dict[str, OutcomeStatus]:
        assert request.window is not None
        ensured.extend(
            (instrument_id, request.frequency, request.window[0].date())
            for instrument_id in request.instruments
        )
        return {instrument_id: OutcomeStatus.FETCHED for instrument_id in request.instruments}

    ledger = _PinOnlyLedger()
    monkeypatch.setattr(bars_job, "prewarm_bar_cache", _prewarm)
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    ctx = _context(("AAPL", "MSFT"), marks=[_mark("AAPL", IngestFrequency.HOUR_1)])

    outcome = bars_job.run_source(IngestionRequest(("AAPL", "MSFT"), _WINDOW, None), ctx)

    assert outcome.instruments_ingested == ("AAPL",)
    assert outcome.observations_written == 2
    assert sorted(ensured) == [
        ("us_equity:AAPL", "1d", TIINGO_IEX_HISTORY_START.date()),
        ("us_equity:AAPL", "1h", TIINGO_IEX_HISTORY_START.date()),
    ]
    assert TIINGO_IEX_HISTORY_START.date() == date(2016, 12, 12)
    for freq in ("1h", "1d"):
        pin = ledger.series(SeriesId("us_equity:AAPL", freq).coverage_key)
        assert pin is not None and pin.vendor == "tiingo_iex"
        assert ledger.series(SeriesId("us_equity:MSFT", freq).coverage_key) is None


def test_tiingo_bars_job_does_nothing_when_plan_is_unconfirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bars_job, "TIINGO_PAID_PLAN_CONFIRMED", False)
    monkeypatch.setattr(bars_job, "prewarm_bar_cache", pytest.fail)
    ctx = _context(("AAPL",), marks=[_mark("AAPL", IngestFrequency.HOUR_1)])

    outcome = bars_job.run_source(IngestionRequest(("AAPL",), _WINDOW, None), ctx)

    assert outcome.instruments_ingested == ()
    assert outcome.observations_written == 0
