"""Regression tests for US equity intraday vendor ordering and epoch-alignment write guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.alpaca.us_equity_sources import US_EQUITY_BAR_SOURCES
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars import fetcher_hook as bar_fetcher_hook
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    TIINGO_IEX,
    YFINANCE_EQUITY,
    CredentialGate,
    USEquityBarSourceDeclaration,
    set_us_equity_bar_sources,
    us_equity_live_backfill_source_order,
)
from rivus.core.market_data.bars.timestamp_convention import (
    BarEpochAlignmentError,
    ensure_bars_epoch_aligned,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesConvention,
    SeriesPin,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import serving_vendor_ids
from rivus.core.research.features.bar.types import BarWriteStatus
from rivus.core.trading.engine.market.bar_data_producer import BarDataProducer

_UTC = timezone.utc


class _RecordingLedger:
    def __init__(self) -> None:
        self.pins: dict[str, SeriesPin] = {}
        self.pin_calls: list[tuple[str, str]] = []
        self.bump_calls: list[tuple[str, str]] = []

    def series(self, key: str) -> SeriesPin | None:
        return self.pins.get(key)

    def current_coverage(self, _key: str) -> tuple[CoverageInterval, ...]:
        return ()

    def pin(self, key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        self.pin_calls.append((key, vendor))
        pin = SeriesPin(vendor, 0, convention)
        self.pins[key] = pin
        return pin

    def bump_epoch(self, key: str, vendor: str, *_a: object, **_k: object) -> int:
        self.bump_calls.append((key, vendor))
        return 1


def _bar(instrument_id: str, ts: datetime, price: float = 50.0) -> Bar:
    return Bar(instrument_id, ts, price, price + 1.0, price - 1.0, price + 0.5, 1000.0)


@pytest.mark.parametrize("frequency", ["1d", "1h", "30m", "15m", "5m", "1m"])
def test_unpinned_us_equity_orders_tiingo_before_yfinance(
    monkeypatch: pytest.MonkeyPatch, frequency: str
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    ledger = _RecordingLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)

    candidates = serving_vendor_ids(SeriesId("us_equity:BMY", frequency))

    assert candidates[0] == f"{TIINGO_IEX}:BMY"
    assert candidates.index(f"{TIINGO_IEX}:BMY") < candidates.index(f"{YFINANCE_EQUITY}:BMY")
    assert us_equity_live_backfill_source_order(frequency)[0] == TIINGO_IEX


@pytest.mark.parametrize("vendor", [YFINANCE_EQUITY, TIINGO_IEX])
def test_write_guard_refuses_misaligned_hourly_bars_without_writing_or_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vendor: str
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    ledger = _RecordingLedger()
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    hot_root = tmp_path / "hot"
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_s3_bucket_configured", lambda: True)
    bar_provider._invalidate_cold_store_list_cache()

    misaligned = [
        _bar(f"{vendor}:BMY", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        _bar(f"{vendor}:BMY", datetime(2026, 11, 2, 15, 30, tzinfo=_UTC)),
    ]

    with pytest.raises(BarEpochAlignmentError, match="expected_bucket_start"):
        bar_provider._persist_immutable_bars_to_cold_store(
            "us_equity:BMY",
            "1h",
            misaligned,
            now=datetime(2026, 11, 10, tzinfo=_UTC),
        )
    with pytest.raises(BarEpochAlignmentError, match="expected_bucket_start"):
        bar_provider._write_backfilled_feather_shards("us_equity:BMY", "1h", hot_root, misaligned)
    with pytest.raises(BarEpochAlignmentError, match="expected_bucket_start"):
        bar_provider._prepare_cold_store_resync("us_equity:BMY", "1h", hot_root, misaligned)

    assert ledger.pins == {}
    assert ledger.pin_calls == []
    assert ledger.bump_calls == []
    assert cold.list_entries("bar/") == {}
    assert list(hot_root.rglob("*.feather")) == []
    assert list(hot_root.rglob("*.parquet")) == []

    reports: list[Any] = []
    monkeypatch.setattr(bar_provider, "record_bar_write_report", reports.append)
    written = bar_provider._write_back_immutable_bars_to_cold_store(
        "us_equity:BMY",
        "1h",
        misaligned,
        now=datetime(2026, 11, 10, tzinfo=_UTC),
    )
    assert written == 0
    assert reports[0].status is BarWriteStatus.CONVENTION_REFUSED
    assert ledger.pins == {}
    assert cold.list_entries("bar/") == {}


def test_unstored_us_equity_1h_fetches_tiingo_first_pins_and_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    ledger = _RecordingLedger()
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_s3_bucket_configured", lambda: True)
    bar_provider._invalidate_cold_store_list_cache()

    asked: list[str] = []
    tiingo_bars = [
        _bar(f"{TIINGO_IEX}:BMY", datetime(2026, 11, 2, 15, 0, tzinfo=_UTC), 52.0),
        _bar(f"{TIINGO_IEX}:BMY", datetime(2026, 11, 2, 16, 0, tzinfo=_UTC), 53.0),
    ]

    class _Fetcher:
        def fetch_bars(self, candidate_id: str, *_a: object, **_k: object) -> list[Bar]:
            asked.append(candidate_id)
            if candidate_id == f"{TIINGO_IEX}:BMY":
                return tiingo_bars
            return []

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    fetched = bar_provider._fetch_live_backfill_bars(
        "us_equity:BMY", datetime(2026, 11, 10, tzinfo=_UTC), "1h", tmp_path / "hot"
    )
    assert asked == [f"{TIINGO_IEX}:BMY"]
    assert fetched == tiingo_bars

    report = bar_provider._persist_immutable_bars_to_cold_store(
        "us_equity:BMY",
        "1h",
        fetched,
        now=datetime(2026, 11, 10, tzinfo=_UTC),
    )
    assert report.shards_written == 1
    assert ledger.pins[SeriesId("us_equity:BMY", "1h").coverage_key].vendor == TIINGO_IEX

    producer = BarDataProducer(instrument_ids=["us_equity:BMY"], frequencies=["1h"])
    folded = producer._fold_bar_event(
        MarketEvent(
            event_id="evt-1",
            sequence=1,
            event_type=EventType.BAR,
            instrument_id="us_equity:BMY",
            timestamp=fetched[0].timestamp,
            payload={
                "frequency": "1h",
                "open": fetched[0].open,
                "high": fetched[0].high,
                "low": fetched[0].low,
                "close": fetched[0].close,
                "volume": fetched[0].volume,
            },
        )
    )
    assert folded.timestamp == datetime(2026, 11, 2, 15, 0, tzinfo=_UTC)


def test_live_backfill_falls_through_misaligned_vendor_to_tiingo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_us_equity_bar_sources(
        (
            USEquityBarSourceDeclaration(YFINANCE_EQUITY, CredentialGate.UNIMPLEMENTED),
            USEquityBarSourceDeclaration(TIINGO_IEX, CredentialGate.GATED),
        )
    )
    ledger = _RecordingLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    asked: list[str] = []
    aligned = [_bar(f"{TIINGO_IEX}:BMY", datetime(2026, 11, 2, 15, 0, tzinfo=_UTC))]

    class _Fetcher:
        def fetch_bars(self, candidate_id: str, *_a: object, **_k: object) -> list[Bar]:
            asked.append(candidate_id)
            if candidate_id == f"{YFINANCE_EQUITY}:BMY":
                return [_bar(candidate_id, datetime(2026, 11, 2, 14, 30, tzinfo=_UTC))]
            return aligned

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    try:
        result = bar_provider._fetch_live_backfill_bars(
            "us_equity:BMY", datetime(2026, 11, 10, tzinfo=_UTC), "1h", tmp_path
        )
    finally:
        set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)

    assert asked == [f"{YFINANCE_EQUITY}:BMY", f"{TIINGO_IEX}:BMY"]
    assert result == aligned


def test_direct_misaligned_vendor_pin_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    ledger = _RecordingLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)

    class _Fetcher:
        def fetch_bars(self, candidate_id: str, *_a: object, **_k: object) -> list[Bar]:
            return [_bar(candidate_id, datetime(2026, 11, 2, 14, 30, tzinfo=_UTC))]

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    with pytest.raises(RuntimeError, match="not epoch-aligned"):
        bar_provider._fetch_live_backfill_bars(
            f"{YFINANCE_EQUITY}:BMY", datetime(2026, 11, 10, tzinfo=_UTC), "1h", tmp_path
        )
    assert ledger.pins == {}


@pytest.mark.parametrize(
    ("frequency", "ts"),
    [
        ("1d", datetime(2026, 11, 2, 0, 0, tzinfo=_UTC)),
        ("1d", datetime(2026, 11, 2, 5, 0, tzinfo=_UTC)),
        ("1w", datetime(2026, 11, 2, 0, 0, tzinfo=_UTC)),
        ("1mo", datetime(2026, 11, 1, 0, 0, tzinfo=_UTC)),
        ("30m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("15m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("10m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("5m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("2m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("1m", datetime(2026, 11, 2, 14, 30, tzinfo=_UTC)),
        ("1h", datetime(2026, 11, 2, 14, 0, tzinfo=_UTC)),
        ("1h", datetime(2026, 11, 2, 9, 0, tzinfo=timezone(timedelta(hours=-5)))),
    ],
)
def test_valid_session_dated_calendar_and_aligned_intraday_bars_pass(
    frequency: str, ts: datetime
) -> None:
    ensure_bars_epoch_aligned([_bar("us_equity:BMY", ts)], "us_equity:BMY", frequency)


def test_naive_intraday_timestamp_is_rejected() -> None:
    with pytest.raises(BarEpochAlignmentError, match="not timezone-aware"):
        ensure_bars_epoch_aligned(
            [_bar("us_equity:BMY", datetime(2026, 11, 2, 14, 0))],
            "us_equity:BMY",
            "1h",
        )


def test_misaligned_bar_after_aligned_bar_is_rejected() -> None:
    with pytest.raises(BarEpochAlignmentError, match="15:30:00"):
        ensure_bars_epoch_aligned(
            [
                _bar("us_equity:BMY", datetime(2026, 11, 2, 15, 0, tzinfo=_UTC)),
                _bar("us_equity:BMY", datetime(2026, 11, 2, 15, 30, tzinfo=_UTC)),
            ],
            "us_equity:BMY",
            "1h",
        )
