"""Regression tests for daily bar ingestion cold-store hydration and 1d vendor fan-out."""

from __future__ import annotations

import io
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.alpaca.us_equity_sources import DATABENTO_EQUITY, US_EQUITY_BAR_SOURCES
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import fetcher_hook as bar_fetcher_hook
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    TIINGO_IEX,
    YFINANCE_EQUITY,
    set_us_equity_bar_sources,
)
from rivus.core.market_data.bars.timestamp_convention import (
    BAR_TIMESTAMP_CONVENTION_VERSION,
    BarShardStampClassError,
    read_convention_file,
    stamped_feather_bytes,
)
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesPin,
)
from rivus.core.market_data.fetch.errors import VenueHTTPError
from rivus.core.market_data.series.errors import SeriesVendorMismatchError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import SERIES_SOURCE_COLUMN, serving_vendor_ids


class _FakeCoverageLedger:
    def __init__(self, intervals: dict[str, tuple[CoverageInterval, ...]] | None = None) -> None:
        self._intervals = intervals or {}
        self._pins: dict[str, SeriesPin] = {}

    def series(self, key: str) -> SeriesPin | None:
        return self._pins.get(key)

    def current_coverage(self, key: str) -> tuple[CoverageInterval, ...]:
        return self._intervals.get(key, ())


_INSTRUMENT = "us_equity:GLD"
_FREQUENCY = "1d"
_PREFIX = SeriesId(_INSTRUMENT, _FREQUENCY).shard_prefix
_SHARD_NAME = f"{_PREFIX}202401_M.feather"
_COLD_KEY = f"bar/consolidated/{_SHARD_NAME}"
_DAY_1 = datetime(2024, 1, 2, tzinfo=timezone.utc)
_DAY_2 = datetime(2024, 1, 3, tzinfo=timezone.utc)
_ET_MIDNIGHT = datetime(2024, 1, 2, 5, 0, tzinfo=timezone.utc)
_UNRECOGNIZED_STAMP = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)


def _frame(
    stamps: list[datetime],
    closes: list[float],
    *,
    source: str | None = YFINANCE_EQUITY,
    sources: list[str | None] | None = None,
    include_source: bool = True,
) -> pd.DataFrame:
    data: dict[str, object] = {
        "timestamp": pd.to_datetime(stamps, utc=True),
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [1000.0] * len(closes),
        "instrument_id": [_INSTRUMENT] * len(closes),
    }
    if include_source:
        data[SERIES_SOURCE_COLUMN] = sources if sources is not None else [source] * len(closes)
    return pd.DataFrame(data)


def _unstamped_bytes(frame: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.to_feather(buf)
    return buf.getvalue()


def _install_cold_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cold_bytes: bytes
) -> tuple[LocalStorageBackend, Path]:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    cold.write_bytes(_COLD_KEY, cold_bytes)
    cold_path = tmp_path / "cold" / _COLD_KEY
    now_ts = cold_path.stat().st_mtime
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_s3_bucket_configured", lambda: True)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_: 0)
    bar_provider._invalidate_cold_store_list_cache()
    hot_root = tmp_path / "hot"
    (hot_root / "consolidated").mkdir(parents=True, exist_ok=True)
    # Return cold_path mtime via the file itself; callers backdate local_shard relative to now_ts.
    assert now_ts > 0
    return cold, hot_root


def _write_older_local_shard(hot_root: Path, raw: bytes, *, cold_file: Path) -> Path:
    dest = hot_root / "consolidated" / _SHARD_NAME
    dest.write_bytes(raw)
    older = cold_file.stat().st_mtime - 3600.0
    os.utime(dest, (older, older))
    return dest


@pytest.mark.parametrize(
    ("legacy_bytes", "expected_reason"),
    [
        (
            _unstamped_bytes(_frame([_DAY_1], [180.0], include_source=False)),
            "convention_mismatch",
        ),
        (
            stamped_feather_bytes(_frame([_DAY_1], [180.0], include_source=False), epoch=0),
            "missing_local_source",
        ),
        (
            stamped_feather_bytes(_frame([_DAY_1], [180.0], source=None), epoch=0),
            "missing_local_source",
        ),
        (
            stamped_feather_bytes(_frame([_ET_MIDNIGHT], [180.0]), epoch=0),
            "unclean_local_stamps",
        ),
        (
            stamped_feather_bytes(_frame([_ET_MIDNIGHT, _DAY_2], [180.0, 181.0]), epoch=0),
            "unclean_local_stamps",
        ),
    ],
    ids=[
        "missing_inline_convention",
        "missing_source_column",
        "null_source_column",
        "et_midnight_local_stamps",
        "mixed_legacy_local_stamps",
    ],
)
def test_superseded_legacy_local_shard_is_replaced_from_verified_cold_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    legacy_bytes: bytes,
    expected_reason: str,
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1, _DAY_2], [190.5, 191.25]), epoch=0)
    _cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    dest = _write_older_local_shard(hot_root, legacy_bytes, cold_file=tmp_path / "cold" / _COLD_KEY)
    key = SeriesId(_INSTRUMENT, _FREQUENCY).coverage_key
    ledger = _FakeCoverageLedger(
        {
            key: (
                CoverageInterval(
                    _DAY_1,
                    datetime(2024, 1, 5, tzinfo=timezone.utc),
                    CoverageKind.PRESENT,
                    YFINANCE_EQUITY,
                    datetime(2024, 1, 5, tzinfo=timezone.utc),
                    None,
                ),
            )
        }
    )
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)

    with caplog.at_level(logging.WARNING, logger=bar_provider.logger.name):
        ensured = bar_provider.ensure_cold_store(
            bar_provider.StoredBarSeries(_INSTRUMENT, _FREQUENCY, hot_root),
            window=(_DAY_1, datetime(2024, 1, 4, tzinfo=timezone.utc)),
            governor=None,
        )

    assert ensured.newest == _DAY_2
    assert read_convention_file(dest) == BAR_TIMESTAMP_CONVENTION_VERSION
    loaded = pd.read_feather(dest)
    assert_allclose(loaded["close"].to_numpy(), [190.5, 191.25])
    assert loaded[SERIES_SOURCE_COLUMN].tolist() == [YFINANCE_EQUITY, YFINANCE_EQUITY]
    assert any(
        r.name == bar_provider.logger.name
        and r.message == bar_provider.BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT
        and r.__dict__.get("reason") == expected_reason
        for r in caplog.records
    )


def test_compatible_local_shard_still_merges_local_only_rows_with_cold_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1], [190.5]), epoch=0)
    local_bytes = stamped_feather_bytes(_frame([_DAY_1, _DAY_2], [180.0, 192.0]), epoch=0)
    _cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    dest = _write_older_local_shard(hot_root, local_bytes, cold_file=tmp_path / "cold" / _COLD_KEY)

    copied = bar_provider._copy_cold_store_shards_to_hot_cache(_INSTRUMENT, _FREQUENCY, hot_root)

    assert copied == 1
    loaded = pd.read_feather(dest)
    assert_allclose(loaded["close"].to_numpy(), [190.5, 192.0])


def test_explicit_foreign_vendor_local_shard_still_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1], [190.5], source=YFINANCE_EQUITY), epoch=0)
    foreign_bytes = stamped_feather_bytes(_frame([_DAY_1], [189.0], source=TIINGO_IEX), epoch=0)
    _cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    dest = _write_older_local_shard(
        hot_root, foreign_bytes, cold_file=tmp_path / "cold" / _COLD_KEY
    )

    copied = bar_provider._copy_cold_store_shards_to_hot_cache(_INSTRUMENT, _FREQUENCY, hot_root)

    assert copied == 0
    assert pd.read_feather(dest)[SERIES_SOURCE_COLUMN].tolist() == [TIINGO_IEX]
    with pytest.raises(RuntimeError, match="failed to materialize"):
        bar_provider._raise_if_shards_not_landed(_INSTRUMENT, _FREQUENCY, hot_root)


def _copy_request(
    cold: LocalStorageBackend, dest: Path, *, local_is_valid: bool = True
) -> bar_provider.ColdStoreShardCopy:
    return bar_provider.ColdStoreShardCopy(
        backend=cold,
        key=_COLD_KEY,
        dest=dest,
        keys=[_COLD_KEY],
        instrument_id=_INSTRUMENT,
        frequency=_FREQUENCY,
        shard_prefix=_PREFIX,
        local_is_valid=local_is_valid,
        epoch=0,
    )


def test_foreign_vendor_with_null_source_row_raises_vendor_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1, _DAY_2], [190.5, 191.25]), epoch=0)
    local_bytes = stamped_feather_bytes(
        _frame([_DAY_1, _DAY_2], [188.0, 189.0], sources=[TIINGO_IEX, None]), epoch=0
    )
    cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    cold_file = tmp_path / "cold" / _COLD_KEY
    dest = _write_older_local_shard(hot_root, local_bytes, cold_file=cold_file)
    request = _copy_request(cold, dest)

    assert (
        bar_provider._superseded_local_shard_incompatibility(local_bytes, cold_bytes, request)
        is None
    )
    with pytest.raises(SeriesVendorMismatchError):
        bar_provider._copy_cold_store_shard(request, cold_file.stat().st_mtime)
    assert_allclose(pd.read_feather(dest)["close"].to_numpy(), [188.0, 189.0])


def test_foreign_vendor_with_unclean_stamps_raises_vendor_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1], [190.5]), epoch=0)
    local_bytes = stamped_feather_bytes(_frame([_ET_MIDNIGHT], [189.0], source=TIINGO_IEX), epoch=0)
    cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    cold_file = tmp_path / "cold" / _COLD_KEY
    dest = _write_older_local_shard(hot_root, local_bytes, cold_file=cold_file)
    request = _copy_request(cold, dest)

    assert (
        bar_provider._superseded_local_shard_incompatibility(local_bytes, cold_bytes, request)
        is None
    )
    with pytest.raises(SeriesVendorMismatchError):
        bar_provider._copy_cold_store_shard(request, cold_file.stat().st_mtime)
    assert_allclose(pd.read_feather(dest)["close"].to_numpy(), [189.0])


def test_unrecognized_local_stamp_class_raises_stamp_class_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_bytes = stamped_feather_bytes(_frame([_DAY_1], [190.5]), epoch=0)
    local_bytes = stamped_feather_bytes(
        _frame([_UNRECOGNIZED_STAMP], [189.0], source=YFINANCE_EQUITY), epoch=0
    )
    cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    cold_file = tmp_path / "cold" / _COLD_KEY
    dest = _write_older_local_shard(hot_root, local_bytes, cold_file=cold_file)
    request = _copy_request(cold, dest)

    assert (
        bar_provider._superseded_local_shard_incompatibility(local_bytes, cold_bytes, request)
        is None
    )
    with pytest.raises(BarShardStampClassError):
        bar_provider._copy_cold_store_shard(request, cold_file.stat().st_mtime)
    assert_allclose(pd.read_feather(dest)["close"].to_numpy(), [189.0])


@pytest.mark.parametrize(
    "cold_sources",
    [
        [YFINANCE_EQUITY, None],
        [None, None],
        [YFINANCE_EQUITY, TIINGO_IEX],
    ],
    ids=["partial_null_cold_source", "all_null_cold_source", "multi_vendor_cold_source"],
)
def test_unverified_cold_shard_source_refuses_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cold_sources: list[str | None],
) -> None:
    cold_bytes = stamped_feather_bytes(
        _frame([_DAY_1, _DAY_2], [190.5, 191.25], sources=cold_sources), epoch=0
    )
    local_bytes = stamped_feather_bytes(_frame([_DAY_1], [180.0], include_source=False), epoch=0)
    cold, hot_root = _install_cold_store(tmp_path, monkeypatch, cold_bytes)
    cold_file = tmp_path / "cold" / _COLD_KEY
    dest = _write_older_local_shard(hot_root, local_bytes, cold_file=cold_file)
    request = _copy_request(cold, dest)

    assert (
        bar_provider._superseded_local_shard_incompatibility(local_bytes, cold_bytes, request)
        is None
    )
    with pytest.raises(SeriesVendorMismatchError):
        bar_provider._copy_cold_store_shard(request, cold_file.stat().st_mtime)
    assert_allclose(pd.read_feather(dest)["close"].to_numpy(), [180.0])


def test_poisoned_cold_store_shard_never_overwrites_valid_local_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poisoned_cold = stamped_feather_bytes(_frame([_ET_MIDNIGHT], [190.5]), epoch=0)
    valid_local = stamped_feather_bytes(_frame([_DAY_1], [189.0]), epoch=0)
    _cold, hot_root = _install_cold_store(tmp_path, monkeypatch, poisoned_cold)
    dest = _write_older_local_shard(hot_root, valid_local, cold_file=tmp_path / "cold" / _COLD_KEY)

    copied = bar_provider._copy_cold_store_shards_to_hot_cache(_INSTRUMENT, _FREQUENCY, hot_root)

    assert copied == 0
    assert_allclose(pd.read_feather(dest)["close"].to_numpy(), [189.0])


def test_serving_vendor_ids_excludes_databento_for_daily_and_keeps_it_for_intraday(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _FakeCoverageLedger()
    )

    daily = serving_vendor_ids(SeriesId("us_equity:AAPL", "1d"))
    intraday = serving_vendor_ids(SeriesId("us_equity:AAPL", "1h"))

    assert daily[0] == f"{TIINGO_IEX}:AAPL"
    assert f"{DATABENTO_EQUITY}:AAPL" not in daily
    assert f"{DATABENTO_EQUITY}:AAPL" in intraday


def test_daily_live_backfill_empty_delisted_symbol_raises_no_bars_without_calling_databento(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _FakeCoverageLedger()
    )
    asked: list[str] = []

    class _Fetcher:
        def fetch_bars(self, instrument_id: str, *_a: object, **_k: object) -> list[Any]:
            asked.append(instrument_id)
            if instrument_id.startswith(f"{DATABENTO_EQUITY}:"):
                raise VenueHTTPError("databento_equity HTTP 422", http_status=422)
            return []

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    with pytest.raises(bar_provider.NoBarsAvailableError):
        bar_provider._fetch_live_backfill_bars(
            "us_equity:ACA",
            datetime(2026, 12, 13, tzinfo=timezone.utc),
            "1d",
            tmp_path,
        )

    assert asked
    assert all(not candidate.startswith(f"{DATABENTO_EQUITY}:") for candidate in asked)


@pytest.mark.parametrize(
    ("instrument_id", "vendor_errors"),
    [
        (
            "us_equity:AFBI",
            {
                "twelve_data_equity:AFBI": VenueHTTPError(
                    'twelve_data_equity HTTP 404: {"code":404,"message":"**symbol** or **figi** '
                    'parameter is missing or invalid."}',
                    http_status=404,
                )
            },
        ),
        (
            "us_equity:AXIA",
            {
                "twelve_data_equity:AXIA": VenueHTTPError(
                    'twelve_data_equity HTTP 404: {"code":404,"message":"This symbol is available '
                    'starting with the Pro or Venture plan."}',
                    http_status=404,
                )
            },
        ),
        (
            "us_equity:SLAI",
            {
                "tiingo_iex:SLAI": VenueHTTPError(
                    'tiingo_iex HTTP 404: {"detail":"Error: Ticker \'SLAI\' not found"}',
                    http_status=404,
                ),
                "twelve_data_equity:SLAI": VenueHTTPError(
                    'twelve_data_equity HTTP 404: {"code":404,"message":"**symbol** or **figi** '
                    'parameter is missing or invalid."}',
                    http_status=404,
                ),
            },
        ),
    ],
    ids=["twelve_data_404_plain_ticker", "twelve_data_404_plan_gated", "tiingo_and_td_404"],
)
def test_daily_live_backfill_plain_404_unknown_symbols_raise_no_bars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instrument_id: str,
    vendor_errors: dict[str, BaseException],
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _FakeCoverageLedger()
    )

    class _Fetcher:
        def fetch_bars(self, candidate_id: str, *_a: object, **_k: object) -> list[Any]:
            if candidate_id in vendor_errors:
                raise vendor_errors[candidate_id]
            return []

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    with pytest.raises(bar_provider.NoBarsAvailableError):
        bar_provider._fetch_live_backfill_bars(
            instrument_id,
            datetime(2026, 12, 13, tzinfo=timezone.utc),
            "1d",
            tmp_path,
        )


@pytest.mark.parametrize(
    ("instrument_id", "candidate_id", "error"),
    [
        (
            "us_equity:BRK-B",
            "twelve_data_equity:BRK-B",
            VenueHTTPError(
                'twelve_data_equity HTTP 404: {"code":404,"message":"**symbol** or **figi** '
                'parameter is missing or invalid."}',
                http_status=404,
            ),
        ),
        (
            "us_equity:AFBI",
            "alpaca_equity:AFBI",
            VenueHTTPError(
                'alpaca_equity HTTP 400: {"message":"invalid symbol: AFBI"}', http_status=400
            ),
        ),
    ],
    ids=["twelve_data_404_punctuated_ticker", "non_404_invalid_symbol"],
)
def test_wire_format_symbol_rejection_still_raises_vendor_symbol_format_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instrument_id: str,
    candidate_id: str,
    error: BaseException,
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _FakeCoverageLedger()
    )

    class _Fetcher:
        def fetch_bars(self, cid: str, *_a: object, **_k: object) -> list[Any]:
            if cid == candidate_id:
                raise error
            return []

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    with pytest.raises(bar_provider.VendorSymbolFormatRejectedError):
        bar_provider._fetch_live_backfill_bars(
            instrument_id,
            datetime(2026, 12, 13, tzinfo=timezone.utc),
            "1d",
            tmp_path,
        )


def test_real_vendor_4xx_beside_404_still_raises_plain_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _FakeCoverageLedger()
    )

    class _Fetcher:
        def fetch_bars(self, cid: str, *_a: object, **_k: object) -> list[Any]:
            if cid == "twelve_data_equity:AFBI":
                raise VenueHTTPError("not found", http_status=404)
            if cid == "alpaca_equity:AFBI":
                raise VenueHTTPError("bad request", http_status=400)
            return []

    monkeypatch.setattr(bar_fetcher_hook, "_factory", lambda instruments, **_k: _Fetcher())

    with pytest.raises(RuntimeError) as raised:
        bar_provider._fetch_live_backfill_bars(
            "us_equity:AFBI",
            datetime(2026, 12, 13, tzinfo=timezone.utc),
            "1d",
            tmp_path,
        )

    assert type(raised.value) is RuntimeError
