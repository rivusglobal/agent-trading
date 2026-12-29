"""HistoricalBarProvider reads each cached local Feather shard at most once."""

from __future__ import annotations

import io
import logging
import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.feather as pf
import pytest
from numpy.testing import assert_allclose

from rivus.core.market_data.bars import (
    bar_resync,
    cold_store_sync,
    provider_errors,
    shard_codec,
    shard_index,
    window_ensure,
)
from rivus.core.market_data.bars import (
    provider as bar_provider,
)
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.provider import HistoricalBarProvider, staged_bar_days
from rivus.core.market_data.bars.strict_decode import MissingBarColumnsError
from rivus.core.market_data.bars.timestamp_convention import (
    BAR_TIMESTAMP_CONVENTION_VERSION,
    CONVENTION_METADATA_KEY,
    SERIES_EPOCH_METADATA_KEY,
    BarTimestampConventionError,
    stamped_feather_bytes,
)

_INSTRUMENT = "okx_spot:BTC-USDT"
_FREQUENCY = "1h"


def _isolate_local(monkeypatch: pytest.MonkeyPatch, *, epoch: int = 0) -> None:
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: None)
    monkeypatch.setattr(bar_provider, "_s3_bucket_configured", lambda: False)
    monkeypatch.setattr(bar_provider, "_is_gcp_cloud_backend", lambda: False)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_: epoch)
    monkeypatch.delenv("RIVUS_BAR_NO_BACKFILL", raising=False)
    monkeypatch.delenv(bar_provider._BAR_CONVENTION_GATE_ENV, raising=False)


def _shard_path(bar_root: Path, month: str) -> Path:
    consolidated = bar_root / "consolidated"
    consolidated.mkdir(parents=True, exist_ok=True)
    return consolidated / f"{bar_provider._safe_id(_INSTRUMENT)}_{_FREQUENCY}_{month}_M.feather"


def _month_frame(year: int, month: int, *, include_optional: bool) -> pd.DataFrame:
    start = datetime(year, month, 1, 0, 0, tzinfo=timezone.utc)
    stamps = pd.to_datetime([start + timedelta(hours=i) for i in range(4)], utc=True)
    base = 100.0 + month * 10.0
    data: dict[str, object] = {
        "timestamp": stamps,
        "open": [base + i for i in range(4)],
        "high": [base + i + 2.0 for i in range(4)],
        "low": [base + i - 1.0 for i in range(4)],
        "close": [base + i + 0.5 for i in range(4)],
        "volume": [10.0 + i for i in range(4)],
    }
    if include_optional:
        data["quote_volume"] = [1000.0 + i * 10.0 for i in range(4)]
        data["base_volume"] = [10.0 + i for i in range(4)]
        data["vwap"] = [base + i + 0.25 for i in range(4)]
        data["split_factor"] = [1.0] * 4
    return pd.DataFrame(data)


def _bar_fields(bar: Bar) -> tuple[object, ...]:
    def _norm(value: float | Decimal) -> float | tuple[str]:
        as_float = float(value)
        return ("nan",) if math.isnan(as_float) else as_float

    return (
        bar.instrument_id,
        bar.timestamp,
        bar.frequency,
        _norm(bar.open),
        _norm(bar.high),
        _norm(bar.low),
        _norm(bar.close),
        _norm(bar.volume),
        bar.trade_count,
        _norm(bar.vwap),
        _norm(bar.quote_volume),
        _norm(bar.base_volume),
        _norm(bar.split_factor),
    )


def test_get_bars_and_staged_bar_days_read_each_cached_shard_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_local(monkeypatch, epoch=2)
    months = ["202401", "202402", "202403", "202404", "202405", "202406"]
    expected: list[Bar] = []
    for idx, month in enumerate(months):
        frame = _month_frame(2024, idx + 1, include_optional=(idx % 2 == 0))
        _shard_path(tmp_path, month).write_bytes(stamped_feather_bytes(frame, epoch=2))
        for row in frame.itertuples(index=False):
            has_opt = idx % 2 == 0
            expected.append(
                Bar(
                    instrument_id=_INSTRUMENT,
                    timestamp=row.timestamp.to_pydatetime(),
                    frequency=Frequency(_FREQUENCY),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close),
                    volume=float(row.volume),
                    trade_count=0,
                    vwap=float(row.vwap) if has_opt else float("nan"),
                    quote_volume=float(row.quote_volume) if has_opt else float("nan"),
                    base_volume=float(row.base_volume) if has_opt else float("nan"),
                    split_factor=1.0 if has_opt else float("nan"),
                )
            )

    read_table_calls: list[str] = []
    read_feather_calls: list[str] = []
    mmap_calls: list[str] = []
    real_read_table = pf.read_table
    real_read_feather = pd.read_feather
    real_memory_map = pa.memory_map

    def _spy_read_table(source: object, *args: object, **kwargs: object) -> pa.Table:
        read_table_calls.append(str(source))
        return real_read_table(source, *args, **kwargs)

    def _spy_read_feather(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        read_feather_calls.append(str(path))
        return real_read_feather(path, *args, **kwargs)

    def _spy_memory_map(path: object, *args: object, **kwargs: object) -> pa.MemoryMappedFile:
        mmap_calls.append(str(path))
        return real_memory_map(path, *args, **kwargs)

    monkeypatch.setattr(pf, "read_table", _spy_read_table)
    monkeypatch.setattr(pd, "read_feather", _spy_read_feather)
    monkeypatch.setattr(pa, "memory_map", _spy_memory_map)

    provider = HistoricalBarProvider(bar_root=tmp_path, fetch_missing=False)
    bars = provider.get_bars(_INSTRUMENT, lookback=0, frequency=_FREQUENCY)

    assert len(read_table_calls) == len(months)
    assert read_feather_calls == []
    assert mmap_calls == []
    assert [_bar_fields(b) for b in bars] == [_bar_fields(b) for b in expected]
    assert_allclose(
        [float(b.close) for b in bars],
        [float(b.close) for b in expected],
        rtol=0,
        atol=0,
    )

    read_table_calls.clear()
    tail_bars = provider.get_bars(_INSTRUMENT, lookback=5, frequency=_FREQUENCY)
    assert len(read_table_calls) == len(months)
    assert [_bar_fields(b) for b in tail_bars] == [_bar_fields(b) for b in expected[-5:]]

    read_table_calls.clear()
    days = staged_bar_days(tmp_path, _INSTRUMENT, _FREQUENCY)
    assert len(read_table_calls) == len(months)
    assert read_feather_calls == []
    assert days == {date(2024, m, 1) for m in range(1, 7)}


def test_corrupt_empty_and_zero_row_shards_preserve_error_and_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _isolate_local(monkeypatch, epoch=0)
    corrupt = _shard_path(tmp_path, "202401")
    corrupt.write_bytes(b"not a feather file")
    zero_byte = _shard_path(tmp_path, "202402")
    zero_byte.write_bytes(b"")
    zero_row = _shard_path(tmp_path, "202403")
    empty_frame = pd.DataFrame(
        {
            "timestamp": pd.Series([], dtype="datetime64[ns, UTC]"),
            "open": pd.Series([], dtype="float64"),
            "high": pd.Series([], dtype="float64"),
            "low": pd.Series([], dtype="float64"),
            "close": pd.Series([], dtype="float64"),
            "volume": pd.Series([], dtype="float64"),
        }
    )
    zero_row.write_bytes(stamped_feather_bytes(empty_frame, epoch=0))

    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    with caplog.at_level(logging.WARNING, logger=bar_provider.logger.name):
        with pytest.raises(RuntimeError, match="RIVUS_BAR_NO_BACKFILL"):
            HistoricalBarProvider(bar_root=tmp_path).get_bars(_INSTRUMENT, 0, _FREQUENCY)

    assert any(
        record.name == bar_provider.logger.name
        and record.getMessage().startswith("bar_local_shard_unreadable")
        and record.__dict__.get("path") == str(corrupt)
        for record in caplog.records
    )

    valid_frame = _month_frame(2024, 4, include_optional=False)
    _shard_path(tmp_path, "202404").write_bytes(stamped_feather_bytes(valid_frame, epoch=0))
    bars = HistoricalBarProvider(bar_root=tmp_path, fetch_missing=False).get_bars(
        _INSTRUMENT, 0, _FREQUENCY
    )
    assert_allclose([float(b.close) for b in bars], valid_frame["close"].to_numpy(), rtol=0, atol=0)


def test_wrong_and_corrupt_epoch_shards_preserve_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_local(monkeypatch, epoch=3)
    stale_frame = _month_frame(2024, 1, include_optional=False)
    current_frame = _month_frame(2024, 2, include_optional=False)
    _shard_path(tmp_path, "202401").write_bytes(stamped_feather_bytes(stale_frame, epoch=2))
    _shard_path(tmp_path, "202402").write_bytes(stamped_feather_bytes(current_frame, epoch=3))

    bars = HistoricalBarProvider(bar_root=tmp_path, fetch_missing=False).get_bars(
        _INSTRUMENT, 0, _FREQUENCY
    )
    assert_allclose(
        [float(b.close) for b in bars], current_frame["close"].to_numpy(), rtol=0, atol=0
    )

    bad_epoch_table = pa.Table.from_pandas(current_frame, preserve_index=False)
    bad_epoch_table = bad_epoch_table.replace_schema_metadata(
        {
            **(bad_epoch_table.schema.metadata or {}),
            CONVENTION_METADATA_KEY: BAR_TIMESTAMP_CONVENTION_VERSION.encode("utf-8"),
            SERIES_EPOCH_METADATA_KEY: b"not-an-int",
        }
    )
    buf = io.BytesIO()
    pf.write_feather(bad_epoch_table, buf)
    _shard_path(tmp_path, "202403").write_bytes(buf.getvalue())

    with pytest.raises(ValueError):
        HistoricalBarProvider(bar_root=tmp_path, fetch_missing=False).get_bars(
            _INSTRUMENT, 0, _FREQUENCY
        )


def test_bad_timestamp_missing_columns_and_convention_gate_raise_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_local(monkeypatch, epoch=0)

    bad_ts_root = tmp_path / "bad_ts"
    bad_ts = pd.DataFrame(
        {
            "timestamp": ["not-a-timestamp"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10.0],
        }
    )
    _shard_path(bad_ts_root, "202401").write_bytes(stamped_feather_bytes(bad_ts, epoch=0))
    with pytest.raises(ValueError):
        HistoricalBarProvider(bar_root=bad_ts_root, fetch_missing=False).get_bars(
            _INSTRUMENT, 0, _FREQUENCY
        )

    missing_col_root = tmp_path / "missing_col"
    missing_col = _month_frame(2024, 1, include_optional=False).drop(columns=["high"])
    _shard_path(missing_col_root, "202401").write_bytes(stamped_feather_bytes(missing_col, epoch=0))
    with pytest.raises(MissingBarColumnsError) as raised:
        HistoricalBarProvider(bar_root=missing_col_root, fetch_missing=False).get_bars(
            _INSTRUMENT, 0, _FREQUENCY
        )
    assert raised.value.missing == ("high",)

    stale_conv_root = tmp_path / "stale_conv"
    frame = _month_frame(2024, 1, include_optional=False)
    _shard_path(stale_conv_root, "202401").write_bytes(
        stamped_feather_bytes(frame, convention="end-aligned-0", epoch=0)
    )
    monkeypatch.setenv(bar_provider._BAR_CONVENTION_GATE_ENV, "1")
    read_count = 0
    real_read_table = pf.read_table

    def _counting_read_table(*args: object, **kwargs: object) -> pa.Table:
        nonlocal read_count
        read_count += 1
        return real_read_table(*args, **kwargs)

    monkeypatch.setattr(pf, "read_table", _counting_read_table)
    with pytest.raises(BarTimestampConventionError, match="end-aligned-0"):
        HistoricalBarProvider(bar_root=stale_conv_root, fetch_missing=False).get_bars(
            _INSTRUMENT, 0, _FREQUENCY
        )
    assert read_count == 1


def test_bar_provider_submodules_share_canonical_provider_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    submodules = (
        provider_errors,
        shard_codec,
        shard_index,
        cold_store_sync,
        bar_resync,
        window_ensure,
    )
    with caplog.at_level(logging.DEBUG, logger=bar_provider.logger.name):
        for submodule in submodules:
            assert submodule.logger is bar_provider.logger
            assert submodule.logger.name == "rivus.core.market_data.bars.provider"
            submodule.logger.debug("logger_scope_probe_%s", submodule.__name__)
    captured = {record.getMessage(): record.name for record in caplog.records}
    for submodule in submodules:
        assert captured[f"logger_scope_probe_{submodule.__name__}"] == bar_provider.logger.name
