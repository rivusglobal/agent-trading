"""Compact bar files: what a shard write may cost, and what a compact file must refuse."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.local.storage.os_local_file_io import OS_LOCAL_FILE_IO
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    CompactReconcileStatus,
    SourceShard,
    compact_bytes,
)
from rivus.core.market_data.bars.timestamp_convention import (
    read_series_epoch,
    stamped_feather_bytes,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar import shard_writer as bar_shard_writer


@pytest.mark.parametrize(
    ("instrument_id", "frequency", "listings"),
    [
        ("polymarket:0xabc", "1h", 0),
        ("okx_spot:BTC-USDT", "1m", 0),
        ("okx_spot:BTC-USDT", "1d", 1),
    ],
)
def test_a_shard_write_lists_the_directory_at_most_once_and_only_for_compactable_series(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instrument_id: str,
    frequency: str,
    listings: int,
) -> None:
    # The epoch comes from the database ledger.
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_: 0)
    listed: list[str] = []

    def glob(directory: Path, pattern: str) -> list[Path]:
        listed.append(pattern)
        return OS_LOCAL_FILE_IO.glob(directory, pattern)

    monkeypatch.setattr(
        bar_provider, "require_local_file_io", lambda: replace(OS_LOCAL_FILE_IO, glob=glob)
    )
    bars = [
        Bar(instrument_id, datetime(2024, month, 15, tzinfo=timezone.utc), 0.5, 0.5, 0.5, 0.5, 1.0)
        for month in (1, 2, 3)
    ]

    assert bar_provider._write_backfilled_feather_shards(instrument_id, frequency, tmp_path, bars)
    assert len([pattern for pattern in listed if pattern.endswith("_R.feather")]) == listings


def _shard(month: int, *, row_month: int | None = None, volume: object = 1.0, epoch: int = 0):
    stamp = datetime(2024, row_month or month, 2, tzinfo=timezone.utc)
    frame = pd.DataFrame({"timestamp": [stamp], "volume": [volume]})
    name = f"X_1d_2024{month:02d}_M.feather"
    return SourceShard(name, 0.0, stamped_feather_bytes(frame, epoch=epoch))


@pytest.mark.parametrize(
    "second",
    [_shard(2, row_month=3), _shard(2, volume="1"), _shard(2, epoch=1)],
    ids=["row_outside_its_month", "column_with_two_types", "mixed_epoch"],
)
def test_shards_one_file_cannot_hold_exactly_are_not_compacted(second: SourceShard) -> None:
    assert compact_bytes([_shard(1), _shard(2)]) is not None
    assert compact_bytes([_shard(1), second]) is None


def test_a_compact_file_of_another_epoch_never_seeds_a_month(tmp_path: Path) -> None:
    path = tmp_path / "X_1d_202401-202402_R.feather"
    compact = compact_bytes([_shard(1), _shard(2)])
    assert compact is not None
    path.write_bytes(compact)
    name = "X_1d_202401_M.feather"

    assert bar_provider._compacted_month_bytes([path], name, 0) is not None
    assert bar_provider._compacted_month_bytes([path], name, 1) is None


_ASHARE = "ashare_equity:600519.SH"
_ASHARE_PREFIX = SeriesId(_ASHARE, "1d").shard_prefix


def _ashare_month_bytes(
    year: int, month: int, *, volume: float, epoch: int, close: float = 100.0
) -> bytes:
    stamp = datetime(year, month, 15, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        {
            "timestamp": [stamp],
            "open": [close],
            "high": [close],
            "low": [close],
            "close": [close],
            "volume": [volume],
        }
    )
    return stamped_feather_bytes(frame, epoch=epoch)


def _seed_stale_ashare_compact(cold: LocalStorageBackend, months: tuple[int, ...]) -> str:
    source_shards: list[SourceShard] = []
    for month in months:
        key = f"bar/consolidated/{_ASHARE_PREFIX}2024{month:02d}_M.feather"
        raw = _ashare_month_bytes(2024, month, volume=500.0, epoch=0)
        cold.write_bytes(key, raw)
        modified = cold.list_entries(key)[key]
        source_shards.append(SourceShard(Path(key).name, modified, raw))
    compact = compact_bytes(source_shards)
    assert compact is not None
    compact_key = (
        f"{BAR_COMPACT_PREFIX}{_ASHARE_PREFIX}2024{months[0]:02d}-2024{months[-1]:02d}_R.feather"
    )
    cold.write_bytes(compact_key, compact)
    return compact_key


def test_stale_epoch_compact_rebuild_eliminates_stale_epoch_shard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    stale_key = _seed_stale_ashare_compact(cold, (1, 2, 3))
    # Untouched older month left at epoch 0 must be ignored when rebuilding epoch 1.
    cold.write_bytes(
        f"bar/consolidated/{_ASHARE_PREFIX}202312_M.feather",
        _ashare_month_bytes(2023, 12, volume=500.0, epoch=0),
    )
    for month in (1, 2, 3, 4, 5):
        cold.write_bytes(
            f"bar/consolidated/{_ASHARE_PREFIX}2024{month:02d}_M.feather",
            _ashare_month_bytes(2024, month, volume=50_000.0, epoch=1),
        )
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)
    bar_provider._invalidate_cold_store_list_cache()

    # Baseline reproduces StaleEpochShardError noise before cleanup.
    with caplog.at_level(logging.WARNING):
        bar_provider._copy_cold_store_shards_to_hot_cache(_ASHARE, "1d", tmp_path / "before")
    assert any(getattr(rec, "error_type", None) == "StaleEpochShardError" for rec in caplog.records)

    dry = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=False)
    assert dry.status is CompactReconcileStatus.WOULD_REBUILD
    assert dry.stale_keys == (stale_key,)
    assert dry.current_monthly_shards == 5
    assert dry.rebuilt_key == stale_key
    assert read_series_epoch(cold.read_bytes(stale_key)) == 0

    rebuilt = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=True)
    assert rebuilt.status is CompactReconcileStatus.REBUILT
    assert rebuilt.rebuilt_key == stale_key
    assert rebuilt.removed_keys == ()
    assert read_series_epoch(cold.read_bytes(stale_key)) == 1
    assert_allclose(pd.read_feather(tmp_path / "cold" / stale_key)["volume"].to_numpy(), 50_000.0)

    # Idempotent rerun.
    again = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=True)
    assert again.status is CompactReconcileStatus.CURRENT

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(
            _ASHARE, "1d", tmp_path / "after"
        )
    assert copied == 5
    assert not any(
        getattr(rec, "error_type", None) == "StaleEpochShardError" for rec in caplog.records
    )
    staged_names = sorted(p.name for p in (tmp_path / "after" / "consolidated").glob("*.feather"))
    assert staged_names == [
        f"{_ASHARE_PREFIX}202401-202403_R.feather",
        f"{_ASHARE_PREFIX}202404_M.feather",
        f"{_ASHARE_PREFIX}202405_M.feather",
    ]


def test_reconcile_refuses_to_remove_epoch_0_compact_when_epoch_1_shards_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    stale_key = _seed_stale_ashare_compact(cold, (1, 2, 3))
    original = cold.read_bytes(stale_key)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)
    bar_provider._invalidate_cold_store_list_cache()

    result = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=True)

    assert result.status is CompactReconcileStatus.MISSING_CURRENT_SHARDS
    assert result.stale_keys == (stale_key,)
    assert result.current_monthly_shards == 0
    assert result.removed_keys == ()
    assert cold.read_bytes(stale_key) == original


def test_reconcile_removes_stale_compact_when_too_few_settled_epoch_1_months_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    stale_key = _seed_stale_ashare_compact(cold, (1, 2, 3))
    for month in (4, 5):
        cold.write_bytes(
            f"bar/consolidated/{_ASHARE_PREFIX}2024{month:02d}_M.feather",
            _ashare_month_bytes(2024, month, volume=50_000.0, epoch=1),
        )
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)
    bar_provider._invalidate_cold_store_list_cache()

    dry = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=False)
    assert dry.status is CompactReconcileStatus.WOULD_REMOVE
    assert stale_key in cold.list_keys(BAR_COMPACT_PREFIX)

    removed = bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=True)
    assert removed.status is CompactReconcileStatus.REMOVED
    assert removed.removed_keys == (stale_key,)
    assert cold.list_keys(BAR_COMPACT_PREFIX) == []

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(_ASHARE, "1d", tmp_path / "job")
    assert copied == 2
    assert not any(
        getattr(rec, "error_type", None) == "StaleEpochShardError" for rec in caplog.records
    )


def test_cold_store_writeback_on_epoch_advance_rebuilds_stale_compact_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    stale_key = _seed_stale_ashare_compact(cold, (1, 2, 3))
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)
    monkeypatch.setattr(bar_shard_writer, "current_series_epoch", lambda _key: 1)
    monkeypatch.setattr(bar_provider, "_recorded_serving_vendor", lambda *_a: "tencent")
    monkeypatch.setattr(bar_provider, "_claim_serving_vendor", lambda *_a: True)
    bar_provider._invalidate_cold_store_list_cache()

    bars = [
        Bar(
            _ASHARE,
            datetime(2024, month, 15, tzinfo=timezone.utc),
            100.0,
            100.0,
            100.0,
            100.0,
            50_000.0,
        )
        for month in (1, 2, 3, 4, 5)
    ]
    written = bar_provider._write_back_immutable_bars_to_cold_store(
        _ASHARE, "1d", bars, now=datetime(2024, 12, 1, tzinfo=timezone.utc)
    )
    assert written == 5
    assert read_series_epoch(cold.read_bytes(stale_key)) == 1
    assert_allclose(pd.read_feather(tmp_path / "cold" / stale_key)["volume"].to_numpy(), 50_000.0)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(_ASHARE, "1d", tmp_path / "job")
    assert copied == 5
    assert not any(
        getattr(rec, "error_type", None) == "StaleEpochShardError" for rec in caplog.records
    )


def test_reconcile_invalidates_listing_cache_even_when_stale_delete_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    stale_key = _seed_stale_ashare_compact(cold, (1, 2, 3))
    for month in (1, 2, 3, 4, 5, 6):
        cold.write_bytes(
            f"bar/consolidated/{_ASHARE_PREFIX}2024{month:02d}_M.feather",
            _ashare_month_bytes(2024, month, volume=50_000.0, epoch=1),
        )

    def _deny_delete(_key: str) -> None:
        raise PermissionError("BlobAccess.FILL denies delete")

    monkeypatch.setattr(cold, "delete", _deny_delete)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)
    bar_provider._invalidate_cold_store_list_cache()

    # Warm the listing cache with only the stale epoch-0 compact key.
    assert bar_provider._compact_scope_entries(cold, _ASHARE_PREFIX.removesuffix("_1d_"), "1d")

    with pytest.raises(PermissionError, match="BlobAccess.FILL"):
        bar_provider.reconcile_series_compact_shards(_ASHARE, "1d", apply=True)

    rebuilt_key = f"{BAR_COMPACT_PREFIX}{_ASHARE_PREFIX}202401-202404_R.feather"
    assert read_series_epoch(cold.read_bytes(rebuilt_key)) == 1
    assert stale_key in cold.list_keys(BAR_COMPACT_PREFIX)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(_ASHARE, "1d", tmp_path / "job")
    assert copied == 6
    assert not any(
        getattr(rec, "error_type", None) == "StaleEpochShardError" for rec in caplog.records
    )
