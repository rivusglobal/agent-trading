"""Regression tests for bar/compact batch listing and market-mirror shard index reads."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data import coverage_ledger_hook
from rivus.core.market_data.bars import market_mirror
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import BAR_COMPACT_PREFIX, SourceShard, compact_bytes
from rivus.core.market_data.bars.provider import snapshot_bars
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.closure.staged_data_manifest import StagedDataSource
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarPrewarmRequest

pd = pytest.importorskip("pandas")

_SYMBOLS = ("us_equity:AAPL", "us_equity:MSFT", "us_equity:NVDA", "us_equity:AMZN")


class _StubCoverageLedger:
    def series(self, _key: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _stub_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _StubCoverageLedger()
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)


def _shard_bytes(ts: datetime, close: float) -> bytes:
    frame = pd.DataFrame(
        {
            "timestamp": [ts],
            "open": [close],
            "high": [close],
            "low": [close],
            "close": [close],
            "volume": [1000.0],
        }
    )
    return stamped_feather_bytes(frame, epoch=0)


def _mirror_copy(cold: LocalStorageBackend, mirror_root: Path, key: str) -> Path:
    modified = cold.list_entries(key)[key]
    dest = mirror_root / market_mirror.mirrored_name(key, modified)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(cold.read_bytes(key))
    return dest


def test_compact_listing_runs_once_across_symbols_and_skips_non_compactable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    jan = datetime(2024, 1, 2, tzinfo=timezone.utc)
    for instrument_id in _SYMBOLS:
        prefix = SeriesId(instrument_id, "1d").shard_prefix
        shard_name = f"{prefix}202401_M.feather"
        shard_key = f"bar/consolidated/{shard_name}"
        shard_data = _shard_bytes(jan, 100.0)
        cold.write_bytes(shard_key, shard_data)
        modified = cold.list_entries(shard_key)[shard_key]
        compacted = compact_bytes([SourceShard(shard_name, modified, shard_data)])
        assert compacted is not None
        cold.write_bytes(f"{BAR_COMPACT_PREFIX}{prefix}202401-202401_R.feather", compacted)

    minute_prefix = SeriesId("us_equity:AAPL", "1m").shard_prefix
    cold.write_bytes(
        f"bar/consolidated/{minute_prefix}202401_M.feather",
        _shard_bytes(datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc), 100.0),
    )

    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    bar_provider._invalidate_cold_store_list_cache()

    listed_prefixes: list[str] = []
    real_list_entries = cold.list_entries

    def recording_list_entries(prefix: str) -> dict[str, float]:
        listed_prefixes.append(prefix)
        return real_list_entries(prefix)

    monkeypatch.setattr(cold, "list_entries", recording_list_entries)

    snapshot_bars(
        BarPrewarmRequest(
            instruments=list(_SYMBOLS),
            frequency="1d",
            window=None,
            delisting_dates={symbol: None for symbol in _SYMBOLS},
        ),
        bar_root=tmp_path / "scratch-1d" / StagedDataSource.BARS.value,
    )

    compact_listings = [p for p in listed_prefixes if p.startswith(BAR_COMPACT_PREFIX)]
    assert compact_listings == [BAR_COMPACT_PREFIX]

    listed_prefixes.clear()
    bar_provider._invalidate_cold_store_list_cache()
    snapshot_bars(
        BarPrewarmRequest(
            instruments=["us_equity:AAPL"],
            frequency="1m",
            window=None,
            delisting_dates={"us_equity:AAPL": None},
        ),
        bar_root=tmp_path / "scratch-1m" / StagedDataSource.BARS.value,
    )

    assert [p for p in listed_prefixes if p.startswith(BAR_COMPACT_PREFIX)] == []


def test_shard_index_and_compact_copy_read_from_market_mirror_without_cold_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    mirror_root = tmp_path / "market"
    instrument_id = "us_equity:AAPL"
    prefix = SeriesId(instrument_id, "1d").shard_prefix
    jan_ts = datetime(2024, 1, 2, tzinfo=timezone.utc)
    feb_ts = datetime(2024, 2, 1, tzinfo=timezone.utc)
    jan_name = f"{prefix}202401_M.feather"
    feb_name = f"{prefix}202402_M.feather"
    jan_key = f"bar/consolidated/{jan_name}"
    feb_key = f"bar/consolidated/{feb_name}"
    jan_data = _shard_bytes(jan_ts, 100.0)
    feb_data = _shard_bytes(feb_ts, 110.0)
    cold.write_bytes(jan_key, jan_data)
    cold.write_bytes(feb_key, feb_data)

    jan_mtime = cold.list_entries(jan_key)[jan_key]
    feb_mtime = cold.list_entries(feb_key)[feb_key]
    compacted = compact_bytes(
        [
            SourceShard(jan_name, jan_mtime, jan_data),
            SourceShard(feb_name, feb_mtime, feb_data),
        ]
    )
    assert compacted is not None
    compact_key = f"{BAR_COMPACT_PREFIX}{prefix}202401-202402_R.feather"
    cold.write_bytes(compact_key, compacted)

    for key in (jan_key, feb_key, compact_key):
        _mirror_copy(cold, mirror_root, key)

    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", mirror_root)
    bar_provider._invalidate_cold_store_list_cache()

    cold_reads: list[str] = []
    real_read_bytes = cold.read_bytes

    def recording_read_bytes(key: str) -> bytes:
        cold_reads.append(key)
        return real_read_bytes(key)

    monkeypatch.setattr(cold, "read_bytes", recording_read_bytes)

    bar_root = tmp_path / "scratch" / StagedDataSource.BARS.value
    snapshot_bars(
        BarPrewarmRequest(
            instruments=[instrument_id],
            frequency="1d",
            window=(jan_ts, datetime(2024, 2, 2, tzinfo=timezone.utc)),
            delisting_dates={instrument_id: None},
        ),
        bar_root=bar_root,
    )

    assert cold_reads == []
    staged_compact = bar_root / "consolidated" / f"{prefix}202401-202402_R.feather"
    assert staged_compact.is_symlink()
    assert bar_provider._cold_store_oldest_ts(instrument_id, "1d", cold) == jan_ts
    assert bar_provider._cold_store_newest_ts(instrument_id, "1d", cold) == feb_ts
    assert cold_reads == []

    # When cold storage advances past the mirrored mtime, _shard_index falls back to cold storage.
    time.sleep(0.02)
    newer_feb_ts = datetime(2024, 2, 5, tzinfo=timezone.utc)
    cold.write_bytes(feb_key, _shard_bytes(newer_feb_ts, 120.0))
    bar_provider._invalidate_cold_store_list_cache()

    assert bar_provider._cold_store_newest_ts(instrument_id, "1d", cold) == newer_feb_ts
    assert cold_reads == [feb_key]
