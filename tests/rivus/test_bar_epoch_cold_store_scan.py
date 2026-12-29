"""Epoch-filtered cold-store coverage avoids scanning every monthly shard in history."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import market_mirror
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import (
    SourceShard,
    compact_bytes,
    compact_shard_key,
)
from rivus.core.market_data.bars.coverage_manifest import COVERAGE_MANIFEST_FILENAME, parse_manifest
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.coverage_ledger import SeriesConvention, SeriesPin
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarPrewarmRequest

_INSTRUMENT = "ashare_equity:000001.SZ"
_OTHER = "ashare_equity:600519.SH"
_FREQUENCY = "1d"
_SERIES = SeriesId(_INSTRUMENT, _FREQUENCY)
_PREFIX = f"bar/consolidated/{_SERIES.shard_prefix}"


def _day(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def _feather(days: list[datetime], *, epoch: int) -> bytes:
    frame = pd.DataFrame(
        {
            "timestamp": days,
            "open": [10.0] * len(days),
            "high": [11.0] * len(days),
            "low": [9.0] * len(days),
            "close": [10.5] * len(days),
            "volume": [1000.0] * len(days),
        }
    )
    return stamped_feather_bytes(frame, epoch=epoch)


def _recording_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LocalStorageBackend, list[str]]:
    cold = LocalStorageBackend(root_dir=tmp_path)
    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    reads: list[str] = []
    real_read_bytes = cold.read_bytes

    def recording_read_bytes(key: str) -> bytes:
        reads.append(key)
        return real_read_bytes(key)

    monkeypatch.setattr(cold, "read_bytes", recording_read_bytes)
    return cold, reads


def test_compact_manifest_resolves_settled_epoch_months_without_reading_monthly_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold, reads = _recording_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)

    sources: list[SourceShard] = []
    for month in range(1, 13):
        key = f"{_PREFIX}2024{month:02d}_M.feather"
        data = _feather([_day(2024, month, 2), _day(2024, month, 15)], epoch=1)
        cold.write_bytes(key, data)
        mtime = cold.list_entries(key)[key]
        sources.append(SourceShard(Path(key).name, mtime, data))
    compact = compact_bytes(sources)
    assert compact is not None
    compact_key = compact_shard_key(_SERIES.shard_prefix, (2024, 1), (2024, 12))
    cold.write_bytes(compact_key, compact)

    # Two uncompacted newest months sit beside the compact file.
    for month in (1, 2):
        key = f"{_PREFIX}2025{month:02d}_M.feather"
        cold.write_bytes(key, _feather([_day(2025, month, 3), _day(2025, month, 20)], epoch=1))

    bounds_calls: list[bytes] = []
    real_bounds = bar_provider._month_bounds_of_feather

    def tracking_bounds(data: bytes) -> dict[tuple[int, int], tuple[datetime, datetime]]:
        bounds_calls.append(data)
        return real_bounds(data)

    monkeypatch.setattr(bar_provider, "_month_bounds_of_feather", tracking_bounds)
    reads.clear()

    covered = bar_provider._cold_store_covered_months(_INSTRUMENT, _FREQUENCY, backend=cold)
    oldest = bar_provider._cold_store_oldest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)
    newest = bar_provider._cold_store_newest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)

    assert covered == tuple([(2024, m) for m in range(1, 13)] + [(2025, 1), (2025, 2)])
    assert oldest == _day(2024, 1, 2)
    assert newest == _day(2025, 2, 20)
    # 1 compact manifest (also seeding settled month bounds) + 2 uncompacted monthly shards;
    # neither the 12 settled monthly shards (including oldest 2024-01) nor the newest 2025-02
    # shard is downloaded a second time.
    for month in range(1, 13):
        assert f"{_PREFIX}2024{month:02d}_M.feather" not in reads
    assert sorted(reads) == sorted(
        [compact_key, f"{_PREFIX}202501_M.feather", f"{_PREFIX}202502_M.feather"]
    )
    # Only the compact file and the newest boundary shard decoded row timestamps.
    assert len(bounds_calls) == 2


def test_stale_compact_skips_unchanged_stale_shards_and_detects_rewritten_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold, reads = _recording_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)

    sources: list[SourceShard] = []
    for month in range(1, 7):
        key = f"{_PREFIX}2024{month:02d}_M.feather"
        data = _feather([_day(2024, month, 2)], epoch=0)
        cold.write_bytes(key, data)
        mtime = cold.list_entries(key)[key]
        sources.append(SourceShard(Path(key).name, mtime, data))
    compact = compact_bytes(sources)
    assert compact is not None
    compact_key = compact_shard_key(_SERIES.shard_prefix, (2024, 1), (2024, 6))
    cold.write_bytes(compact_key, compact)

    # Rewrite months 5 and 6 at epoch 1 with a strictly newer mtime than recorded in the compact.
    for month in (5, 6):
        key = f"{_PREFIX}2024{month:02d}_M.feather"
        cold.write_bytes(key, _feather([_day(2024, month, 5)], epoch=1))
        path = tmp_path / key
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10.0))

    bar_provider._invalidate_cold_store_list_cache()
    reads.clear()

    covered = bar_provider._cold_store_covered_months(_INSTRUMENT, _FREQUENCY, backend=cold)
    oldest = bar_provider._cold_store_oldest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)
    newest = bar_provider._cold_store_newest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)

    assert covered == ((2024, 5), (2024, 6))
    assert oldest == _day(2024, 5, 5)
    assert newest == _day(2024, 6, 5)
    # Months 1..4 still matched the stale epoch-0 compact manifest and were never downloaded.
    for month in range(1, 5):
        assert f"{_PREFIX}2024{month:02d}_M.feather" not in reads


def test_yearly_shard_short_circuits_monthly_epoch_reads_in_covered_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold, reads = _recording_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)

    yearly_key = f"{_PREFIX}2024_Y.feather"
    cold.write_bytes(yearly_key, _feather([_day(2024, 1, 2), _day(2024, 12, 30)], epoch=1))
    for month in range(1, 13):
        key = f"{_PREFIX}2024{month:02d}_M.feather"
        cold.write_bytes(key, _feather([_day(2024, month, 2)], epoch=1))

    reads.clear()
    covered = bar_provider._cold_store_covered_months(_INSTRUMENT, _FREQUENCY, backend=cold)

    assert covered == tuple((2024, m) for m in range(1, 13))
    assert reads == [yearly_key]


def test_boundary_lookups_stop_early_without_scanning_interior_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold, reads = _recording_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)

    # 10 monthly shards: months 1-2 stale, months 3-9 current, month 10 stale.
    for month in range(1, 11):
        key = f"{_PREFIX}2024{month:02d}_M.feather"
        epoch = 1 if 3 <= month <= 9 else 0
        cold.write_bytes(key, _feather([_day(2024, month, 2), _day(2024, month, 20)], epoch=epoch))

    reads.clear()
    oldest = bar_provider._cold_store_oldest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)
    newest = bar_provider._cold_store_newest_ts(_INSTRUMENT, _FREQUENCY, backend=cold)
    mid = bar_provider._shard_boundary_ts(
        _INSTRUMENT, _FREQUENCY, (2024, 6), want="max", backend=cold
    )

    assert oldest == _day(2024, 3, 2)
    assert newest == _day(2024, 9, 20)
    assert mid == _day(2024, 6, 20)
    # Interior months 4, 5, 7, 8 were never downloaded by any boundary lookup.
    for month in (4, 5, 7, 8):
        assert f"{_PREFIX}2024{month:02d}_M.feather" not in reads


def test_scoped_invalidation_drops_epoch_cache_only_for_written_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold, reads = _recording_backend(tmp_path, monkeypatch)
    other_series = SeriesId(_OTHER, _FREQUENCY)
    written_key = f"bar/consolidated/{_SERIES.shard_prefix}202401_M.feather"
    other_key = f"bar/consolidated/{other_series.shard_prefix}202401_M.feather"
    cold.write_bytes(written_key, _feather([_day(2024, 1, 2)], epoch=1))
    cold.write_bytes(other_key, _feather([_day(2024, 1, 2)], epoch=1))

    assert bar_provider._shard_epoch(cold, written_key, _SERIES.slug, _FREQUENCY) == 1
    assert bar_provider._shard_epoch(cold, other_key, other_series.slug, _FREQUENCY) == 1
    assert reads == [written_key, other_key]

    bar_provider._invalidate_cold_store_list_cache(_SERIES)
    reads.clear()

    assert bar_provider._shard_epoch(cold, other_key, other_series.slug, _FREQUENCY) == 1
    assert reads == []
    assert bar_provider._shard_epoch(cold, written_key, _SERIES.slug, _FREQUENCY) == 1
    assert reads == [written_key]


def test_committed_e1_shards_and_compact_resolve_coverage_and_snapshot_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst = "us_equity:MSFT"
    series = SeriesId(inst, _FREQUENCY)
    cold, reads = _recording_backend(tmp_path / "cold", monkeypatch)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "live_fetch_disabled", lambda: False)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 1)

    sources: list[SourceShard] = []
    for month in (1, 2):
        key = f"bar/consolidated/{series.shard_prefix}e1_2024{month:02d}_M.feather"
        data = _feather([_day(2024, month, 2), _day(2024, month, 20)], epoch=1)
        cold.write_bytes(key, data)
        sources.append(SourceShard(Path(key).name, cold.list_entries(key)[key], data))
    compact = compact_bytes(sources)
    assert compact is not None
    compact_key = compact_shard_key(series.shard_prefix, (2024, 1), (2024, 2), epoch=1)
    cold.write_bytes(compact_key, compact)

    # Gap at 2024-03, followed by 2024-04 monthly shard.
    apr_key = f"bar/consolidated/{series.shard_prefix}e1_202404_M.feather"
    cold.write_bytes(apr_key, _feather([_day(2024, 4, 3), _day(2024, 4, 25)], epoch=1))

    with bar_provider.stored_shard_index(cold, inst, _FREQUENCY):
        covered = bar_provider._cold_store_covered_months(inst, _FREQUENCY, backend=cold)
        oldest = bar_provider._cold_store_oldest_ts(inst, _FREQUENCY, backend=cold)
        newest = bar_provider._cold_store_newest_ts(inst, _FREQUENCY, backend=cold)
        run_start = bar_provider._shard_boundary_ts(
            inst, _FREQUENCY, (2024, 4), want="min", backend=cold
        )

    assert covered == ((2024, 1), (2024, 2), (2024, 4))
    assert oldest == _day(2024, 1, 2)
    assert newest == _day(2024, 4, 25)
    assert run_start == _day(2024, 4, 3)

    snap_root = tmp_path / "snap"
    bar_provider._invalidate_cold_store_list_cache()
    bar_provider.snapshot_bars(
        BarPrewarmRequest(
            instruments=[inst],
            frequency=_FREQUENCY,
            window=(_day(2024, 1, 1), _day(2024, 5, 1)),
            delisting_dates={inst: None},
        ),
        bar_root=snap_root,
    )
    assert sorted(p.name for p in (snap_root / "consolidated").glob("*.feather")) == [
        "us_equity_MSFT_1d_e1_202401-202402_R.feather",
        "us_equity_MSFT_1d_e1_202404_M.feather",
    ]
    manifest = parse_manifest((snap_root / COVERAGE_MANIFEST_FILENAME).read_bytes())
    assert manifest[series.coverage_key].oldest_ts == _day(2024, 1, 2)
    assert manifest[series.coverage_key].newest_ts == _day(2024, 4, 25)


def test_uncommitted_staged_e1_shards_at_epoch0_do_not_leak_into_coverage_or_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst = "us_equity:YUM"
    series = SeriesId(inst, _FREQUENCY)
    cold, reads = _recording_backend(tmp_path / "cold", monkeypatch)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "live_fetch_disabled", lambda: False)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_a: 0)

    class _Epoch0Ledger:
        def series(self, _key: str) -> SeriesPin:
            return SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED)

        def current_coverage(self, _key: str) -> tuple[object, ...]:
            return ()

    monkeypatch.setattr(bar_provider, "require_coverage_ledger", lambda: _Epoch0Ledger())

    ep0_sources: list[SourceShard] = []
    for month in (1, 2):
        key = f"bar/consolidated/{series.shard_prefix}2024{month:02d}_M.feather"
        data = _feather([_day(2024, month, 3), _day(2024, month, 21)], epoch=0)
        cold.write_bytes(key, data)
        ep0_sources.append(SourceShard(Path(key).name, cold.list_entries(key)[key], data))
    compact = compact_bytes(ep0_sources)
    assert compact is not None
    cold.write_bytes(compact_shard_key(series.shard_prefix, (2024, 1), (2024, 2), epoch=0), compact)
    cold.write_bytes(
        f"bar/consolidated/{series.shard_prefix}202403_M.feather",
        _feather([_day(2024, 3, 4), _day(2024, 3, 22)], epoch=0),
    )

    # Uncommitted staged _e1_ shards and _e1_ compact from an aborted pre-commit repin.
    uncommitted_keys: list[str] = []
    uncommitted_sources: list[SourceShard] = []
    for year, month in ((2020, 1), (2024, 1), (2024, 2), (2024, 3), (2024, 4)):
        k = f"bar/consolidated/{series.shard_prefix}e1_{year}{month:02d}_M.feather"
        blob = _feather([_day(year, month, 5), _day(year, month, 25)], epoch=1)
        cold.write_bytes(k, blob)
        uncommitted_keys.append(k)
        if (year, month) in ((2024, 1), (2024, 2)):
            uncommitted_sources.append(SourceShard(Path(k).name, cold.list_entries(k)[k], blob))
    uncommitted_compact = compact_bytes(uncommitted_sources)
    assert uncommitted_compact is not None
    cold.write_bytes(
        compact_shard_key(series.shard_prefix, (2024, 1), (2024, 2), epoch=1),
        uncommitted_compact,
    )

    reads.clear()
    with bar_provider.stored_shard_index(cold, inst, _FREQUENCY):
        covered = bar_provider._cold_store_covered_months(inst, _FREQUENCY, backend=cold)
        oldest = bar_provider._cold_store_oldest_ts(inst, _FREQUENCY, backend=cold)
        newest = bar_provider._cold_store_newest_ts(inst, _FREQUENCY, backend=cold)
        boundary = bar_provider._shard_boundary_ts(
            inst, _FREQUENCY, (2024, 1), want="min", backend=cold
        )

    assert covered == ((2024, 1), (2024, 2), (2024, 3))
    assert oldest == _day(2024, 1, 3)
    assert newest == _day(2024, 3, 22)
    assert boundary == _day(2024, 1, 3)
    assert all(k not in reads for k in uncommitted_keys)

    snap_root = tmp_path / "snap"
    bar_provider._invalidate_cold_store_list_cache()
    bar_provider.snapshot_bars(
        BarPrewarmRequest(
            instruments=[inst],
            frequency=_FREQUENCY,
            window=(_day(2020, 1, 1), _day(2024, 5, 1)),
            delisting_dates={inst: None},
        ),
        bar_root=snap_root,
    )
    assert sorted(p.name for p in (snap_root / "consolidated").glob("*.feather")) == [
        "us_equity_YUM_1d_202401-202402_R.feather",
        "us_equity_YUM_1d_202403_M.feather",
    ]
    manifest = parse_manifest((snap_root / COVERAGE_MANIFEST_FILENAME).read_bytes())
    assert manifest[series.coverage_key].oldest_ts == _day(2024, 1, 3)
    assert manifest[series.coverage_key].newest_ts == _day(2024, 3, 22)
