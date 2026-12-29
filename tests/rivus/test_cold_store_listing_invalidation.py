"""Cold-store listing cache invalidation: scoped freshness, concurrency, and partition isolation."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data import coverage_ledger_hook
from rivus.core.market_data.bars import market_mirror
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import BAR_COMPACT_PREFIX, SourceShard, compact_bytes
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.client import Bar
from rivus.core.market_data.series.identity import SeriesId

_DIR = "bar/consolidated/"
_WRITTEN = SeriesId("us_equity:AAPL", "1m")
_SAME_INSTRUMENT_OTHER_FREQ = SeriesId("us_equity:AAPL", "1d")
_FREQ_PREFIX_NEIGHBOR = SeriesId("us_equity:AAPL", "1mo")
_OTHER = SeriesId("us_equity:MSFT", "1m")
_ASHARE = SeriesId("ashare_equity:600519.SH", "1d")


class _StubCoverageLedger:
    def series(self, _key: object) -> None:
        return None


def _shard_bytes(ts: datetime, close: float = 100.0) -> bytes:
    frame = pd.DataFrame(
        {
            "timestamp": [ts],
            "open": [close],
            "high": [close],
            "low": [close],
            "close": [close],
            "volume": [1000.0],
            "source": ["yfinance_equity"],
        }
    )
    return stamped_feather_bytes(frame, epoch=0)


def test_series_write_back_is_seen_and_unrelated_listings_stay_cached(tmp_path: Path) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path)
    bar_provider._invalidate_cold_store_list_cache()
    written = f"{_DIR}{_WRITTEN.shard_prefix}202401_M.feather"
    other = f"{_DIR}{_OTHER.shard_prefix}202401_M.feather"
    other_freq = f"{_DIR}{_SAME_INSTRUMENT_OTHER_FREQ.shard_prefix}202401_M.feather"
    freq_neighbor = f"{_DIR}{_FREQ_PREFIX_NEIGHBOR.shard_prefix}202401_M.feather"
    ashare = f"{_DIR}{_ASHARE.shard_prefix}202401_M.feather"
    compact = f"{BAR_COMPACT_PREFIX}{_OTHER.shard_prefix}202401-202402_R.feather"
    ashare_prefix = f"{_DIR}ashare_equity_"

    def listed() -> dict[str, set[str]]:
        return {
            "written": set(
                bar_provider.consolidated_scope_entries(
                    cold, _DIR, _WRITTEN.slug, _WRITTEN.frequency
                )
            ),
            "written_shard_prefix": set(
                bar_provider._cold_store_entries_cached(cold, f"{_DIR}{_WRITTEN.shard_prefix}")
            ),
            "dir": set(bar_provider._cold_store_entries_cached(cold, _DIR)),
            "root": set(bar_provider._cold_store_entries_cached(cold, "")),
            "no_slash_dir": set(bar_provider._cold_store_entries_cached(cold, "bar/consolidated")),
            "other": set(
                bar_provider.consolidated_scope_entries(cold, _DIR, _OTHER.slug, _OTHER.frequency)
            ),
            "other_freq": set(
                bar_provider.consolidated_scope_entries(
                    cold,
                    _DIR,
                    _SAME_INSTRUMENT_OTHER_FREQ.slug,
                    _SAME_INSTRUMENT_OTHER_FREQ.frequency,
                )
            ),
            "freq_neighbor": set(
                bar_provider.consolidated_scope_entries(
                    cold, _DIR, _FREQ_PREFIX_NEIGHBOR.slug, _FREQ_PREFIX_NEIGHBOR.frequency
                )
            ),
            "ashare_prefix": set(bar_provider._cold_store_entries_cached(cold, ashare_prefix)),
            "compact": set(bar_provider._cold_store_entries_cached(cold, BAR_COMPACT_PREFIX)),
        }

    assert all(keys == set() for keys in listed().values())
    all_consolidated = {written, other, other_freq, freq_neighbor, ashare}
    for key in (*all_consolidated, compact):
        cold.write_bytes(key, b"x")

    bar_provider._invalidate_cold_store_list_cache(_WRITTEN)
    after_us_write = listed()
    assert after_us_write["written"] == {written}
    assert after_us_write["written_shard_prefix"] == {written}
    assert after_us_write["dir"] == all_consolidated
    assert after_us_write["root"] == all_consolidated | {compact}
    assert after_us_write["no_slash_dir"] == all_consolidated
    assert after_us_write["other"] == set()
    assert after_us_write["other_freq"] == set()
    assert after_us_write["freq_neighbor"] == set()
    assert after_us_write["ashare_prefix"] == set()
    assert after_us_write["compact"] == set()

    bar_provider._invalidate_cold_store_list_cache(_ASHARE)
    after_ashare_write = listed()
    assert after_ashare_write["ashare_prefix"] == {ashare}
    assert after_ashare_write["other"] == set()
    assert after_ashare_write["compact"] == set()

    bar_provider._invalidate_cold_store_list_cache()
    after_full_invalidation = listed()
    assert after_full_invalidation["other"] == {other}
    assert after_full_invalidation["other_freq"] == {other_freq}
    assert after_full_invalidation["freq_neighbor"] == {freq_neighbor}
    assert after_full_invalidation["compact"] == {compact}


def test_real_writeback_and_version_id_keep_compact_and_other_series_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path / "cold")
    jan = datetime(2024, 1, 2, tzinfo=timezone.utc)
    feb = datetime(2024, 2, 1, tzinfo=timezone.utc)
    symbols = ("us_equity:AAPL", "us_equity:MSFT", "us_equity:NVDA")
    for instrument_id in symbols:
        prefix = SeriesId(instrument_id, "1d").shard_prefix
        shard_name = f"{prefix}202401_M.feather"
        shard_key = f"{_DIR}{shard_name}"
        raw = _shard_bytes(jan)
        cold.write_bytes(shard_key, raw)
        modified = cold.list_entries(shard_key)[shard_key]
        compacted = compact_bytes([SourceShard(shard_name, modified, raw)])
        assert compacted is not None
        cold.write_bytes(f"{BAR_COMPACT_PREFIX}{prefix}202401-202401_R.feather", compacted)

    ledger = _StubCoverageLedger()
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: cold)
    monkeypatch.setattr(bar_provider, "_recorded_serving_vendor", lambda *_a: "yfinance_equity")
    monkeypatch.setattr(bar_provider, "_claim_serving_vendor", lambda *_a: True)
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    bar_provider._invalidate_cold_store_list_cache()

    listed_prefixes: list[str] = []
    real_list_entries = cold.list_entries

    def recording_list_entries(prefix: str) -> dict[str, float]:
        listed_prefixes.append(prefix)
        return real_list_entries(prefix)

    monkeypatch.setattr(cold, "list_entries", recording_list_entries)

    for instrument_id in symbols:
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(
            instrument_id, "1d", tmp_path / "warm"
        )
        assert copied == 1
    assert listed_prefixes.count(BAR_COMPACT_PREFIX) == 1

    before_version = bar_provider.cold_store_version_id("us_equity:AAPL", "1d")
    report = bar_provider._persist_immutable_bars_to_cold_store(
        "us_equity:AAPL",
        "1d",
        [Bar("yfinance_equity:AAPL", feb, 105.0, 106.0, 104.0, 105.5, 2000.0)],
        now=datetime(2024, 12, 1, tzinfo=timezone.utc),
    )
    assert report.shards_written == 1
    after_version = bar_provider.cold_store_version_id("us_equity:AAPL", "1d")
    assert after_version != before_version

    aapl_keys = set(
        bar_provider.consolidated_scope_entries(
            cold, _DIR, SeriesId("us_equity:AAPL", "1d").slug, "1d"
        )
    )
    assert f"{_DIR}{SeriesId('us_equity:AAPL', '1d').shard_prefix}202402_M.feather" in aapl_keys

    # Other series and bar/compact/ remain warm after AAPL's write-back and version check.
    pre_recheck_count = len(listed_prefixes)
    for other_symbol in ("us_equity:MSFT", "us_equity:NVDA"):
        copied = bar_provider._copy_cold_store_shards_to_hot_cache(
            other_symbol, "1d", tmp_path / "fresh-hot"
        )
        assert copied == 1
    assert len(listed_prefixes) == pre_recheck_count
    assert listed_prefixes.count(BAR_COMPACT_PREFIX) == 1


def test_in_flight_listing_invalidated_mid_rpc_never_poisons_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path)
    bar_provider._invalidate_cold_store_list_cache()
    written_prefix = f"{_DIR}{_WRITTEN.coverage_key}"
    written_key = f"{_DIR}{_WRITTEN.shard_prefix}202401_M.feather"
    compact_key = f"{BAR_COMPACT_PREFIX}{_OTHER.shard_prefix}202401-202402_R.feather"
    cold.write_bytes(compact_key, b"c")

    real_list_entries = cold.list_entries
    written_entered = threading.Event()
    written_release = threading.Event()
    compact_entered = threading.Event()
    compact_release = threading.Event()
    list_calls: list[str] = []
    calls_lock = threading.Lock()

    def controlled_list_entries(prefix: str) -> dict[str, float]:
        with calls_lock:
            list_calls.append(prefix)
            call_num = sum(1 for item in list_calls if item == prefix)
        snapshot = real_list_entries(prefix)
        if prefix == written_prefix and call_num == 1:
            written_entered.set()
            assert written_release.wait(timeout=5.0)
        elif prefix == BAR_COMPACT_PREFIX and call_num == 1:
            compact_entered.set()
            assert compact_release.wait(timeout=5.0)
        return snapshot

    monkeypatch.setattr(cold, "list_entries", controlled_list_entries)

    results: dict[str, dict[str, float]] = {}

    def fetch_written() -> None:
        results["written"] = bar_provider._cold_store_entries_cached(cold, written_prefix)

    def fetch_compact() -> None:
        results["compact"] = bar_provider._cold_store_entries_cached(cold, BAR_COMPACT_PREFIX)

    t_written = threading.Thread(target=fetch_written)
    t_compact = threading.Thread(target=fetch_compact)
    t_written.start()
    t_compact.start()
    assert written_entered.wait(timeout=5.0)
    assert compact_entered.wait(timeout=5.0)

    # While both listings are mid-flight, a write-back lands for _WRITTEN and invalidates it.
    cold.write_bytes(written_key, b"new")
    bar_provider._invalidate_cold_store_list_cache(_WRITTEN)

    written_release.set()
    compact_release.set()
    t_written.join(timeout=5.0)
    t_compact.join(timeout=5.0)
    assert not t_written.is_alive()
    assert not t_compact.is_alive()

    # The stale pre-write snapshot was not committed: the very next read sees the new shard.
    fresh = bar_provider.consolidated_scope_entries(cold, _DIR, _WRITTEN.slug, _WRITTEN.frequency)
    assert set(fresh) == {written_key}

    # Unrelated in-flight bar/compact/ listing was NOT invalidated and stays cached.
    cached_compact = bar_provider._cold_store_entries_cached(cold, BAR_COMPACT_PREFIX)
    assert set(cached_compact) == {compact_key}
    assert list_calls.count(BAR_COMPACT_PREFIX) == 1


def test_concurrent_series_writebacks_observe_own_shards_and_keep_compact_single_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path)
    bar_provider._invalidate_cold_store_list_cache()
    series_list = [SeriesId(f"us_equity:SYM{idx}", "1d") for idx in range(8)]
    for series in series_list:
        cold.write_bytes(f"{BAR_COMPACT_PREFIX}{series.shard_prefix}202401-202402_R.feather", b"c")

    real_list_entries = cold.list_entries
    compact_calls = 0
    count_lock = threading.Lock()

    def counting_list_entries(prefix: str) -> dict[str, float]:
        nonlocal compact_calls
        if prefix == BAR_COMPACT_PREFIX:
            with count_lock:
                compact_calls += 1
        return real_list_entries(prefix)

    monkeypatch.setattr(cold, "list_entries", counting_list_entries)

    def worker(series: SeriesId) -> None:
        compact_before = bar_provider._compact_scope_entries(cold, series.slug, series.frequency)
        assert len(compact_before) == 1
        assert (
            bar_provider.consolidated_scope_entries(cold, _DIR, series.slug, series.frequency) == {}
        )

        shard_key = f"{_DIR}{series.shard_prefix}202403_M.feather"
        cold.write_bytes(shard_key, b"bars")
        bar_provider._invalidate_cold_store_list_cache(series)

        observed = bar_provider.consolidated_scope_entries(
            cold, _DIR, series.slug, series.frequency
        )
        assert set(observed) == {shard_key}
        compact_after = bar_provider._compact_scope_entries(cold, series.slug, series.frequency)
        assert len(compact_after) == 1

    with ThreadPoolExecutor(max_workers=len(series_list)) as pool:
        futures = [pool.submit(worker, series) for series in series_list]
        for future in futures:
            future.result()

    assert compact_calls == 1


def test_partition_isolation_and_returned_dict_immutability(tmp_path: Path) -> None:
    part_a = LocalStorageBackend(root_dir=tmp_path / "job_a")
    part_b = LocalStorageBackend(root_dir=tmp_path / "job_b")
    bar_provider._invalidate_cold_store_list_cache()

    key_a = f"{_DIR}{_WRITTEN.shard_prefix}202401_M.feather"
    key_b = f"{_DIR}{_WRITTEN.shard_prefix}202402_M.feather"
    compact_a = f"{BAR_COMPACT_PREFIX}{_WRITTEN.shard_prefix}202401-202401_R.feather"
    compact_b = f"{BAR_COMPACT_PREFIX}{_WRITTEN.shard_prefix}202402-202402_R.feather"
    part_a.write_bytes(key_a, b"a")
    part_b.write_bytes(key_b, b"b")
    part_a.write_bytes(compact_a, b"ca")
    part_b.write_bytes(compact_b, b"cb")

    listed_a = bar_provider._cold_store_entries_cached(part_a, f"{_DIR}{_WRITTEN.coverage_key}")
    listed_b = bar_provider._cold_store_entries_cached(part_b, f"{_DIR}{_WRITTEN.coverage_key}")
    assert set(listed_a) == {key_a}
    assert set(listed_b) == {key_b}
    assert set(bar_provider._cold_store_entries_cached(part_a, BAR_COMPACT_PREFIX)) == {compact_a}
    assert set(bar_provider._cold_store_entries_cached(part_b, BAR_COMPACT_PREFIX)) == {compact_b}

    # Mutating a returned dict must not corrupt the cached listing for subsequent callers.
    listed_a.clear()
    listed_a["forged"] = 0.0
    assert set(
        bar_provider._cold_store_entries_cached(part_a, f"{_DIR}{_WRITTEN.coverage_key}")
    ) == {key_a}


def test_scoped_invalidation_keeps_other_series_boundary_and_failure_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = LocalStorageBackend(root_dir=tmp_path)
    bar_provider._invalidate_cold_store_list_cache()
    jan = datetime(2024, 1, 2, tzinfo=timezone.utc)
    written_key = f"{_DIR}{_WRITTEN.shard_prefix}202401_M.feather"
    other_key = f"{_DIR}{_OTHER.shard_prefix}202401_M.feather"
    cold.write_bytes(written_key, _shard_bytes(jan, 100.0))
    cold.write_bytes(other_key, _shard_bytes(jan, 200.0))

    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    reads: list[str] = []
    real_read_bytes = cold.read_bytes

    def recording_read_bytes(key: str) -> bytes:
        reads.append(key)
        return real_read_bytes(key)

    monkeypatch.setattr(cold, "read_bytes", recording_read_bytes)

    bar_provider._shard_index(cold, written_key, _WRITTEN.slug, _WRITTEN.frequency)
    bar_provider._shard_index(cold, other_key, _OTHER.slug, _OTHER.frequency)
    assert reads == [written_key, other_key]

    written_mtime = cold.list_entries(written_key)[written_key]
    other_mtime = cold.list_entries(other_key)[other_key]
    bar_provider._record_shard_copy_failure(cold, written_key, written_mtime)
    bar_provider._record_shard_copy_failure(cold, other_key, other_mtime)

    bar_provider._invalidate_cold_store_list_cache(_WRITTEN)
    assert not bar_provider._shard_copy_recently_failed(cold, written_key, written_mtime)
    assert bar_provider._shard_copy_recently_failed(cold, other_key, other_mtime)

    reads.clear()
    bar_provider._shard_index(cold, other_key, _OTHER.slug, _OTHER.frequency)
    assert reads == []
    bar_provider._shard_index(cold, written_key, _WRITTEN.slug, _WRITTEN.frequency)
    assert reads == [written_key]
