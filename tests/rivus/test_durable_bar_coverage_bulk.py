"""Bulk durable-bar coverage lookup: one listing plus one bulk index read."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.market_data import durable_bar_cache
from rivus.core.market_data.client import Bar
from rivus.core.market_data.series.identity import SeriesId


class _CountingBackend(LocalStorageBackend):
    def __init__(self, root: Path) -> None:
        super().__init__(root_dir=root)
        self.exists_calls: list[str] = []
        self.list_calls: list[str] = []
        self.reads: list[str] = []

    def exists(self, key: str) -> bool:
        self.exists_calls.append(key)
        return super().exists(key)

    def list_entries(self, prefix: str) -> dict[str, float]:
        self.list_calls.append(prefix)
        return super().list_entries(prefix)

    def read_bytes(self, key: str) -> bytes:
        self.reads.append(key)
        return super().read_bytes(key)


def _bar(instrument_id: str, hour: int) -> Bar:
    ts = dt.datetime(2026, 7, 13, hour, 0, tzinfo=dt.timezone.utc)
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        open=0.5,
        high=0.6,
        low=0.4,
        close=0.55,
        volume=10.0,
    )


def test_read_durable_coverages_uses_bulk_index_and_zero_exists(tmp_path: Path) -> None:
    durable_bar_cache._invalidate_durable_coverage_cache()
    backend = _CountingBackend(tmp_path)
    present_a = "polymarket:sol-updown-15m-a"
    present_b = "polymarket:sol-updown-15m-b"
    absent = "polymarket:sol-updown-15m-missing"
    t0 = dt.datetime(2026, 7, 13, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(2026, 7, 13, 1, 0, tzinfo=dt.timezone.utc)

    durable_bar_cache.write_durable_bars(
        backend, SeriesId(present_a, "15m"), t0, t1, [_bar(present_a, 0)]
    )
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(present_b, "15m"), t0, t1, [_bar(present_b, 0)]
    )

    durable_bar_cache._invalidate_durable_coverage_cache()
    backend.exists_calls.clear()
    backend.list_calls.clear()
    backend.reads.clear()

    first = durable_bar_cache.read_durable_coverages(backend, [present_a, present_b, absent], "15m")
    assert first[present_a] is not None
    assert first[present_b] is not None
    assert first[absent] is None
    assert backend.exists_calls == []
    assert backend.list_calls
    assert all(p != f"{durable_bar_cache._DURABLE_PREFIX}/" for p in backend.list_calls)
    assert backend.reads == [durable_bar_cache._coverage_index_key("15m")]

    # New process (empty in-memory cache) reads ONLY bulk index + scoped listings, zero pointers.
    durable_bar_cache._invalidate_durable_coverage_cache()
    backend.exists_calls.clear()
    backend.list_calls.clear()
    backend.reads.clear()

    second = durable_bar_cache.read_durable_coverages(
        backend, [present_a, present_b, absent], "15m"
    )
    assert second == first
    assert backend.exists_calls == []
    assert backend.list_calls
    assert all(p != f"{durable_bar_cache._DURABLE_PREFIX}/" for p in backend.list_calls)
    assert len(backend.reads) == 1
    assert backend.reads[0].endswith("_coverage_index_15m.json")

    # Writing a contract's durable bars invalidates the in-memory caches cleanly.
    t2 = dt.datetime(2026, 7, 13, 2, 0, tzinfo=dt.timezone.utc)
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(present_a, "15m"), t0, t2, [_bar(present_a, 0)]
    )
    updated = durable_bar_cache.read_durable_coverages(backend, [present_a], "15m")
    entry = updated[present_a]
    assert entry is not None
    assert entry.fetched_end == t2


def test_same_second_rewrite_and_concurrent_invalidation(
    tmp_path: Path,
) -> None:
    """Same-second rewrites evict persisted index; concurrent writes skip cache poisoning."""
    durable_bar_cache._invalidate_durable_coverage_cache()
    backend = _CountingBackend(tmp_path)
    cid = "polymarket:sol-updown-15m-same-sec"
    series = SeriesId(cid, "15m")
    t0 = dt.datetime(2026, 7, 13, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(2026, 7, 13, 1, 0, tzinfo=dt.timezone.utc)
    t2 = dt.datetime(2026, 7, 13, 2, 0, tzinfo=dt.timezone.utc)

    durable_bar_cache.write_durable_bars(backend, series, t0, t1, [_bar(cid, 0)])
    # Populate the persisted _coverage_index_15m.json at t1.
    durable_bar_cache._invalidate_durable_coverage_cache()
    first = durable_bar_cache.read_durable_coverages(backend, [cid], "15m")[cid]
    assert first is not None and first.fetched_end == t1

    pointer_key = durable_bar_cache._coverage_key(cid, "15m")
    pointer_path = tmp_path / pointer_key
    mtime_before = pointer_path.stat().st_mtime

    # Rewrite in the same second (simulated via os.utime clamping mtime back to mtime_before).
    durable_bar_cache.write_durable_bars(backend, series, t0, t2, [_bar(cid, 0)])
    os.utime(pointer_path, (pointer_path.stat().st_atime, mtime_before))

    # Even in a fresh process reading only the persisted index + listing, t2 must be observed.
    durable_bar_cache._invalidate_durable_coverage_cache()
    refetched = durable_bar_cache.read_durable_coverages(backend, [cid], "15m")[cid]
    assert refetched is not None and refetched.fetched_end == t2

    # Active-flight invalidation guard: concurrent write mid-listing skips caching stale snapshot.
    t3 = dt.datetime(2026, 7, 13, 3, 0, tzinfo=dt.timezone.utc)

    class _ConcurrentWriteBackend(_CountingBackend):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self._triggered = False

        def list_entries(self, prefix: str) -> dict[str, float]:
            entries = super().list_entries(prefix)
            if not self._triggered and prefix.startswith(durable_bar_cache._DURABLE_PREFIX):
                self._triggered = True
                durable_bar_cache.write_durable_bars(self, series, t0, t3, [_bar(cid, 0)])
            return entries

    durable_bar_cache._invalidate_durable_coverage_cache()
    racy_backend = _ConcurrentWriteBackend(tmp_path)
    _ = durable_bar_cache.read_durable_coverages(racy_backend, [cid], "15m")
    # Next read must NOT hit a poisoned pre-write listing cache; it re-lists and sees t3.
    racy_backend.list_calls.clear()
    after = durable_bar_cache.read_durable_coverages(racy_backend, [cid], "15m")[cid]
    assert after is not None and after.fetched_end == t3
    assert len(racy_backend.list_calls) == 1


def test_read_durable_coverages_2880_contracts_avoids_broad_prefix_and_is_fast(
    tmp_path: Path,
) -> None:
    """1-month 15m prediction window (2880 contracts) uses tight prefix buckets."""
    import time

    durable_bar_cache._invalidate_durable_coverage_cache()
    backend = _CountingBackend(tmp_path)
    base_ts = 1761955200  # 2025-11-01T00:00:00Z
    contract_ids = [f"polymarket:sol-updown-15m-{base_ts + 900 * i}" for i in range(2880)]
    t0 = dt.datetime(2025, 11, 1, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(2025, 11, 1, 0, 15, tzinfo=dt.timezone.utc)

    # Seed a sample of durable 15m bars plus unrelated BTC/5s distractors.
    for cid in contract_ids[:20]:
        durable_bar_cache.write_durable_bars(backend, SeriesId(cid, "15m"), t0, t1, [_bar(cid, 0)])
    for j in range(100):
        distractor = f"polymarket:btc-updown-5s-{base_ts + 5 * j}"
        durable_bar_cache.write_durable_bars(
            backend, SeriesId(distractor, "5s"), t0, t1, [_bar(distractor, 0)]
        )

    durable_bar_cache._invalidate_durable_coverage_cache()
    backend.list_calls.clear()
    backend.exists_calls.clear()
    backend.reads.clear()

    started = time.perf_counter()
    res = durable_bar_cache.read_durable_coverages(backend, contract_ids, "15m")
    elapsed = time.perf_counter() - started

    assert elapsed < 3.0
    assert len(res) == 2880
    assert all(res[cid] is not None for cid in contract_ids[:20])
    assert all(res[cid] is None for cid in contract_ids[20:])
    assert backend.exists_calls == []
    assert 1 < len(backend.list_calls) <= 64
    assert all(
        p != f"{durable_bar_cache._DURABLE_PREFIX}/"
        and p != f"{durable_bar_cache._DURABLE_PREFIX}/polymarket_"
        and p != f"{durable_bar_cache._DURABLE_PREFIX}/polymarket_sol-updown-15m-"
        for p in backend.list_calls
    )


def test_read_durable_coverages_by_family_uses_public_index_and_invalidates_on_write(
    tmp_path: Path,
) -> None:
    """Coarse-family public API lists once per rolling family, honors prefetched index, and
    invalidates cleanly when durable bars are written or deleted."""
    durable_bar_cache.invalidate_durable_coverage_cache()
    backend = _CountingBackend(tmp_path)
    base_ts = 1761955200
    family_ids = [f"polymarket:sol-updown-15m-{base_ts + 900 * i}" for i in range(20)]
    non_family_id = "polymarket:custom-event-alpha"
    t0 = dt.datetime(2025, 11, 1, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(2025, 11, 1, 0, 15, tzinfo=dt.timezone.utc)
    t2 = dt.datetime(2025, 11, 1, 0, 30, tzinfo=dt.timezone.utc)

    for cid in [*family_ids[:18], non_family_id]:
        durable_bar_cache.write_durable_bars(backend, SeriesId(cid, "15m"), t0, t1, [_bar(cid, 0)])

    durable_bar_cache.invalidate_durable_coverage_cache()
    prefetched = durable_bar_cache.read_durable_coverage_index(backend, "15m")
    backend.list_calls.clear()
    backend.reads.clear()

    res = durable_bar_cache.read_durable_coverages_by_family(
        backend, [*family_ids, non_family_id], "15m", prefetched_index=prefetched
    )
    for cid in family_ids[:18]:
        entry = res[cid]
        assert entry is not None and entry.fetched_end == t1
    assert all(res[cid] is None for cid in family_ids[18:])
    non_family_entry = res[non_family_id]
    assert non_family_entry is not None and non_family_entry.fetched_end == t1
    expected_family_prefix = f"{durable_bar_cache._DURABLE_PREFIX}/polymarket_sol-updown-15m-"
    assert expected_family_prefix in backend.list_calls
    assert not any(k.endswith(".coverage.json") for k in backend.reads)

    # Second read within TTL hits the process family-listing cache (zero new family listings).
    backend.list_calls.clear()
    cached = durable_bar_cache.read_durable_coverages_by_family(
        backend, family_ids, "15m", prefetched_index=prefetched
    )
    assert cached[family_ids[0]] == res[family_ids[0]]
    assert backend.list_calls == []

    # Writing a new contract invalidates the family listing cache so the new entry is observed.
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(family_ids[18], "15m"), t0, t2, [_bar(family_ids[18], 0)]
    )
    backend.list_calls.clear()
    after_write = durable_bar_cache.read_durable_coverages_by_family(backend, family_ids, "15m")
    assert backend.list_calls == [expected_family_prefix]
    written_entry = after_write[family_ids[18]]
    assert written_entry is not None and written_entry.fetched_end == t2
