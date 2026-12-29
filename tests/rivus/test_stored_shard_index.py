"""A series' stored shard index: a later process reads it instead of the shards."""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import BAR_COMPACT_PREFIX, SourceShard, compact_bytes
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.series.identity import SeriesId

pd = pytest.importorskip("pandas")

_ID = "ashare_equity:000001.SZ"
_SERIES = SeriesId(_ID, "1d")
_EPOCH = 1


class _CountingBackend(LocalStorageBackend):
    def __init__(self, root: Path) -> None:
        super().__init__(root_dir=root)
        self.reads: list[str] = []

    def read_bytes(self, key: str) -> bytes:
        self.reads.append(key)
        return super().read_bytes(key)


def _key(year: int, month: int) -> str:
    return f"bar/consolidated/{_SERIES.shard_prefix}{year}{month:02d}_M.feather"


def _write(
    backend: LocalStorageBackend, year: int, month: int, *days: int, epoch: int = _EPOCH
) -> bytes:
    stamps = [datetime(year, month, day, tzinfo=timezone.utc) for day in days]
    bar = {column: [1.0] * len(days) for column in ("open", "high", "low", "close", "volume")}
    data = stamped_feather_bytes(pd.DataFrame({"timestamp": stamps, **bar}), epoch=epoch)
    backend.write_bytes(_key(year, month), data)
    return data


def _derive(backend: LocalStorageBackend, month: tuple[int, int] = (2024, 1)) -> tuple[object, ...]:
    """What the bar-coverage preflight derives."""
    with bar_provider.stored_shard_index(backend, _ID, "1d"):
        return (
            bar_provider._cold_store_covered_months(_ID, "1d", backend=backend),
            bar_provider._cold_store_oldest_ts(_ID, "1d", backend=backend),
            bar_provider._cold_store_newest_ts(_ID, "1d", backend=backend),
            bar_provider._shard_boundary_ts(_ID, "1d", month, want="min", backend=backend),
            bar_provider._shard_boundary_ts(_ID, "1d", month, want="max", backend=backend),
        )


def _new_process(
    backend: LocalStorageBackend, month: tuple[int, int] = (2024, 1)
) -> tuple[object, ...]:
    bar_provider._invalidate_cold_store_list_cache()
    return _derive(backend, month)


def _rewrite(root: Path, key: str) -> None:
    path = root / key
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))


def test_a_cold_process_reads_only_the_index_and_rewritten_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_: _EPOCH)
    backend = _CountingBackend(tmp_path)
    # Months before a gap, the shape compaction never covers.
    old = [_write(backend, 2001, month, 5, 20) for month in (3, 4)]
    for month in (1, 2, 3):
        _write(backend, 2024, month, 3, 25)
    sources = [
        SourceShard(
            Path(_key(2001, month)).name,
            backend.list_entries(_key(2001, month))[_key(2001, month)],
            data,
        )
        for month, data in zip((3, 4), old, strict=True)
    ]
    compacted = compact_bytes(sources)
    assert compacted is not None
    backend.write_bytes(
        f"{BAR_COMPACT_PREFIX}{_SERIES.shard_prefix}200103-200104_R.feather", compacted
    )
    index_key = f"bar/shard_index/v1/{_SERIES.slug}_1d.json"

    first = _new_process(backend)
    assert first[0] == ((2001, 3), (2001, 4), (2024, 1), (2024, 2), (2024, 3))
    assert first[3:] == (
        datetime(2024, 1, 3, tzinfo=timezone.utc),
        datetime(2024, 1, 25, tzinfo=timezone.utc),
    )

    backend.reads.clear()
    assert _new_process(backend) == first
    assert backend.reads == [index_key]
    assert _derive(backend) == first
    assert backend.reads == [index_key]
    # Memos another reader filled with epochs alone must not replace the stored bounds.
    bar_provider._invalidate_cold_store_list_cache()
    for key in backend.list_entries("bar/consolidated/"):
        bar_provider._shard_epoch(backend, key, _SERIES.slug, "1d")
    backend.reads.clear()
    assert _derive(backend) == first
    assert _new_process(backend) == first
    assert backend.reads == [index_key, index_key]
    # A month recorded by epoch only is read when its bounds are first asked for.
    assert _new_process(backend, (2001, 4))[4] == datetime(2001, 4, 20, tzinfo=timezone.utc)

    # A shard re-stamped with an older epoch is not read as its recorded one.
    _write(backend, 2024, 3, 3, epoch=0)
    _rewrite(tmp_path, _key(2024, 3))
    backend.reads.clear()
    changed = _new_process(backend)
    assert changed[0] == first[0][:-1]
    assert changed[2] == datetime(2024, 2, 25, tzinfo=timezone.utc)
    # February becomes the newest month, so its bounds are read for the first time.
    assert set(backend.reads) == {index_key, _key(2024, 2), _key(2024, 3)}


def test_consolidated_scopes_entries_and_summary_roundtrip(tmp_path: Path) -> None:
    """Bulk scope listing issues scoped per-series listings (never broad corpus prefixes)."""
    from datetime import date

    class _CountingListBackend(_CountingBackend):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.list_prefixes: list[str] = []

        def list_entries(self, prefix: str) -> dict[str, float]:
            self.list_prefixes.append(prefix)
            return super().list_entries(prefix)

    bar_provider._invalidate_cold_store_list_cache()
    backend = _CountingListBackend(tmp_path)
    s1 = SeriesId("us_equity:AAPL", "1d")
    s2 = SeriesId("us_equity:MSFT", "1d")
    k1 = f"bar/consolidated/{s1.shard_prefix}202401_M.feather"
    k2_epoch = f"bar/consolidated/{s2.shard_prefix}e2_202402_M.feather"
    data = stamped_feather_bytes(
        pd.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 2, tzinfo=timezone.utc)],
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [1.0],
                "volume": [1.0],
            }
        ),
        epoch=1,
    )
    backend.write_bytes(k1, data)
    backend.write_bytes(k2_epoch, data)

    # Distractor series must not leak into s1/s2 buckets.
    s3 = SeriesId("us_equity:AAPLX", "1d")
    backend.write_bytes(f"bar/consolidated/{s3.shard_prefix}202401_M.feather", data)

    buckets = bar_provider.consolidated_scopes_entries(
        backend,
        bar_provider._BAR_CONSOLIDATED_PREFIX,
        [(s1.slug, "1d"), (s2.slug, "1d")],
    )
    assert set(backend.list_prefixes) == {
        f"bar/consolidated/{s1.slug}_1d",
        f"bar/consolidated/{s2.slug}_1d",
    }
    assert list(buckets[(s1.slug, "1d")]) == [k1]
    assert list(buckets[(s2.slug, "1d")]) == [k2_epoch]

    # Subsequent per-series listing hits the seeded ProcessCache with zero extra list_entries calls.
    backend.list_prefixes.clear()
    assert list(bar_provider._listed_consolidated_shards(backend, s2.slug, "1d")) == [k2_epoch]
    assert backend.list_prefixes == []

    summary = bar_provider.ConsolidatedCoverageSummary(
        epoch=2,
        listing_digest=bar_provider.shard_listing_digest(buckets[(s2.slug, "1d")]),
        covered_months=((2024, 2),),
        bar_start=date(2024, 2, 1),
        bar_end=date(2024, 2, 29),
        first_bar=date(2024, 2, 1),
        last_bar=date(2024, 2, 29),
    )
    bar_provider.write_consolidated_summary(backend, "1d", {s2.coverage_key: summary})
    bar_provider._invalidate_cold_store_list_cache()
    loaded = bar_provider.read_consolidated_summary(backend, "1d")
    assert loaded == {s2.coverage_key: summary}


def test_consolidated_scopes_entries_avoids_broad_corpus_scan_and_respects_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-scope listings honor TTL, concurrent invalidation, and scale to 387 scopes < 2s."""
    import threading
    import time

    s1 = SeriesId("us_equity:AAPL", "1d")
    s2 = SeriesId("us_equity:MSFT", "1d")
    k1 = f"bar/consolidated/{s1.shard_prefix}202401_M.feather"
    k2 = f"bar/consolidated/{s2.shard_prefix}202401_M.feather"
    data = stamped_feather_bytes(
        pd.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 2, tzinfo=timezone.utc)],
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [1.0],
                "volume": [1.0],
            }
        ),
        epoch=1,
    )

    class _ListingBackend(LocalStorageBackend):
        def __init__(self, root: Path) -> None:
            super().__init__(root_dir=root)
            self._lock = threading.Lock()
            self.list_prefixes: list[str] = []
            self.invalidate_mid_list = False

        def list_entries(self, prefix: str) -> dict[str, float]:
            with self._lock:
                self.list_prefixes.append(prefix)
                trigger = self.invalidate_mid_list and prefix.endswith(f"{s1.slug}_1d")
                if trigger:
                    self.invalidate_mid_list = False
            entries = super().list_entries(prefix)
            if trigger:
                bar_provider._invalidate_cold_store_list_cache(s1)
            return entries

    backend = _ListingBackend(tmp_path)
    backend.write_bytes(k1, data)
    backend.write_bytes(k2, data)

    clock = 100.0
    monkeypatch.setattr(bar_provider.time, "monotonic", lambda: clock)
    bar_provider._invalidate_cold_store_list_cache()

    scopes = [(s1.slug, "1d"), (s2.slug, "1d")]
    bar_provider.consolidated_scopes_entries(backend, bar_provider._BAR_CONSOLIDATED_PREFIX, scopes)
    clock = 401.0
    backend.list_prefixes.clear()
    bar_provider.consolidated_scope_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, s2.slug, "1d"
    )
    assert backend.list_prefixes == [f"bar/consolidated/{s2.slug}_1d"]

    # An invalidation for s1 during listing prevents stale seeding of s1's scope cache.
    bar_provider._invalidate_cold_store_list_cache()
    backend.list_prefixes.clear()
    backend.invalidate_mid_list = True
    bar_provider.consolidated_scopes_entries(backend, bar_provider._BAR_CONSOLIDATED_PREFIX, scopes)
    backend.list_prefixes.clear()
    bar_provider.consolidated_scope_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, s1.slug, "1d"
    )
    assert backend.list_prefixes == [f"bar/consolidated/{s1.slug}_1d"]

    # Scale/latency check: 387 us_equity 1d scopes with broad corpus distractors never list
    # ``bar/consolidated/`` or ``bar/consolidated/us_equity_``.
    monkeypatch.setattr(bar_provider.time, "monotonic", time.monotonic)
    bar_provider._invalidate_cold_store_list_cache()
    equity_scopes = [(f"us_equity_SYM{i:03d}", "1d") for i in range(387)]
    for slug, freq in equity_scopes[:10]:
        backend.write_bytes(f"bar/consolidated/{slug}_{freq}_202401_M.feather", data)
    for i in range(200):
        backend.write_bytes(f"bar/consolidated/us_equity_DISTRACT{i:03d}_1m_202401_M.feather", data)
    backend.list_prefixes.clear()
    t0 = time.perf_counter()
    result = bar_provider.consolidated_scopes_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, equity_scopes
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert len(result) == 387
    assert 1 <= len(backend.list_prefixes) <= 32
    assert all(
        p != "bar/consolidated/" and p != "bar/consolidated/us_equity_"
        for p in backend.list_prefixes
    )

    # Warm hit serves from _cold_store_list_cache with zero extra list_entries calls in < 0.5s.
    backend.list_prefixes.clear()
    t1 = time.perf_counter()
    warm_result = bar_provider.consolidated_scopes_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, equity_scopes
    )
    warm_elapsed = time.perf_counter() - t1
    assert warm_elapsed < 0.5
    assert backend.list_prefixes == []
    assert warm_result == result


def test_consolidated_scopes_entries_buckets_mixed_equities_under_cap(
    tmp_path: Path,
) -> None:
    """Mixed A..Z, dotted/underscored, and multi-venue tickers stay <= 32 list calls."""
    import time

    class _CountingLocalBackend(LocalStorageBackend):
        def __init__(self, root_dir: Path) -> None:
            super().__init__(root_dir=root_dir)
            self.list_prefixes: list[str] = []

        def list_entries(self, prefix: str = "") -> dict[str, float]:
            self.list_prefixes.append(prefix)
            return super().list_entries(prefix)

    bar_provider._invalidate_cold_store_list_cache()
    backend = _CountingLocalBackend(tmp_path)
    df = pd.DataFrame(
        {
            "open_time": [1_700_000_000_000],
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
            "volume": [1.0],
        }
    )
    buf = io.BytesIO()
    df.to_feather(buf)
    data = buf.getvalue()

    tickers = [
        f"us_equity_{chr(65 + (i % 26))}{chr(65 + ((i // 26) % 26))}{i % 10}" for i in range(385)
    ] + ["us_equity_BRK_A", "us_equity_BRK_B"]
    mixed_scopes = [(slug, "1d") for slug in tickers] + [("ashare_equity_000001_SZ", "1d")]
    backend.write_bytes("bar/consolidated/us_equity_BRK_A_1d_202401_M.feather", data)
    backend.write_bytes("bar/consolidated/us_equity_BRK_B_1d_202401_M.feather", data)
    backend.write_bytes("bar/consolidated/ashare_equity_000001_SZ_1d_202401_M.feather", data)

    t2 = time.perf_counter()
    mixed_result = bar_provider.consolidated_scopes_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, mixed_scopes
    )
    assert time.perf_counter() - t2 < 2.0
    assert 1 <= len(backend.list_prefixes) <= 32
    assert all(
        p
        not in (
            "bar/consolidated/",
            "bar/consolidated/us_equity_",
            "bar/consolidated/ashare_equity_",
        )
        and not p.endswith("_")
        for p in backend.list_prefixes
    )
    assert list(mixed_result[("us_equity_BRK_A", "1d")]) == [
        "bar/consolidated/us_equity_BRK_A_1d_202401_M.feather"
    ]
    assert list(mixed_result[("us_equity_BRK_B", "1d")]) == [
        "bar/consolidated/us_equity_BRK_B_1d_202401_M.feather"
    ]
    assert list(mixed_result[("ashare_equity_000001_SZ", "1d")]) == [
        "bar/consolidated/ashare_equity_000001_SZ_1d_202401_M.feather"
    ]


def test_object_store_uses_exact_scope_prefixes_and_versioned_summary_dirty_markers(
    tmp_path: Path,
) -> None:
    """Object-store backends skip coarse bucketing and detect peer updates via version/dirty."""

    class _ObjectStoreBackend(LocalStorageBackend):
        prefers_prefix_bucketing: bool = False

        def __init__(self, root_dir: Path) -> None:
            super().__init__(root_dir=root_dir)
            self.list_prefixes: list[str] = []
            self.read_keys: list[str] = []

        def list_entries(self, prefix: str = "") -> dict[str, float]:
            self.list_prefixes.append(prefix)
            return super().list_entries(prefix)

        def read_bytes(self, key: str) -> bytes:
            self.read_keys.append(key)
            return super().read_bytes(key)

    bar_provider._invalidate_cold_store_list_cache()
    backend = _ObjectStoreBackend(tmp_path)
    scopes = [(f"us_equity_S{i:03d}", "1d") for i in range(20)]
    backend.write_bytes("bar/consolidated/us_equity_S000_1d_202401_M.feather", b"dummy")
    result = bar_provider.consolidated_scopes_entries(
        backend, bar_provider._BAR_CONSOLIDATED_PREFIX, scopes
    )
    assert len(backend.list_prefixes) == 20
    assert sorted(backend.list_prefixes) == sorted(
        f"bar/consolidated/{slug}_{freq}" for slug, freq in scopes
    )
    assert list(result[("us_equity_S000", "1d")]) == [
        "bar/consolidated/us_equity_S000_1d_202401_M.feather"
    ]

    # Versioned summary caches hit with zero read_bytes and reload when a peer writes a new version.
    from datetime import date

    s1 = SeriesId("us_equity:S000", "1d")
    s2 = SeriesId("us_equity:S001", "1d")
    entry1 = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d1",
        covered_months=((2024, 1),),
        bar_start=date(2024, 1, 2),
        bar_end=date(2024, 1, 31),
        first_bar=date(2024, 1, 2),
        last_bar=date(2024, 1, 31),
    )
    entry2 = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d2",
        covered_months=((2024, 2),),
        bar_start=date(2024, 2, 1),
        bar_end=date(2024, 2, 29),
        first_bar=date(2024, 2, 1),
        last_bar=date(2024, 2, 29),
    )
    bar_provider.write_consolidated_summary(backend, "1d", {s1.coverage_key: entry1})
    backend.read_keys.clear()
    assert bar_provider.read_consolidated_summary(backend, "1d") == {s1.coverage_key: entry1}
    assert backend.read_keys == []

    # Peer replica writes an updated summary directly to disk, changing its version token.
    bar_provider._invalidate_cold_store_list_cache()
    peer_summary = bar_provider._encode_summary_payload(
        {s1.coverage_key: entry1, s2.coverage_key: entry2}
    )
    bar_provider._shard_summary_cache[(type(backend).__name__, backend.locator, "1d")] = (
        "stale-version",
        {s1.coverage_key: entry1},
    )
    backend.write_bytes("bar/shard_index/v1/_summary_1d.json", peer_summary)
    backend.read_keys.clear()
    refreshed = bar_provider.read_consolidated_summary(backend, "1d")
    assert refreshed == {s1.coverage_key: entry1, s2.coverage_key: entry2}
    assert backend.read_keys == ["bar/shard_index/v1/_summary_1d.json"]

    # Consumed dirty marker removal leaves markers written concurrently intact.
    bar_provider.mark_consolidated_summary_dirty(backend, s1)
    first_pass = bar_provider.list_dirty_consolidated_scopes(backend, "1d")
    assert list(first_pass) == [s1.slug]
    bar_provider.mark_consolidated_summary_dirty(backend, s1)
    bar_provider.clear_dirty_consolidated_markers(backend, first_pass[s1.slug])
    remaining = bar_provider.list_dirty_consolidated_scopes(backend, "1d")
    assert len(remaining[s1.slug]) == 1
    bar_provider.clear_dirty_consolidated_markers(backend, remaining[s1.slug])
    assert bar_provider.list_dirty_consolidated_scopes(backend, "1d") == {}


def test_summary_cas_exact_etag_avoids_stat_toctou_and_handles_corrupt_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CAS commits cache the write ETag without post-write stat; corrupt payloads recover."""
    from datetime import date

    from rivus.core.infra.storage.base import (
        RangeReadBackend,
        RangeReadStat,
        StorageWriteConflictError,
    )

    class _CasRangeBackend(LocalStorageBackend, RangeReadBackend):
        prefers_prefix_bucketing: bool = False

        def __init__(self, root_dir: Path) -> None:
            super().__init__(root_dir=root_dir)
            self._etags: dict[str, str] = {}
            self.etag_seq = 0
            self.stat_calls = 0
            self.read_version_calls = 0
            self.fail_cas = False

        def range_reader(self) -> RangeReadBackend:
            return self

        def _bump_etag(self, key: str) -> str:
            self.etag_seq += 1
            etag = f"etag-{self.etag_seq}"
            self._etags[key] = etag
            return etag

        def write_bytes(self, key: str, data: bytes) -> None:
            super().write_bytes(key, data)
            self._bump_etag(key)

        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            from rivus.core.infra.storage.base import ABSENT_VERSION

            if self.fail_cas:
                raise StorageWriteConflictError(f"injected conflict on {key}")
            current = self._etags.get(key, ABSENT_VERSION)
            if current != expected_version:
                raise StorageWriteConflictError(
                    f"etag mismatch on {key}: {expected_version!r} != {current!r}"
                )
            super().write_bytes(key, data)
            return self._bump_etag(key)

        def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
            self.read_version_calls += 1
            data = self.read_bytes(key)
            return data, self._etags[key]

        def stat(self, key: str) -> RangeReadStat:
            self.stat_calls += 1
            p = self._resolve_key(key)
            if not p.exists():
                raise FileNotFoundError(key)
            return RangeReadStat(size=p.stat().st_size, version=self._etags[key])

        def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
            return self.read_bytes(key)[offset : offset + length]

    monkeypatch.setattr(bar_provider, "_sleep_summary_cas_conflict", lambda _attempt: None)
    bar_provider._invalidate_cold_store_list_cache()
    backend = _CasRangeBackend(tmp_path)
    s1 = SeriesId("us_equity:AAPL", "1d")
    s2 = SeriesId("us_equity:MSFT", "1d")
    entry1 = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d1",
        covered_months=((2025, 1),),
        bar_start=date(2025, 1, 2),
        bar_end=date(2025, 1, 31),
        first_bar=date(2025, 1, 2),
        last_bar=date(2025, 1, 31),
    )
    entry2 = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d2",
        covered_months=((2025, 2),),
        bar_start=date(2025, 2, 3),
        bar_end=date(2025, 2, 28),
        first_bar=date(2025, 2, 3),
        last_bar=date(2025, 2, 28),
    )

    assert bar_provider.write_consolidated_summary(backend, "1d", {s1.coverage_key: entry1}) is True
    assert backend.stat_calls == 0

    # Unchanged ETag hits _shard_summary_cache via stat() without calling read_bytes_with_version.
    backend.read_version_calls = 0
    assert bar_provider.read_consolidated_summary(backend, "1d") == {s1.coverage_key: entry1}
    assert backend.stat_calls == 1
    assert backend.read_version_calls == 0

    # CAS contention past max_attempts returns False cleanly without poisoning the summary cache.
    backend.fail_cas = True
    assert (
        bar_provider.write_consolidated_summary(backend, "1d", {s2.coverage_key: entry2}) is False
    )
    assert bar_provider.read_consolidated_summary(backend, "1d") == {s1.coverage_key: entry1}
    backend.fail_cas = False

    # Corrupt/truncated JSON on disk recovers cleanly to {} and rebuilds on next write.
    for bad_payload in (
        b"{truncated",
        b"null",
        b'{"version": 2}',
        b'{"version": 99, "entries": {}}',
        b"\xff\xfe",
    ):
        bar_provider._invalidate_cold_store_list_cache()
        backend.write_bytes("bar/shard_index/v1/_summary_1d.json", bad_payload)
        assert bar_provider.read_consolidated_summary(backend, "1d") == {}
    assert bar_provider.write_consolidated_summary(backend, "1d", {s2.coverage_key: entry2}) is True
    bar_provider._invalidate_cold_store_list_cache()
    assert bar_provider.read_consolidated_summary(backend, "1d") == {s2.coverage_key: entry2}


def test_summary_v2_run_encoding_shrinks_payload_and_decodes_v1_and_v2() -> None:
    """Compact v2 month-run encoding shrinks 20-year multi-hundred-symbol summaries by >10x
    while round-tripping exact months/tail metadata and still decoding legacy v1 payloads."""
    import json
    from datetime import date

    months_20y = tuple((y, m) for y in range(2006, 2026) for m in range(1, 13))
    entries = {
        f"us_equity_S{i:03d}_1d": bar_provider.ConsolidatedCoverageSummary(
            epoch=1,
            listing_digest=f"digest_{i:03d}",
            covered_months=months_20y,
            bar_start=date(2006, 1, 3),
            bar_end=date(2025, 12, 31),
            first_bar=date(2006, 1, 3),
            last_bar=date(2025, 12, 31),
            newest_key=f"bar/consolidated/us_equity_S{i:03d}_1d_202512_M.feather",
            settled_digest=f"settled_{i:03d}",
            settled_months=months_20y[:-1],
        )
        for i in range(400)
    }
    v2_bytes = bar_provider._encode_summary_payload(entries)
    v1_bytes = json.dumps(
        {
            "version": 1,
            "entries": {
                k: [
                    s.epoch,
                    s.listing_digest,
                    [[y, m] for y, m in s.covered_months],
                    s.bar_start.isoformat(),
                    s.bar_end.isoformat(),
                    s.first_bar.isoformat(),
                    s.last_bar.isoformat(),
                ]
                for k, s in entries.items()
            },
        }
    ).encode("utf-8")

    # v2 is >10x smaller than legacy v1 (avoiding 3+ MB blob reads and Gen-2 GC stalls).
    assert len(v2_bytes) * 10 < len(v1_bytes)
    assert bar_provider._decode_summary_payload(v2_bytes) == entries

    decoded_v1 = bar_provider._decode_summary_payload(v1_bytes)
    assert len(decoded_v1) == 400
    sample_v1 = decoded_v1["us_equity_S000_1d"]
    assert sample_v1.covered_months == months_20y
    assert sample_v1.newest_key is None
    assert sample_v1.settled_digest is None
    assert sample_v1.settled_months is None

    # Invalid month-run bounds decode cleanly as corrupt payload ({}).
    bad_runs = json.dumps(
        {
            "version": 2,
            "entries": {
                "us_equity_S000_1d": [
                    1,
                    "d",
                    [[2025, 13, 2025, 13]],
                    "2025-01-02",
                    "2025-01-31",
                    "2025-01-02",
                    "2025-01-31",
                ]
            },
        }
    ).encode("utf-8")
    assert bar_provider._decode_summary_payload(bad_runs) == {}


class _CountingLocalBackend(LocalStorageBackend):
    def __init__(self, root: Path) -> None:
        super().__init__(root_dir=root)
        self.root = root
        self.read_keys: list[str] = []

    def read_bytes(self, key: str) -> bytes:
        self.read_keys.append(key)
        return super().read_bytes(key)


def _make_feather_shard_bytes(days: list[datetime], epoch: int = 1) -> bytes:
    import io

    import pyarrow as pa
    import pyarrow.feather as pf

    from rivus.core.market_data.bars.timestamp_convention import (
        BAR_TIMESTAMP_CONVENTION_VERSION,
        CONVENTION_METADATA_KEY,
        SERIES_EPOCH_METADATA_KEY,
    )

    table = pa.table(
        {
            "timestamp": pa.array(days, type=pa.timestamp("us", tz="UTC")),
            "open": pa.array([10.0] * len(days), type=pa.float64()),
            "high": pa.array([11.0] * len(days), type=pa.float64()),
            "low": pa.array([9.0] * len(days), type=pa.float64()),
            "close": pa.array([10.5] * len(days), type=pa.float64()),
            "volume": pa.array([100.0] * len(days), type=pa.float64()),
        }
    ).replace_schema_metadata(
        {
            CONVENTION_METADATA_KEY: BAR_TIMESTAMP_CONVENTION_VERSION.encode(),
            SERIES_EPOCH_METADATA_KEY: str(epoch).encode(),
        }
    )
    buf = io.BytesIO()
    pf.write_feather(table, buf)
    return buf.getvalue()


def test_incremental_tail_summary_refreshes_topup_and_rollover_in_one_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Daily tail top-up and month rollover refresh from 1 tail-shard read; unsafe mutations
    return None so callers fall back to full derivation."""
    import os
    from datetime import date, datetime, timezone

    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)
    backend = _CountingLocalBackend(tmp_path)
    iid, freq = "us_equity:AAPL", "1d"
    prefix = "bar/consolidated/us_equity_AAPL_1d_"
    for month in range(1, 5):
        backend.write_bytes(
            f"{prefix}2025{month:02d}_M.feather",
            _make_feather_shard_bytes(
                [
                    datetime(2025, month, 2, tzinfo=timezone.utc),
                    datetime(2025, month, 20, tzinfo=timezone.utc),
                ]
            ),
        )
    listed = bar_provider._listed_consolidated_shards(backend, "us_equity_AAPL", freq)
    covered = ((2025, 1), (2025, 2), (2025, 3), (2025, 4))
    newest_key, settled_digest, settled_months = bar_provider.summary_tail_metadata(
        listed, iid, freq, covered
    )
    baseline = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest=bar_provider.shard_listing_digest(listed),
        covered_months=covered,
        bar_start=date(2025, 1, 2),
        bar_end=date(2025, 4, 20),
        first_bar=date(2025, 1, 2),
        last_bar=date(2025, 4, 20),
        newest_key=newest_key,
        settled_digest=settled_digest,
        settled_months=settled_months,
    )

    # Case A: Daily top-up rewrites only 2025-04 shard with 2025-04-28 bar.
    tail_path = tmp_path / f"{prefix}202504_M.feather"
    backend.write_bytes(
        f"{prefix}202504_M.feather",
        _make_feather_shard_bytes(
            [datetime(2025, 4, 2, tzinfo=timezone.utc), datetime(2025, 4, 28, tzinfo=timezone.utc)]
        ),
    )
    os.utime(tail_path, (tail_path.stat().st_atime + 10, tail_path.stat().st_mtime + 10))
    bar_provider._invalidate_cold_store_list_cache()
    listed_topup = bar_provider._listed_consolidated_shards(backend, "us_equity_AAPL", freq)
    backend.read_keys.clear()
    updated = bar_provider.incremental_tail_summary(backend, iid, freq, listed_topup, baseline)
    assert updated is not None
    assert backend.read_keys == [f"{prefix}202504_M.feather"]
    assert (updated.first_bar, updated.last_bar, updated.bar_end, updated.covered_months) == (
        date(2025, 1, 2),
        date(2025, 4, 28),
        date(2025, 4, 28),
        covered,
    )

    # Case B: Month rollover appends brand-new 2025-05 shard while prior shards stay unchanged.
    backend.write_bytes(
        f"{prefix}202505_M.feather",
        _make_feather_shard_bytes(
            [datetime(2025, 5, 1, tzinfo=timezone.utc), datetime(2025, 5, 15, tzinfo=timezone.utc)]
        ),
    )
    bar_provider._invalidate_cold_store_list_cache()
    listed_rollover = bar_provider._listed_consolidated_shards(backend, "us_equity_AAPL", freq)
    backend.read_keys.clear()
    rolled = bar_provider.incremental_tail_summary(backend, iid, freq, listed_rollover, updated)
    assert rolled is not None
    assert backend.read_keys == [f"{prefix}202505_M.feather"]
    assert (rolled.first_bar, rolled.last_bar, rolled.covered_months) == (
        date(2025, 1, 2),
        date(2025, 5, 15),
        (*covered, (2025, 5)),
    )

    # Case C & D: Stale-epoch tail or interior shard mutation returns None (fail-closed fallback).
    stale_path = tmp_path / f"{prefix}202505_M.feather"
    backend.write_bytes(
        f"{prefix}202505_M.feather",
        _make_feather_shard_bytes([datetime(2025, 5, 1, tzinfo=timezone.utc)], epoch=0),
    )
    os.utime(stale_path, (stale_path.stat().st_atime + 20, stale_path.stat().st_mtime + 20))
    bar_provider._invalidate_cold_store_list_cache()
    listed_stale = bar_provider._listed_consolidated_shards(backend, "us_equity_AAPL", freq)
    assert bar_provider.incremental_tail_summary(backend, iid, freq, listed_stale, rolled) is None

    interior_path = tmp_path / f"{prefix}202502_M.feather"
    os.utime(
        interior_path, (interior_path.stat().st_atime + 20, interior_path.stat().st_mtime + 20)
    )
    bar_provider._invalidate_cold_store_list_cache()
    listed_mutated = bar_provider._listed_consolidated_shards(backend, "us_equity_AAPL", freq)
    assert bar_provider.incremental_tail_summary(backend, iid, freq, listed_mutated, rolled) is None


def _full_derive_coverage(backend: LocalStorageBackend, iid: str, freq: str) -> tuple[object, ...]:
    bar_provider._invalidate_cold_store_list_cache()
    with bar_provider.stored_shard_index(backend, iid, freq):
        covered_months = bar_provider._cold_store_covered_months(iid, freq, backend=backend)
        runs = bar_provider._covered_month_runs(covered_months)
        first_bar = bar_provider._cold_store_oldest_ts(iid, freq, backend=backend).date()
        last_bar = bar_provider._cold_store_newest_ts(iid, freq, backend=backend).date()
        bar_start = (
            first_bar
            if len(runs) == 1
            else bar_provider._shard_boundary_ts(
                iid, freq, runs[-1][0], want="min", backend=backend
            ).date()
        )
    return first_bar, last_bar, bar_start, last_bar, covered_months


def _baseline_summary_from_full_derive(
    backend: LocalStorageBackend, iid: str, slug: str, freq: str
) -> bar_provider.ConsolidatedCoverageSummary:
    from datetime import date

    listed = bar_provider._listed_consolidated_shards(backend, slug, freq)
    first_bar, last_bar, bar_start, bar_end, covered_months = _full_derive_coverage(
        backend, iid, freq
    )
    assert isinstance(first_bar, date) and isinstance(last_bar, date)
    assert isinstance(bar_start, date) and isinstance(bar_end, date)
    assert isinstance(covered_months, tuple)
    newest_key, settled_digest, settled_months = bar_provider.summary_tail_metadata(
        listed, iid, freq, covered_months
    )
    return bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest=bar_provider.shard_listing_digest(listed),
        covered_months=covered_months,
        bar_start=bar_start,
        bar_end=bar_end,
        first_bar=first_bar,
        last_bar=last_bar,
        newest_key=newest_key,
        settled_digest=settled_digest,
        settled_months=settled_months,
    )


def _rewrite_tail_and_refresh(
    backend: _CountingLocalBackend,
    series: SeriesId,
    tail_key: str,
    days: list[datetime],
    cached: bar_provider.ConsolidatedCoverageSummary,
) -> bar_provider.ConsolidatedCoverageSummary | None:
    tail_path = backend.root / tail_key
    prev_mtime = tail_path.stat().st_mtime
    backend.write_bytes(tail_key, _make_feather_shard_bytes(days))
    st = tail_path.stat()
    next_mtime = max(st.st_mtime, prev_mtime) + 10
    os.utime(tail_path, (st.st_atime + 10, next_mtime))
    bar_provider._invalidate_cold_store_list_cache()
    listed = bar_provider._listed_consolidated_shards(backend, series.slug, series.frequency)
    backend.read_keys.clear()
    return bar_provider.incremental_tail_summary(
        backend, series.instrument_id, series.frequency, listed, cached
    )


def test_incremental_tail_summary_gapped_tail_inplace_mutation_matches_full_derive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-place mutation of a tail shard that starts the latest run after a gap refreshes
    bar_start from the rewritten tail (earlier/later first bar) and fails closed when a
    multi-month tail loses bars in that run's start month."""
    from datetime import date

    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)
    backend = _CountingLocalBackend(tmp_path)
    series = SeriesId("us_equity:GAP", "1d")
    prefix = f"bar/consolidated/{series.shard_prefix}"

    for month in (1, 2):
        backend.write_bytes(
            f"{prefix}2025{month:02d}_M.feather",
            _make_feather_shard_bytes(
                [
                    datetime(2025, month, 2, tzinfo=timezone.utc),
                    datetime(2025, month, 20, tzinfo=timezone.utc),
                ]
            ),
        )
    tail_key = f"{prefix}202504_M.feather"
    backend.write_bytes(
        tail_key,
        _make_feather_shard_bytes(
            [datetime(2025, 4, 10, tzinfo=timezone.utc), datetime(2025, 4, 15, tzinfo=timezone.utc)]
        ),
    )
    baseline = _baseline_summary_from_full_derive(
        backend, series.instrument_id, series.slug, series.frequency
    )
    assert baseline.bar_start == date(2025, 4, 10)

    earlier = _rewrite_tail_and_refresh(
        backend,
        series,
        tail_key,
        [datetime(2025, 4, 1, tzinfo=timezone.utc), datetime(2025, 4, 25, tzinfo=timezone.utc)],
        baseline,
    )
    assert earlier is not None
    assert backend.read_keys == [tail_key]
    assert earlier.bar_start == date(2025, 4, 1)
    assert (
        earlier.first_bar,
        earlier.last_bar,
        earlier.bar_start,
        earlier.bar_end,
        earlier.covered_months,
    ) == _full_derive_coverage(backend, series.instrument_id, series.frequency)

    later = _rewrite_tail_and_refresh(
        backend,
        series,
        tail_key,
        [datetime(2025, 4, 14, tzinfo=timezone.utc), datetime(2025, 4, 25, tzinfo=timezone.utc)],
        earlier,
    )
    assert later is not None
    assert backend.read_keys == [tail_key]
    assert later.bar_start == date(2025, 4, 14)
    assert (
        later.first_bar,
        later.last_bar,
        later.bar_start,
        later.bar_end,
        later.covered_months,
    ) == _full_derive_coverage(backend, series.instrument_id, series.frequency)

    yearly_series = SeriesId("us_equity:GAPYR", "1d")
    yearly_prefix = f"bar/consolidated/{yearly_series.shard_prefix}"
    backend.write_bytes(
        f"{yearly_prefix}202301_M.feather",
        _make_feather_shard_bytes(
            [datetime(2023, 1, 3, tzinfo=timezone.utc), datetime(2023, 1, 20, tzinfo=timezone.utc)]
        ),
    )
    yearly_tail_key = f"{yearly_prefix}2025_Y.feather"
    backend.write_bytes(
        yearly_tail_key,
        _make_feather_shard_bytes(
            [datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 2, 18, tzinfo=timezone.utc)]
        ),
    )
    yearly_baseline = _baseline_summary_from_full_derive(
        backend, yearly_series.instrument_id, yearly_series.slug, yearly_series.frequency
    )
    assert (
        _rewrite_tail_and_refresh(
            backend,
            yearly_series,
            yearly_tail_key,
            [
                datetime(2025, 2, 10, tzinfo=timezone.utc),
                datetime(2025, 2, 25, tzinfo=timezone.utc),
            ],
            yearly_baseline,
        )
        is None
    )
    with pytest.raises(RuntimeError):
        _full_derive_coverage(backend, yearly_series.instrument_id, yearly_series.frequency)
