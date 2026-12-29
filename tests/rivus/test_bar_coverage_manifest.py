"""Regression tests for ingestion-updated bar-coverage manifests, CAS race safety, and
same-second cache invalidation across consolidated, Polymarket durable, sports, and NBA bars."""

from __future__ import annotations

import datetime as dt
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.universe_bar_extent import stored_bar_extent
from rivus.adapters.polymarket.market_data import durable_bar_cache
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    RangeReadBackend,
    RangeReadStat,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.client import Bar
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.prediction_markets.discovery.types import BarExtent, BarGap
from rivus.core.prediction_markets.game_market.bar_manifest import (
    GameBarManifestKind,
    batch_game_bar_manifest_updates,
    invalidate_game_bar_manifest_cache,
    read_game_bar_keys,
    record_game_bar_keys,
    remove_game_bar_keys,
    seed_game_bar_manifest,
)

pd: Any = pytest.importorskip("pandas")

_UTC = dt.timezone.utc


class _TrackingLocalBackend(LocalStorageBackend):
    def __init__(self, root: Path) -> None:
        super().__init__(root_dir=root)
        self.list_prefixes: list[str] = []
        self.read_keys: list[str] = []
        self.exists_keys: list[str] = []

    def list_entries(self, prefix: str) -> dict[str, float]:
        self.list_prefixes.append(prefix)
        return super().list_entries(prefix)

    def read_bytes(self, key: str) -> bytes:
        self.read_keys.append(key)
        return super().read_bytes(key)

    def exists(self, key: str) -> bool:
        self.exists_keys.append(key)
        return super().exists(key)


def _feather_bytes(days: list[tuple[int, int, int]], *, epoch: int = 1) -> bytes:
    frame = pd.DataFrame(
        [
            {
                "timestamp": dt.datetime(y, m, d, 0, tzinfo=_UTC),
                "open": 10.0,
                "high": 11.0,
                "low": 9.5,
                "close": 10.5,
                "volume": 100.0,
            }
            for y, m, d in days
        ]
    )
    return stamped_feather_bytes(frame, epoch=epoch)


def _durable_bar(instrument_id: str, ts: dt.datetime) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        open=0.5,
        high=0.6,
        low=0.4,
        close=0.55,
        volume=10.0,
    )


def test_consolidated_write_updates_manifest_directly_and_invalidates_same_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing shards via ``_on_cold_shards_written`` and ``batch_consolidated_summary_updates``
    updates ``_summary_1d.json`` directly with zero dirty markers and zero stale same-second reads.
    """
    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)
    backend = _TrackingLocalBackend(tmp_path)

    # Seed empty manifest at 1d, query with reused client -> empty.
    bar_provider.seed_consolidated_summary_manifest(backend, frequencies=("1d",))
    initial = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert initial.complete is True
    assert initial.entries == {}

    # Ingest two series inside a batch context (coalesced into 1 CAS commit) within the same second.
    s1 = SeriesId("us_equity:AAPL", "1d")
    s2 = SeriesId("ashare_equity:000001.SZ", "1d")
    with bar_provider.batch_consolidated_summary_updates(backend, chunk_size=10):
        backend.write_bytes(
            f"bar/consolidated/{s1.shard_prefix}202501_M.feather",
            _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
        )
        bar_provider._on_cold_shards_written(backend, s1)
        backend.write_bytes(
            f"bar/consolidated/{s2.shard_prefix}202502_M.feather",
            _feather_bytes([(2025, 2, 3), (2025, 2, 28)]),
        )
        bar_provider._on_cold_shards_written(backend, s2)

    # Re-query with the SAME reused backend/process: 0 directory listings, both series present.
    backend.list_prefixes.clear()
    backend.read_keys.clear()
    after = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert backend.list_prefixes == []
    assert after.complete is True
    assert after.dirty == {}
    assert set(after.entries) == {s1.coverage_key, s2.coverage_key}
    assert after.entries[s1.coverage_key].last_bar == dt.date(2025, 1, 31)
    assert after.entries[s2.coverage_key].first_bar == dt.date(2025, 2, 3)

    # Incremental tail top-up updates manifest directly in 1 shard read; reader does 0 listings.
    backend.write_bytes(
        f"bar/consolidated/{s1.shard_prefix}202502_M.feather",
        _feather_bytes([(2025, 2, 3), (2025, 2, 27)]),
    )
    bar_provider._on_cold_shards_written(backend, s1)
    backend.list_prefixes.clear()
    after_topup = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert backend.list_prefixes == []
    assert after_topup.entries[s1.coverage_key].last_bar == dt.date(2025, 2, 27)
    assert after_topup.entries[s1.coverage_key].covered_months == ((2025, 1), (2025, 2))


def test_manifest_monotonic_merge_guards_absent_and_dirty_token_races(
    tmp_path: Path,
) -> None:
    """Monotonic CAS merge prevents cold-start absent bootstrap from hiding a concurrent write
    and prevents a slower reader from clearing a newer dirty token."""
    bar_provider._invalidate_cold_store_list_cache()
    backend = _TrackingLocalBackend(tmp_path)
    s1 = SeriesId("us_equity:AAPL", "1d")
    summary_v1 = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d1",
        covered_months=((2025, 1),),
        bar_start=dt.date(2025, 1, 2),
        bar_end=dt.date(2025, 1, 31),
        first_bar=dt.date(2025, 1, 2),
        last_bar=dt.date(2025, 1, 31),
    )

    # Writer commits s1 first; slower cold-start reader attempts to record s1 in absent.
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(updates={s1.coverage_key: summary_v1}),
    )
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(
            add_absent=(s1.coverage_key, "us_equity_EMPTY_1d"),
            bootstrap_entries_only=True,
        ),
    )
    m1 = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert s1.coverage_key in m1.entries
    assert s1.coverage_key not in m1.absent
    assert "us_equity_EMPTY_1d" in m1.absent

    # Dirty token race: writer marks tok1, reader observes tok1, writer marks tok2 before reader
    # commits clear_dirty={s1: tok1} -> tok2 MUST survive.
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(mark_dirty={s1.coverage_key: "tok1"}),
    )
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(mark_dirty={s1.coverage_key: "tok2"}),
    )
    summary_stale = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="stale",
        covered_months=((2025, 1),),
        bar_start=dt.date(2025, 1, 2),
        bar_end=dt.date(2025, 1, 15),
        first_bar=dt.date(2025, 1, 2),
        last_bar=dt.date(2025, 1, 15),
    )
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(
            updates={s1.coverage_key: summary_stale},
            clear_dirty={s1.coverage_key: "tok1"},
            bootstrap_entries_only=True,
        ),
    )
    m2 = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert m2.dirty.get(s1.coverage_key) == "tok2"
    assert m2.entries[s1.coverage_key].bar_end == dt.date(2025, 1, 31)


def test_dirty_overflow_cas_clear_preserves_concurrent_overflow_activation(
    tmp_path: Path,
) -> None:
    """A concurrent overflow writer bumping ``_dirty_overflow_1d.json`` causes CAS clear to
    return False and leave the sentinel active."""

    class _CasRangeBackend(LocalStorageBackend, RangeReadBackend):
        def __init__(self, root: Path) -> None:
            super().__init__(root_dir=root)
            self._etags: dict[str, str] = {}
            self._seq = 0

        def range_reader(self) -> RangeReadBackend:
            return self

        def _bump(self, key: str) -> str:
            self._seq += 1
            etag = f"e-{self._seq}"
            self._etags[key] = etag
            return etag

        def write_bytes(self, key: str, data: bytes) -> None:
            super().write_bytes(key, data)
            self._bump(key)

        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            cur = self._etags.get(key, ABSENT_VERSION)
            if cur != expected_version:
                raise StorageWriteConflictError(f"conflict on {key}")
            super().write_bytes(key, data)
            return self._bump(key)

        def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
            return self.read_bytes(key), self._etags[key]

        def stat(self, key: str) -> RangeReadStat:
            p = self._resolve_key(key)
            if not p.exists():
                raise FileNotFoundError(key)
            return RangeReadStat(size=p.stat().st_size, version=self._etags[key])

        def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
            return self.read_bytes(key)[offset : offset + length]

    bar_provider._invalidate_cold_store_list_cache()
    backend = _CasRangeBackend(tmp_path)
    from rivus.core.market_data.bars import shard_index

    shard_index._write_dirty_overflow(backend, "1d", "us_equity_AAPL")
    active, version = shard_index.read_dirty_overflow_state(backend, "1d")
    assert active is True and version is not None

    # Drain the marker, then simulate a concurrent overflow write bumping the sentinel ETag.
    markers = list(backend.list_entries(shard_index.dirty_summary_prefix("1d")))
    shard_index.clear_dirty_consolidated_markers(backend, markers)
    backend.write_bytes(shard_index.dirty_overflow_key("1d"), b'{"active":true,"nonce":"new"}')

    assert shard_index.clear_dirty_overflow_if_empty(backend, "1d", version) is False
    still_active, fresh_version = shard_index.read_dirty_overflow_state(backend, "1d")
    assert still_active is True
    assert shard_index.clear_dirty_overflow_if_empty(backend, "1d", fresh_version) is True
    final_active, _ = shard_index.read_dirty_overflow_state(backend, "1d")
    assert final_active is False


def test_durable_v2_complete_index_serves_zero_listings_and_invalidates_on_write_and_delete(
    tmp_path: Path,
) -> None:
    """Once seeded (``complete=True``), durable coverage lookups do 0 directory listings across
    cold and reused clients, and reflect writes and deletes immediately."""
    durable_bar_cache.invalidate_durable_coverage_cache()
    backend = _TrackingLocalBackend(tmp_path)
    base_ts = 1761955200
    cids = [f"polymarket:sol-updown-15m-{base_ts + 900 * i}" for i in range(20)]
    t0 = dt.datetime(2025, 11, 1, 0, 0, tzinfo=_UTC)
    t1 = dt.datetime(2025, 11, 1, 0, 15, tzinfo=_UTC)
    t2 = dt.datetime(2025, 11, 1, 0, 30, tzinfo=_UTC)

    # Seed empty store -> complete=True.
    seeded = durable_bar_cache.seed_durable_coverage_index(backend, "15m")
    assert seeded.complete is True
    assert seeded.entries == {}

    # Query empty with reused client -> 0 listings, all None.
    backend.list_prefixes.clear()
    empty_res = durable_bar_cache.read_durable_coverages_by_family(backend, cids, "15m")
    assert all(v is None for v in empty_res.values())
    assert backend.list_prefixes == []

    # Ingest first contract via write_durable_bars -> immediately visible on same reused client
    # AND on a cold replica with 0 list_entries and 0 exists calls.
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(cids[0], "15m"), t0, t1, [_durable_bar(cids[0], t0)]
    )
    backend.list_prefixes.clear()
    backend.exists_keys.clear()
    backend.read_keys.clear()
    after_write = durable_bar_cache.read_durable_coverages_by_family(backend, cids, "15m")
    first_cov = after_write[cids[0]]
    assert first_cov is not None
    assert first_cov.fetched_end == t1
    assert after_write[cids[1]] is None
    assert backend.list_prefixes == []
    assert backend.exists_keys == []
    assert (
        durable_bar_cache.read_durable_coverage_from_index(backend, cids[0], "15m")
        == (after_write[cids[0]])
    )

    # Update same contract within the same second + verify cold replica sees t2 with 0 listings.
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(cids[0], "15m"), t0, t2, [_durable_bar(cids[0], t0)]
    )
    durable_bar_cache.invalidate_durable_coverage_cache()
    backend.list_prefixes.clear()
    after_update = durable_bar_cache.read_durable_coverages(backend, [cids[0], cids[1]], "15m")
    updated_cov = after_update[cids[0]]
    assert updated_cov is not None
    assert updated_cov.fetched_end == t2
    assert backend.list_prefixes == []

    # Delete removes from index atomically.
    durable_bar_cache.delete_durable_coverage(backend, cids[0], "15m")
    backend.list_prefixes.clear()
    after_delete = durable_bar_cache.read_durable_coverages_by_family(backend, [cids[0]], "15m")
    assert after_delete[cids[0]] is None
    assert backend.list_prefixes == []


def test_game_bar_manifests_cold_bootstrap_batch_write_delete_and_zero_listings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sports and NBA game-bar manifests bootstrap pre-existing files once, update atomically
    on write/delete, and serve ``stored_bar_extent`` with zero directory scans."""
    invalidate_game_bar_manifest_cache()
    backend = _TrackingLocalBackend(tmp_path)

    # Pre-existing bar file on disk before manifest exists (cold-start safety).
    preexisting_nba = "bar/polymarket_nba_0022500001_15s_20260110_20260110.parquet"
    backend.write_bytes(preexisting_nba, b"parquet")
    preexisting_sports = "bar/polymarket_sports_nfl-buf-kc-2026-01-12_1m_20260112_20260112.parquet"
    backend.write_bytes(preexisting_sports, b"parquet")

    # Cold-start read discovers pre-existing files and persists manifests.
    nba_ext = stored_bar_extent(
        [{"asset_class": "nba"}], worldview_frequency="15s", backend=backend
    )
    assert nba_ext == BarExtent(dt.date(2026, 1, 10), dt.date(2026, 1, 10))
    sports_ext = stored_bar_extent(
        [
            {
                "asset_class": "game_market",
                "league": "nfl",
                "start_date": "2026-01-01",
                "end_date": "2026-01-31",
            }
        ],
        worldview_frequency="1m",
        backend=backend,
    )
    assert sports_ext == BarExtent(dt.date(2026, 1, 12), dt.date(2026, 1, 12))

    # Subsequent reads (even after clearing in-process cache) do ZERO directory scans.
    invalidate_game_bar_manifest_cache()
    backend.list_prefixes.clear()

    def _forbid_scandir(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("os.scandir must not run when game-bar manifests are seeded")

    monkeypatch.setattr(os, "scandir", _forbid_scandir)
    assert read_game_bar_keys(backend, GameBarManifestKind.NBA) == (preexisting_nba,)
    assert read_game_bar_keys(backend, GameBarManifestKind.SPORTS) == (preexisting_sports,)
    assert backend.list_prefixes == []

    # Batch write + delete update manifest without directory scans and reflect immediately.
    new_nba = "bar/polymarket_nba_0022500002_15s_20260115_20260115.parquet"
    with batch_game_bar_manifest_updates(backend, GameBarManifestKind.NBA):
        record_game_bar_keys(backend, GameBarManifestKind.NBA, (new_nba,))
    updated_ext = stored_bar_extent(
        [{"asset_class": "nba"}], worldview_frequency="15s", backend=backend
    )
    assert updated_ext == BarExtent(dt.date(2026, 1, 10), dt.date(2026, 1, 15))

    remove_game_bar_keys(backend, GameBarManifestKind.NBA, (preexisting_nba, new_nba))
    empty_ext = stored_bar_extent(
        [{"asset_class": "nba"}], worldview_frequency="15s", backend=backend
    )
    assert isinstance(empty_ext, BarGap)
    monkeypatch.undo()
    assert seed_game_bar_manifest(backend, GameBarManifestKind.NBA, dry_run=True) == (
        preexisting_nba,
    )


def test_seed_consolidated_handles_single_word_venues_and_dry_run_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeding preserves single-word venues (polymarket, okx, binance, hyperliquid) alongside
    multi-word venues, and ``dry_run=True`` executes zero storage writes (including shard-index)."""
    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_: 1)
    backend = _TrackingLocalBackend(tmp_path)
    written: list[str] = []
    real_write = backend.write_bytes

    def _recording_write(key: str, data: bytes) -> None:
        written.append(key)
        real_write(key, data)

    series_ids = (
        SeriesId("polymarket:will-btc-hit-100k", "1h"),
        SeriesId("okx:BTC-USDT", "1h"),
        SeriesId("binance:BTCUSDT", "1h"),
        SeriesId("hyperliquid:BTC", "1h"),
        SeriesId("us_equity:AAPL", "1h"),
    )
    for series in series_ids:
        real_write(
            f"bar/consolidated/{series.shard_prefix}202501_M.feather",
            _feather_bytes([(2025, 1, 2), (2025, 1, 15)]),
        )

    monkeypatch.setattr(backend, "write_bytes", _recording_write)
    dry_counts = bar_provider.seed_consolidated_summary_manifest(
        backend, frequencies=("1h",), dry_run=True
    )
    assert dry_counts == {"1h": 5}
    assert written == []

    applied_counts = bar_provider.seed_consolidated_summary_manifest(
        backend, frequencies=("1h",), dry_run=False
    )
    assert applied_counts == {"1h": 5}
    manifest = bar_provider.read_consolidated_summary_manifest(backend, "1h")
    assert manifest.complete is True
    for series in series_ids:
        assert series.coverage_key in manifest.entries


def test_refresh_consolidated_preserves_concurrent_dirty_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write-time refresh never uses wildcard clear_dirty and never erases a newer dirty token."""
    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_: 1)
    backend = _TrackingLocalBackend(tmp_path)
    aapl = SeriesId("us_equity:AAPL", "1d")
    backend.write_bytes(
        f"bar/consolidated/{aapl.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
    )
    assert bar_provider.refresh_consolidated_summary(backend, (aapl,))

    # Concurrent Writer B marks dirty token "tok_feb" in the manifest.
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(mark_dirty={aapl.coverage_key: "tok_feb"}),
    )

    # Stale Writer A had observed no dirty token (or an older one) before deriving Jan.
    stale_jan = bar_provider.read_consolidated_summary_manifest(backend, "1d").entries[
        aapl.coverage_key
    ]
    assert bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(
            updates={aapl.coverage_key: stale_jan},
            clear_dirty={aapl.coverage_key: "tok_old"},
        ),
    )
    manifest = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert manifest.dirty.get(aapl.coverage_key) == "tok_feb"


def test_batch_context_isolation_across_unrelated_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thread A holding a batch context must never buffer unrelated Thread B writes."""
    bar_provider._invalidate_cold_store_list_cache()
    invalidate_game_bar_manifest_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_: 1)
    backend = _TrackingLocalBackend(tmp_path)
    aapl = SeriesId("us_equity:AAPL", "1d")
    msft = SeriesId("us_equity:MSFT", "1d")
    backend.write_bytes(
        f"bar/consolidated/{aapl.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
    )
    backend.write_bytes(
        f"bar/consolidated/{msft.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 3), (2025, 1, 30)]),
    )
    nba_b = "bar/polymarket_nba_0022500099_15s_20260120_20260120.parquet"
    backend.write_bytes(nba_b, b"parquet")

    entered = threading.Event()
    release = threading.Event()

    def _thread_a() -> None:
        with (
            bar_provider.batch_consolidated_summary_updates(backend),
            batch_game_bar_manifest_updates(backend, GameBarManifestKind.NBA),
        ):
            bar_provider._on_cold_shards_written(backend, aapl)
            entered.set()
            release.wait(timeout=5.0)

    worker = threading.Thread(target=_thread_a)
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        # Thread B writes outside any batch while Thread A holds both batches open.
        bar_provider._on_cold_shards_written(backend, msft)
        record_game_bar_keys(backend, GameBarManifestKind.NBA, (nba_b,))
        # Thread B's writes MUST already be committed in storage (not buffered in Thread A).
        bar_provider._invalidate_cold_store_list_cache()
        invalidate_game_bar_manifest_cache()
        manifest = bar_provider.read_consolidated_summary_manifest(backend, "1d")
        assert msft.coverage_key in manifest.entries
        assert aapl.coverage_key not in manifest.entries
        assert nba_b in read_game_bar_keys(backend, GameBarManifestKind.NBA)
    finally:
        release.set()
        worker.join(timeout=5.0)


def test_seed_preserves_vendor_us_equity_epoch_stray_files_and_concurrent_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeding parses concrete US-equity vendor prefixes (e.g. ``tiingo_iex``) with epoch
    filtering intact, routes stray non-alphanumeric stems into ``unparsed_keys`` without crashing,
    and preserves concurrent live writes on both consolidated and durable seeders."""
    bar_provider._invalidate_cold_store_list_cache()
    durable_bar_cache.invalidate_durable_coverage_cache()
    backend = _TrackingLocalBackend(tmp_path)
    monkeypatch.setattr(
        bar_provider,
        "stored_shard_epoch",
        lambda iid, _freq: 2 if iid == "tiingo_iex:AAPL" else 1,
    )
    tiingo = SeriesId("tiingo_iex:AAPL", "1d")
    backend.write_bytes(
        f"bar/consolidated/{tiingo.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 2), (2025, 1, 31)], epoch=0),
    )
    backend.write_bytes(
        f"bar/consolidated/{tiingo.shard_prefix}e2_202502_M.feather",
        _feather_bytes([(2025, 2, 3), (2025, 2, 28)], epoch=2),
    )
    # Stray non-alphanumeric frequency token must NOT crash seed; holds complete=False.
    stray_key = "bar/consolidated/us_equity_AAPL_1d.bak_202501_M.feather"
    backend.write_bytes(stray_key, b"stray")

    counts = bar_provider.seed_consolidated_summary_manifest(backend, frequencies=("1d",))
    assert counts == {"1d": 1}
    manifest = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert manifest.complete is False
    tiingo_entry = manifest.entries[tiingo.coverage_key]
    assert tiingo_entry.epoch == 2
    assert tiingo_entry.covered_months == ((2025, 2),)
    backend.delete(stray_key)

    # Concurrent live write after listing must NOT be deleted or regressed by seed.
    nvda = SeriesId("us_equity:NVDA", "1d")
    real_list_entries = backend.list_entries
    injected = False

    def _list_then_concurrent_write(prefix: str) -> dict[str, float]:
        nonlocal injected
        result = real_list_entries(prefix)
        if not injected and prefix == "bar/consolidated/":
            injected = True
            backend.write_bytes(
                f"bar/consolidated/{nvda.shard_prefix}202503_M.feather",
                _feather_bytes([(2025, 3, 3), (2025, 3, 31)], epoch=1),
            )
            bar_provider._on_cold_shards_written(backend, nvda)
        return result

    monkeypatch.setattr(backend, "list_entries", _list_then_concurrent_write)
    bar_provider.seed_consolidated_summary_manifest(backend, frequencies=("1d",))
    after_seed = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert after_seed.complete is True
    assert nvda.coverage_key in after_seed.entries


def test_read_game_bar_keys_cold_bootstrap_never_resurrects_concurrently_purged_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a concurrent denylist purge creates the manifest without a key before cold bootstrap
    writes, ``read_game_bar_keys`` keeps the winner's manifest and never resurrects the key."""
    invalidate_game_bar_manifest_cache()
    backend = _TrackingLocalBackend(tmp_path)
    purged = "bar/polymarket_nba_0022500001_15s_20260110_20260110.parquet"
    kept = "bar/polymarket_nba_0022500002_15s_20260111_20260111.parquet"
    backend.write_bytes(purged, b"parquet")
    backend.write_bytes(kept, b"parquet")

    real_list_keys = backend.list_keys
    purged_once = False

    def _list_then_purge(prefix: str) -> list[str]:
        nonlocal purged_once
        keys = real_list_keys(prefix)
        if not purged_once and prefix == "bar/polymarket_nba_":
            purged_once = True
            backend.delete(purged)
            remove_game_bar_keys(backend, GameBarManifestKind.NBA, (purged,))
        return keys

    monkeypatch.setattr(backend, "list_keys", _list_then_purge)
    result = read_game_bar_keys(backend, GameBarManifestKind.NBA)
    assert result == (kept,)
    invalidate_game_bar_manifest_cache()
    monkeypatch.undo()
    assert read_game_bar_keys(backend, GameBarManifestKind.NBA) == (kept,)


def test_shard_index_marks_dirty_without_injected_refresher_while_provider_refreshes_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``shard_index`` holds no global refresher: bare calls mark dirty while ``provider``
    injects its refresher explicitly on both direct and batched writes."""
    from rivus.core.market_data.bars import shard_index

    bar_provider._invalidate_cold_store_list_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)
    backend = _TrackingLocalBackend(tmp_path)
    s_dirty = SeriesId("us_equity:AAPL", "1d")
    s_refreshed = SeriesId("us_equity:MSFT", "1d")
    backend.write_bytes(
        f"bar/consolidated/{s_dirty.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
    )
    backend.write_bytes(
        f"bar/consolidated/{s_refreshed.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 3), (2025, 1, 30)]),
    )

    shard_index._on_cold_shards_written(backend, s_dirty)
    manifest_after_bare = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert s_dirty.coverage_key in manifest_after_bare.dirty
    assert s_dirty.coverage_key not in manifest_after_bare.entries

    with shard_index.batch_consolidated_summary_updates(backend):
        bar_provider._on_cold_shards_written(backend, s_refreshed)
    manifest_after_provider = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert s_refreshed.coverage_key in manifest_after_provider.entries
    assert s_refreshed.coverage_key not in manifest_after_provider.dirty


def test_higher_manifest_versions_are_never_overwritten_across_all_manifest_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A reader encountering a newer manifest version falls back read-only and refuses to
    downgrade/clobber consolidated summary, Polymarket durable index, or sports/NBA manifests."""
    import json

    bar_provider._invalidate_cold_store_list_cache()
    durable_bar_cache.invalidate_durable_coverage_cache()
    invalidate_game_bar_manifest_cache()
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_a: 1)

    backend = _TrackingLocalBackend(tmp_path)

    # 1. Consolidated summary v4 must survive reads, writes, dirty marks, and seed.
    summary_key = "bar/shard_index/v1/_summary_1d.json"
    future_summary = json.dumps(
        {"version": 4, "complete": True, "entries": {"future_schema": [1, 2, 3]}},
        separators=(",", ":"),
    ).encode("utf-8")
    backend.write_bytes(summary_key, future_summary)

    s1 = SeriesId("us_equity:AAPL", "1d")
    backend.write_bytes(
        f"bar/consolidated/{s1.shard_prefix}202501_M.feather",
        _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
    )
    with caplog.at_level("WARNING"):
        read_summary = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert read_summary.exists is False
    assert read_summary.unsupported_version == 4
    assert "consolidated_summary_unsupported_version" in caplog.text

    committed = bar_provider.write_consolidated_summary_manifest(
        backend,
        "1d",
        bar_provider.ConsolidatedSummaryPatch(
            add_absent=(s1.coverage_key,),
            set_complete=False,
        ),
    )
    assert committed is False
    assert backend.read_bytes(summary_key) == future_summary

    bar_provider.seed_consolidated_summary_manifest(backend, frequencies=("1d",), dry_run=False)
    assert backend.read_bytes(summary_key) == future_summary

    # 2. Polymarket durable coverage index v3 must survive reads, bar writes, and seed.
    durable_key = durable_bar_cache._coverage_index_key("15m")
    future_durable = json.dumps(
        {"version": 3, "complete": True, "entries": {"future": [1]}},
        separators=(",", ":"),
    ).encode("utf-8")
    backend.write_bytes(durable_key, future_durable)

    read_durable = durable_bar_cache.read_durable_coverage_index(backend, "15m")
    assert read_durable.exists is False
    assert read_durable.unsupported_version == 3

    t0 = dt.datetime(2026, 7, 13, 0, 0, tzinfo=_UTC)
    t1 = dt.datetime(2026, 7, 13, 0, 15, tzinfo=_UTC)
    cid = "polymarket:sol-updown-15m-future"
    durable_bar_cache.write_durable_bars(
        backend, SeriesId(cid, "15m"), t0, t1, [_durable_bar(cid, t0)]
    )
    assert backend.read_bytes(durable_key) == future_durable

    durable_bar_cache.seed_durable_coverage_index(backend, "15m", dry_run=False)
    assert backend.read_bytes(durable_key) == future_durable

    # 3. Sports and NBA game-bar span manifests v2 must survive reads, deltas, and seed.
    for kind, bar_key in (
        (
            GameBarManifestKind.SPORTS,
            "bar/polymarket_sports_cbb-duke-unc-2026-01-15_1m_20260115_20260115.parquet",
        ),
        (
            GameBarManifestKind.NBA,
            "bar/polymarket_nba_0022500001_15s_20260110_20260110.parquet",
        ),
    ):
        from rivus.core.prediction_markets.game_market.bar_manifest import manifest_key_for

        mkey = manifest_key_for(kind)
        future_game = json.dumps(
            {"version": 2, "complete": True, "keys": [bar_key]},
            separators=(",", ":"),
        ).encode("utf-8")
        backend.write_bytes(bar_key, b"parquet")
        backend.write_bytes(mkey, future_game)

        # Falls back read-only to listing storage without clobbering v2 manifest.
        assert read_game_bar_keys(backend, kind) == (bar_key,)
        assert backend.read_bytes(mkey) == future_game

        record_game_bar_keys(backend, kind, (bar_key,))
        remove_game_bar_keys(backend, kind, (bar_key,))
        seed_game_bar_manifest(backend, kind, dry_run=False)
        assert backend.read_bytes(mkey) == future_game


def test_seed_consolidated_summary_manifest_caps_concurrency_at_postgres_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``seed_consolidated_summary_manifest`` defaults below and hard-caps at
    ``POSTGRES_MAX_CONNECTIONS_PER_PROCESS`` even when a caller passes a higher ``max_workers``."""
    import time

    from rivus.core.contracts.rivus_constant import POSTGRES_MAX_CONNECTIONS_PER_PROCESS
    from rivus.core.market_data.bars import cold_store_sync

    bar_provider._invalidate_cold_store_list_cache()
    assert cold_store_sync.DEFAULT_SUMMARY_SEED_MAX_WORKERS <= POSTGRES_MAX_CONNECTIONS_PER_PROCESS

    backend = _TrackingLocalBackend(tmp_path)
    for idx in range(20):
        series = SeriesId(f"us_equity:SYM{idx:03d}", "1d")
        backend.write_bytes(
            f"bar/consolidated/{series.shard_prefix}202501_M.feather",
            _feather_bytes([(2025, 1, 2), (2025, 1, 31)]),
        )

    lock = threading.Lock()
    active = 0
    peak = 0

    def _counting_epoch(_instrument_id: str, _frequency: str) -> int | None:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return 1

    monkeypatch.setattr(bar_provider, "stored_shard_epoch", _counting_epoch)
    counts = bar_provider.seed_consolidated_summary_manifest(
        backend, frequencies=("1d",), max_workers=32, dry_run=True
    )
    assert counts == {"1d": 20}
    assert 1 <= peak <= POSTGRES_MAX_CONNECTIONS_PER_PROCESS


def test_summary_is_consistent_handles_partial_yearly_shards_and_rejects_corrupt() -> None:
    """Mid-year IPO and partial-year ``_Y.feather`` summaries pass; corrupt months fail."""
    full_2024 = tuple((2024, m) for m in range(1, 13))
    full_2025 = tuple((2025, m) for m in range(1, 13))

    ipo_yearly = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d1",
        covered_months=full_2024 + full_2025,
        bar_start=dt.date(2024, 4, 2),
        bar_end=dt.date(2025, 10, 30),
        first_bar=dt.date(2024, 4, 2),
        last_bar=dt.date(2025, 10, 30),
    )
    assert bar_provider.summary_is_consistent(ipo_yearly) is True

    # Gapped series resuming in a partial yearly shard (latest run starts in 2025_Y, bars in Mar).
    gapped_yearly = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d2",
        covered_months=((2023, 1),) + full_2025,
        bar_start=dt.date(2025, 3, 5),
        bar_end=dt.date(2025, 11, 20),
        first_bar=dt.date(2023, 1, 3),
        last_bar=dt.date(2025, 11, 20),
    )
    assert bar_provider.summary_is_consistent(gapped_yearly) is True

    # Corrupt: first_bar month not covered at all.
    corrupt_outside = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d3",
        covered_months=((2024, 12),),
        bar_start=dt.date(2025, 1, 3),
        bar_end=dt.date(2025, 1, 30),
        first_bar=dt.date(2025, 1, 3),
        last_bar=dt.date(2025, 1, 30),
    )
    assert bar_provider.summary_is_consistent(corrupt_outside) is False

    # Corrupt: monthly-only boundary (not a full 12-month year) with mismatched first_bar month.
    corrupt_monthly = bar_provider.ConsolidatedCoverageSummary(
        epoch=1,
        listing_digest="d4",
        covered_months=((2025, 2), (2025, 3)),
        bar_start=dt.date(2025, 3, 1),
        bar_end=dt.date(2025, 3, 31),
        first_bar=dt.date(2025, 3, 1),
        last_bar=dt.date(2025, 3, 31),
    )
    assert bar_provider.summary_is_consistent(corrupt_monthly) is False


def test_sports_preindexed_spans_reuse_cached_index_per_etag_and_refresh_on_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``read_sports_game_spans_by_league`` builds the span index once per manifest ETag and
    serves warm requests without rescanning all manifest keys."""
    from rivus.core.prediction_markets.game_market import bar_manifest as bm

    invalidate_game_bar_manifest_cache()
    backend = _TrackingLocalBackend(tmp_path)
    cbb_key = "bar/polymarket_sports_cbb-duke-unc-2026-01-15_1m_20260115_20260115.parquet"
    nhl_key = "bar/polymarket_sports_nhl-bos-nyr-2026-01-16_1m_20260116_20260116.parquet"
    backend.write_bytes(cbb_key, b"parquet")
    backend.write_bytes(nhl_key, b"parquet")
    seed_game_bar_manifest(backend, GameBarManifestKind.SPORTS, dry_run=False)

    from collections.abc import Iterable

    from rivus.core.prediction_markets.game_market.nba_bar_file_span import NbaBarSpan

    build_calls = 0
    real_builder = bm.sports_game_spans_by_frequency

    def _counting_builder(keys: Iterable[str]) -> dict[str, dict[str, NbaBarSpan]]:
        nonlocal build_calls
        build_calls += 1
        return real_builder(keys)

    monkeypatch.setattr(bm, "sports_game_spans_by_frequency", _counting_builder)
    invalidate_game_bar_manifest_cache()

    cbb_spans = bm.read_sports_game_spans_by_league(backend, "1m", "cbb")
    nhl_spans = bm.read_sports_game_spans_by_league(backend, "1m", "nhl")
    all_spans = bm.read_sports_game_spans(backend, "1m")
    cbb_entries = bm.read_sports_game_entries_by_league(backend, "1m", "cbb")
    assert set(cbb_spans) == {"cbb-duke-unc-2026-01-15"}
    assert set(nhl_spans) == {"nhl-bos-nyr-2026-01-16"}
    assert set(all_spans) == {"cbb-duke-unc-2026-01-15", "nhl-bos-nyr-2026-01-16"}
    assert len(cbb_entries) == 1
    assert cbb_entries[0].slug == "cbb-duke-unc-2026-01-15"
    assert cbb_entries[0].day == dt.date(2026, 1, 15)
    assert build_calls == 1

    # Adding a new game bumps the manifest version and rebuilds the pre-indexed spans once.
    cbb_key_2 = "bar/polymarket_sports_cbb-ku-uk-2026-01-17_1m_20260117_20260117.parquet"
    backend.write_bytes(cbb_key_2, b"parquet")
    record_game_bar_keys(backend, GameBarManifestKind.SPORTS, (cbb_key_2,))
    updated_cbb = bm.read_sports_game_spans_by_league(backend, "1m", "cbb")
    updated_entries = bm.read_sports_game_entries_by_league(backend, "1m", "cbb")
    assert set(updated_cbb) == {"cbb-duke-unc-2026-01-15", "cbb-ku-uk-2026-01-17"}
    assert [e.slug for e in updated_entries] == [
        "cbb-duke-unc-2026-01-15",
        "cbb-ku-uk-2026-01-17",
    ]
    assert build_calls == 2


def test_durable_index_single_flight_and_lazy_decode_avoids_thundering_herd(
    tmp_path: Path,
) -> None:
    """Concurrent cold readers coalesce onto one manifest read and decode only queried keys."""
    from concurrent.futures import ThreadPoolExecutor

    durable_bar_cache.invalidate_durable_coverage_cache()
    backend = _TrackingLocalBackend(tmp_path)
    t0 = dt.datetime(2026, 7, 13, 0, 0, tzinfo=_UTC)
    t1 = dt.datetime(2026, 7, 13, 1, 0, tzinfo=_UTC)
    cids = [f"polymarket:event-alpha-{i}" for i in range(12)]
    for cid in cids:
        durable_bar_cache.write_durable_bars(
            backend, SeriesId(cid, "1m"), t0, t1, [_durable_bar(cid, t0)]
        )
    durable_bar_cache.seed_durable_coverage_index(backend, "1m", dry_run=False)
    durable_bar_cache.invalidate_durable_coverage_cache()
    backend.read_keys.clear()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda cid: durable_bar_cache.read_durable_coverage_from_index(backend, cid, "1m"),
                cids,
            )
        )
    assert all(r is not None and r.fetched_end == t1 for r in results)
    index_key = durable_bar_cache._coverage_index_key("1m")
    assert backend.read_keys.count(index_key) == 1


def test_catalog_store_frequency_scoped_availabilities_never_dumps_whole_catalog() -> None:
    """``list_availabilities_for_instruments_at_frequency`` queries only ``key_suffix='.<freq>'``
    for >400 instruments, avoids whole-catalog ``availability/`` scans, and invalidates on write."""
    from collections.abc import Mapping, Sequence

    from rivus.core.market_data.catalog.canonical import (
        TENCENT_DATA_CLIENT,
        DataClientAvailability,
    )
    from rivus.core.market_data.catalog.schema import AvailabilityStatus
    from rivus.core.market_data.catalog.store import CatalogStore

    class _FreqTrackingBackend:
        def __init__(self) -> None:
            self._rows: dict[str, dict[str, object]] = {}
            self.prefix_calls: list[tuple[str, str | None]] = []
            self.prefixes_calls: list[tuple[int, str | None]] = []

        def read(self, key: str) -> dict[str, object] | None:
            return self._rows.get(key)

        def write(self, key: str, data: Mapping[str, object]) -> None:
            self._rows[key] = dict(data)

        def query_prefix(
            self, prefix: str, *, consistent: bool = True, key_suffix: str | None = None
        ) -> list[dict[str, object]]:
            del consistent
            self.prefix_calls.append((prefix, key_suffix))
            return [
                {"key": k, "content": v, "content_type": "json"}
                for k, v in self._rows.items()
                if k.startswith(prefix) and (key_suffix is None or k.endswith(key_suffix))
            ]

        def query_prefixes(
            self,
            prefixes: Sequence[str],
            *,
            consistent: bool = True,
            key_suffix: str | None = None,
        ) -> list[dict[str, object]]:
            del consistent
            plist = list(prefixes)
            self.prefixes_calls.append((len(plist), key_suffix))
            return [
                {"key": k, "content": v, "content_type": "json"}
                for k, v in self._rows.items()
                if any(k.startswith(p) for p in plist)
                and (key_suffix is None or k.endswith(key_suffix))
            ]

    from typing import cast

    from rivus.core.infra.storage.store import StorageBackend as CatalogStorageBackend

    backend = _FreqTrackingBackend()
    store = CatalogStore(cast(CatalogStorageBackend, backend))
    symbols = [f"{600000 + i:06d}" for i in range(450)]
    for sym in symbols:
        for freq in ("1d", "1h", "15m"):
            backend._rows[f"availability/{sym}.{TENCENT_DATA_CLIENT}.{freq}"] = {
                "instrument_id": sym,
                "client": TENCENT_DATA_CLIENT,
                "frequency": freq,
                "earliest_bar": "2015-01-01",
                "latest_bar": "2026-12-01",
                "status": AvailabilityStatus.CACHED.value,
                "preference_rank": 1,
                "fetch_instrument_id": f"ashare_equity:{sym}.SH",
                "notes": None,
            }

    first = store.list_availabilities_for_instruments_at_frequency(symbols, "1d")
    assert len(first) == 450
    assert all(len(rows) == 1 and rows[0].frequency == "1d" for rows in first.values())
    assert backend.prefix_calls == []
    assert backend.prefixes_calls == [(450, ".1d")]

    # Warm repeat hits the frequency memo with zero backend queries.
    backend.prefixes_calls.clear()
    second = store.list_availabilities_for_instruments_at_frequency(symbols, "1d")
    assert len(second) == 450
    assert backend.prefixes_calls == []

    # Writing a new availability bumps catalog generation and invalidates the memo.
    store.put_availability(
        symbols[0],
        DataClientAvailability(
            client=TENCENT_DATA_CLIENT,
            frequency="1d",
            earliest_bar=dt.date(2016, 1, 1),
            latest_bar=dt.date(2026, 12, 20),
            status=AvailabilityStatus.CACHED,
            preference_rank=1,
            fetch_instrument_id=f"ashare_equity:{symbols[0]}.SH",
            notes=None,
        ),
    )
    refreshed = store.list_availabilities_for_instruments_at_frequency([symbols[0]], "1d")
    assert refreshed[symbols[0]][0].latest_bar == dt.date(2026, 12, 20)
    assert backend.prefix_calls == [(f"availability/{symbols[0]}.", ".1d")]

    # Malformed frequencies containing '.' or empty strings must never issue a query.
    backend.prefix_calls.clear()
    backend.prefixes_calls.clear()
    assert store.list_availabilities_for_instruments_at_frequency(symbols[:2], "foo.1d") == {
        symbols[0]: [],
        symbols[1]: [],
    }
    assert store.list_availabilities_for_instruments_at_frequency(symbols[:2], "") == {
        symbols[0]: [],
        symbols[1]: [],
    }
    assert backend.prefix_calls == []
    assert backend.prefixes_calls == []


def test_boolean_manifest_version_rejected_across_all_decoders(tmp_path: Path) -> None:
    """JSON ``{"version": true}`` must never be accepted as v1 (Python ``True == 1``)."""
    import json

    from rivus.core.prediction_markets.game_market import bar_manifest as bm

    backend = LocalStorageBackend(tmp_path)

    # 1. Consolidated summary manifest
    summary_key = bar_provider._summary_index_key("1d")
    backend.write_bytes(
        summary_key,
        json.dumps({"version": True, "entries": {"a": []}}).encode("utf-8"),
    )
    bar_provider._invalidate_cold_store_list_cache()
    summary = bar_provider.read_consolidated_summary_manifest(backend, "1d")
    assert not summary.exists
    assert summary.unsupported_version is None

    # 2. Durable coverage index
    durable_key = durable_bar_cache._coverage_index_key("1m")
    backend.write_bytes(
        durable_key,
        json.dumps({"version": True, "complete": True, "entries": {}}).encode("utf-8"),
    )
    durable_bar_cache.invalidate_durable_coverage_cache()
    durable = durable_bar_cache.read_durable_coverage_index(backend, "1m")
    assert not durable.exists
    assert durable.unsupported_version is None

    # 3. Game bar manifest
    sports_key = bm.manifest_key_for(GameBarManifestKind.SPORTS)
    backend.write_bytes(
        sports_key,
        json.dumps({"version": True, "complete": True, "keys": []}).encode("utf-8"),
    )
    decoded = bm._decode_manifest(
        backend.read_bytes(sports_key), bm._SPECS[GameBarManifestKind.SPORTS]
    )
    assert not decoded.exists
    assert decoded.unsupported_version is None


def test_summary_is_consistent_rejects_single_run_corrupt_bar_start() -> None:
    """Single-run yearly-sharded summaries must keep ``bar_start == first_bar``."""
    from rivus.core.market_data.bars.shard_index import ConsolidatedCoverageSummary

    months_2025 = tuple((2025, m) for m in range(1, 13))
    corrupt = ConsolidatedCoverageSummary(
        epoch=None,
        listing_digest="digest",
        covered_months=months_2025,
        bar_start=dt.date(2025, 6, 1),
        bar_end=dt.date(2025, 12, 31),
        first_bar=dt.date(2025, 3, 1),
        last_bar=dt.date(2025, 12, 31),
    )
    assert not bar_provider.summary_is_consistent(corrupt)


def test_durable_lazy_entries_corrupt_fallback_and_mapping_contract(tmp_path: Path) -> None:
    """Corrupt entries in a complete v2 index fall back to the authoritative ``.coverage.json``
    pointer, and ``_LazyDurableIndexEntries`` keeps ``len()``/``bool()`` aligned with ``iter()``.
    """
    import json

    durable_bar_cache.invalidate_durable_coverage_cache()
    backend = LocalStorageBackend(tmp_path)
    t0 = dt.datetime(2026, 7, 13, 0, 0, tzinfo=_UTC)
    t1 = dt.datetime(2026, 7, 13, 1, 0, tzinfo=_UTC)
    cid_ok = "polymarket:event-good"
    cid_corrupt = "polymarket:event-corrupt"
    for cid in (cid_ok, cid_corrupt):
        durable_bar_cache.write_durable_bars(
            backend, SeriesId(cid, "1m"), t0, t1, [_durable_bar(cid, t0)]
        )
    durable_bar_cache.seed_durable_coverage_index(backend, "1m", dry_run=False)
    index_key = durable_bar_cache._coverage_index_key("1m")
    payload = json.loads(backend.read_bytes(index_key).decode("utf-8"))
    corrupt_cov_key = durable_bar_cache._coverage_key(cid_corrupt, "1m")
    payload["entries"][corrupt_cov_key] = [1.0, "not-an-iso-timestamp", "bad", None]
    backend.write_bytes(index_key, json.dumps(payload).encode("utf-8"))
    durable_bar_cache.invalidate_durable_coverage_cache()

    index = durable_bar_cache.read_durable_coverage_index(backend, "1m")
    assert len(index.entries) == 1
    assert bool(index.entries) is True
    assert list(index.entries) == [durable_bar_cache._coverage_key(cid_ok, "1m")]

    # Single-contract and bulk complete-index reads both recover the corrupt entry from its pointer.
    recovered = durable_bar_cache.read_durable_coverage_from_index(backend, cid_corrupt, "1m")
    assert recovered is not None and recovered.fetched_start == t0 and recovered.fetched_end == t1
    bulk = durable_bar_cache.read_durable_coverages(backend, [cid_ok, cid_corrupt], "1m")
    assert bulk[cid_ok] is not None and bulk[cid_ok].fetched_end == t1
    assert bulk[cid_corrupt] is not None and bulk[cid_corrupt].fetched_end == t1

    # All-corrupt snapshot has len == 0 and bool == False.
    only_corrupt = durable_bar_cache._LazyDurableIndexEntries({corrupt_cov_key: ["bad"]})
    assert len(only_corrupt) == 0
    assert bool(only_corrupt) is False


def test_sports_preindexed_spans_are_readonly_and_ignore_hyphenless_slugs(tmp_path: Path) -> None:
    """Pre-indexed cached span maps are read-only and exclude hyphenless slugs from league index."""
    from rivus.core.prediction_markets.game_market import bar_manifest as bm

    backend = LocalStorageBackend(tmp_path)
    valid_key = "bar/polymarket_sports_cbb-duke-unc-2026-01-15_1m_20260115_20260115.parquet"
    hyphenless_key = "bar/polymarket_sports_cbb_1m_20260115_20260115.parquet"
    backend.write_bytes(valid_key, b"parquet")
    backend.write_bytes(hyphenless_key, b"parquet")
    seed_game_bar_manifest(backend, GameBarManifestKind.SPORTS, dry_run=False)
    invalidate_game_bar_manifest_cache()

    from typing import Any, cast

    league_spans = bm.read_sports_game_spans_by_league(backend, "1m", "cbb")
    assert set(league_spans) == {"cbb-duke-unc-2026-01-15"}
    with pytest.raises(TypeError):
        cast(Any, league_spans)["mutated"] = league_spans["cbb-duke-unc-2026-01-15"]
