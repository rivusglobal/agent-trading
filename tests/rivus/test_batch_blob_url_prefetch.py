"""Regression tests for batched read-URL prefetching in closure staging and bar prewarm."""

from __future__ import annotations

import stat
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest
from azure.core.exceptions import ResourceNotFoundError

if TYPE_CHECKING:
    from azure.core import MatchConditions
    from azure.storage.blob import BlobClient, StorageStreamDownloader

from rivus.adapters.azure.storage.backend import BlobStorageBackend
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.nba_game_resolution_materialize import (
    _split_cached_resolutions,
)
from rivus.adapters.polymarket.game_markets.nba_slate_venue import NbaSlateVenue
from rivus.adapters.polymarket.resolution_stage import stage_durable_resolutions
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data import coverage_ledger_hook
from rivus.core.market_data.bars import market_mirror
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.provider import (
    _copy_cold_store_shards_to_hot_cache,
    snapshot_bars,
)
from rivus.core.market_data.bars.timestamp_convention import (
    stamped_feather_bytes,
    stamped_parquet_bytes,
)
from rivus.core.market_data.closure.constant import STAGED_OBJECT_MODE
from rivus.core.market_data.closure.object import (
    declared_object_path,
    sports_object_requirements,
    stage_closure_objects,
)
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.prediction_markets.contracts.types import ResolutionLeg, ResolutionOutcome
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.research.features.bar.types import BarPrewarmRequest

_PREFIX = "artifacts-root/"


class _StubCoverageLedger:
    def series(self, _key: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _stub_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _StubCoverageLedger()
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)


@dataclass(frozen=True)
class _ListedBlob:
    name: str
    last_modified: datetime


@dataclass
class _FakeDownloader:
    data: bytes

    @property
    def properties(self) -> object:
        @dataclass(frozen=True)
        class _Props:
            etag: str = '"etag-1"'

        return _Props()

    def readall(self) -> bytes:
        return self.data


class _PrefetchRecordingContainerClient:
    """In-memory Azure container port implementing ``PrefetchContainerPort``."""

    def __init__(self, store: LocalStorageBackend, *, download_delay_s: float = 0.0) -> None:
        self._store = store
        self._download_delay_s = download_delay_s
        self._lock = threading.Lock()
        self.prefetch_batches: list[list[str]] = []
        self.prefetched: set[str] = set()
        self.unprefetched_downloads: list[str] = []
        self.download_count = 0
        self._in_flight = 0
        self.peak_in_flight = 0

    def _rel(self, full_name: str) -> str:
        assert full_name.startswith(_PREFIX)
        return full_name[len(_PREFIX) :]

    def prefetch_urls(self, names: Iterable[str]) -> None:
        batch = list(names)
        with self._lock:
            self.prefetch_batches.append(batch)
            self.prefetched.update(batch)

    def get_blob_client(self, blob: str) -> BlobClient:
        raise NotImplementedError(blob)

    def download_blob(
        self,
        blob: str,
        offset: int | None = None,
        length: int | None = None,
        *,
        etag: str | None = None,
        match_condition: MatchConditions | None = None,
    ) -> StorageStreamDownloader[bytes]:
        del offset, length, etag, match_condition
        with self._lock:
            self._in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
        if self._download_delay_s > 0:
            time.sleep(self._download_delay_s)
        with self._lock:
            self._in_flight -= 1
            self.download_count += 1
            if blob not in self.prefetched:
                self.unprefetched_downloads.append(blob)
        if not self._store.exists(self._rel(blob)):
            raise ResourceNotFoundError(blob)
        return cast(
            "StorageStreamDownloader[bytes]",
            _FakeDownloader(self._store.read_bytes(self._rel(blob))),
        )

    def upload_blob(self, name: str, data: bytes, *, overwrite: bool) -> BlobClient:
        del overwrite
        self._store.write_bytes(self._rel(name), data)
        raise NotImplementedError(name)

    def delete_blob(self, blob: str) -> None:
        self._store.delete(self._rel(blob))

    def list_blobs(self, name_starts_with: str) -> Iterator[_ListedBlob]:
        rel_prefix = self._rel(name_starts_with)
        for key, modified in self._store.list_entries(rel_prefix).items():
            yield _ListedBlob(
                name=f"{_PREFIX}{key}",
                last_modified=datetime.fromtimestamp(modified, timezone.utc),
            )


def _sports_parquet_bytes(price: float) -> bytes:
    frame = pd.DataFrame(
        {
            "timestamp": [datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)],
            "open": [price],
            "high": [price],
            "low": [price],
            "close": [price],
            "volume": [10.0],
        }
    )
    return stamped_parquet_bytes(frame)


def _bar_feather_bytes(year: int, month: int, close: float) -> bytes:
    frame = pd.DataFrame(
        {
            "timestamp": [datetime(year, month, 15, tzinfo=timezone.utc)],
            "open": [close],
            "high": [close],
            "low": [close],
            "close": [close],
            "volume": [1000.0],
        }
    )
    return stamped_feather_bytes(frame, epoch=0)


def test_stage_closure_objects_prefetches_all_atp_keys_and_stages_in_parallel(
    tmp_path: Path,
) -> None:
    store = LocalStorageBackend(root_dir=tmp_path / "durable")
    n_games = 32
    slugs = [f"atp-p{i}-q{i}-2026-03-01" for i in range(n_games)]
    missing_slug = "atp-missing-game-2026-03-01"
    expected_bytes: dict[str, bytes] = {}
    for i, slug in enumerate(slugs):
        payload = _sports_parquet_bytes(0.5 + i * 0.001)
        key = f"bar/polymarket_sports_{slug}_1m_20260301_20260302.parquet"
        store.write_bytes(key, payload)
        expected_bytes[slug] = payload

    container = _PrefetchRecordingContainerClient(store, download_delay_s=0.02)
    backend = BlobStorageBackend(
        container="artifacts",
        account_url="https://acct.blob.core.windows.net",
        prefix=_PREFIX,
        client=container,
    )
    all_slugs = [*slugs, missing_slug]
    instruments = [f"polymarket_sports:{slug}" for slug in all_slugs]
    reqs = [req for inst in instruments for req in sports_object_requirements(inst, "1m")]
    config = RivusConfig(instruments=list(instruments))
    staging_root = tmp_path / "bar_cache"

    skipped = stage_closure_objects(reqs, backend, staging_root, config=config)

    assert list(skipped) == [f"polymarket_sports:{missing_slug}"]
    assert len(container.prefetch_batches) == 1
    assert len(container.prefetch_batches[0]) == n_games
    assert all(
        key.startswith(f"{_PREFIX}bar/polymarket_sports_") for key in container.prefetch_batches[0]
    )
    assert container.unprefetched_downloads == []
    assert container.download_count == n_games
    assert container.peak_in_flight > 1

    for slug in slugs:
        req = sports_object_requirements(f"polymarket_sports:{slug}", "1m")[0]
        staged = declared_object_path(staging_root, req)
        assert staged.read_bytes() == expected_bytes[slug]
        assert stat.S_IMODE(staged.stat().st_mode) == STAGED_OBJECT_MODE
    assert list(staging_root.glob("*.tmp")) == []


def test_snapshot_bars_prefetches_ashare_consolidated_shards_across_universe_in_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStorageBackend(root_dir=tmp_path / "cold")
    symbols = [f"ashare_equity:{idx:06d}.SZ" for idx in range(1, 13)]
    months = [(2023, m) for m in range(1, 13)] + [(2024, m) for m in range(1, 9)]
    for idx, inst in enumerate(symbols):
        prefix = SeriesId(inst, "1d").shard_prefix
        for year, month in months:
            key = f"bar/consolidated/{prefix}{year}{month:02d}_M.feather"
            store.write_bytes(key, _bar_feather_bytes(year, month, 10.0 + idx + month * 0.1))

    container = _PrefetchRecordingContainerClient(store)
    backend = BlobStorageBackend(
        container="artifacts",
        account_url="https://acct.blob.core.windows.net",
        prefix=_PREFIX,
        client=container,
    )
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    bar_provider._invalidate_cold_store_list_cache()

    bar_root = tmp_path / "scratch_bars"
    snapshot_bars(
        BarPrewarmRequest(
            instruments=symbols,
            frequency="1d",
            window=(
                datetime(2023, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 9, 1, tzinfo=timezone.utc),
            ),
            delisting_dates={inst: None for inst in symbols},
        ),
        bar_root=bar_root,
    )

    total_shards = len(symbols) * len(months)
    # One universe-wide prefetch call covers every shard (and _copy_cold_store_shards_to_hot_cache's
    # per-instrument prefetch only passes keys already cached in the client in production).
    assert len(container.prefetch_batches[0]) == total_shards
    assert container.unprefetched_downloads == []
    assert len(list((bar_root / "consolidated").glob("*.feather"))) == total_shards


def test_single_instrument_cold_store_copy_prefetches_pending_shards_and_skips_warm_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStorageBackend(root_dir=tmp_path / "cold")
    inst = "ashare_equity:000063.SZ"
    prefix = SeriesId(inst, "1d").shard_prefix
    for month in range(1, 9):
        key = f"bar/consolidated/{prefix}2023{month:02d}_M.feather"
        store.write_bytes(key, _bar_feather_bytes(2023, month, 20.0 + month))

    container = _PrefetchRecordingContainerClient(store)
    backend = BlobStorageBackend(
        container="artifacts",
        account_url="https://acct.blob.core.windows.net",
        prefix=_PREFIX,
        client=container,
    )
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(market_mirror, "MARKET_MIRROR_MOUNT", tmp_path / "absent-mirror")
    bar_provider._invalidate_cold_store_list_cache()

    bar_root = tmp_path / "hot"
    copied = _copy_cold_store_shards_to_hot_cache(inst, "1d", bar_root)
    assert copied == 8
    assert len(container.prefetch_batches) == 1
    assert len(container.prefetch_batches[0]) == 8
    assert container.unprefetched_downloads == []

    # Second call sees all 8 local shards warm -> zero prefetch calls and zero downloads.
    container.prefetch_batches.clear()
    before_downloads = container.download_count
    copied_again = _copy_cold_store_shards_to_hot_cache(inst, "1d", bar_root)
    assert copied_again == 8
    assert container.prefetch_batches == []
    assert container.download_count == before_downloads


def _sample_resolution(index: int) -> VenueResolution:
    cid = f"0x{index:064x}"
    return VenueResolution(
        venue=POLYMARKET_VENUE_ID,
        condition_id=cid,
        resolved_at=datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc),
        outcome=ResolutionOutcome.DECIDED,
        winner=ResolutionLeg(token_id=f"yes-{index}", payout=Decimal("1")),
        loser=ResolutionLeg(token_id=f"no-{index}", payout=Decimal("0")),
    )


class _UnlistableContainerClient(_PrefetchRecordingContainerClient):
    """A prefix too large to list within the job-token route's timeout."""

    def list_blobs(self, name_starts_with: str) -> Iterator[_ListedBlob]:
        raise AssertionError(f"listed {name_starts_with}")


def test_resolution_staging_reads_only_the_requested_ids_and_never_lists(
    tmp_path: Path,
) -> None:
    durable_local = LocalStorageBackend(root_dir=tmp_path / "durable")
    durable_writer = VenueResolutionStore(backend=durable_local)
    n_present = 24
    present_cids = []
    for idx in range(n_present):
        res = _sample_resolution(idx)
        durable_writer.write(res)
        present_cids.append(res.condition_id)
    missing_cid = f"0x{999:064x}"
    durable_writer.write(_sample_resolution(500))  # stored, never requested

    # ``_PrefetchRecordingContainerClient.get_blob_client`` raises NotImplementedError, so any
    # N+1 ``backend.exists()`` / ``GET /blobs/url`` call would fail this test immediately.
    container = _UnlistableContainerClient(durable_local)
    durable_backend = BlobStorageBackend(
        container="artifacts",
        account_url="https://acct.blob.core.windows.net",
        prefix=_PREFIX,
        client=container,
    )
    durable_store = VenueResolutionStore(backend=durable_backend)
    scratch_store = VenueResolutionStore(
        backend=LocalStorageBackend(root_dir=tmp_path / "scratch-1")
    )

    candidates = [(f"polymarket_sports:game-{i}", cid) for i, cid in enumerate(present_cids)]
    candidates.append(("polymarket_sports:missing", missing_cid))
    venue = NbaSlateVenue(
        scratch_store=scratch_store,
        durable_store=durable_store,
        spec_store=None,
        governor=JobRequestGovernor(),
        client=None,
    )
    cached, missing = _split_cached_resolutions(candidates, venue)
    assert set(cached) == set(present_cids)
    assert missing == [missing_cid]
    assert len(container.prefetch_batches) == 1
    assert len(container.prefetch_batches[0]) == len(candidates)
    assert container.unprefetched_downloads == []
    assert container.download_count == len(candidates)

    # Second pass finds every staged record on local scratch with zero durable calls.
    container.prefetch_batches.clear()
    before_downloads = container.download_count
    staged_again = stage_durable_resolutions(
        [(POLYMARKET_VENUE_ID, cid) for cid in present_cids],
        scratch_store,
        durable_store,
    )
    assert len(staged_again) == n_present
    assert container.prefetch_batches == []
    assert container.download_count == before_downloads
