"""Concurrent Polymarket bar prewarm dedupe via zero-delete CAS claims on the durable tier."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket import bar_fetcher as bar_fetcher_mod
from rivus.adapters.polymarket.bar_fetcher import (
    PolymarketBarFetcher,
    _claim_key,
    _ClaimRecord,
    _ClaimState,
    _encode_claim,
    _HeldClaim,
    _release_claim,
)
from rivus.adapters.polymarket.market_data import durable_bar_cache
from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.durable_bar_cache import (
    TieredDurableCache,
    read_durable_coverage,
    write_durable_bars,
)
from rivus.adapters.polymarket.types import PolymarketJobHandoff
from rivus.core.infra.storage.base import ABSENT_VERSION, ConditionalWriteBackend, StorageBackend
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import ensured_data_key, read_bar_stamp
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_TRADES
from rivus.core.market_data.bars.ensure.ensure import ensure
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.client import Bar
from rivus.core.market_data.fetch.coalescer import FetchClaimHeldError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError

AS_OF = datetime(2026, 5, 10, 12, tzinfo=timezone.utc)
START = datetime(2026, 4, 1, tzinfo=timezone.utc)
END = datetime(2026, 4, 2, tzinfo=timezone.utc)
EXPIRY_FINAL = END


def _bars_for(instrument_id: str, start: datetime = START, count: int = 4) -> list[Bar]:
    return [
        Bar(
            instrument_id=instrument_id,
            timestamp=start + timedelta(minutes=i),
            open=0.40,
            high=0.45,
            low=0.38,
            close=round(0.42 + i * 0.01, 2),
            volume=5.0 + i,
        )
        for i in range(count)
    ]


class _NoDeleteFillBackend(StorageBackend):
    """Mirrors Azure Batch ``BlobAccess.FILL``: read, create, overwrite, CAS — never delete."""

    def __init__(self, inner: LocalStorageBackend) -> None:
        self._inner = inner

    @property
    def locator(self) -> str:
        return self._inner.locator

    def read_bytes(self, key: str) -> bytes:
        return self._inner.read_bytes(key)

    def write_bytes(self, key: str, data: bytes) -> None:
        self._inner.write_bytes(key, data)

    def exists(self, key: str) -> bool:
        return self._inner.exists(key)

    def list_keys(self, prefix: str) -> list[str]:
        return self._inner.list_keys(prefix)

    def list_entries(self, prefix: str) -> dict[str, float]:
        return self._inner.list_entries(prefix)

    def cas_writer(self) -> ConditionalWriteBackend:
        return self._inner.cas_writer()

    def last_modified_reader(self):
        return self._inner.last_modified_reader()

    def delete(self, key: str) -> None:
        raise PermissionError(f"BlobAccess.FILL forbids delete on {key!r}")


class _NonCasBackend(StorageBackend):
    """Minimal backend whose ``cas_writer()`` returns ``None``."""

    def __init__(self, inner: LocalStorageBackend) -> None:
        self._inner = inner

    @property
    def locator(self) -> str:
        return self._inner.locator

    def read_bytes(self, key: str) -> bytes:
        return self._inner.read_bytes(key)

    def write_bytes(self, key: str, data: bytes) -> None:
        self._inner.write_bytes(key, data)

    def exists(self, key: str) -> bool:
        return self._inner.exists(key)

    def list_keys(self, prefix: str) -> list[str]:
        return self._inner.list_keys(prefix)

    def list_entries(self, prefix: str) -> dict[str, float]:
        return self._inner.list_entries(prefix)

    def delete(self, key: str) -> None:
        self._inner.delete(key)


class _CountingSource:
    def __init__(
        self,
        *,
        empty_ids: set[str] | None = None,
        latency_s: float = 0.015,
    ) -> None:
        self._empty_ids = empty_ids or set()
        self._latency_s = latency_s
        self._lock = threading.Lock()
        self.calls: Counter[str] = Counter()

    def fetch_window(
        self, instrument_id: str, start: datetime, end: datetime, frequency: str
    ) -> list[Bar]:
        with self._lock:
            self.calls[instrument_id] += 1
        if self._latency_s > 0:
            time.sleep(self._latency_s)
        if instrument_id in self._empty_ids:
            return []
        return _bars_for(instrument_id, start=start)


@pytest.fixture(autouse=True)
def _fast_claim_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bar_fetcher_mod, "_PREWARM_CLAIM_POLL_SECONDS", 0.005)


def test_concurrent_eval_jobs_fetch_each_contract_once_and_never_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path / "shared"))
    contracts = [f"polymarket:0x{idx:04x}:YES" for idx in range(20)]
    empty_ids = set(contracts[-2:])
    expiries = {inst: EXPIRY_FINAL for inst in contracts}
    requests = [BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END) for inst in contracts]
    source = _CountingSource(empty_ids=empty_ids, latency_s=0.02)

    write_lock = threading.Lock()
    durable_writes = 0
    orig_write = durable_bar_cache.write_durable_bars

    def _counting_write(backend, series, start, end, bars):
        nonlocal durable_writes
        with write_lock:
            durable_writes += 1
        return orig_write(backend, series, start, end, bars)

    monkeypatch.setattr(durable_bar_cache, "write_durable_bars", _counting_write)

    num_jobs = 4
    barrier = threading.Barrier(num_jobs)
    delivered_by_job: list[dict[str, list[Bar]]] = [{} for _ in range(num_jobs)]
    done_counts = [0] * num_jobs
    fetchers: list[PolymarketBarFetcher | None] = [None] * num_jobs
    reports = [None] * num_jobs

    def _run_job(idx: int) -> None:
        cache = TieredDurableCache((shared_backend,))

        def _on_done() -> None:
            done_counts[idx] += 1

        ensurer = PolymarketBarFetcher(
            shared_backend,
            cache,
            cast(PolymarketBarSource, source),
            expiries,
            PolymarketJobHandoff(
                lambda req, served: delivered_by_job[idx].setdefault(req.instrument_id, served),
                8,
                _on_done,
            ),
        )
        fetchers[idx] = ensurer
        barrier.wait()
        reports[idx] = ensure(requests, {CLIENT_VENUE_TRADES: ensurer}, shared_backend, AS_OF)

    with ThreadPoolExecutor(max_workers=num_jobs) as pool:
        futs = [pool.submit(_run_job, i) for i in range(num_jobs)]
        for fut in futs:
            fut.result()

    assert source.calls == Counter(contracts)
    assert durable_writes == len(contracts) - len(empty_ids)
    assert sum(f.raced_refetches for f in fetchers if f is not None) == 0
    assert sum(f.coalesced_hits for f in fetchers if f is not None) == (
        sum(f.durable_misses for f in fetchers if f is not None) - len(contracts)
    )
    assert done_counts == [len(contracts)] * num_jobs

    traded = [inst for inst in contracts if inst not in empty_ids]
    for idx in range(num_jobs):
        assert set(delivered_by_job[idx]) == set(traded)
        for inst in traded:
            assert [b.close for b in delivered_by_job[idx][inst]] == [0.42, 0.43, 0.44, 0.45]
        report = reports[idx]
        assert report is not None
        assert [r.request for r in report.results] == requests
        empty_results = [r for r in report.results if r.status is OutcomeStatus.EMPTY]
        assert {r.request.instrument_id for r in empty_results} == empty_ids

    for inst in empty_ids:
        assert read_durable_coverage(shared_backend, inst, "1m") is None
        req = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)
        assert read_bar_stamp(shared_backend, ensured_data_key(req)) is None


def test_two_tier_node_local_disk_plus_shared_cloud_dedupes_across_jobs(tmp_path: Path) -> None:
    shared_cloud = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path / "cloud"))
    contracts = [f"polymarket:0x{idx:04x}:YES" for idx in range(12)]
    expiries = {inst: EXPIRY_FINAL for inst in contracts}
    requests = [BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END) for inst in contracts]
    source = _CountingSource(latency_s=0.02)

    num_jobs = 4
    barrier = threading.Barrier(num_jobs)
    delivered_counts = [0] * num_jobs
    raced = [0] * num_jobs

    def _run_job(idx: int) -> None:
        node_disk = LocalStorageBackend(root_dir=tmp_path / f"node_{idx}")
        cache = TieredDurableCache((node_disk, shared_cloud))
        count = 0

        def _deliver(_req: BarEnsureRequest, bars: list[Bar]) -> None:
            nonlocal count
            count += len(bars)

        ensurer = PolymarketBarFetcher(
            shared_cloud,
            cache,
            cast(PolymarketBarSource, source),
            expiries,
            PolymarketJobHandoff(_deliver, 4, lambda: None),
        )
        barrier.wait()
        ensure(requests, {CLIENT_VENUE_TRADES: ensurer}, shared_cloud, AS_OF)
        delivered_counts[idx] = count
        raced[idx] = ensurer.raced_refetches

    with ThreadPoolExecutor(max_workers=num_jobs) as pool:
        for fut in [pool.submit(_run_job, i) for i in range(num_jobs)]:
            fut.result()

    assert source.calls == Counter(contracts)
    assert sum(raced) == 0
    assert delivered_counts == [len(contracts) * 4] * num_jobs
    for idx in range(num_jobs):
        node_disk = LocalStorageBackend(root_dir=tmp_path / f"node_{idx}")
        for inst in contracts:
            assert read_durable_coverage(node_disk, inst, "1m") is not None


def test_expired_claim_is_taken_over_and_stale_release_never_clobbers_successor(
    tmp_path: Path,
) -> None:
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    cas = backend.cas_writer()
    inst = "polymarket:0xdead:YES"
    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)
    key = _claim_key(request)

    expired = _ClaimRecord(
        owner="crashed-worker",
        state=_ClaimState.CLAIMED,
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=10),
    )
    stale_version = cas.write_bytes_if_match(key, _encode_claim(expired), ABSENT_VERSION)

    source = _CountingSource(latency_s=0.0)
    delivered: list[list[Bar]] = []
    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, b: delivered.append(b), 1, lambda: None),
    )
    (outcome,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF).results
    assert outcome.status is OutcomeStatus.FETCHED
    assert source.calls[inst] == 1
    assert len(delivered[0]) == 4

    _, current_version = cas.read_bytes_with_version(key)
    successor = _ClaimRecord(
        owner="live-successor",
        state=_ClaimState.CLAIMED,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=120),
    )
    cas.write_bytes_if_match(key, _encode_claim(successor), current_version)
    _release_claim(cas, _HeldClaim(key, "crashed-worker", stale_version))

    after_raw, _ = cas.read_bytes_with_version(key)
    after = json.loads(after_raw.decode("utf-8"))
    assert after["owner"] == "live-successor"
    assert after["state"] == _ClaimState.CLAIMED.value


@pytest.mark.parametrize(
    "bad_payload",
    [
        b"{not valid json",
        json.dumps(
            {
                "owner": "attacker",
                "state": "claimed",
                "expires_at": "9999-12-31T23:59:59+00:00",
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "owner": "attacker",
                "state": "released",
                "expires_at": "2026-05-10T12:00:00+00:00",
                "empty_start": "0001-01-01T00:00:00+00:00",
                "empty_end": "9999-12-31T23:59:59+00:00",
                "empty_expires_at": "9999-12-31T23:59:59+00:00",
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "owner": "attacker",
                "state": "released",
                "expires_at": "2026-05-10T12:00:00+00:00",
                "empty_start": END.isoformat(),
                "empty_end": START.isoformat(),
                "empty_expires_at": (
                    datetime.now(timezone.utc) + timedelta(seconds=60)
                ).isoformat(),
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "owner": "attacker",
                "state": "claimed",
                "expires_at": "9999-12-31T23:59:59-05:00",
            }
        ).encode("utf-8"),
        b'{"a":' + b"9" * 4500 + b"}",
        b"[" * 5000 + b"]" * 5000,
    ],
)
def test_malformed_oversized_or_out_of_bounds_claim_blob_is_replaced_cleanly(
    tmp_path: Path, bad_payload: bytes
) -> None:
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    inst = "polymarket:0xbad:YES"
    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)
    backend.write_bytes(_claim_key(request), bad_payload)

    source = _CountingSource(latency_s=0.0)
    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, lambda: None),
    )
    (outcome,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF).results
    assert outcome.status is OutcomeStatus.FETCHED
    assert source.calls[inst] == 1


def test_live_claim_past_max_wait_raises_fetch_claim_held_without_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bar_fetcher_mod, "_PREWARM_CLAIM_MAX_WAIT_SECONDS", 0.03)
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    cas = backend.cas_writer()
    inst = "polymarket:0xheld:YES"
    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)
    live_claim = _ClaimRecord(
        owner="other-job",
        state=_ClaimState.CLAIMED,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=60),
    )
    cas.write_bytes_if_match(_claim_key(request), _encode_claim(live_claim), ABSENT_VERSION)

    source = _CountingSource(latency_s=0.0)
    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, lambda: None),
    )
    with pytest.raises(FetchClaimHeldError):
        ensure([request], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF)
    assert source.calls[inst] == 0


def test_transport_failure_releases_claim_without_empty_hint(tmp_path: Path) -> None:
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    inst = "polymarket:0xflaky:YES"
    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)

    class _FlakySource:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_window(self, instrument_id, start, end, frequency):
            self.calls += 1
            if self.calls == 1:
                raise DataApiRetriesExhaustedError("503 x5")
            return _bars_for(instrument_id, start=start)

    source = _FlakySource()
    ensurer1 = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, lambda: None),
    )
    (first,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer1}, backend, AS_OF).results
    assert first.status is OutcomeStatus.FAILED

    ensurer2 = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, lambda: None),
    )
    (second,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer2}, backend, AS_OF).results
    assert second.status is OutcomeStatus.FETCHED
    assert source.calls == 2


def test_unexpected_worker_error_releases_sibling_and_reacquired_same_key_claims(
    tmp_path: Path,
) -> None:
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    bad = "polymarket:0xbad1:YES"
    shared = "polymarket:0xshared1:YES"
    mid = START + timedelta(hours=12)
    req_shared_1 = BarEnsureRequest(CLIENT_VENUE_TRADES, shared, "1m", START, mid)
    req_bad = BarEnsureRequest(CLIENT_VENUE_TRADES, bad, "1m", START, END)
    req_shared_2 = BarEnsureRequest(CLIENT_VENUE_TRADES, shared, "1m", START, END)
    shared_2_started = threading.Event()
    bad_can_fail = threading.Event()

    class _BoomSource:
        def fetch_window(self, instrument_id, start, end, frequency):
            if instrument_id == shared and end == mid:
                return _bars_for(instrument_id, start=start)
            if instrument_id == shared and end == END:
                shared_2_started.set()
                bad_can_fail.wait(timeout=5.0)
                return _bars_for(instrument_id, start=start)
            shared_2_started.wait(timeout=5.0)
            bad_can_fail.set()
            raise ValueError("malformed payload")

    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, _BoomSource()),
        {bad: EXPIRY_FINAL, shared: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 2, lambda: None),
    )
    with pytest.raises(ValueError, match="malformed payload"):
        ensure(
            [req_shared_1, req_bad, req_shared_2], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF
        )

    for req in (req_bad, req_shared_2):
        payload = json.loads(backend.read_bytes(_claim_key(req)).decode("utf-8"))
        assert payload["state"] == _ClaimState.RELEASED.value


def test_release_failure_during_unwind_never_masks_original_error_or_leaks_siblings(
    tmp_path: Path,
) -> None:
    inner = LocalStorageBackend(root_dir=tmp_path)
    bad = "polymarket:0xbad2:YES"
    g1 = "polymarket:0xgooda:YES"
    g2 = "polymarket:0xgoodb:YES"
    req_bad = BarEnsureRequest(CLIENT_VENUE_TRADES, bad, "1m", START, END)
    req_g1 = BarEnsureRequest(CLIENT_VENUE_TRADES, g1, "1m", START, END)
    req_g2 = BarEnsureRequest(CLIENT_VENUE_TRADES, g2, "1m", START, END)
    g1_key = _claim_key(req_g1)

    class _FlakyReleaseCas:
        def __init__(self, wrapped: ConditionalWriteBackend) -> None:
            self._wrapped = wrapped

        def read_bytes_with_version(self, key: str):
            return self._wrapped.read_bytes_with_version(key)

        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            if key == g1_key and expected_version != ABSENT_VERSION:
                raise RuntimeError("blob 503 on g1 release")
            return self._wrapped.write_bytes_if_match(key, data, expected_version)

    class _FlakyReleaseBackend(_NoDeleteFillBackend):
        def cas_writer(self) -> ConditionalWriteBackend:
            return cast(ConditionalWriteBackend, _FlakyReleaseCas(super().cas_writer()))

    backend = _FlakyReleaseBackend(inner)
    started = threading.Barrier(3)

    class _Source:
        def fetch_window(self, instrument_id, start, end, frequency):
            started.wait(timeout=5.0)
            if instrument_id == bad:
                raise ValueError("original boom")
            time.sleep(0.03)
            return _bars_for(instrument_id, start=start)

    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, _Source()),
        {bad: EXPIRY_FINAL, g1: EXPIRY_FINAL, g2: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 3, lambda: None),
    )
    with pytest.raises(ValueError, match="original boom"):
        ensure([req_bad, req_g1, req_g2], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF)

    for req in (req_bad, req_g2):
        payload = json.loads(inner.read_bytes(_claim_key(req)).decode("utf-8"))
        assert payload["state"] == _ClaimState.RELEASED.value


def test_live_tail_writeback_never_shrinks_wider_coverage_on_any_tier(tmp_path: Path) -> None:
    tier0 = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path / "tier0"))
    tier1 = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path / "tier1"))
    inst = "polymarket:0xwide:YES"
    horizon = AS_OF - timedelta(hours=24)
    wide_start = horizon - timedelta(hours=6)
    narrow_start = horizon - timedelta(hours=2)
    write_durable_bars(
        tier0,
        SeriesId(inst, "1m"),
        wide_start,
        horizon,
        _bars_for(inst, start=wide_start),
    )

    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", narrow_start, AS_OF)
    live_bars = [
        *_bars_for(inst, start=narrow_start, count=2),
        Bar(inst, horizon + timedelta(minutes=5), 0.50, 0.55, 0.48, 0.52, 9.0),
    ]

    class _LiveSource:
        def fetch_window(self, instrument_id, start, end, frequency):
            return live_bars

    delivered: list[list[Bar]] = []
    ensurer = PolymarketBarFetcher(
        tier1,
        TieredDurableCache((tier0, tier1)),
        cast(PolymarketBarSource, _LiveSource()),
        {inst: AS_OF + timedelta(days=1)},
        PolymarketJobHandoff(lambda _r, b: delivered.append(b), 1, lambda: None),
    )
    (outcome,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer}, tier1, AS_OF).results
    assert outcome.status is OutcomeStatus.FETCHED
    assert len(delivered[0]) == 3

    cov0 = read_durable_coverage(tier0, inst, "1m")
    cov1 = read_durable_coverage(tier1, inst, "1m")
    assert cov0 is not None and (cov0.fetched_start, cov0.fetched_end) == (wide_start, horizon)
    assert cov1 is not None and (cov1.fetched_start, cov1.fetched_end) == (narrow_start, horizon)


def test_empty_hint_does_not_suppress_wider_window_and_overlapping_windows_expand(
    tmp_path: Path,
) -> None:
    backend = _NoDeleteFillBackend(LocalStorageBackend(root_dir=tmp_path))
    inst = "polymarket:0xoverlap:YES"
    mid = START + timedelta(hours=12)
    narrow_req = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", mid, END)
    wide_req = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)

    class _WindowAwareSource:
        def __init__(self) -> None:
            self.calls: list[tuple[datetime, datetime]] = []

        def fetch_window(self, instrument_id, start, end, frequency):
            self.calls.append((start, end))
            if start >= mid:
                return []
            return _bars_for(instrument_id, start=start)

    source = _WindowAwareSource()
    done = 0

    def _on_done() -> None:
        nonlocal done
        done += 1

    ensurer1 = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, _on_done),
    )
    (o1,) = ensure([narrow_req], {CLIENT_VENUE_TRADES: ensurer1}, backend, AS_OF).results
    assert o1.status is OutcomeStatus.EMPTY

    ensurer2 = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, _on_done),
    )
    (o2,) = ensure([wide_req], {CLIENT_VENUE_TRADES: ensurer2}, backend, AS_OF).results
    assert o2.status is OutcomeStatus.FETCHED
    assert source.calls == [(mid, END), (START, END)]
    assert done == 2


def test_non_cas_backend_falls_back_to_direct_fetch(tmp_path: Path) -> None:
    backend = _NonCasBackend(LocalStorageBackend(root_dir=tmp_path))
    inst = "polymarket:0xnocas:YES"
    request = BarEnsureRequest(CLIENT_VENUE_TRADES, inst, "1m", START, END)
    source = _CountingSource(latency_s=0.0)
    ensurer = PolymarketBarFetcher(
        backend,
        TieredDurableCache((backend,)),
        cast(PolymarketBarSource, source),
        {inst: EXPIRY_FINAL},
        PolymarketJobHandoff(lambda _r, _b: None, 1, lambda: None),
    )
    (outcome,) = ensure([request], {CLIENT_VENUE_TRADES: ensurer}, backend, AS_OF).results
    assert outcome.status is OutcomeStatus.FETCHED
    assert source.calls[inst] == 1
