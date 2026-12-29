"""The Fetcher for ``polymarket:`` contract trade bars (every Polymarket bar family except NBA
games).

Not the venue bar fetcher: these bars are sparse trade buckets with no month shard, stored per
contract in the tiered durable cache, and how much of a window is final comes from the
contract's expiry. The durable read is in ``fetch_and_store``, not ``find_stored``: serving a
request includes delivering it into the job's fresh scratch (a live tail is delivered and never
stored), and a covered window without a bar is EMPTY at ``as_of``.

Concurrent jobs (e.g. multiple eval jobs of one campaign running on Azure Batch or local workers)
coordinate uncovered durably-cacheable contracts through zero-delete CAS lease objects on the
shared durable tier (``bar/polymarket_prewarm_claims/``), so each contract is fetched once and
peer jobs reuse the landed durable bars instead of stampeding the Polymarket Data API.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Iterable, List, Mapping, Sequence

from rivus.adapters.polymarket.market_data import durable_bar_cache
from rivus.adapters.polymarket.market_data.durable_bar_cache import (
    durable_parquet_bytes,
    read_durable_coverage,
)
from rivus.adapters.polymarket.types import PolymarketJobHandoff
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars.bar_builder import Frequency, bar_end_instant
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp import content_version_id
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    ensured_data_key,
    read_bar_stamp,
    request_stamp,
    write_bar_stamp,
)
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_TRADES
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import (
    Outcome,
    OutcomeStatus,
    fetch_failed_outcome,
)
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.market_data.fetch.coalescer import FetchClaimHeldError
from rivus.core.market_data.fetch.errors import TransientVenueError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.prediction_markets.constant import TRADE_BAR_SOURCE_VERSION
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError

if TYPE_CHECKING:
    from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.market_data.client import Bar
    from rivus.core.market_data.closure.prewarm_services import DurableBarCache

logger = logging.getLogger(__name__)

_PREWARM_CLAIM_PREFIX = f"bar/polymarket_prewarm_claims/{TRADE_BAR_SOURCE_VERSION}"
_PREWARM_CLAIM_PK = "polymarket-bar-prewarm"
# Per-contract lease TTL: long enough for a multi-page trade fetch, short enough that a crashed or
# Spot-reclaimed Batch task is taken over cleanly by waiting peers via CAS.
_PREWARM_CLAIM_TTL_SECONDS = 300.0
_PREWARM_CLAIM_CLOCK_SKEW_SECONDS = 30.0
_PREWARM_CLAIM_POLL_SECONDS = 0.5
# Strictly exceeds TTL + tolerated forward clock skew so a dead holder is taken over before timeout.
_PREWARM_CLAIM_MAX_WAIT_SECONDS = (
    _PREWARM_CLAIM_TTL_SECONDS + _PREWARM_CLAIM_CLOCK_SKEW_SECONDS + 10.0
)
# Short coordination TTL for a peer-confirmed zero-trade finalized window (never stored as
# durable coverage; prevents concurrent siblings from re-hitting Data API for the same slice).
_PREWARM_EMPTY_HINT_TTL_SECONDS = 300.0
# Legitimate claim JSON is ~250 bytes; cap reads before decode to prevent CPU/RAM amplification.
_MAX_CLAIM_BYTES = 4096


class _ClaimState(StrEnum):
    CLAIMED = "claimed"
    RELEASED = "released"


class _ProbeKind(StrEnum):
    ACQUIRED = "acquired"
    HELD_BY_PEER = "held_by_peer"
    PEER_EMPTY = "peer_empty"


class _WorkerKind(StrEnum):
    FETCHED = "fetched"
    EMPTY = "empty"
    FAILED = "failed"
    HELD_BY_PEER = "held_by_peer"
    PEER_STORED = "peer_stored"
    PEER_EMPTY = "peer_empty"


@dataclass(frozen=True)
class _ClaimRecord:
    owner: str
    state: _ClaimState
    expires_at: datetime
    empty_start: datetime | None = None
    empty_end: datetime | None = None
    empty_expires_at: datetime | None = None


@dataclass(frozen=True)
class _HeldClaim:
    key: str
    owner: str
    version: str


@dataclass(frozen=True)
class _ClaimProbe:
    kind: _ProbeKind
    held: _HeldClaim | None = None


@dataclass(frozen=True)
class _WorkerResult:
    kind: _WorkerKind
    bars: tuple["Bar", ...] = ()
    held: _HeldClaim | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class _CoordinatedWave:
    cas: ConditionalWriteBackend
    as_of: datetime
    results: dict[BarEnsureRequest, Outcome]
    released_claims: set[_HeldClaim]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _claim_key(request: BarEnsureRequest) -> str:
    series = SeriesId(request.instrument_id, request.frequency)
    return f"{_PREWARM_CLAIM_PREFIX}/{series.coverage_key}.claim.json"


def _parse_iso_utc(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        logger.debug(
            "polymarket_prewarm_claim_bad_timestamp",
            extra={"error_type": type(exc).__name__},
        )
        return None


def _encode_claim(record: _ClaimRecord) -> bytes:
    payload = {
        "owner": record.owner,
        "state": record.state.value,
        "expires_at": record.expires_at.astimezone(timezone.utc).isoformat(),
        "empty_start": (
            None
            if record.empty_start is None
            else record.empty_start.astimezone(timezone.utc).isoformat()
        ),
        "empty_end": (
            None
            if record.empty_end is None
            else record.empty_end.astimezone(timezone.utc).isoformat()
        ),
        "empty_expires_at": (
            None
            if record.empty_expires_at is None
            else record.empty_expires_at.astimezone(timezone.utc).isoformat()
        ),
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def _decode_claim(raw: bytes, key: str) -> _ClaimRecord | None:
    if len(raw) > _MAX_CLAIM_BYTES:
        logger.warning(
            "polymarket_prewarm_claim_oversized",
            extra={"key": key, "size": len(raw)},
        )
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        logger.warning(
            "polymarket_prewarm_claim_corrupt",
            extra={"key": key, "error_type": type(exc).__name__},
        )
        return None
    if not isinstance(payload, dict):
        return None
    owner = payload.get("owner")
    raw_state = payload.get("state")
    expires_at = _parse_iso_utc(payload.get("expires_at"))
    if (
        not isinstance(owner, str)
        or not owner
        or raw_state not in (_ClaimState.CLAIMED.value, _ClaimState.RELEASED.value)
        or expires_at is None
    ):
        return None
    return _ClaimRecord(
        owner=owner,
        state=_ClaimState(raw_state),
        expires_at=expires_at,
        empty_start=_parse_iso_utc(payload.get("empty_start")),
        empty_end=_parse_iso_utc(payload.get("empty_end")),
        empty_expires_at=_parse_iso_utc(payload.get("empty_expires_at")),
    )


def _peer_empty_covers(
    record: _ClaimRecord, request: BarEnsureRequest, now: datetime, key: str
) -> bool:
    if (
        record.state is not _ClaimState.RELEASED
        or record.empty_start is None
        or record.empty_end is None
        or record.empty_expires_at is None
        or record.empty_start >= record.empty_end
    ):
        return False
    max_empty_expiry = now + timedelta(
        seconds=_PREWARM_EMPTY_HINT_TTL_SECONDS + _PREWARM_CLAIM_CLOCK_SKEW_SECONDS
    )
    if record.empty_expires_at > max_empty_expiry:
        logger.warning("polymarket_prewarm_claim_empty_expiry_out_of_bounds", extra={"key": key})
        return False
    return (
        record.empty_expires_at > now
        and record.empty_start <= request.window_start
        and record.empty_end >= request.window_end
    )


def _live_peer_claim(record: _ClaimRecord, now: datetime, key: str) -> bool:
    if record.state is not _ClaimState.CLAIMED:
        return False
    max_claim_expiry = now + timedelta(
        seconds=_PREWARM_CLAIM_TTL_SECONDS + _PREWARM_CLAIM_CLOCK_SKEW_SECONDS
    )
    if record.expires_at > max_claim_expiry:
        logger.warning("polymarket_prewarm_claim_expiry_out_of_bounds", extra={"key": key})
        return False
    return record.expires_at > now


def _try_acquire_claim(
    cas: ConditionalWriteBackend, request: BarEnsureRequest, owner: str
) -> _ClaimProbe:
    key = _claim_key(request)
    now = _utc_now()
    try:
        raw, version = cas.read_bytes_with_version(key)
    except FileNotFoundError:
        logger.debug("polymarket_prewarm_claim_absent", extra={"key": key})
        raw = None
        version = ABSENT_VERSION
    if raw is not None:
        record = _decode_claim(raw, key)
        if record is not None and _peer_empty_covers(record, request, now, key):
            return _ClaimProbe(_ProbeKind.PEER_EMPTY)
        if record is not None and _live_peer_claim(record, now, key):
            return _ClaimProbe(_ProbeKind.HELD_BY_PEER)
    claimed = _ClaimRecord(
        owner=owner,
        state=_ClaimState.CLAIMED,
        expires_at=now + timedelta(seconds=_PREWARM_CLAIM_TTL_SECONDS),
    )
    try:
        new_version = cas.write_bytes_if_match(key, _encode_claim(claimed), version)
    except StorageWriteConflictError:
        logger.debug("polymarket_prewarm_claim_contended", extra={"key": key})
        return _ClaimProbe(_ProbeKind.HELD_BY_PEER)
    return _ClaimProbe(_ProbeKind.ACQUIRED, _HeldClaim(key, owner, new_version))


def _release_claim(
    cas: ConditionalWriteBackend,
    held: _HeldClaim,
    empty_window: tuple[datetime, datetime] | None = None,
) -> None:
    now = _utc_now()
    released = _ClaimRecord(
        owner=held.owner,
        state=_ClaimState.RELEASED,
        expires_at=now,
        empty_start=None if empty_window is None else empty_window[0],
        empty_end=None if empty_window is None else empty_window[1],
        empty_expires_at=(
            None
            if empty_window is None
            else now + timedelta(seconds=_PREWARM_EMPTY_HINT_TTL_SECONDS)
        ),
    )
    try:
        cas.write_bytes_if_match(held.key, _encode_claim(released), held.version)
    except StorageWriteConflictError:
        logger.debug("polymarket_prewarm_claim_release_superseded", extra={"key": held.key})
    except (OSError, RuntimeError) as exc:
        # Lease is TTL-bounded; a transient release failure must never mask an earlier exception
        # or abort cleanup of sibling held claims.
        logger.warning(
            "polymarket_prewarm_claim_release_failed",
            extra={"key": held.key, "error_type": type(exc).__name__},
        )


class PolymarketBarFetcher:
    # A live-tail window is fetched and delivered; only its provably-final part is stored durably.
    dataset = Dataset(CLIENT_VENUE_TRADES, lag_guarded=False, remembers_empty=False)

    def __init__(
        self,
        stamp_backend: "StorageBackend",
        durable_cache: "DurableBarCache",
        source: "PolymarketBarSource",
        expiries: Mapping[str, datetime],
        handoff: PolymarketJobHandoff,
    ) -> None:
        self._stamp_backend = stamp_backend
        self._durable_cache = durable_cache
        self._source = source
        self._handoff = handoff
        self._expiries = expiries
        # Per-job observability, mutated on the calling thread only and read by the caller's summary
        # log.
        self.served_from_disk = 0
        self.served_from_s3 = 0
        self.durable_misses = 0
        self.live_tail_misses = 0
        self.raced_refetches = 0
        self.coalesced_hits = 0
        # Units whose fetch failed in transport; the job proceeds without them (standing order 13).
        self.fetch_errors: dict[BarEnsureRequest, BaseException] = {}

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        return None

    def _fetch(self, request: BarEnsureRequest) -> "List[Bar]":
        return self._source.fetch_window(
            instrument_id=request.instrument_id,
            start=request.window_start,
            end=request.window_end,
            frequency=request.frequency,
        )

    def _durable_end(self, request: BarEnsureRequest, horizon: datetime) -> datetime:
        if self._expiries[request.instrument_id] <= horizon:
            return request.window_end
        return min(request.window_end, horizon)

    def _any_tier_covers(
        self, instrument_id: str, frequency: str, start: datetime, end: datetime
    ) -> bool:
        return any(
            (coverage := read_durable_coverage(tier, instrument_id, frequency)) is not None
            and coverage.covers(start, end)
            for tier in self._durable_cache.tiers
        )

    def _write_uncovered_tiers(
        self,
        request: BarEnsureRequest,
        durable_end: datetime,
        durable_bars: "List[Bar]",
    ) -> None:
        """Write ``durable_bars`` only to tiers that do not already cover ``[start, durable_end)``.

        Never shrinks wider coverage already written by a peer on any tier.
        """
        uncovered_tiers = [
            tier
            for tier in self._durable_cache.tiers
            if not (
                (existing := read_durable_coverage(tier, request.instrument_id, request.frequency))
                is not None
                and existing.covers(request.window_start, durable_end)
            )
        ]
        if len(uncovered_tiers) == len(self._durable_cache.tiers):
            self._durable_cache.write_all(
                request.instrument_id,
                request.frequency,
                request.window_start,
                durable_end,
                durable_bars,
            )
            return
        series = SeriesId(request.instrument_id, request.frequency)
        for tier in uncovered_tiers:
            durable_bar_cache.write_durable_bars(
                tier, series, request.window_start, durable_end, durable_bars
            )

    def _stored_version(
        self, request: BarEnsureRequest, tier_index: int, served: "List[Bar]"
    ) -> str:
        """The serving tier's pointer version; an entry written before versioning has none, so its
        id is the content hash of the bars served."""
        coverage = read_durable_coverage(
            self._durable_cache.tiers[tier_index], request.instrument_id, request.frequency
        )
        if coverage is None:
            raise ValueError(
                f"tier {tier_index} served {request.instrument_id} without durable coverage"
            )
        if coverage.version_id is None:
            return content_version_id(durable_parquet_bytes(served))
        return coverage.version_id

    def _serve_durable(
        self, request: BarEnsureRequest, tier_index: int, bars: "List[Bar]", as_of: datetime
    ) -> Outcome:
        if not bars:
            # Coverage proves the wider interval was fetched; this sub-window holds no trades.
            logger.warning(
                "polymarket_prewarm_durable_reuse_zero_bars_contract_excluded",
                extra={
                    "instrument_id": request.instrument_id,
                    "frequency": request.frequency,
                    "bounded_start": request.window_start.isoformat(),
                    "bounded_end": request.window_end.isoformat(),
                    "durable_tier_index": tier_index,
                },
            )
            return Outcome(
                request,
                OutcomeStatus.EMPTY,
                None,
                as_of,
                f"durable tier {tier_index} covers the window but holds no bars in it",
            )
        self._handoff.deliver(request, bars)
        if tier_index == 0:
            self.served_from_disk += 1
        else:
            self.served_from_s3 += 1
        stamp = read_bar_stamp(self._stamp_backend, ensured_data_key(request))
        return Outcome(
            request,
            OutcomeStatus.PRESENT,
            self._stored_version(request, tier_index, bars),
            None if stamp is None else stamp.fetched_at,
            f"served from durable tier {tier_index}",
        )

    def _store_fetched(
        self, request: BarEnsureRequest, bars: "List[Bar]", as_of: datetime
    ) -> Outcome:
        # The job gets the FULL fetched window; the durable store only the provably-final part.
        self._handoff.deliver(request, bars)
        horizon = as_of - BAR_COMPLETENESS_LAG
        durable_end = self._durable_end(request, horizon)
        # Any tier may hold a peer job's write-back (the disk tier is a shared mount), so check all.
        if self._any_tier_covers(
            request.instrument_id, request.frequency, request.window_start, request.window_end
        ):
            self.raced_refetches += 1
        frequency = Frequency(request.frequency)
        durable_bars = [b for b in bars if bar_end_instant(b, frequency) <= durable_end]
        # The id names the stored object. Nothing stored (every bar still inside the lag) leaves
        # only the delivered content to name, and the stamp is then ``complete=False``.
        version_id = content_version_id(durable_parquet_bytes(durable_bars or bars))
        if durable_bars:
            self._write_uncovered_tiers(request, durable_end, durable_bars)
        write_bar_stamp(
            self._stamp_backend,
            ensured_data_key(request),
            request_stamp(request, as_of, TRADE_BAR_SOURCE_VERSION, version_id),
        )
        return Outcome(request, OutcomeStatus.FETCHED, version_id, as_of, "fetched")

    def _record_transport_failure(
        self, request: BarEnsureRequest, as_of: datetime, exc: BaseException
    ) -> Outcome:
        failed = fetch_failed_outcome(request, as_of, exc)
        logger.warning(
            "polymarket_prewarm_unit_skipped",
            extra={
                "instrument_id": request.instrument_id,
                "frequency": request.frequency,
                "bounded_start": request.window_start.isoformat(),
                "bounded_end": request.window_end.isoformat(),
                "reason": clean_vendor_text(failed.detail),
            },
        )
        self.fetch_errors[request] = exc
        return failed

    @staticmethod
    def _record_empty(request: BarEnsureRequest, as_of: datetime, detail: str) -> Outcome:
        logger.warning(
            "polymarket_prewarm_zero_trade_contract_excluded",
            extra={
                "instrument_id": request.instrument_id,
                "frequency": request.frequency,
                "bounded_start": request.window_start.isoformat(),
                "bounded_end": request.window_end.isoformat(),
            },
        )
        return Outcome(request, OutcomeStatus.EMPTY, None, as_of, detail)

    def _worker_coordinated(
        self, cas: ConditionalWriteBackend, request: BarEnsureRequest, owner: str
    ) -> _WorkerResult:
        probe = _try_acquire_claim(cas, request, owner)
        if probe.kind is _ProbeKind.HELD_BY_PEER:
            return _WorkerResult(_WorkerKind.HELD_BY_PEER)
        if probe.kind is _ProbeKind.PEER_EMPTY:
            return _WorkerResult(_WorkerKind.PEER_EMPTY)
        held = probe.held
        if held is None:
            raise RuntimeError(f"acquired prewarm claim without token for {request.instrument_id}")
        handed_off = False
        released = False
        try:
            if self._any_tier_covers(
                request.instrument_id, request.frequency, request.window_start, request.window_end
            ):
                _release_claim(cas, held)
                released = True
                return _WorkerResult(_WorkerKind.PEER_STORED)
            try:
                bars = self._fetch(request)
            except (DataApiRetriesExhaustedError, TransientVenueError) as exc:
                _release_claim(cas, held)
                released = True
                return _WorkerResult(_WorkerKind.FAILED, error=exc)
            if not bars:
                _release_claim(cas, held, empty_window=(request.window_start, request.window_end))
                released = True
                return _WorkerResult(_WorkerKind.EMPTY)
            handed_off = True
            return _WorkerResult(_WorkerKind.FETCHED, bars=tuple(bars), held=held)
        finally:
            if not handed_off and not released:
                _release_claim(cas, held)

    def _fetch_direct(
        self,
        requests: Sequence[BarEnsureRequest],
        as_of: datetime,
        results: dict[BarEnsureRequest, Outcome],
    ) -> None:
        executor = ThreadPoolExecutor(max_workers=self._handoff.max_workers)
        try:
            futures = {executor.submit(self._fetch, r): r for r in requests}
            for future in as_completed(futures):
                request = futures[future]
                try:
                    bars = future.result()
                except (DataApiRetriesExhaustedError, TransientVenueError) as exc:
                    results[request] = self._record_transport_failure(request, as_of, exc)
                    self._handoff.on_done()
                    continue
                if bars:
                    results[request] = self._store_fetched(request, bars, as_of)
                else:
                    results[request] = self._record_empty(
                        request, as_of, "the Data API returned no trades in the window"
                    )
                self._handoff.on_done()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def _recheck_durable(
        self,
        pending: Sequence[BarEnsureRequest],
        as_of: datetime,
        results: dict[BarEnsureRequest, Outcome],
    ) -> list[BarEnsureRequest]:
        remaining: list[BarEnsureRequest] = []
        for request in pending:
            reuse = self._durable_cache.read_covering(
                request.instrument_id, request.frequency, request.window_start, request.window_end
            )
            if reuse is None:
                remaining.append(request)
                continue
            results[request] = self._serve_durable(request, reuse[0], reuse[1], as_of)
            self.coalesced_hits += 1
            self._handoff.on_done()
        return remaining

    def _apply_coordinated_result(
        self,
        wave: _CoordinatedWave,
        request: BarEnsureRequest,
        worker_result: _WorkerResult,
    ) -> bool:
        """Apply one completed coordinated worker result on the main thread.

        Returns True when ``request`` is settled, or False when it must be retried in a later wave.
        """
        if worker_result.kind is _WorkerKind.HELD_BY_PEER:
            return False
        if worker_result.kind is _WorkerKind.PEER_STORED:
            reuse = self._durable_cache.read_covering(
                request.instrument_id, request.frequency, request.window_start, request.window_end
            )
            if reuse is None:
                return False
            wave.results[request] = self._serve_durable(request, reuse[0], reuse[1], wave.as_of)
            self.coalesced_hits += 1
            self._handoff.on_done()
            return True
        if worker_result.kind is _WorkerKind.PEER_EMPTY:
            wave.results[request] = self._record_empty(
                request, wave.as_of, "peer confirmed no trades in the window"
            )
            self.coalesced_hits += 1
            self._handoff.on_done()
            return True
        if worker_result.kind is _WorkerKind.FAILED:
            if worker_result.error is None:
                raise RuntimeError(f"missing transport error for {request.instrument_id}")
            wave.results[request] = self._record_transport_failure(
                request, wave.as_of, worker_result.error
            )
            self._handoff.on_done()
            return True
        if worker_result.kind is _WorkerKind.EMPTY:
            wave.results[request] = self._record_empty(
                request, wave.as_of, "the Data API returned no trades in the window"
            )
            self._handoff.on_done()
            return True
        held = worker_result.held
        try:
            wave.results[request] = self._store_fetched(
                request, list(worker_result.bars), wave.as_of
            )
        finally:
            if held is not None:
                _release_claim(wave.cas, held)
                wave.released_claims.add(held)
        self._handoff.on_done()
        return True

    @staticmethod
    def _release_dangling_claims(
        wave: _CoordinatedWave,
        futures: Mapping[Future[_WorkerResult], BarEnsureRequest],
    ) -> None:
        for future in futures:
            if future.done() and not future.cancelled() and future.exception() is None:
                res = future.result()
                if res.held is not None and res.held not in wave.released_claims:
                    _release_claim(wave.cas, res.held)
                    wave.released_claims.add(res.held)

    def _drain_coordinated_wave(
        self,
        wave: _CoordinatedWave,
        futures: Mapping[Future[_WorkerResult], BarEnsureRequest],
    ) -> list[BarEnsureRequest]:
        next_pending: list[BarEnsureRequest] = []
        for future in as_completed(futures):
            request = futures[future]
            worker_result = future.result()
            settled = self._apply_coordinated_result(wave, request, worker_result)
            if not settled:
                next_pending.append(request)
        return next_pending

    def _fetch_coordinated(
        self,
        cas: ConditionalWriteBackend,
        requests: Sequence[BarEnsureRequest],
        as_of: datetime,
        results: dict[BarEnsureRequest, Outcome],
    ) -> None:
        owner = uuid.uuid4().hex
        pending = list(requests)
        if self._handoff.max_workers > 1 and len(pending) > 1:
            offset = int(owner[:8], 16) % len(pending)
            pending = pending[offset:] + pending[:offset]
        wait_started = time.monotonic()
        active_wave = _CoordinatedWave(cas, as_of, results, set())
        active_futures: Mapping[Future[_WorkerResult], BarEnsureRequest] | None = None
        executor = ThreadPoolExecutor(max_workers=self._handoff.max_workers)
        try:
            while pending:
                before = len(pending)
                active_wave = _CoordinatedWave(cas, as_of, results, set())
                active_futures = {
                    executor.submit(self._worker_coordinated, cas, req, owner): req
                    for req in pending
                }
                held = self._drain_coordinated_wave(active_wave, active_futures)
                active_futures = None
                pending = self._recheck_durable(held, as_of, results)
                if not pending:
                    break
                if len(pending) < before:
                    wait_started = time.monotonic()
                    continue
                waited = time.monotonic() - wait_started
                if waited >= _PREWARM_CLAIM_MAX_WAIT_SECONDS:
                    raise FetchClaimHeldError(_PREWARM_CLAIM_PK, _claim_key(pending[0]), waited)
                time.sleep(_PREWARM_CLAIM_POLL_SECONDS)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            if active_futures is not None:
                self._release_dangling_claims(active_wave, active_futures)

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        results: dict[BarEnsureRequest, Outcome] = {}
        uncovered: list[BarEnsureRequest] = []
        for request in batch:
            reuse = self._durable_cache.read_covering(
                request.instrument_id, request.frequency, request.window_start, request.window_end
            )
            if reuse is None:
                uncovered.append(request)
                continue
            results[request] = self._serve_durable(request, reuse[0], reuse[1], as_of)
            self._handoff.on_done()
        self.durable_misses = len(uncovered)
        horizon = as_of - BAR_COMPLETENESS_LAG
        self.live_tail_misses = sum(
            1 for r in uncovered if self._expiries[r.instrument_id] > horizon
        )
        if uncovered:
            cas = self._durable_cache.tiers[-1].cas_writer()
            coordinated = (
                [r for r in uncovered if self._durable_end(r, horizon) >= r.window_end]
                if cas is not None
                else []
            )
            coordinated_set = set(coordinated)
            direct = [r for r in uncovered if r not in coordinated_set]
            if coordinated and cas is not None:
                self._fetch_coordinated(cas, coordinated, as_of, results)
            if direct:
                self._fetch_direct(direct, as_of, results)
        return tuple(results[request] for request in batch)
