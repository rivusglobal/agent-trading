"""``PeriodCacheCoordinator``: tiered local-disk/S3 caching and cross-process fetch
coordination for ``PeriodFetchSource`` clients.

Read order per ``(source_id, symbol, period)``: hot local, S3 cold, then a
coalesced live fetch written back via ``CacheWritePlan``.
``source.is_period_satisfied`` is the single check for both confirmed-empty (a
durable hit, not refetched forever) and the disposition read rule.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.feather as pa_feather
import pyarrow.parquet as pa_parquet

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodFetchSource
from rivus.core.market_data.cache.write_plan import (
    CacheWritePlan,
    apply_write_plan,
    commit_marker_key,
    read_committed_bytes,
)
from rivus.core.market_data.fetch.coalescer import coalesce_fetch
from rivus.core.market_data.fetch.types import CoalesceFetchSteps
from rivus.core.market_data.paths import bar_cache_slug, get_rivus_runtime_dir, get_storage_backend

_PERIOD_CACHE_CLAIM_PK = "period-cache-claim"


def cold_store_key(source_id: str, symbol: str, period: CachePeriod, suffix: str) -> str:
    """The cold-store key for one ``(source_id, symbol, period)`` artifact
    under the given ``suffix`` -- shared by both a source's own payload
    (``suffix=source.artifact_suffix``) and any companion sidecar an adapter
    keys the same way (e.g. a disposition sidecar under a different suffix),
    so the two can never silently diverge into two different naming schemes.
    """
    safe_symbol = bar_cache_slug(symbol)
    return f"{source_id}/consolidated/{safe_symbol}_{period.key}{suffix}"


@dataclass(frozen=True)
class CompanionWritePlan:
    """One adapter-supplied companion plan for ``read_or_fetch_with_companions``.

    ``deletes``/``writes`` apply around the payload write (companion deletes, companion
    writes, payload, commit marker). ``after_commit`` runs once, only after the plan is
    durable: raising earlier would inspect state that was never persisted.
    """

    deletes: tuple[str, ...]
    writes: tuple[tuple[str, bytes], ...]
    after_commit: Callable[[], None]


@dataclass(frozen=True)
class PeriodFetchOutcome:
    """Result of `read_or_fetch_with_companions`.

    ``table`` is always valid and current. ``fetched_here`` is True iff this call's own live fetch
    ran (so ``companion_plan``'s writeback ran), False for a durable hit or a peer's coalesced
    write.
    """

    table: pa.Table
    fetched_here: bool


def _serialize_table(table: pa.Table, artifact_suffix: str) -> bytes:
    buf = io.BytesIO()
    if artifact_suffix == ".feather":
        pa_feather.write_feather(table, buf, compression="zstd")
    else:
        pa_parquet.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def _deserialize_table(data: bytes, artifact_suffix: str) -> pa.Table:
    buf = io.BytesIO(data)
    if artifact_suffix == ".feather":
        return pa_feather.read_table(buf)
    return pa_parquet.read_table(buf)


@dataclass(frozen=True)
class DateColumnWindow:
    """``[start, end]`` over a column of ISO dates or timestamps (first 10 characters)."""

    date_column: str
    start: date
    end: date


class PeriodCacheCoordinator:
    """Drives any `PeriodFetchSource` through tiered caching + coalescing."""

    def __init__(self, storage: StorageBackend, hot_root: Path) -> None:
        self._storage = storage
        self._hot_root = hot_root

    @classmethod
    def for_runtime(cls) -> PeriodCacheCoordinator:
        """The process's storage backend with the runtime dir's ``period-cache-hot`` tier."""
        return cls(
            storage=get_storage_backend(), hot_root=get_rivus_runtime_dir() / "period-cache-hot"
        )

    def read_window(
        self,
        source: PeriodFetchSource,
        symbol: str,
        periods: Iterable[CachePeriod],
        window: DateColumnWindow,
    ) -> pa.Table:
        """Every period read through the cache, restricted to the rows dated inside ``window``.

        A window that does not align to period boundaries means a cached period's table may
        carry rows outside it.
        """
        combined = pa.concat_tables(
            [self.read_or_fetch(source, symbol, period) for period in periods]
        )
        if combined.num_rows == 0:
            return combined
        dates = [
            date.fromisoformat(raw[:10]) for raw in combined.column(window.date_column).to_pylist()
        ]
        return combined.filter(pa.array([window.start <= day <= window.end for day in dates]))

    def _cold_store_key(self, source: PeriodFetchSource, symbol: str, period: CachePeriod) -> str:
        return cold_store_key(source.source_id, symbol, period, source.artifact_suffix)

    def payload_key(self, source: PeriodFetchSource, symbol: str, period: CachePeriod) -> str:
        """The cold-store payload key for ``(symbol, period)`` -- exposed so an
        adapter using `read_or_fetch_with_companions` can key its own
        companion sidecars (e.g. a disposition) consistently, without
        duplicating this format."""
        return self._cold_store_key(source, symbol, period)

    def invalidate(self, source: PeriodFetchSource, symbol: str, period: CachePeriod) -> None:
        """Delete the payload artifact (hot file + cold payload + commit
        marker) for ``(symbol, period)`` so the next read is a genuine miss.
        Companion sidecars an adapter wrote via `read_or_fetch_with_companions`
        (e.g. a disposition) are left untouched -- callers that need those
        cleared too must delete them explicitly via their own key builder."""
        hot_path = self._hot_path(source, symbol, period)
        if hot_path.exists():
            hot_path.unlink()
        payload_key = self._cold_store_key(source, symbol, period)
        self._storage.delete(payload_key)
        self._storage.delete(commit_marker_key(payload_key))

    def _hot_path(self, source: PeriodFetchSource, symbol: str, period: CachePeriod) -> Path:
        safe_symbol = bar_cache_slug(symbol)
        return (
            self._hot_root
            / source.source_id
            / f"{safe_symbol}_{period.key}{source.artifact_suffix}"
        )

    def _read_hot(
        self, source: PeriodFetchSource, symbol: str, period: CachePeriod
    ) -> pa.Table | None:
        hot_path = self._hot_path(source, symbol, period)
        if not hot_path.exists():
            return None
        return _deserialize_table(hot_path.read_bytes(), source.artifact_suffix)

    def _hydrate_hot(
        self, source: PeriodFetchSource, symbol: str, period: CachePeriod, table: pa.Table
    ) -> None:
        hot_path = self._hot_path(source, symbol, period)
        hot_path.parent.mkdir(parents=True, exist_ok=True)
        hot_path.write_bytes(_serialize_table(table, source.artifact_suffix))

    def _read_cold(
        self, source: PeriodFetchSource, symbol: str, period: CachePeriod
    ) -> pa.Table | None:
        payload_key = self._cold_store_key(source, symbol, period)
        data = read_committed_bytes(self._storage, payload_key)
        if data is None:
            return None
        return _deserialize_table(data, source.artifact_suffix)

    def peek(self, source: PeriodFetchSource, symbol: str, period: CachePeriod) -> pa.Table | None:
        """Read-only tier check for ``(symbol, period)``: hot, then cold (hydrating hot).

        Returns ``None`` on a miss; never fetches.
        """
        hot_table = self._read_hot(source, symbol, period)
        if hot_table is not None and source.is_period_satisfied(symbol, period, hot_table):
            return hot_table
        cold_table = self._read_cold(source, symbol, period)
        if cold_table is not None and source.is_period_satisfied(symbol, period, cold_table):
            self._hydrate_hot(source, symbol, period, cold_table)
            return cold_table
        return None

    def read_or_fetch(
        self, source: PeriodFetchSource, symbol: str, period: CachePeriod
    ) -> pa.Table:
        """Return `source`'s data for ``(symbol, period)``, fetching live and
        writing back through every tier only on a genuine miss."""

        def _writeback(table: pa.Table) -> None:
            plan = CacheWritePlan(
                companion_deletes=(),
                companion_writes=(),
                payload_key=self._cold_store_key(source, symbol, period),
                payload_bytes=_serialize_table(table, source.artifact_suffix),
            )
            apply_write_plan(self._storage, plan)
            self._hydrate_hot(source, symbol, period, table)

        return self._read_or_fetch(source, symbol, period, writeback=_writeback).table

    def read_or_fetch_with_companions(
        self,
        source: PeriodFetchSource,
        symbol: str,
        period: CachePeriod,
        *,
        companion_plan: Callable[[pa.Table], CompanionWritePlan],
    ) -> PeriodFetchOutcome:
        """``read_or_fetch`` with adapter sidecar deletes/writes and a post-commit hook around
        the payload write.

        ``companion_plan`` is required: an adapter with none returns an empty
        :class:`CompanionWritePlan` explicitly.
        """

        def _writeback(table: pa.Table) -> None:
            plan_extra = companion_plan(table)
            plan = CacheWritePlan(
                companion_deletes=plan_extra.deletes,
                companion_writes=plan_extra.writes,
                payload_key=self._cold_store_key(source, symbol, period),
                payload_bytes=_serialize_table(table, source.artifact_suffix),
            )
            apply_write_plan(self._storage, plan)
            self._hydrate_hot(source, symbol, period, table)
            plan_extra.after_commit()

        return self._read_or_fetch(source, symbol, period, writeback=_writeback)

    def _read_or_fetch(
        self,
        source: PeriodFetchSource,
        symbol: str,
        period: CachePeriod,
        *,
        writeback: Callable[[pa.Table], None],
    ) -> PeriodFetchOutcome:
        peeked = self.peek(source, symbol, period)
        if peeked is not None:
            return PeriodFetchOutcome(table=peeked, fetched_here=False)

        def _still_needed() -> bool:
            return self.peek(source, symbol, period) is None

        def _fetch() -> pa.Table:
            return source.fetch_period(symbol, period)

        result = coalesce_fetch(
            pk=_PERIOD_CACHE_CLAIM_PK,
            sk=f"{source.source_id}/{symbol}/{period.key}",
            steps=CoalesceFetchSteps(
                still_needed=_still_needed,
                fetch=_fetch,
                writeback=writeback,
                invalidate_local_view=lambda: None,
            ),
        )
        if result.value is not None:
            return PeriodFetchOutcome(table=result.value, fetched_here=True)

        # A peer's live fetch resolved this while we waited; re-derive from
        # durable state exactly as a fresh top-of-loop cold-store hit would.
        peer_table = self._read_cold(source, symbol, period)
        if peer_table is None:
            raise RuntimeError(
                f"period_cache_coordinator: coalesced miss for "
                f"{source.source_id}/{symbol}/{period.key} but no durable "
                "result is present -- this is an invariant violation, not a "
                "recoverable state."
            )
        self._hydrate_hot(source, symbol, period, peer_table)
        return PeriodFetchOutcome(table=peer_table, fetched_here=False)
