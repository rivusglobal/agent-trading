"""Shared insert-if-absent monthly cold-store shard writer for bar ingestion jobs.

Writes monthly feather shards under ``bar/consolidated/`` using compare-and-swap
(``ConditionalWriteBackend``) and per-(instrument, frequency) fetch claims, then records
the proven ``PRESENT`` span in the coverage ledger. Pre-existing rows are never overwritten;
bars inside ``IMMUTABILITY_LAG`` (24h) are excluded so the cold store never persists
still-forming or mutable tail bars.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from rivus.core.infra.storage.base import ABSENT_VERSION, ConditionalWriteBackend, StorageBackend
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.bars.provider import (
    _BAR_CONSOLIDATED_PREFIX,
    _consolidated_shard_filename,
    _get_cold_store_backend,
    _merge_bar_rows_into_feather_bytes,
    _on_cold_shards_written,
    _safe_id,
    bar_backfill_claim_key,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
)
from rivus.core.market_data.coverage_ledger_hook import (
    current_series_epoch,
    require_coverage_ledger,
)
from rivus.core.market_data.fetch.coalescer import ClaimOutcome, fetch_claim
from rivus.core.market_data.fetch.governor import bucket_for_instrument
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarShardTarget

logger = logging.getLogger(__name__)

IMMUTABILITY_LAG = timedelta(hours=24)
COL_TIMESTAMP = "timestamp"

ClaimFactory = Callable[[str, str], AbstractContextManager[bool]]


@dataclass(frozen=True)
class ColdBarRecord:
    """One bar to persist into a monthly cold-store shard (volume already in base units)."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    base_volume: float
    quote_volume: float

    @classmethod
    def from_bar(cls, bar: Bar, *, quote_volume: float | None = None) -> ColdBarRecord:
        inferred_quote = bar.volume * bar.close if quote_volume is None else quote_volume
        return cls(
            timestamp=bar.timestamp.astimezone(timezone.utc),
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
            base_volume=bar.volume,
            quote_volume=inferred_quote,
        )


@dataclass(frozen=True)
class ColdBarsRunContext:
    """Shared run context for cold-store bar ingestion jobs."""

    now: datetime
    dry_run: bool
    events: list[dict[str, object]]


@dataclass(frozen=True)
class ColdBarWriteTarget:
    """Target ``(instrument_id, frequency)`` for one cold-store insert-if-absent write."""

    instrument_id: str
    frequency: str
    now: datetime | None = None


@dataclass(frozen=True)
class ColdShardWriteResult:
    """Summary of one (instrument, frequency, month) insert-if-absent edit."""

    instrument_id: str
    frequency: str
    month: str
    shard_key: str
    rows_added: int
    written: bool


def shard_key(instrument_id: str, frequency: str, month: str) -> str:
    """Cold-store consolidated shard object key for ``(instrument_id, frequency, month)``."""
    sid = _safe_id(instrument_id)
    return f"{_BAR_CONSOLIDATED_PREFIX}{_consolidated_shard_filename(sid, frequency, month)}"


def cold_store_backend() -> StorageBackend:
    """Return the configured cold-store storage backend or raise."""
    backend = _get_cold_store_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend configured; refusing to run")
    return backend


@contextmanager
def default_claim(instrument_id: str, frequency: str) -> Iterator[bool]:
    """Per-(instrument, frequency) distributed claim shared with prewarm cold-store write-back."""
    pk, sk = bar_backfill_claim_key(instrument_id, frequency)
    with fetch_claim(pk=pk, sk=sk) as outcome:
        yield outcome is ClaimOutcome.ACQUIRED


def immutable_end(end: datetime, now: datetime) -> datetime:
    """Clip ``end`` to ``now - IMMUTABILITY_LAG`` (hour-floored, UTC)."""
    horizon = (now.astimezone(timezone.utc) - IMMUTABILITY_LAG).replace(
        minute=0, second=0, microsecond=0
    )
    return min(end.astimezone(timezone.utc), horizon)


def _existing_timestamps(existing_bytes: bytes | None) -> set[pd.Timestamp]:
    if existing_bytes is None:
        return set()
    frame = pd.read_feather(io.BytesIO(existing_bytes))
    if frame.empty or COL_TIMESTAMP not in frame.columns:
        return set()
    return set(pd.to_datetime(frame[COL_TIMESTAMP], utc=True))


def _row_dict(record: ColdBarRecord, instrument_id: str) -> dict[str, object]:
    return {
        COL_TIMESTAMP: record.timestamp,
        "open": record.open,
        "high": record.high,
        "low": record.low,
        "close": record.close,
        "volume": record.volume,
        "quote_volume": record.quote_volume,
        "base_volume": record.base_volume,
        "instrument_id": instrument_id,
    }


def _record_cold_bar_coverage(
    target: ColdBarWriteTarget,
    records: Sequence[ColdBarRecord],
    *,
    now: datetime,
) -> None:
    """Record the proven ``PRESENT`` span in the coverage ledger after shards land."""
    timestamps = [rec.timestamp.astimezone(timezone.utc) for rec in records]
    present_start = min(timestamps)
    delta = FREQUENCY_DELTAS[Frequency(target.frequency)]
    utc_now = now.astimezone(timezone.utc)
    present_end = min(
        max(timestamps) + delta,
        recordable_coverage_end(target.instrument_id, utc_now, target.frequency),
    )
    if present_start >= present_end:
        return
    series_key = SeriesId(target.instrument_id, target.frequency).coverage_key
    require_coverage_ledger().record(
        series_key,
        SeriesConvention.VERIFIED,
        CoverageInterval(
            present_start,
            present_end,
            CoverageKind.PRESENT,
            bucket_for_instrument(target.instrument_id),
            utc_now,
            None,
        ),
        utc_now,
    )


def write_cold_bars_insert_absent(
    target: ColdBarWriteTarget,
    records: Sequence[ColdBarRecord],
    *,
    backend: StorageBackend,
    claim: ClaimFactory = default_claim,
    dry_run: bool = False,
) -> list[ColdShardWriteResult]:
    """Insert missing bars into monthly cold-store shards for one ``(instrument_id, frequency)``.

    Pre-existing rows in any monthly shard are left untouched; writes are compare-and-swap.
    Refuses to write into a month whose year already has a consolidated yearly shard.
    Records the proven ``PRESENT`` interval in the coverage ledger after all shard bytes land.
    """
    instrument_id, frequency = target.instrument_id, target.frequency
    if not isinstance(backend, ConditionalWriteBackend):
        raise TypeError(f"{type(backend).__name__} lacks compare-and-swap writes; refusing to run")
    if not records:
        return []
    series_key = SeriesId(instrument_id, frequency).coverage_key
    by_month: dict[str, list[ColdBarRecord]] = {}
    for record in records:
        month = record.timestamp.astimezone(timezone.utc).strftime("%Y%m")
        by_month.setdefault(month, []).append(record)

    results: list[ColdShardWriteResult] = []
    wrote_any = False
    with claim(instrument_id, frequency) as acquired:
        if not acquired:
            raise RuntimeError(
                f"claim_not_acquired: another writer holds ({instrument_id!r}, {frequency!r})"
            )
        for month in sorted(by_month):
            key = shard_key(instrument_id, frequency, month)
            yearly_key = shard_key(instrument_id, frequency, f"{month[:4]}_Y")
            if backend.exists(yearly_key):
                raise RuntimeError(
                    f"yearly shard {yearly_key!r} exists; refusing to write monthly {key!r}"
                )
            try:
                existing_bytes, version = backend.read_bytes_with_version(key)
            except FileNotFoundError:
                existing_bytes, version = None, ABSENT_VERSION
            present = _existing_timestamps(existing_bytes)
            absent = [
                rec
                for rec in sorted(by_month[month], key=lambda item: item.timestamp)
                if pd.Timestamp(rec.timestamp) not in present
            ]
            if not absent:
                results.append(
                    ColdShardWriteResult(
                        instrument_id=instrument_id,
                        frequency=frequency,
                        month=month,
                        shard_key=key,
                        rows_added=0,
                        written=False,
                    )
                )
                continue
            if dry_run:
                results.append(
                    ColdShardWriteResult(
                        instrument_id=instrument_id,
                        frequency=frequency,
                        month=month,
                        shard_key=key,
                        rows_added=len(absent),
                        written=False,
                    )
                )
                continue
            merged_bytes = _merge_bar_rows_into_feather_bytes(
                existing_bytes,
                [_row_dict(rec, instrument_id) for rec in absent],
                BarShardTarget(
                    instrument_id,
                    frequency,
                    month,
                    shard_key=f"{instrument_id}/{month}",
                    epoch=current_series_epoch(series_key),
                    keep_out_of_window_rows=True,
                ),
            )
            backend.write_bytes_if_match(key, merged_bytes, version)
            wrote_any = True
            results.append(
                ColdShardWriteResult(
                    instrument_id=instrument_id,
                    frequency=frequency,
                    month=month,
                    shard_key=key,
                    rows_added=len(absent),
                    written=True,
                )
            )
        if wrote_any:
            _on_cold_shards_written(backend, SeriesId(instrument_id, frequency))
        if not dry_run:
            _record_cold_bar_coverage(
                target,
                records,
                now=datetime.now(timezone.utc) if target.now is None else target.now,
            )
    return results
