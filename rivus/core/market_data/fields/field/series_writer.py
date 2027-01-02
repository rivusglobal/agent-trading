"""Write one field series file: read what is there, derive the new frame, rename it into place.

A canonical series also has an identity in the coverage ledger (content digest, rows, last
stamp). The writer records it around the rename and refuses to write over a file that is not the
recorded one (:class:`FieldSeriesDivergedError`); a reader compares with
:func:`series_file_state`.

The canonical series lives on a share replicas mount over the network, so file locks are not
relied on. One TTL claim per series (``fetch_claim``, keyed ``<field>:<instrument>``) serializes
the whole read-derive-rename section across processes, so a peer's rows are read before they can
be overwritten. A store private to one process (scratch cache, per-run event root) skips the claim.

The identity is also compare-and-set, so a writer that stalls past the claim TTL cannot write over
a successor. Before its pending record it names its temp file by the file's content; a writer that
finds a pending record renames that file into place first (the writer died, or stalled), derives
from it, and the stalled writer then has nothing left to rename. The stalled writer renames only
while the identity is still its own pending one: a successor whose directory listing missed the
staged file (NFS close-to-open consistency) has moved the identity on, and the stalled write then
fails as contention instead of landing on top of it.
"""

from __future__ import annotations

import glob
import hashlib
import io
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa

from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.feed_delays import check_feed_delay_seconds
from rivus.core.market_data.coverage_ledger import ABSENT_CONTENT, SeriesContent, field_series_key
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.fetch.coalescer import (
    ClaimOutcome,
    FetchClaimUnavailableError,
    fetch_claim,
)
from rivus.core.market_data.fields.constant import (
    FIELD_PARQUET_TIMESTAMP_COL,
    FIELD_PARQUET_VALUE_COL,
    FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS,
    FIELD_SERIES_CLAIM_PK,
    FIELD_SERIES_CLAIM_POLL_SECONDS,
    FIELD_SERIES_TEMP_MAX_AGE_SECONDS,
)
from rivus.core.market_data.fields.field.errors import (
    FieldSeriesDivergedError,
    FieldSeriesWriteContentionError,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.local_file_io import require_local_file_io

logger = logging.getLogger(__name__)

DeriveFrame = Callable[["pd.DataFrame | None"], "pd.DataFrame | None"]
_RETRYABLE_FLUSH_ERRORS = (OSError, RuntimeError, ValueError, pa.ArrowException)


@dataclass(frozen=True)
class FlushResult:
    """Outcome of flushing buffered field observations to parquet."""

    flushed_paths: tuple[Path, ...]
    rows_written: int


class FieldSeriesFlushError(RuntimeError):
    """One or more buffered series files failed to flush atomically.

    Independent files that succeeded remain flushed and cleared from the buffer.
    Every file listed in :attr:`failed` retains its pending observations in the
    buffer (merged with any concurrent appends in original order) for retry.
    """

    def __init__(
        self,
        flushed_paths: tuple[Path, ...],
        failed: tuple[tuple[Path, Exception], ...],
        rows_written: int,
    ) -> None:
        self.flushed_paths = flushed_paths
        self.failed = failed
        self.rows_written = rows_written
        summary = ", ".join(f"{path}: {exc}" for path, exc in failed)
        super().__init__(f"Failed to flush {len(failed)} field series file(s): {summary}")


@dataclass(frozen=True)
class BufferedSeriesMeta:
    """Optional scope and retention metadata attached to a buffered series path."""

    field_name: str | None = None
    root: Path | None = None
    retention: int | None = None


@dataclass(frozen=True)
class StrictAppendGuard:
    """Pre-read disk tail and generation guard for atomic strict-monotonic appends."""

    min_after: datetime | None = None
    expected_gen: int | None = None


@dataclass(frozen=True)
class BufferSnapshot:
    """Point-in-time snapshot of unflushed observations for linearizable read-through."""

    generation: int
    observations: tuple[FieldObservation, ...]
    retention: int | None


@dataclass(frozen=True)
class _QueuedObservation:
    seq: int
    observation: FieldObservation


@dataclass
class _PendingSeries:
    path: Path
    field_name: str | None
    root: Path | None
    retention: int | None
    entries: list[_QueuedObservation]


@dataclass(frozen=True)
class _InFlightBatch:
    path: Path
    field_name: str | None
    root: Path | None
    retention: int | None
    entries: tuple[_QueuedObservation, ...]


def _to_utc_datetime(ts: datetime) -> datetime:
    if ts.tzinfo is timezone.utc:
        return ts
    if ts.tzinfo is None:
        raise ValueError(f"observation timestamp must be tz-aware UTC, got naive {ts!r}")
    if ts.utcoffset() != timedelta(0):
        raise ValueError(
            f"observation timestamp must be UTC (offset {ts.utcoffset()!r}), got {ts!r}"
        )
    return ts.astimezone(timezone.utc)


def merge_series_columns(
    disk_timestamps: Sequence[datetime],
    disk_values: Sequence[float],
    pending: Sequence[FieldObservation],
    *,
    retention: int | None = None,
) -> tuple[list[datetime], list[float]]:
    """Merge on-disk rows with pending observations using last-write-wins timestamp dedupe.

    Shared by both read-through and batch flush so readers observe the exact
    ordering, deduplication, and retention trimming that flush writes to parquet.
    """
    merged: dict[datetime, float] = {}
    for ts, val in zip(disk_timestamps, disk_values, strict=True):
        merged[_to_utc_datetime(ts)] = float(val)
    for obs in pending:
        merged[_to_utc_datetime(obs.timestamp)] = float(obs.value)
    if not merged:
        return [], []
    ordered_ts = sorted(merged)
    if retention is not None and len(ordered_ts) > retention:
        ordered_ts = ordered_ts[-retention:]
    return ordered_ts, [merged[ts] for ts in ordered_ts]


def merge_series_observations(
    existing: pd.DataFrame | None,
    observations: Sequence[FieldObservation],
    *,
    retention: int | None = None,
) -> pd.DataFrame | None:
    """Merge ``observations`` over ``existing`` with UTC sort, last-write-wins, and retention."""
    if not observations:
        return None
    disk_ts: list[datetime] = []
    disk_vals: list[float] = []
    if existing is not None and not existing.empty:
        stamps = pd.to_datetime(existing[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
        disk_ts = [ts.to_pydatetime() for ts in stamps]
        disk_vals = [float(v) for v in existing[FIELD_PARQUET_VALUE_COL]]
    timestamps, values = merge_series_columns(disk_ts, disk_vals, observations, retention=retention)
    return pd.DataFrame(
        {
            FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime(
                [pd.Timestamp(ts) for ts in timestamps], utc=True
            ),
            FIELD_PARQUET_VALUE_COL: values,
        }
    )


@dataclass(frozen=True)
class _BufferScope:
    field_name: str | None = None
    root: Path | None = None
    target_paths: frozenset[Path] | None = None


def _matches_buffer_scope(
    resolved_path: Path,
    field_name: str | None,
    root: Path | None,
    scope: _BufferScope,
) -> bool:
    if scope.target_paths is not None and resolved_path not in scope.target_paths:
        return False
    if scope.field_name is not None and field_name != scope.field_name:
        return False
    if scope.root is not None:
        if root is not None:
            if root != scope.root:
                return False
        elif scope.root not in resolved_path.parents:
            return False
    return True


def _validate_retention(retention: int | None) -> int | None:
    if retention is not None and retention < 1:
        raise ValueError(f"retention must be >= 1 when set, got {retention}")
    return retention


class FieldObservationBuffer:
    """Thread-safe in-memory write buffer for single-process field series parquet files.

    Buffers appended :class:`FieldObservation` values per resolved target path so
    a burst of writes collapses into one atomic read-modify-write per file on
    :meth:`flush`. Reads through :meth:`read_frame`, :meth:`read_observations`,
    and :meth:`snapshot` merge on-disk rows with both queued and in-flight
    observations using :func:`merge_series_columns`.

    The internal lock guards only in-memory metadata and is never held during
    disk I/O. Per-path in-flight tracking prevents concurrent flushes from
    racing on the same file, and failed atomic writes restore their entries
    merged with any concurrent appends in original sequence order.
    """

    def __init__(self, *, retention: int | None = None) -> None:
        self._retention = _validate_retention(retention)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._next_seq = 0
        self._pending: dict[Path, _PendingSeries] = {}
        self._inflight: dict[Path, _InFlightBatch] = {}
        self._flush_gen: dict[Path, int] = {}

    def append(
        self,
        path: Path,
        observation: FieldObservation,
        *,
        field_name: str | None = None,
        root: Path | None = None,
    ) -> None:
        """Buffer one observation for ``path``."""
        self.append_many(path, [observation], field_name=field_name, root=root)

    def append_many(
        self,
        path: Path,
        observations: Sequence[FieldObservation],
        *,
        field_name: str | None = None,
        root: Path | None = None,
    ) -> None:
        """Buffer ``observations`` for ``path`` in arrival order."""
        if not observations:
            return
        meta = BufferedSeriesMeta(field_name=field_name, root=root, retention=self._retention)
        self._enqueue(path, observations, meta=meta, strict_monotonic=False, guard=None)

    def append_strict_many(
        self,
        path: Path,
        observations: Sequence[FieldObservation],
        *,
        meta: BufferedSeriesMeta | None = None,
        guard: StrictAppendGuard | None = None,
    ) -> bool:
        """Buffer ``observations`` after atomically checking generation and strict order.

        Returns ``False`` without enqueuing when ``guard.expected_gen`` does not match the
        buffer's current commit generation for ``path``.
        """
        if not observations:
            return True
        resolved_meta = meta if meta is not None else BufferedSeriesMeta(retention=self._retention)
        _validate_retention(resolved_meta.retention)
        return self._enqueue(
            path,
            observations,
            meta=resolved_meta,
            strict_monotonic=True,
            guard=guard,
        )

    def _enqueue(
        self,
        path: Path,
        observations: Sequence[FieldObservation],
        *,
        meta: BufferedSeriesMeta,
        strict_monotonic: bool,
        guard: StrictAppendGuard | None,
    ) -> bool:
        key = path.resolve(strict=False)
        resolved_root = meta.root.resolve(strict=False) if meta.root is not None else None
        retention = meta.retention if meta.retention is not None else self._retention
        utc_stamps = [_to_utc_datetime(obs.timestamp) for obs in observations]
        min_after = guard.min_after if guard is not None else None
        expected_gen = guard.expected_gen if guard is not None else None
        utc_min_after = _to_utc_datetime(min_after) if min_after is not None else None
        with self._lock:
            if expected_gen is not None and self._flush_gen_locked(key) != expected_gen:
                return False
            if strict_monotonic:
                last_ts = self._last_timestamp_locked(key)
                if utc_min_after is not None and (last_ts is None or utc_min_after > last_ts):
                    last_ts = utc_min_after
                label = meta.field_name if meta.field_name is not None else key.parent.name
                for ts in utc_stamps:
                    if last_ts is not None and ts <= last_ts:
                        raise ValueError(
                            f"Out-of-order append for field {label!r} on {key.stem!r}: "
                            f"new timestamp {ts.isoformat()} is not strictly "
                            f"after last stored timestamp {last_ts.isoformat()}."
                        )
                    last_ts = ts
            entry = self._pending.get(key)
            if entry is None:
                entry = _PendingSeries(
                    path=key,
                    field_name=meta.field_name,
                    root=resolved_root,
                    retention=retention,
                    entries=[],
                )
                self._pending[key] = entry
            else:
                if entry.field_name is None:
                    entry.field_name = meta.field_name
                if entry.root is None:
                    entry.root = resolved_root
                if retention is not None:
                    entry.retention = retention
            for observation in observations:
                self._next_seq += 1
                entry.entries.append(_QueuedObservation(self._next_seq, observation))
            return True

    def _last_timestamp_locked(self, key: Path) -> datetime | None:
        latest: datetime | None = None
        inflight = self._inflight.get(key)
        if inflight is not None:
            for item in inflight.entries:
                ts = _to_utc_datetime(item.observation.timestamp)
                if latest is None or ts > latest:
                    latest = ts
        pending = self._pending.get(key)
        if pending is not None:
            for item in pending.entries:
                ts = _to_utc_datetime(item.observation.timestamp)
                if latest is None or ts > latest:
                    latest = ts
        return latest

    def _ordered_unflushed_locked(self, key: Path) -> tuple[list[FieldObservation], int | None]:
        inflight = self._inflight.get(key)
        pending = self._pending.get(key)
        if inflight is None and pending is None:
            return [], self._retention
        combined: list[_QueuedObservation] = []
        retention = self._retention
        if inflight is not None:
            combined.extend(inflight.entries)
            if inflight.retention is not None:
                retention = inflight.retention
        if pending is not None:
            combined.extend(pending.entries)
            if pending.retention is not None:
                retention = pending.retention
        combined.sort(key=lambda item: item.seq)
        return [item.observation for item in combined], retention

    def pending_count(self, *, field_name: str | None = None, root: Path | None = None) -> int:
        """Return total unflushed observations (queued plus in-flight) matching the scope."""
        scope = _BufferScope(
            field_name=field_name,
            root=root.resolve(strict=False) if root is not None else None,
        )
        total = 0
        with self._lock:
            for key, entry in self._pending.items():
                if _matches_buffer_scope(key, entry.field_name, entry.root, scope):
                    total += len(entry.entries)
            for key, batch in self._inflight.items():
                if _matches_buffer_scope(key, batch.field_name, batch.root, scope):
                    total += len(batch.entries)
        return total

    def pending_paths(
        self, *, field_name: str | None = None, root: Path | None = None
    ) -> tuple[Path, ...]:
        """Return resolved target paths with unflushed observations matching the scope."""
        scope = _BufferScope(
            field_name=field_name,
            root=root.resolve(strict=False) if root is not None else None,
        )
        matched: set[Path] = set()
        with self._lock:
            for key, entry in self._pending.items():
                if _matches_buffer_scope(key, entry.field_name, entry.root, scope):
                    matched.add(key)
            for key, batch in self._inflight.items():
                if _matches_buffer_scope(key, batch.field_name, batch.root, scope):
                    matched.add(key)
        return tuple(sorted(matched))

    def has_pending(self, path: Path) -> bool:
        """Return True when ``path`` has queued or in-flight observations."""
        key = path.resolve(strict=False)
        with self._lock:
            return key in self._pending or key in self._inflight

    def has_series(self, path: Path) -> bool:
        """Return True when ``path`` has unflushed observations or exists on disk."""
        return self.has_pending(path) or path.exists()

    def last_timestamp(self, path: Path) -> datetime | None:
        """Return the latest unflushed UTC timestamp for ``path``, or ``None``."""
        key = path.resolve(strict=False)
        with self._lock:
            return self._last_timestamp_locked(key)

    def _flush_gen_locked(self, key: Path) -> int:
        return self._flush_gen[key] if key in self._flush_gen else 0

    def generation(self, path: Path) -> int:
        """Return the monotonic commit counter for ``path``."""
        key = path.resolve(strict=False)
        with self._lock:
            return self._flush_gen_locked(key)

    def snapshot(self, path: Path) -> BufferSnapshot:
        """Capture generation, ordered unflushed observations, and retention for ``path``."""
        key = path.resolve(strict=False)
        with self._lock:
            observations, retention = self._ordered_unflushed_locked(key)
            return BufferSnapshot(
                generation=self._flush_gen_locked(key),
                observations=tuple(observations),
                retention=retention,
            )

    def read_frame(self, path: Path) -> pd.DataFrame | None:
        """Read ``path`` from disk merged with any unflushed observations (linearizable)."""
        key = path.resolve(strict=False)
        while True:
            snap = self.snapshot(key)
            disk_frame = read_series_frame(key)
            if not snap.observations:
                return disk_frame
            if self.generation(key) == snap.generation:
                return merge_series_observations(
                    disk_frame,
                    snap.observations,
                    retention=snap.retention,
                )

    def read_observations(self, path: Path) -> list[FieldObservation] | None:
        """Read ``path`` as sorted :class:`FieldObservation` rows including unflushed entries."""
        frame = self.read_frame(path)
        if frame is None:
            return None
        return [
            FieldObservation(timestamp=ts.to_pydatetime(), value=float(val))
            for ts, val in zip(
                frame[FIELD_PARQUET_TIMESTAMP_COL],
                frame[FIELD_PARQUET_VALUE_COL],
                strict=True,
            )
        ]

    def discard(self, path: Path) -> int:
        """Wait for any in-flight flush of ``path`` and drop its pending observations."""
        key = path.resolve(strict=False)
        with self._cond:
            while key in self._inflight:
                self._cond.wait()
            entry = self._pending.pop(key, None)
            return 0 if entry is None else len(entry.entries)

    def flush(
        self,
        *,
        field_name: str | None = None,
        root: Path | None = None,
        on_flushed: Callable[[Path], None] | None = None,
    ) -> FlushResult:
        """Flush all pending files matching ``field_name`` / ``root`` (or all when omitted)."""
        return self._flush_matching(
            field_name=field_name,
            root=root,
            target_paths=None,
            on_flushed=on_flushed,
        )

    def flush_paths(
        self,
        paths: Sequence[Path],
        *,
        on_flushed: Callable[[Path], None] | None = None,
    ) -> FlushResult:
        """Flush pending observations only for the specified ``paths``."""
        if not paths:
            return FlushResult(flushed_paths=(), rows_written=0)
        resolved = frozenset(path.resolve(strict=False) for path in paths)
        return self._flush_matching(
            field_name=None,
            root=None,
            target_paths=resolved,
            on_flushed=on_flushed,
        )

    def _claim_next_batch(
        self,
        scope: _BufferScope,
        attempted: set[Path],
    ) -> tuple[Path, _InFlightBatch] | None:
        with self._cond:
            while True:
                contended = False
                for key, entry in list(self._pending.items()):
                    if key in attempted:
                        continue
                    if not _matches_buffer_scope(key, entry.field_name, entry.root, scope):
                        continue
                    if key in self._inflight:
                        contended = True
                        continue
                    self._pending.pop(key)
                    batch = _InFlightBatch(
                        path=entry.path,
                        field_name=entry.field_name,
                        root=entry.root,
                        retention=entry.retention,
                        entries=tuple(entry.entries),
                    )
                    self._inflight[key] = batch
                    return key, batch
                if not contended:
                    for key, active in self._inflight.items():
                        if key in attempted:
                            continue
                        if _matches_buffer_scope(key, active.field_name, active.root, scope):
                            contended = True
                            break
                if not contended:
                    return None
                self._cond.wait()

    def _restore_failed_batch(self, key: Path, batch: _InFlightBatch) -> None:
        with self._cond:
            self._inflight.pop(key, None)
            existing = self._pending.get(key)
            if existing is None:
                self._pending[key] = _PendingSeries(
                    path=batch.path,
                    field_name=batch.field_name,
                    root=batch.root,
                    retention=batch.retention,
                    entries=list(batch.entries),
                )
            else:
                existing.entries = sorted(
                    (*batch.entries, *existing.entries),
                    key=lambda item: item.seq,
                )
                if existing.field_name is None:
                    existing.field_name = batch.field_name
                if existing.root is None:
                    existing.root = batch.root
                if existing.retention is None:
                    existing.retention = batch.retention
            self._cond.notify_all()

    def _complete_batch(self, key: Path) -> None:
        with self._cond:
            self._inflight.pop(key, None)
            self._flush_gen[key] = self._flush_gen_locked(key) + 1
            self._cond.notify_all()

    def _flush_one(
        self,
        key: Path,
        batch: _InFlightBatch,
        on_flushed: Callable[[Path], None] | None,
    ) -> tuple[int, Exception | None]:
        observations = [item.observation for item in batch.entries]
        rows = 0

        def derive(existing: pd.DataFrame | None) -> pd.DataFrame | None:
            nonlocal rows
            merged = merge_series_observations(existing, observations, retention=batch.retention)
            rows = 0 if merged is None else len(merged)
            return merged

        written = False
        try:
            write_series_file(batch.path, derive)
            written = True
        except _RETRYABLE_FLUSH_ERRORS as exc:
            return 0, exc
        finally:
            if not written:
                self._restore_failed_batch(key, batch)
        try:
            if on_flushed is not None:
                on_flushed(batch.path)
        finally:
            self._complete_batch(key)
        return rows, None

    def _flush_matching(
        self,
        *,
        field_name: str | None,
        root: Path | None,
        target_paths: frozenset[Path] | None,
        on_flushed: Callable[[Path], None] | None,
    ) -> FlushResult:
        scope = _BufferScope(
            field_name=field_name,
            root=root.resolve(strict=False) if root is not None else None,
            target_paths=target_paths,
        )
        attempted: set[Path] = set()
        flushed: list[Path] = []
        failures: list[tuple[Path, Exception]] = []
        total_rows = 0

        while True:
            claimed = self._claim_next_batch(scope, attempted)
            if claimed is None:
                break
            key, batch = claimed
            attempted.add(key)
            rows, exc = self._flush_one(key, batch, on_flushed)
            if exc is not None:
                failures.append((batch.path, exc))
                continue
            flushed.append(batch.path)
            total_rows += rows

        if failures:
            raise FieldSeriesFlushError(tuple(flushed), tuple(failures), total_rows)
        return FlushResult(flushed_paths=tuple(flushed), rows_written=total_rows)


def read_series_frame_bytes(body: bytes) -> pd.DataFrame:
    """Parquet bytes as a UTC-stamped, oldest-first frame (same normalization as
    :func:`read_series_frame`, without touching the filesystem)."""
    frame = pd.read_parquet(io.BytesIO(body))
    stamps = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    return frame.assign(**{FIELD_PARQUET_TIMESTAMP_COL: stamps}).sort_values(
        FIELD_PARQUET_TIMESTAMP_COL
    )


def read_series_frame(path: Path) -> pd.DataFrame | None:
    """The series file as a UTC-stamped, oldest-first frame; ``None`` when absent."""
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    return frame.assign(**{FIELD_PARQUET_TIMESTAMP_COL: stamps}).sort_values(
        FIELD_PARQUET_TIMESTAMP_COL
    )


def series_content_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 over the column names, dtypes and per-row hashes of a frame as read back.

    ``hash_pandas_object`` sees row values only, so the schema is folded in separately: a column
    renamed or retyped with identical values must not hash the same. The row index is ignored.
    """
    schema = repr([(str(name), str(dtype)) for name, dtype in frame.dtypes.items()])
    digest = hashlib.sha256(schema.encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def series_file_state(frame: pd.DataFrame | None) -> str:
    """What :class:`SeriesContent.accepted` is compared with."""
    return ABSENT_CONTENT if frame is None else series_content_sha256(frame)


def series_matches(content: SeriesContent, frame: pd.DataFrame | None) -> bool:
    """Whether ``frame`` is the file ``content`` describes.

    An identity with no digest (carried from a series head written before heads held one) is
    compared on rows and last stamp only, until the series' next write records its digest.
    """
    if content.accepted:
        return series_file_state(frame) in content.accepted
    return (
        frame is not None
        and len(frame) == content.rows
        and frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime() == content.last_ts
    )


def describe_series_frame(frame: pd.DataFrame | None) -> str:
    """What is on disk: ``file absent``, or the file's rows and last stamp.

    Lets one log line tell a missing file (share not mounted or wrong root) from a damaged
    or replaced one.
    """
    if frame is None:
        return "file absent"
    if frame.empty:
        return "file rows=0"
    last = frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime().isoformat()
    return f"file rows={len(frame)}, last={last}"


def series_content_of(frame: pd.DataFrame) -> SeriesContent:
    """The identity of a file read back as ``frame`` (non-empty)."""
    return SeriesContent(
        (series_content_sha256(frame),),
        len(frame),
        frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime(),
    )


@contextmanager
def _staged_file(path: Path, frame: pd.DataFrame) -> Iterator[Path]:
    """``frame`` written to a temp file beside ``path``, removed unless the caller renamed it."""
    file_io = require_local_file_io()
    file_io.make_parent_dir(path)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        yield tmp
    finally:
        file_io.remove_file(tmp)


def write_series_file(path: Path, derive: DeriveFrame) -> bool:
    """Rename ``derive(current frame)`` over ``path``; ``False`` (nothing written) on ``None``.

    No claim is taken and no identity kept: only a store no other process writes may call this.
    """
    combined = derive(read_series_frame(path))
    if combined is None:
        return False
    with _staged_file(path, combined) as tmp:
        tmp.replace(path)
    return True


def stage_series_file_with_delay(source: Path, dest: Path, delay_seconds: int) -> None:
    """Copy a canonical field series parquet to ``dest``, shifting timestamps by ``delay_seconds``.

    Runs on the trusted parent when staging raw event-time field feeds into a sandboxed child's
    scratch cache so observations stamped at event wallclock stay hidden until ``ts + delay``.
    """
    check_feed_delay_seconds(FeedId(str(source)), delay_seconds)
    frame = read_series_frame(source)
    if frame is None:
        raise FileNotFoundError(source)
    staged = (
        frame
        if delay_seconds == 0
        else frame.assign(
            **{
                FIELD_PARQUET_TIMESTAMP_COL: frame[FIELD_PARQUET_TIMESTAMP_COL]
                + pd.Timedelta(seconds=delay_seconds)
            }
        )
    )
    with _staged_file(dest, staged) as tmp:
        tmp.replace(dest)


def remove_series_file(path: Path) -> bool:
    """Remove ``path`` if present; ``True`` when a file was removed.

    No claim is taken and no identity kept: only a store no other process writes may call this.
    """
    existed = path.exists()
    if existed:
        require_local_file_io().remove_file(path)
    return existed


def _staged_tag(digest: str) -> str:
    """The part of a staged file's name that says what it holds."""
    return f".{digest[:32]}."


def _finish_pending_write(path: Path, digest: str) -> None:
    """Rename into place the file a pending write staged and has not renamed."""
    pattern = f"{glob.escape(path.name)}{_staged_tag(digest)}*.tmp"
    file_port = require_local_file_io()
    for staged in file_port.glob(path.parent, pattern):
        if file_port.rename_if_present(staged, path):
            logger.info("field_series_rolled_forward", extra={"path": str(path)})


def sweep_orphan_series_temp_files(root: Path, now: float) -> tuple[Path, ...]:
    """Delete the series temp files under ``root`` older than ``FIELD_SERIES_TEMP_MAX_AGE_SECONDS``
    at ``now`` (epoch seconds), keeping every file a pending write still has to rename.

    Returns the deleted paths.
    """
    contents = require_coverage_ledger().all_content().values()
    pending = [_staged_tag(c.accepted[1]) for c in contents if len(c.accepted) == 2]
    file_port = require_local_file_io()
    deleted = []
    for tmp in file_port.glob(root, "*/*.parquet.*.tmp"):
        modified = file_port.modified_at(tmp)
        if modified is None or now - modified <= FIELD_SERIES_TEMP_MAX_AGE_SECONDS:
            continue
        if any(tag in tmp.name for tag in pending):
            continue
        file_port.remove_file(tmp)
        deleted.append(tmp)
        logger.info("field_series_orphan_temp_deleted", extra={"path": str(tmp)})
    return tuple(deleted)


def _write_identified(path: Path, field_name: str, instrument_id: str, derive: DeriveFrame) -> bool:
    """:func:`write_series_file` against the series' ledger identity. The caller holds the claim."""
    started = time.monotonic()
    ledger = require_coverage_ledger()
    series_key = field_series_key(field_name, instrument_id)
    held = ledger.content_of((series_key,)).get(series_key)
    if held is not None and len(held.accepted) == 2:
        _finish_pending_write(path, held.accepted[1])
    frame = read_series_frame(path)
    if held is not None and not series_matches(held, frame):
        raise FieldSeriesDivergedError(field_name, instrument_id, describe_series_frame(frame))
    combined = derive(frame)
    if combined is None:
        return False
    with _staged_file(path, combined) as tmp:
        # Hashed from the file as a later reader will see it, not from ``combined``.
        written = series_content_of(read_series_frame(tmp))
        name = f"{path.name}{_staged_tag(written.accepted[0])}{uuid.uuid4().hex}.tmp"
        staged = tmp.replace(path.with_name(name))
    try:
        pending = replace(written, accepted=(series_file_state(frame), *written.accepted))
        if not ledger.swap_content(series_key, held, pending):
            raise FieldSeriesWriteContentionError(
                field_name, instrument_id, time.monotonic() - started
            )
        if ledger.content_of((series_key,)).get(series_key) == pending:
            require_local_file_io().rename_if_present(staged, path)
        elif staged.exists():
            # A successor moved the identity on without this file: it wrote from the old state.
            raise FieldSeriesWriteContentionError(
                field_name, instrument_id, time.monotonic() - started
            )
    finally:
        require_local_file_io().remove_file(staged)
    # Fails only when a successor has already moved on from this file, which it kept.
    ledger.swap_content(series_key, pending, written)
    return True


def _remove_identified(path: Path, field_name: str, instrument_id: str) -> bool:
    """Remove ``path`` and drop its ledger identity under the series claim."""
    ledger = require_coverage_ledger()
    series_key = field_series_key(field_name, instrument_id)
    held = ledger.content_of((series_key,)).get(series_key)
    if held is not None and len(held.accepted) == 2:
        _finish_pending_write(path, held.accepted[1])
    frame = read_series_frame(path)
    if held is not None and not series_matches(held, frame):
        raise FieldSeriesDivergedError(field_name, instrument_id, describe_series_frame(frame))
    existed = path.exists()
    if existed:
        require_local_file_io().remove_file(path)
    if held is not None:
        ledger.forget_content(series_key)
    return existed


def remove_series_under_claim(path: Path, field_name: str, instrument_id: str) -> bool:
    """Remove ``path`` under the series' claim and forget its ledger identity.

    Operator rebuild only. Waits for the claim like :func:`write_series_under_claim` and raises
    :class:`FieldSeriesDivergedError` if the file on disk does not match its ledger identity.
    """
    sort_key = f"{field_name}:{instrument_id}"
    started = time.monotonic()
    while True:
        with fetch_claim(FIELD_SERIES_CLAIM_PK, sort_key) as outcome:
            if outcome is ClaimOutcome.ACQUIRED:
                return _remove_identified(path, field_name, instrument_id)
            if outcome is ClaimOutcome.STORE_UNREACHABLE:
                raise FetchClaimUnavailableError(
                    FIELD_SERIES_CLAIM_PK, sort_key, "the claim store did not answer"
                )
        waited = time.monotonic() - started
        if waited >= FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS:
            raise FieldSeriesWriteContentionError(field_name, instrument_id, waited)
        require_local_file_io().sleep(FIELD_SERIES_CLAIM_POLL_SECONDS)


def write_series_under_claim(
    path: Path, field_name: str, instrument_id: str, derive: DeriveFrame
) -> bool:
    """Write under the series' claim and ledger identity; the shared canonical root's form.

    A held claim is polled for up to ``FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS``, then
    :class:`FieldSeriesWriteContentionError` (retryable, nothing written). A claim store that does
    not answer raises :class:`FetchClaimUnavailableError` at once.
    """
    sort_key = f"{field_name}:{instrument_id}"
    started = time.monotonic()
    while True:
        with fetch_claim(FIELD_SERIES_CLAIM_PK, sort_key) as outcome:
            if outcome is ClaimOutcome.ACQUIRED:
                return _write_identified(path, field_name, instrument_id, derive)
            if outcome is ClaimOutcome.STORE_UNREACHABLE:
                raise FetchClaimUnavailableError(
                    FIELD_SERIES_CLAIM_PK, sort_key, "the claim store did not answer"
                )
        waited = time.monotonic() - started
        if waited >= FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS:
            raise FieldSeriesWriteContentionError(field_name, instrument_id, waited)
        require_local_file_io().sleep(FIELD_SERIES_CLAIM_POLL_SECONDS)
