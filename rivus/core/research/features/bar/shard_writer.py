"""Grow-only cold-store writer for monthly bar shards.

The caller holds the instrument claim. Each month is compare-and-set written and only
absent bars inserted: stored bars are never rewritten and a differing fetch is
``SERIES_CONFLICT``, refusing the batch. Every refusal is decided for all months
before the first write.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import PurePosixPath
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from rivus.core.infra.failures.closed import capture_failure
from rivus.core.infra.failures.lens import FailureLens, no_emit
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars.timestamp_convention import (
    read_series_epoch,
    stamped_feather_table_bytes,
)
from rivus.core.market_data.coverage_ledger_hook import current_series_epoch
from rivus.core.market_data.equity_adjustment_resync import ADJUSTMENT_BASIS_REL_TOLERANCE
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarShardTarget, BarWriteReport, BarWriteStatus

logger = logging.getLogger(__name__)

_SHARD_FAILURE_LENS: FailureLens[None] = FailureLens(
    stored_class_name, lambda _exc: None, no_emit, propagate=(StorageWriteConflictError,)
)

_COMPARED_COLUMNS = ("open", "high", "low", "close", "volume")
_CONFLICT_EXAMPLE_LIMIT = 3
_REL_DIFF_EPSILON = 1e-9
#: Outside the ``bar/consolidated/`` listing prefix, so no reader ever serves it.
_SUPERSEDED_PREFIX = "bar/superseded/"
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SESSION_DATED_FREQUENCIES = frozenset({"1d", "1w"})
_REQUIRED_TABLE_COLUMNS = frozenset({"timestamp", "open", "high", "low", "close", "volume"})

#: The shard byte format's owner merges ``new_rows`` into a stored shard's bytes.
MergeShardRows = Callable[[bytes | None, list[dict[str, object]], BarShardTarget], bytes]


@dataclass(frozen=True)
class _MonthSplit:
    absent: list[dict[str, object]]
    identical: int
    differing: list[pd.Timestamp]
    shared_closes: list[tuple[pd.Timestamp, bool]]
    differing_columns: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _PlannedMonth:
    month_key: str
    key: str
    merged: bytes | None
    version: str
    superseded: bytes | None
    absent_count: int
    identical: int


@dataclass(frozen=True)
class _BatchPlan:
    planned: Sequence[_PlannedMonth]
    conflicts: Sequence[str]
    shared_closes: Sequence[tuple[pd.Timestamp, bool]]
    differing_columns: tuple[str, ...]


class BarShardWriter:
    def __init__(
        self,
        backend: StorageBackend,
        merge_rows: MergeShardRows,
        on_shards_written: Callable[[], None],
        *,
        epoch: int | None = None,
        newest_first: bool = False,
    ) -> None:
        if not isinstance(backend, ConditionalWriteBackend):
            raise TypeError(
                f"{type(backend).__name__} cannot compare-and-set; the bar cold store must be a "
                "ConditionalWriteBackend"
            )
        self._backend: StorageBackend = backend
        self._cas: ConditionalWriteBackend = backend
        self._merge_rows = merge_rows
        self._on_shards_written = on_shards_written
        self._epoch = epoch
        self._newest_first = newest_first

    def write_months(
        self,
        keys_by_month: Mapping[str, str],
        rows_by_month: Mapping[str, Sequence[dict[str, object]]],
        instrument_id: str,
        frequency: str,
        tail_excluded: int,
    ) -> BarWriteReport:
        """Insert the absent rows of each month (``rows_by_month`` and ``keys_by_month`` keyed by
        ``YYYYMM``).

        A stored bar always wins. One that differs from the fetched bar beyond
        ``ADJUSTMENT_BASIS_REL_TOLERANCE`` is counted and named and blocks nothing, unless the
        closes show another price basis (the newest shared bar's close, or most shared closes,
        differ): then ``SERIES_CONFLICT`` and nothing is written, so two bases are never spliced.
        """
        planned: list[_PlannedMonth] = []
        conflicts: list[str] = []
        shared_closes: list[tuple[pd.Timestamp, bool]] = []
        differing_columns_set: set[str] = set()
        resolved_epoch = (
            current_series_epoch(SeriesId(instrument_id, frequency).coverage_key)
            if self._epoch is None
            else self._epoch
        )
        for month_key, rows in rows_by_month.items():
            target = BarShardTarget(
                instrument_id,
                frequency,
                month_key,
                shard_key=keys_by_month[month_key],
                epoch=resolved_epoch,
            )
            plan, month = self._plan_month(target, rows)
            planned.append(plan)
            conflicts.extend(f"{plan.key}@{stamp.isoformat()}" for stamp in month.differing)
            shared_closes.extend(month.shared_closes)
            differing_columns_set.update(month.differing_columns)
        differing_columns = tuple(col for col in _COMPARED_COLUMNS if col in differing_columns_set)
        return self._commit_plans(
            _BatchPlan(planned, conflicts, shared_closes, differing_columns),
            instrument_id,
            frequency,
            tail_excluded,
        )

    def write_month_tables(
        self,
        keys_by_month: Mapping[str, str],
        tables_by_month: Mapping[str, pa.Table],
        instrument_id: str,
        frequency: str,
        tail_excluded: int,
    ) -> BarWriteReport:
        """Columnar Arrow form of :meth:`write_months` (avoids row-dict / Pandas round-trips).

        New monthly shards with strictly ascending, in-window UTC timestamps serialize directly to
        stamped Feather bytes; existing shards, session-dated frequencies, or unsorted inputs fall
        back to the exact row classification and merge contract.
        """
        planned: list[_PlannedMonth] = []
        conflicts: list[str] = []
        shared_closes: list[tuple[pd.Timestamp, bool]] = []
        differing_columns_set: set[str] = set()
        resolved_epoch = (
            current_series_epoch(SeriesId(instrument_id, frequency).coverage_key)
            if self._epoch is None
            else self._epoch
        )
        for month_key, table in tables_by_month.items():
            target = BarShardTarget(
                instrument_id,
                frequency,
                month_key,
                shard_key=keys_by_month[month_key],
                epoch=resolved_epoch,
            )
            plan, month = self._plan_month_table(target, table)
            planned.append(plan)
            conflicts.extend(f"{plan.key}@{stamp.isoformat()}" for stamp in month.differing)
            shared_closes.extend(month.shared_closes)
            differing_columns_set.update(month.differing_columns)
        differing_columns = tuple(col for col in _COMPARED_COLUMNS if col in differing_columns_set)
        return self._commit_plans(
            _BatchPlan(planned, conflicts, shared_closes, differing_columns),
            instrument_id,
            frequency,
            tail_excluded,
        )

    def _commit_plans(
        self,
        batch: _BatchPlan,
        instrument_id: str,
        frequency: str,
        tail_excluded: int,
    ) -> BarWriteReport:
        planned, conflicts, shared_closes = batch.planned, batch.conflicts, batch.shared_closes
        basis_break = _is_basis_break(shared_closes)
        if conflicts:
            logger.log(
                logging.ERROR if basis_break else logging.WARNING,
                "bar_writeback_series_conflict",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": frequency,
                    "differing_bars": len(conflicts),
                    "basis_break": basis_break,
                    "differing_columns": list(batch.differing_columns),
                    "examples": conflicts[:_CONFLICT_EXAMPLE_LIMIT],
                },
            )
        differs_detail = (
            f"{len(conflicts)} stored bars differ from the fetched ones; e.g. "
            f"{', '.join(conflicts[:_CONFLICT_EXAMPLE_LIMIT])}"
            if conflicts
            else ""
        )
        if basis_break:
            return BarWriteReport(
                instrument_id,
                frequency,
                BarWriteStatus.SERIES_CONFLICT,
                0,
                0,
                0,
                0,
                len(conflicts),
                differs_detail,
            )

        shards_written = bars_inserted = bars_already_stored = 0
        cas_lost: list[str] = []
        failed: list[str] = []
        for plan in sorted(planned, key=lambda p: p.month_key, reverse=self._newest_first):
            # Writing an older month past a failed one would leave a gap behind the oldest bar.
            if self._newest_first and (cas_lost or failed):
                break
            month_key, key, merged = plan.month_key, plan.key, plan.merged
            bars_already_stored += plan.identical
            if merged is None:
                continue
            try:
                shard_failure = capture_failure(
                    "bar_shard_writer.write_shard",
                    partial(self._write_shard, key, merged, plan.version, plan.superseded),
                    lens=_SHARD_FAILURE_LENS,
                    otherwise=lambda record: record.summary,
                )
            except StorageWriteConflictError:
                logger.exception(
                    "bar_writeback_cas_lost",
                    extra={"instrument_id": instrument_id, "frequency": frequency, "key": key},
                )
                cas_lost.append(month_key)
                continue
            if shard_failure is not None:
                logger.warning(
                    "bar_backfill_cold_store_writeback_shard_failed",
                    extra={
                        "instrument_id": instrument_id,
                        "frequency": frequency,
                        "key": key,
                        "error_type": shard_failure,
                    },
                )
                failed.append(f"{month_key}: {shard_failure}")
                continue
            shards_written += 1
            bars_inserted += plan.absent_count
        if shards_written:
            # A same-process follow-up read must see the new shard, not the pre-write listing.
            self._on_shards_written()
        if cas_lost:
            status, detail = BarWriteStatus.CAS_LOST, f"months changed under the claim: {cas_lost}"
        elif failed:
            status, detail = BarWriteStatus.WRITE_FAILED, f"months not written: {failed}"
        elif shards_written:
            status, detail = BarWriteStatus.WRITTEN, differs_detail
        else:
            status, detail = BarWriteStatus.ALREADY_STORED, differs_detail
        return BarWriteReport(
            instrument_id,
            frequency,
            status,
            shards_written,
            bars_inserted,
            bars_already_stored,
            tail_excluded,
            len(conflicts),
            detail,
        )

    def _plan_month(
        self, target: BarShardTarget, rows: Sequence[dict[str, object]]
    ) -> tuple[_PlannedMonth, _MonthSplit]:
        existing_bytes, version = self._read(target.shard_key)
        superseded = None
        if existing_bytes is not None and read_series_epoch(existing_bytes) != target.epoch:
            # Written before a basis break: absent, replaced under the version just read.
            superseded, existing_bytes = existing_bytes, None
        month = _classify(rows, existing_bytes)
        merged = self._merge_rows(existing_bytes, month.absent, target) if month.absent else None
        plan = _PlannedMonth(
            target.month_key,
            target.shard_key,
            merged,
            version,
            superseded,
            len(month.absent),
            month.identical,
        )
        return plan, month

    def _plan_month_table(
        self, target: BarShardTarget, table: pa.Table
    ) -> tuple[_PlannedMonth, _MonthSplit]:
        existing_bytes, version = self._read(target.shard_key)
        superseded = None
        if existing_bytes is not None and read_series_epoch(existing_bytes) != target.epoch:
            superseded, existing_bytes = existing_bytes, None
        if table.num_rows == 0:
            empty_split = _MonthSplit([], 0, [], [])
            return (
                _PlannedMonth(target.month_key, target.shard_key, None, version, superseded, 0, 0),
                empty_split,
            )
        if existing_bytes is None:
            fast_bytes = _try_fast_serialize_month_table(table, target)
            if fast_bytes is not None:
                return (
                    _PlannedMonth(
                        target.month_key,
                        target.shard_key,
                        fast_bytes,
                        version,
                        superseded,
                        table.num_rows,
                        0,
                    ),
                    _MonthSplit([], 0, [], []),
                )
        rows: list[dict[str, object]] = table.to_pylist()
        month = _classify(rows, existing_bytes)
        merged = self._merge_rows(existing_bytes, month.absent, target) if month.absent else None
        plan = _PlannedMonth(
            target.month_key,
            target.shard_key,
            merged,
            version,
            superseded,
            len(month.absent),
            month.identical,
        )
        return plan, month

    def _write_shard(
        self, key: str, merged: bytes, version: str, superseded: bytes | None
    ) -> str | None:
        if superseded is not None:
            # The only overwrite of stored bars: keep the replaced version first.
            digest = hashlib.sha256(superseded).hexdigest()[:16]
            name = PurePosixPath(key).stem
            self._backend.write_bytes(f"{_SUPERSEDED_PREFIX}{name}.{digest}.feather", superseded)
        self._cas.write_bytes_if_match(key, merged, version)
        return None

    def _read(self, key: str) -> tuple[bytes | None, str]:
        try:
            data, version = self._cas.read_bytes_with_version(key)
        except FileNotFoundError:
            return None, ABSENT_VERSION
        return data, version


def _classify(rows: Sequence[dict[str, object]], existing_bytes: bytes | None) -> _MonthSplit:
    """Split fetched ``rows`` against a stored shard."""
    if existing_bytes is None:
        return _MonthSplit(list(rows), 0, [], [])
    stored = pd.read_feather(io.BytesIO(existing_bytes))
    stored["timestamp"] = pd.to_datetime(stored["timestamp"], utc=True)
    stored = stored.drop_duplicates("timestamp", keep="last").set_index("timestamp")
    fetched = pd.DataFrame(list(rows))
    fetched["timestamp"] = pd.to_datetime(fetched["timestamp"], utc=True)
    fetched = fetched.set_index("timestamp")
    present = fetched.index.isin(stored.index)
    absent = [row for row, is_present in zip(rows, present, strict=False) if not is_present]
    overlap = fetched[present]
    columns = list(_COMPARED_COLUMNS)
    held = stored.loc[overlap.index, columns].to_numpy(dtype=float)
    fetched_values = overlap[columns].to_numpy(dtype=float)
    scale = np.maximum(np.maximum(np.abs(held), np.abs(fetched_values)), _REL_DIFF_EPSILON)
    # `not (<=)`, so a stored NaN (which compares False) differs from any fetched value.
    differs = ~(np.abs(held - fetched_values) / scale <= ADJUSTMENT_BASIS_REL_TOLERANCE)
    differing = list(overlap.index[differs.any(axis=1)])
    differing_columns = frozenset(
        col
        for col, col_differs in zip(columns, differs.any(axis=0).tolist(), strict=True)
        if col_differs
    )
    close_differs = differs[:, columns.index("close")]
    return _MonthSplit(
        absent,
        int(present.sum()) - len(differing),
        differing,
        list(zip(overlap.index, close_differs.tolist(), strict=True)),
        differing_columns,
    )


def _try_fast_serialize_month_table(table: pa.Table, target: BarShardTarget) -> bytes | None:
    """Serialize a clean, strictly ascending, in-window monthly Arrow table directly to Feather.

    Returns ``None`` when the caller must fall back to ``_merge_rows`` (session-dated daily/weekly
    shards, non-monthly keys, missing columns, or unsorted/duplicate rows). Raises ``ValueError``
    loudly if any row falls outside ``target.month_key``'s half-open UTC calendar month window.
    """
    month_key = target.month_key
    if (
        len(month_key) != 6
        or not month_key.isdigit()
        or target.frequency in _SESSION_DATED_FREQUENCIES
    ):
        return None
    col_names = set(table.column_names)
    if not _REQUIRED_TABLE_COLUMNS.issubset(col_names) or "instrument_id" not in col_names:
        return None
    ts_col = table.column("timestamp")
    if (
        ts_col.null_count > 0
        or not pa.types.is_timestamp(ts_col.type)
        or ts_col.type.tz is None
        or table.column("instrument_id").null_count > 0
    ):
        return None
    ts_ns = (
        pc.cast(ts_col, pa.timestamp("ns", tz="UTC"))
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .view(np.int64)
    )
    year, month = int(month_key[:4]), int(month_key[4:6])
    win_start = datetime(year, month, 1, tzinfo=timezone.utc)
    win_end = (
        datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        if month == 12
        else datetime(year, month + 1, 1, tzinfo=timezone.utc)
    )
    win_start_ns = (win_start - _EPOCH_UTC).days * 86_400 * 1_000_000_000
    win_end_ns = (win_end - _EPOCH_UTC).days * 86_400 * 1_000_000_000
    if int(ts_ns.min()) < win_start_ns or int(ts_ns.max()) >= win_end_ns:
        raise ValueError(
            f"BarShardWriter.write_month_tables: row(s) fall outside [{win_start.isoformat()}, "
            f"{win_end.isoformat()}) for month {month_key!r}"
        )
    if ts_ns.size > 1 and not bool(np.all(ts_ns[:-1] < ts_ns[1:])):
        return None
    return stamped_feather_table_bytes(table, epoch=target.epoch)


def _is_basis_break(shared_closes: Sequence[tuple[pd.Timestamp, bool]]) -> bool:
    """True when the newest shared bar's close differs, or most shared closes do: a restated
    history. A lone wrong bar, or a differing volume, is not."""
    if not shared_closes:
        return False
    newest_differs = max(shared_closes)[1]
    return newest_differs or 2 * sum(differs for _, differs in shared_closes) > len(shared_closes)
