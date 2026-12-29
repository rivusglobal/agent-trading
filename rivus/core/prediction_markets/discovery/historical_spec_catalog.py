"""HistoricalSpecCatalog: append-only persistent store of every
``PredictionContractSpec`` discovery saw, keyed by ``instrument_id``, updated in place
and never deleted, so backtests can query expired contracts.
"""

from __future__ import annotations

import contextvars
import io
import re
import threading
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import List

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rivus.core.infra.process.state import ProcessCache
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    RangeReadBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.infra.storage.range_reads.file import (
    SparseParquetSource,
    as_range_read_backend,
    open_parquet_file,
    open_sparse_parquet_footer,
    read_parquet_row_group_projected,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    direction_window_start,
)
from rivus.core.prediction_markets.contracts.types import LifeEndSource, PredictionContractSubtype
from rivus.core.prediction_markets.discovery.has_empty_contract_life import has_empty_contract_life
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    row_to_spec,
    spec_to_row,
)

MERGE_MAX_ATTEMPTS = 8
_READ_BATCH_ROWS = 20_000
_RG_PREFETCH_WORKERS = 8
# Day-granular pre-filter: covers any UTC offset in a stored timestamp.
_WINDOW_MARGIN_SECONDS = 2 * 86_400
_ISO_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_ROW_IDX_COL = "__row_idx__"
_PARQUET_STR_SIGNATURE = ("BYTE_ARRAY", "STRING")
_FILTER_WINDOW_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "underlying",
    "contract_subtype",
    "duration_minutes",
    "expiry",
    "market_start",
    "life_end",
    "life_end_source",
)

_PredicateCacheKey = tuple[
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    int | None,
    int | None,
]


@dataclass(frozen=True)
class _WindowScanPlan:
    rg_indices: list[int]
    filter_cols: list[str]
    predicate: "CatalogPredicate | None"
    pred_key: _PredicateCacheKey
    effective_start_fn: Callable[[], datetime]


@dataclass
class _CatalogVersionCache:
    """Thread-safe per-version in-process cache of footer metadata and filtered row groups."""

    version_token: str
    tail_span: tuple[int, bytes]
    metadata: pq.FileMetaData
    predicate_batches: dict[tuple[_PredicateCacheKey, int], pa.Table]
    decoded_specs: dict[tuple[_PredicateCacheKey, int], dict[int, PredictionContractSpec]]
    decoded_filter_specs: dict[tuple[_PredicateCacheKey, int], dict[int, PredictionContractSpec]]


_spec_catalog_window_cache: ProcessCache[
    tuple[str, str, str],
    _CatalogVersionCache,
] = ProcessCache(
    "rivus.core.prediction_markets.discovery.historical_spec_catalog._spec_catalog_window_cache"
)
_spec_catalog_cache_lock = threading.Lock()


def _specs_from_parquet(data: bytes) -> List[PredictionContractSpec]:
    df = pd.read_parquet(io.BytesIO(data), engine="pyarrow")
    return [row_to_spec(row) for row in df.to_dict(orient="records")]


def _compute(function: str, *args: object, options: object = None) -> pa.Array:
    return pc.call_function(function, list(args), options)


def _day_seconds(column: pa.Array) -> pa.Array:
    day = _compute("utf8_slice_codeunits", column, options=pc.SliceOptions(0, 10))
    parse = pc.StrptimeOptions("%Y-%m-%d", unit="s", error_is_null=True)
    return _compute("strptime", day, options=parse).cast(pa.int64())


def _near_window(batch: pa.RecordBatch, window_start: datetime, window_end: datetime) -> pa.Array:
    """Rows whose contract can overlap the window, judged on the stored strings: a superset."""
    expiry = _day_seconds(batch.column("expiry"))
    ends = expiry
    if "life_end" in batch.schema.names:
        ends = _compute("coalesce", _day_seconds(batch.column("life_end")), expiry)
    # As ``row_to_spec`` reads it: an empty market_start is the epoch, and a direction contract
    # starts at ``expiry - duration``, so take the earlier of the two.
    listed = pc.fill_null(_day_seconds(batch.column("market_start")), 0)
    duration = batch.column("duration_minutes")
    blank = _compute("equal", duration, "")
    minutes = _compute("if_else", blank, pa.scalar(None, duration.type), duration)
    seconds = _compute("multiply", minutes.cast(pa.int64()), 60)
    starts = _compute("min_element_wise", listed, _compute("subtract", expiry, seconds))
    lowest = int(window_start.timestamp()) - _WINDOW_MARGIN_SECONDS
    highest = int(window_end.timestamp()) + _WINDOW_MARGIN_SECONDS
    overlaps = _compute(
        "and",
        _compute("greater_equal", ends, lowest),
        _compute("less_equal", starts, highest),
    )
    # An unreadable expiry is kept so ``row_to_spec`` refuses it.
    return pc.fill_null(overlaps, True)


@dataclass(frozen=True)
class CatalogPredicate:
    """Optional column predicates applied inside Arrow before Python row deserialization."""

    underlyings: Collection[str] | None = None
    contract_subtypes: Collection[str] | None = None
    min_duration_minutes: int | None = None
    max_duration_minutes: int | None = None


def _matches_catalog_predicates(
    batch: pa.RecordBatch, predicate: CatalogPredicate | None
) -> pa.Array | None:
    """Optional Arrow pre-filter on filterable spec columns before Python deserialization."""
    if predicate is None:
        return None
    mask: pa.Array | None = None

    def _and(next_mask: pa.Array) -> None:
        nonlocal mask
        mask = next_mask if mask is None else _compute("and", mask, next_mask)

    if predicate.underlyings is not None and "underlying" in batch.schema.names:
        values = pa.array(list(predicate.underlyings), pa.string())
        hit = _compute(
            "is_in",
            batch.column("underlying"),
            options=pc.SetLookupOptions(value_set=values),
        )
        _and(pc.fill_null(hit, False))
    if predicate.contract_subtypes is not None and "contract_subtype" in batch.schema.names:
        values = pa.array(list(predicate.contract_subtypes), pa.string())
        hit = _compute(
            "is_in",
            batch.column("contract_subtype"),
            options=pc.SetLookupOptions(value_set=values),
        )
        _and(pc.fill_null(hit, False))
    if (
        predicate.min_duration_minutes is not None or predicate.max_duration_minutes is not None
    ) and "duration_minutes" in batch.schema.names:
        duration = batch.column("duration_minutes")
        blank = _compute("equal", duration, "")
        minutes = _compute("if_else", blank, pa.scalar(None, duration.type), duration)
        int_mins = minutes.cast(pa.int64())
        if predicate.min_duration_minutes is not None:
            _and(
                pc.fill_null(
                    _compute("greater_equal", int_mins, predicate.min_duration_minutes), False
                )
            )
        if predicate.max_duration_minutes is not None:
            _and(
                pc.fill_null(
                    _compute("less_equal", int_mins, predicate.max_duration_minutes), False
                )
            )
    return mask


def _has_id(batch: pa.RecordBatch, ids: pa.Array) -> pa.Array:
    options = pc.SetLookupOptions(value_set=ids)
    return _compute("is_in", batch.column("instrument_id"), options=options)


def _as_stored(batch: pa.RecordBatch, schema: pa.Schema) -> pa.Table:
    """``batch`` in the current columns; one written before a column existed is re-serialized."""
    if set(batch.schema.names) == set(schema.names):
        return pa.Table.from_batches([batch]).select(schema.names).cast(schema)
    rows = [spec_to_row(row_to_spec(row)) for row in batch.to_pylist()]
    return pa.Table.from_pylist(rows, schema=schema)


def _upsert_parquet(
    data: bytes | None, specs: List[PredictionContractSpec], *, overwrite: bool
) -> tuple[bytes, int] | None:
    """The catalog bytes with ``specs`` upserted and the count of new ids, or ``None`` when an
    insert finds every id stored. One batch of stored rows is held at a time: the catalog holds
    every contract ever listed, so materializing it costs gigabytes (paper engines were
    OOM-killed at 2 GB doing so).
    """
    incoming = {s.instrument_id: spec_to_row(s) for s in specs}
    schema = pa.schema([(name, pa.string()) for name in next(iter(incoming.values()))])
    ids = pa.array(list(incoming), pa.string())
    present: set[str] = set()
    out = io.BytesIO()
    with pq.ParquetWriter(out, schema) as writer:
        if data is not None:
            stored = pq.ParquetFile(pa.BufferReader(data))
            for batch in stored.iter_batches(batch_size=_READ_BATCH_ROWS, use_threads=False):
                hit = _has_id(batch, ids)
                present.update(batch.filter(hit).column("instrument_id").to_pylist())
                if overwrite:
                    batch = batch.filter(_compute("invert", hit))
                writer.write_table(_as_stored(batch, schema))
        rows = [row for iid, row in incoming.items() if overwrite or iid not in present]
        if not rows:
            return None
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    return out.getvalue(), len(incoming.keys() - present)


def require_cas_backend(storage: StorageBackend, owner: str) -> ConditionalWriteBackend:
    """``storage`` as a compare-and-swap writer; ``TypeError`` when it cannot be one."""
    if not isinstance(storage, ConditionalWriteBackend):
        raise TypeError(
            f"{type(storage).__name__} has no compare-and-swap write; "
            f"{owner} needs a ConditionalWriteBackend"
        )
    return storage


class HistoricalSpecCatalog:
    """Append-only Parquet catalog of historical prediction-contract specs."""

    _SUBDIR = "prediction_markets"
    _FILENAME = "spec_catalog.parquet"

    def __init__(
        self,
        storage_backend: StorageBackend,
        *,
        newest_first: bool = False,
    ) -> None:
        """Initialise the catalog over the caller's byte backend."""
        self._storage = storage_backend
        self._key = f"{self._SUBDIR}/{self._FILENAME}"
        self._newest_first = newest_first

    def merge(self, specs: List[PredictionContractSpec]) -> int:
        """Upsert ``specs`` (last write wins) with a compare-and-swap (see :meth:`_rewrite`).
        Returns the number of new ids. Raises ``ValueError`` naming every spec whose
        ``expiry`` is not after ``market_start``.
        """
        return self._rewrite(specs, overwrite=True)

    def insert_new(self, specs: List[PredictionContractSpec]) -> int:
        """Add the ``specs`` whose ``instrument_id`` is absent; never overwrite an entry.

        A concurrent writer's entry for the same id is kept.
        """
        return self._rewrite(specs, overwrite=False)

    def _rewrite(self, specs: List[PredictionContractSpec], *, overwrite: bool) -> int:
        """Read, combine and write back under a compare-and-swap on the stored version."""
        if not specs:
            return 0
        empty_life = [s.instrument_id for s in specs if has_empty_contract_life(s)]
        if empty_life:
            raise ValueError(
                f"inconsistent_contract_life: expiry is not after market_start for {empty_life}; "
                "such a contract has no tradeable life and is never persisted."
            )
        cas = require_cas_backend(self._storage, "the spec catalog")
        for attempt in range(MERGE_MAX_ATTEMPTS):
            try:
                data, version = cas.read_bytes_with_version(self._key)
            except FileNotFoundError:
                data, version = None, ABSENT_VERSION
            upserted = _upsert_parquet(data, specs, overwrite=overwrite)
            if upserted is None:
                return 0
            payload, added_count = upserted
            try:
                cas.write_bytes_if_match(self._key, payload, version)
            except StorageWriteConflictError:
                if attempt == MERGE_MAX_ATTEMPTS - 1:
                    raise
                continue
            return added_count
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _open_cached_source(
        self, backend: RangeReadBackend
    ) -> tuple[SparseParquetSource, _CatalogVersionCache]:
        stat = backend.stat(self._key)
        cache_key = (type(self._storage).__name__, self._storage.locator, self._key)
        version_token = f"{stat.version}:{stat.size}"
        with _spec_catalog_cache_lock:
            cached = _spec_catalog_window_cache.get(cache_key)
        if cached is not None and cached.version_token == version_token:
            source = SparseParquetSource(
                backend=backend,
                key=self._key,
                stat=stat,
                tail_span=cached.tail_span,
                metadata=cached.metadata,
            )
            return source, cached
        source = open_sparse_parquet_footer(backend, self._key, stat=stat)
        fresh = _CatalogVersionCache(
            version_token=version_token,
            tail_span=source.tail_span,
            metadata=source.metadata,
            predicate_batches={},
            decoded_specs={},
            decoded_filter_specs={},
        )
        with _spec_catalog_cache_lock:
            existing = _spec_catalog_window_cache.get(cache_key)
            if existing is not None and existing.version_token == version_token:
                return source, existing
            _spec_catalog_window_cache[cache_key] = fresh
            return source, fresh

    def load_ids(self, instrument_ids: Collection[str]) -> List[PredictionContractSpec]:
        """The stored specs among ``instrument_ids``, reading only matching row groups."""
        if not instrument_ids or not self._storage.exists(self._key):
            return []
        sorted_ids = sorted(set(instrument_ids))
        ids = pa.array(sorted_ids, pa.string())
        range_backend = as_range_read_backend(self._storage)
        if range_backend is not None:
            source, _ = self._open_cached_source(range_backend)
            all_cols = [
                source.metadata.schema.column(i).name for i in range(source.metadata.num_columns)
            ]
            out: List[PredictionContractSpec] = []
            for rg_idx in range(source.metadata.num_row_groups):
                rg_meta = source.metadata.row_group(rg_idx)
                if not _row_group_matches_ids(rg_meta, sorted_ids):
                    continue
                id_tbl = read_parquet_row_group_projected(source, rg_idx, ["instrument_id"])
                has_hit = any(
                    b.filter(_has_id(b, ids)).num_rows > 0
                    for b in id_tbl.to_batches(max_chunksize=_READ_BATCH_ROWS)
                )
                if not has_hit:
                    continue
                full_tbl = read_parquet_row_group_projected(source, rg_idx, all_cols)
                for batch in full_tbl.to_batches(max_chunksize=_READ_BATCH_ROWS):
                    for row in batch.filter(_has_id(batch, ids)).to_pylist():
                        out.append(row_to_spec(row))
            return out
        parquet = open_parquet_file(self._storage, self._key)
        return [
            row_to_spec(row)
            for batch in parquet.iter_batches(batch_size=_READ_BATCH_ROWS, use_threads=False)
            for row in batch.filter(_has_id(batch, ids)).to_pylist()
        ]

    def load_all(self) -> List[PredictionContractSpec]:
        """Return all specs in the catalog, or ``[]`` if the key is missing."""
        if not self._storage.exists(self._key):
            return []

        return _specs_from_parquet(self._storage.read_bytes(self._key))

    def iter_near_window(
        self,
        window_start: datetime,
        window_end: datetime,
        *,
        predicate: CatalogPredicate | None = None,
        min_window_start: Callable[[], datetime] | None = None,
        filter_only: bool = False,
    ) -> Iterator[List[PredictionContractSpec]]:
        """Specs that can overlap the window, one batch at a time; the caller applies the exact
        bounds. The catalog holds every contract ever listed, so :meth:`load_all` costs gigabytes:
        a request-serving process reads through here.

        When ``filter_only=True``, only the window/filter columns (including ``instrument_id``) are
        read from each row group — skipping heavy metadata columns (tokens, questions, URLs) for
        callers that only need matched ``instrument_id``s.
        """
        if not self._storage.exists(self._key):
            return iter(())
        range_backend = as_range_read_backend(self._storage)
        if range_backend is not None:
            return self._iter_range_near_window(
                range_backend,
                (window_start, window_end),
                predicate=predicate,
                min_window_start=min_window_start,
                filter_only=filter_only,
            )
        return self._iter_file_near_window(
            (window_start, window_end),
            predicate=predicate,
            min_window_start=min_window_start,
            filter_only=filter_only,
        )

    def _iter_range_near_window(
        self,
        backend: RangeReadBackend,
        window: tuple[datetime, datetime],
        *,
        predicate: CatalogPredicate | None,
        min_window_start: Callable[[], datetime] | None,
        filter_only: bool = False,
    ) -> Iterator[List[PredictionContractSpec]]:
        window_start, window_end = window
        source, cache = self._open_cached_source(backend)
        schema_names = [
            source.metadata.schema.column(i).name for i in range(source.metadata.num_columns)
        ]
        plan = _WindowScanPlan(
            rg_indices=_ordered_rg_indices(
                source.metadata.num_row_groups, newest_first=self._newest_first
            ),
            filter_cols=_present_columns(schema_names, _FILTER_WINDOW_COLUMNS),
            predicate=predicate,
            pred_key=_predicate_cache_key(predicate),
            effective_start_fn=lambda: (
                window_start if min_window_start is None else min_window_start()
            ),
        )
        for rg_idx, pred_tbl in _iter_rg_phase1(source, cache, plan):
            if pred_tbl.num_rows == 0:
                continue
            effective_start = window_start if min_window_start is None else min_window_start()
            matched_indices = _matching_row_indices(pred_tbl, effective_start, window_end)
            if not matched_indices:
                continue
            specs = (
                _filter_specs_for_rg_indices(
                    cache, plan.pred_key, rg_idx, pred_tbl, matched_indices
                )
                if filter_only
                else _specs_for_rg_indices(source, cache, plan.pred_key, rg_idx, matched_indices)
            )
            for start_idx in range(0, len(specs), _READ_BATCH_ROWS):
                yield specs[start_idx : start_idx + _READ_BATCH_ROWS]

    def _iter_file_near_window(
        self,
        window: tuple[datetime, datetime],
        *,
        predicate: CatalogPredicate | None,
        min_window_start: Callable[[], datetime] | None,
        filter_only: bool = False,
    ) -> Iterator[List[PredictionContractSpec]]:
        window_start, window_end = window
        parquet = open_parquet_file(self._storage, self._key)
        columns = (
            _present_columns(parquet.schema_arrow.names, _FILTER_WINDOW_COLUMNS)
            if filter_only
            else None
        )
        decoder = _row_to_filter_spec if filter_only else row_to_spec
        for batch in parquet.iter_batches(
            batch_size=_READ_BATCH_ROWS, columns=columns, use_threads=False
        ):
            extra = _matches_catalog_predicates(batch, predicate)
            if extra is not None:
                batch = batch.filter(extra)
                if batch.num_rows == 0:
                    continue
            effective_start = window_start if min_window_start is None else min_window_start()
            near = _near_window(batch, effective_start, window_end)
            filtered = batch.filter(near)
            if filtered.num_rows == 0:
                continue
            yield [decoder(row) for row in filtered.to_pylist()]

    def filter(
        self,
        underlying: str | None,
        contract_subtype: str | None,
        expiry_after: datetime | None,
    ) -> List[PredictionContractSpec]:
        """Return specs matching all non-``None`` predicates (AND-filter).

        Args:
            underlying: Match ``spec.underlying`` exactly. ``None`` = any.
            contract_subtype: Match ``spec.contract_subtype`` exactly. ``None`` = any.
            expiry_after: Keep specs with ``spec.expiry >= expiry_after``. ``None``
                = any. The boundary is inclusive to align with
                ``PredictionUniverseFilter.matches`` (which uses ``expiry < min_expiry``
                to reject). A spec that expires exactly at ``expiry_after`` passes
                both filters.
        """
        specs = self.load_all()
        out: List[PredictionContractSpec] = []
        for s in specs:
            if underlying is not None and s.underlying != underlying:
                continue
            if contract_subtype is not None and s.contract_subtype != contract_subtype:
                continue
            if expiry_after is not None and s.expiry < expiry_after:
                continue
            out.append(s)
        return out


def _present_columns(schema_names: Collection[str], wanted: tuple[str, ...]) -> list[str]:
    present = set(schema_names)
    return [name for name in wanted if name in present]


def _ordered_rg_indices(num_row_groups: int, *, newest_first: bool) -> list[int]:
    if newest_first:
        return list(range(num_row_groups - 1, -1, -1))
    return list(range(num_row_groups))


def _predicate_cache_key(predicate: CatalogPredicate | None) -> _PredicateCacheKey:
    if predicate is None:
        return (None, None, None, None)
    return (
        None if predicate.underlyings is None else tuple(sorted(predicate.underlyings)),
        None if predicate.contract_subtypes is None else tuple(sorted(predicate.contract_subtypes)),
        predicate.min_duration_minutes,
        predicate.max_duration_minutes,
    )


def _is_utf8_stats(stats: pq.Statistics | None) -> pq.Statistics | None:
    if (
        stats is not None
        and stats.has_min_max
        and (stats.physical_type, stats.logical_type.type) == _PARQUET_STR_SIGNATURE
    ):
        return stats
    return None


def _rg_str_stats(rg_meta: pq.RowGroupMetaData, col_name: str) -> pq.Statistics | None:
    for idx in range(rg_meta.num_columns):
        col_meta = rg_meta.column(idx)
        if col_meta.path_in_schema == col_name:
            return _is_utf8_stats(col_meta.statistics)
    return None


def _bounded_str_stats(rg_meta: pq.RowGroupMetaData, col_name: str) -> pq.Statistics | None:
    stats = _rg_str_stats(rg_meta, col_name)
    if stats is None or stats.null_count != 0:
        return None
    min_val = str(stats.min)
    max_val = str(stats.max)
    if len(min_val) >= 64 or len(max_val) >= 64:
        return None
    return stats


def _row_group_matches_ids(rg_meta: pq.RowGroupMetaData, sorted_ids: Sequence[str]) -> bool:
    stats = _bounded_str_stats(rg_meta, "instrument_id")
    if stats is None:
        return True
    min_id = str(stats.min)
    max_id = str(stats.max)
    return any(min_id <= iid <= max_id for iid in sorted_ids)


def _iso_day_utc(raw: str) -> datetime | None:
    if len(raw) < 10:
        return None
    day_part = raw[:10]
    if not _ISO_DAY_RE.fullmatch(day_part):
        return None
    return datetime.combine(date.fromisoformat(day_part), datetime.min.time(), tzinfo=timezone.utc)


def _row_group_max_end(rg_meta: pq.RowGroupMetaData) -> datetime | None:
    exp_stats = _rg_str_stats(rg_meta, "expiry")
    if exp_stats is None or exp_stats.null_count != 0:
        return None
    exp_max = _iso_day_utc(str(exp_stats.max))
    if exp_max is None:
        return None
    # ``YYYY-MM-DD`` truncates up to 24h off the end of that UTC day.
    end_bound = exp_max + timedelta(days=1)
    for idx in range(rg_meta.num_columns):
        col_meta = rg_meta.column(idx)
        if col_meta.path_in_schema != "life_end":
            continue
        le_stats = col_meta.statistics
        if le_stats is None:
            return None
        if le_stats.null_count == rg_meta.num_rows:
            return end_bound
        if _is_utf8_stats(le_stats) is None:
            return None
        le_max_raw = str(le_stats.max)
        if le_max_raw == "":
            return end_bound
        le_max = _iso_day_utc(le_max_raw)
        if le_max is None:
            return None
        return max(end_bound, le_max + timedelta(days=1))
    return end_bound


def _row_group_might_match(
    rg_meta: pq.RowGroupMetaData,
    predicate: CatalogPredicate | None,
    effective_start: datetime,
) -> bool:
    """True when Parquet row-group statistics do not rule out all contracts."""
    if predicate is not None:
        if predicate.underlyings is not None:
            u_stats = _bounded_str_stats(rg_meta, "underlying")
            if u_stats is not None and not any(
                u_stats.min <= u <= u_stats.max for u in predicate.underlyings
            ):
                return False
        if predicate.contract_subtypes is not None:
            c_stats = _bounded_str_stats(rg_meta, "contract_subtype")
            if c_stats is not None and not any(
                c_stats.min <= c <= c_stats.max for c in predicate.contract_subtypes
            ):
                return False
    rg_end = _row_group_max_end(rg_meta)
    if rg_end is not None and rg_end < effective_start - timedelta(seconds=_WINDOW_MARGIN_SECONDS):
        return False
    return True


def _apply_predicate_to_rg(tbl: pa.Table, predicate: CatalogPredicate | None) -> pa.Table:
    indexed = tbl.append_column(_ROW_IDX_COL, pa.array(range(tbl.num_rows), type=pa.int32()))
    if predicate is None:
        return indexed
    kept_batches: list[pa.RecordBatch] = []
    for sub_batch in indexed.to_batches(max_chunksize=_READ_BATCH_ROWS):
        extra = _matches_catalog_predicates(sub_batch, predicate)
        filtered = sub_batch if extra is None else sub_batch.filter(extra)
        if filtered.num_rows > 0:
            kept_batches.append(filtered)
    if not kept_batches:
        return indexed.slice(0, 0)
    return pa.Table.from_batches(kept_batches)


def _matching_row_indices(
    pred_tbl: pa.Table, window_start: datetime, window_end: datetime
) -> list[int]:
    matched: list[int] = []
    for sub_batch in pred_tbl.to_batches(max_chunksize=_READ_BATCH_ROWS):
        near = _near_window(sub_batch, window_start, window_end)
        kept = sub_batch.filter(near)
        if kept.num_rows > 0:
            matched.extend(int(idx) for idx in kept.column(_ROW_IDX_COL).to_pylist())
    return matched


def _load_uncached_rg_phase1(
    source: SparseParquetSource, rg_idx: int, plan: _WindowScanPlan
) -> pa.Table:
    tbl = read_parquet_row_group_projected(source, rg_idx, plan.filter_cols)
    return _apply_predicate_to_rg(tbl, plan.predicate)


def _fetch_missing_rgs(
    source: SparseParquetSource, missing_rgs: list[int], plan: _WindowScanPlan
) -> dict[int, pa.Table]:
    if not missing_rgs:
        return {}
    if len(missing_rgs) == 1:
        rg_idx = missing_rgs[0]
        return {rg_idx: _load_uncached_rg_phase1(source, rg_idx, plan)}
    with ThreadPoolExecutor(max_workers=len(missing_rgs)) as executor:
        futures = [
            executor.submit(
                contextvars.copy_context().run,
                _load_uncached_rg_phase1,
                source,
                rg_idx,
                plan,
            )
            for rg_idx in missing_rgs
        ]
        return {
            rg_idx: future.result() for rg_idx, future in zip(missing_rgs, futures, strict=True)
        }


def _iter_rg_phase1(
    source: SparseParquetSource,
    cache: _CatalogVersionCache,
    plan: _WindowScanPlan,
) -> Iterator[tuple[int, pa.Table]]:
    """Yield ``(rg_idx, predicate_table)`` in waves, reading uncached RGs in Phase 1."""
    pos = 0
    first_wave = True
    while pos < len(plan.rg_indices):
        wave_limit = 1 if first_wave else _RG_PREFETCH_WORKERS
        first_wave = False
        effective_start = plan.effective_start_fn()
        wave_rgs: list[int] = []
        while pos < len(plan.rg_indices) and len(wave_rgs) < wave_limit:
            rg_idx = plan.rg_indices[pos]
            pos += 1
            if _row_group_might_match(
                source.metadata.row_group(rg_idx), plan.predicate, effective_start
            ):
                wave_rgs.append(rg_idx)
        if not wave_rgs:
            continue
        with _spec_catalog_cache_lock:
            hits = {
                rg_idx: cache.predicate_batches[(plan.pred_key, rg_idx)]
                for rg_idx in wave_rgs
                if (plan.pred_key, rg_idx) in cache.predicate_batches
            }
        missing = [rg_idx for rg_idx in wave_rgs if rg_idx not in hits]
        fetched = _fetch_missing_rgs(source, missing, plan)
        if fetched:
            with _spec_catalog_cache_lock:
                for rg_idx, tbl in fetched.items():
                    cache.predicate_batches[(plan.pred_key, rg_idx)] = tbl
        for rg_idx in wave_rgs:
            yield rg_idx, hits[rg_idx] if rg_idx in hits else fetched[rg_idx]


def _row_to_filter_spec(row: dict[str, object]) -> PredictionContractSpec:
    """Deserialize only the filter/window fields needed to match contract ids."""
    expiry = datetime.fromisoformat(str(row["expiry"]))
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    duration_raw = row.get("duration_minutes")
    duration_minutes = (
        None if duration_raw is None or duration_raw == "" else int(str(duration_raw))
    )
    market_start_raw = row.get("market_start")
    if market_start_raw is None or market_start_raw == "":
        market_start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    else:
        market_start = datetime.fromisoformat(str(market_start_raw))
        if market_start.tzinfo is None:
            market_start = market_start.replace(tzinfo=timezone.utc)
    contract_subtype = str(row["contract_subtype"])
    life_end_raw = row.get("life_end")
    if life_end_raw is None or life_end_raw == "":
        life_end: datetime | None = None
        life_end_source = LifeEndSource.GAMMA_END_DATE
    else:
        life_end = datetime.fromisoformat(str(life_end_raw))
        if life_end.tzinfo is None:
            life_end = life_end.replace(tzinfo=timezone.utc)
        life_end_source = LifeEndSource(str(row["life_end_source"]))
    if (
        contract_subtype == PredictionContractSubtype.DIRECTION
        and duration_minutes is not None
        and duration_minutes > 0
    ):
        market_start = direction_window_start(expiry, duration_minutes)
    return PredictionContractSpec(
        instrument_id=str(row["instrument_id"]),
        venue="",
        condition_id="",
        yes_token_id="",
        no_token_id="",
        underlying=str(row["underlying"]),
        strike_usd=None,
        expiry=expiry,
        contract_subtype=contract_subtype,
        duration_minutes=duration_minutes,
        market_start=market_start,
        life_end=life_end,
        life_end_source=life_end_source,
    )


def _filter_specs_for_rg_indices(
    cache: _CatalogVersionCache,
    pred_key: _PredicateCacheKey,
    rg_idx: int,
    pred_tbl: pa.Table,
    row_indices: list[int],
) -> List[PredictionContractSpec]:
    key = (pred_key, rg_idx)
    with _spec_catalog_cache_lock:
        decoded_map = cache.decoded_filter_specs.setdefault(key, {})
        missing = [idx for idx in row_indices if idx not in decoded_map]
    if missing:
        missing_set = set(missing)
        row_ids = pred_tbl.column(_ROW_IDX_COL).to_pylist()
        pos_by_row_idx = {
            int(row_idx): pos for pos, row_idx in enumerate(row_ids) if int(row_idx) in missing_set
        }
        take_positions = [pos_by_row_idx[idx] for idx in missing]
        selected = pred_tbl.take(take_positions)
        newly_decoded = [
            (row_idx, _row_to_filter_spec(row))
            for row_idx, row in zip(missing, selected.to_pylist(), strict=True)
        ]
        with _spec_catalog_cache_lock:
            decoded_map = cache.decoded_filter_specs.setdefault(key, {})
            for row_idx, spec in newly_decoded:
                decoded_map[row_idx] = spec
    with _spec_catalog_cache_lock:
        decoded_map = cache.decoded_filter_specs[key]
        return [decoded_map[idx] for idx in row_indices]


def _specs_for_rg_indices(
    source: SparseParquetSource,
    cache: _CatalogVersionCache,
    pred_key: _PredicateCacheKey,
    rg_idx: int,
    row_indices: list[int],
) -> List[PredictionContractSpec]:
    key = (pred_key, rg_idx)
    with _spec_catalog_cache_lock:
        decoded_map = cache.decoded_specs.setdefault(key, {})
        missing = [idx for idx in row_indices if idx not in decoded_map]
    if missing:
        schema_names = [
            source.metadata.schema.column(i).name for i in range(source.metadata.num_columns)
        ]
        full_tbl = read_parquet_row_group_projected(source, rg_idx, schema_names)
        selected = full_tbl.take(missing)
        newly_decoded = [
            (row_idx, row_to_spec(row))
            for row_idx, row in zip(missing, selected.to_pylist(), strict=True)
        ]
        with _spec_catalog_cache_lock:
            decoded_map = cache.decoded_specs.setdefault(key, {})
            for row_idx, spec in newly_decoded:
                decoded_map[row_idx] = spec
    with _spec_catalog_cache_lock:
        decoded_map = cache.decoded_specs[key]
        return [decoded_map[idx] for idx in row_indices]
