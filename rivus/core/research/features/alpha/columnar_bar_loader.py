"""Direct columnar Arrow -> NumPy bar loader for local Feather shards.

Decoupled from ``HistoricalBarProvider.get_bars`` so ``AlphaIcRunner`` + ``AlphaReplayPanel``
can read local Feather shards directly into contiguous float64/int64 arrays in a single
Arrow read per shard (eliminating double Feather reads, Pandas boxing, and ``Bar`` object
allocation), while enforcing every corruption, series-epoch, timestamp-convention,
required-column, volume-unit, and VWAP guard of ``HistoricalBarProvider.get_bars``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as pf

from rivus.core.market_data.bar_stream.safe_log_text import safe_log_text
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.bars.price_splits import OhlcColumns, split_adjusted_bars
from rivus.core.market_data.bars.provider import (
    _BAR_CONVENTION_GATE_ENV,
    _LOCAL_SHARD_READ_ERRORS,
    HistoricalBarProvider,
    _bar_convention_gate_enabled,
    _copy_cold_store_shards_to_hot_cache,
    _is_gcp_cloud_backend,
    _series_epoch,
)
from rivus.core.market_data.bars.strict_decode import (
    REQUIRED_BAR_COLUMNS,
    MissingBarColumnsError,
)
from rivus.core.market_data.bars.timestamp_convention import (
    BAR_TIMESTAMP_CONVENTION_VERSION,
    CONVENTION_METADATA_KEY,
    SERIES_EPOCH_METADATA_KEY,
    ensure_marker_present_and_matches,
    marker_is_current,
)
from rivus.core.market_data.bars.volume_units import VolumeReferenceColumns, base_unit_volumes
from rivus.core.market_data.hooks.live_fetch_hook import live_fetch_disabled
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import s3_bucket_configured
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.utils import bars_to_arrays

logger = logging.getLogger(__name__)

# Matches ``AlphaReplayPanel.REPLAY_FIELDS`` order exactly.
COLUMNAR_REPLAY_FIELDS: Final[Tuple[str, ...]] = (
    "close",
    "high",
    "low",
    "open",
    "volume",
    "quote_volume",
    "base_volume",
    "vwap",
)


@dataclass(frozen=True)
class ColumnarInstrumentBars:
    """Contiguous columnar bars for one instrument in ``COLUMNAR_REPLAY_FIELDS`` row order."""

    timestamps_ns: np.ndarray  # (n_bars,) int64 UTC nanoseconds, strictly increasing
    data: np.ndarray  # (8, n_bars) float64 in COLUMNAR_REPLAY_FIELDS order


class TimestampDatetimeCache:
    """Per-run cache avoiding repeated ns->datetime boxing when instruments share timestamps."""

    def __init__(self) -> None:
        self._last_ns: Optional[np.ndarray] = None
        self._last_dts: Optional[List[datetime]] = None

    def to_datetimes(self, ts_ns: np.ndarray) -> List[datetime]:
        if (
            self._last_ns is not None
            and self._last_dts is not None
            and ts_ns.shape == self._last_ns.shape
            and np.array_equal(ts_ns, self._last_ns)
        ):
            return self._last_dts
        dts = [datetime.fromtimestamp(int(ns) / 1e9, tz=timezone.utc) for ns in ts_ns]
        self._last_ns = ts_ns
        self._last_dts = dts
        return dts


def bars_to_columnar(bars: Sequence[Bar]) -> ColumnarInstrumentBars:
    """Pack a sequence of ``Bar`` objects into :class:`ColumnarInstrumentBars`."""
    if not bars:
        return ColumnarInstrumentBars(
            timestamps_ns=np.empty(0, dtype=np.int64),
            data=np.empty((len(COLUMNAR_REPLAY_FIELDS), 0), dtype=np.float64),
        )
    arrays = bars_to_arrays(bars)
    ts_ns = pd.to_datetime(list(arrays.timestamps), utc=True).as_unit("ns").asi8
    data = np.empty((len(COLUMNAR_REPLAY_FIELDS), ts_ns.size), dtype=np.float64)
    data[0] = arrays.closes
    data[1] = arrays.highs
    data[2] = arrays.lows
    data[3] = arrays.opens
    data[4] = arrays.volumes
    data[5] = arrays.quote_volumes
    data[6] = arrays.base_volumes
    data[7] = arrays.vwaps
    return ColumnarInstrumentBars(timestamps_ns=ts_ns, data=data)


def _read_valid_shard_table(shard: Path) -> Optional[pa.Table]:
    """Read one Feather shard once; log and return ``None`` if empty, truncated, or corrupt."""
    try:
        if shard.stat().st_size == 0:
            return None
        table = pf.read_table(str(shard))
    except _LOCAL_SHARD_READ_ERRORS as exc:
        logger.warning(
            "bar_local_shard_unreadable path=%s error_type=%s",
            safe_log_text(str(shard)),
            type(exc).__name__,
            extra={"path": str(shard), "error_type": type(exc).__name__},
        )
        return None
    return table if table.num_rows > 0 else None


def _table_series_epoch(table: pa.Table) -> int:
    metadata = table.schema.metadata or {}
    raw = metadata.get(SERIES_EPOCH_METADATA_KEY)
    return int(raw.decode("utf-8")) if raw else 0


def _gate_table_convention(
    table: pa.Table, shard: Path, *, instrument_id: str, frequency: str
) -> None:
    """Enforce the exact convention read-side gate using ``table.schema.metadata``."""
    metadata = table.schema.metadata or {}
    raw = metadata.get(CONVENTION_METADATA_KEY)
    marker = raw.decode("utf-8").strip() if raw else None
    if _bar_convention_gate_enabled():
        ensure_marker_present_and_matches(marker, artifact=str(shard))
        return
    if marker_is_current(marker):
        return
    logger.warning(
        "bar_convention_gate_disabled_unverified_shard_served",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "shard": str(shard),
            "marker": marker,
            "expected_marker": BAR_TIMESTAMP_CONVENTION_VERSION,
            "gate_env": _BAR_CONVENTION_GATE_ENV,
        },
    )


def _arrow_timestamp_ns(col: pa.ChunkedArray) -> np.ndarray:
    """Convert an Arrow timestamp column directly to int64 UTC nanoseconds."""
    col_type = col.type
    if pa.types.is_timestamp(col_type):
        if col_type.tz is None:
            return col.cast(pa.timestamp("ns")).to_numpy(zero_copy_only=False).view(np.int64)
        return col.cast(pa.timestamp("ns", tz="UTC")).to_numpy(zero_copy_only=False).view(np.int64)
    return pd.DatetimeIndex(pd.to_datetime(col.to_pandas(), utc=True)).as_unit("ns").asi8


def _arrow_float64(table: pa.Table, name: str) -> Optional[np.ndarray]:
    """Extract one numeric Arrow column as float64, or ``None`` if absent from ``table``."""
    if name not in table.column_names:
        return None
    col = table[name]
    col_type = col.type
    if pa.types.is_null(col_type):
        return np.full(table.num_rows, np.nan, dtype=np.float64)
    if (
        pa.types.is_floating(col_type)
        or pa.types.is_integer(col_type)
        or pa.types.is_decimal(col_type)
    ):
        return np.asarray(col.cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64)
    return pd.to_numeric(col.to_pandas(), errors="coerce").to_numpy(dtype=np.float64)


def _resolve_vwap_vectorized(
    vwap: np.ndarray, quote_volume: np.ndarray, base_volume: np.ndarray
) -> np.ndarray:
    """Exact vectorized counterpart of ``resolve_bar_vwap``."""
    native_ok = np.isfinite(vwap) & (vwap > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        derived = np.where(
            np.isnan(quote_volume) | np.isnan(base_volume) | (base_volume == 0.0),
            np.nan,
            quote_volume / base_volume,
        )
    return np.where(native_ok, vwap, derived)


def _collect_local_tables(
    bar_root: Path, instrument_id: str, frequency: str
) -> List[Tuple[Path, pa.Table]]:
    """Glob, validate once, and epoch-filter local Feather shards for one instrument."""
    pattern = f"{SeriesId(instrument_id, frequency).shard_prefix}*.feather"
    glob = require_local_file_io().glob
    candidates = sorted({*glob(bar_root, pattern), *glob(bar_root, f"consolidated/{pattern}")})
    if not candidates:
        return []
    check_epoch = not live_fetch_disabled()
    expected_epoch = _series_epoch(instrument_id, frequency) if check_epoch else 0
    accepted: List[Tuple[Path, pa.Table]] = []
    for shard in candidates:
        table = _read_valid_shard_table(shard)
        if table is None:
            continue
        if check_epoch and _table_series_epoch(table) != expected_epoch:
            continue
        accepted.append((shard, table))
    return accepted


def _decode_tables_to_arrays(
    tables: List[Tuple[Path, pa.Table]],
    *,
    instrument_id: str,
    frequency: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], bool, bool]:
    """Validate required columns & conventions across shards and concatenate into NumPy arrays."""
    ts_parts: List[np.ndarray] = []
    col_parts: Dict[str, List[np.ndarray]] = {name: [] for name in COLUMNAR_REPLAY_FIELDS}
    has_base_volume = False
    has_quote_volume = False

    for shard, table in tables:
        _gate_table_convention(table, shard, instrument_id=instrument_id, frequency=frequency)
        missing = tuple(c for c in REQUIRED_BAR_COLUMNS if c not in table.column_names)
        if missing:
            raise MissingBarColumnsError(missing, tuple(table.column_names))
        n_rows = table.num_rows
        ts_parts.append(_arrow_timestamp_ns(table["timestamp"]))
        for name in ("close", "high", "low", "open", "volume"):
            arr = _arrow_float64(table, name)
            col_parts[name].append(
                arr if arr is not None else np.full(n_rows, np.nan, dtype=np.float64)
            )
        qv = _arrow_float64(table, "quote_volume")
        if qv is not None:
            has_quote_volume = True
            col_parts["quote_volume"].append(qv)
        else:
            col_parts["quote_volume"].append(np.full(n_rows, np.nan, dtype=np.float64))
        bv = _arrow_float64(table, "base_volume")
        if bv is not None:
            has_base_volume = True
            col_parts["base_volume"].append(bv)
        else:
            col_parts["base_volume"].append(np.full(n_rows, np.nan, dtype=np.float64))
        vw = _arrow_float64(table, "vwap")
        col_parts["vwap"].append(
            vw if vw is not None else np.full(n_rows, np.nan, dtype=np.float64)
        )

    if len(ts_parts) == 1:
        ts_ns = ts_parts[0]
        columns = {name: parts[0] for name, parts in col_parts.items()}
    else:
        ts_ns = np.concatenate(ts_parts)
        columns = {name: np.concatenate(parts) for name, parts in col_parts.items()}
    return ts_ns, columns, has_base_volume, has_quote_volume


def _sort_and_dedup_last(
    ts_ns: np.ndarray, columns: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Stable-sort by timestamp and keep the last occurrence of any duplicate timestamp."""
    n = ts_ns.size
    if n <= 1:
        return ts_ns, columns
    already_strictly_increasing = bool(np.all(ts_ns[1:] > ts_ns[:-1]))
    if already_strictly_increasing:
        return ts_ns, columns
    order = np.argsort(ts_ns, kind="stable")
    sorted_ts = ts_ns[order]
    keep = np.empty(n, dtype=bool)
    keep[:-1] = sorted_ts[:-1] != sorted_ts[1:]
    keep[-1] = True
    selected = order[keep]
    return sorted_ts[keep], {name: arr[selected] for name, arr in columns.items()}


def load_historical_bars_columnar(
    provider: HistoricalBarProvider,
    instrument_id: str,
    frequency: str,
    dt_cache: Optional[TimestampDatetimeCache] = None,
) -> Optional[ColumnarInstrumentBars]:
    """Load one instrument's local Feather shards directly into :class:`ColumnarInstrumentBars`.

    Returns ``None`` when no valid local shards are present (caller falls back to
    ``provider.get_bars`` so sandbox missing-shard errors, ``fetch_missing=False``, and live
    backfill behave identically).
    """
    bar_root = provider._bar_root
    if not live_fetch_disabled() and (_is_gcp_cloud_backend() or s3_bucket_configured()):
        _copy_cold_store_shards_to_hot_cache(instrument_id, frequency, bar_root)
    tables = _collect_local_tables(bar_root, instrument_id, frequency)
    if not tables:
        return None
    ts_ns, columns, has_base_volume, has_quote_volume = _decode_tables_to_arrays(
        tables, instrument_id=instrument_id, frequency=frequency
    )
    ts_ns, columns = _sort_and_dedup_last(ts_ns, columns)

    cache = dt_cache if dt_cache is not None else TimestampDatetimeCache()
    dts = cache.to_datetimes(ts_ns)
    volumes = base_unit_volumes(
        instrument_id,
        dts,
        columns["volume"],
        frequency=frequency,
        reference=VolumeReferenceColumns(
            base_volumes=columns["base_volume"] if has_base_volume else None,
            closes=columns["close"],
            quote_volumes=columns["quote_volume"] if has_quote_volume else None,
        ),
    )
    adjusted = split_adjusted_bars(
        instrument_id,
        dts,
        OhlcColumns(columns["open"], columns["high"], columns["low"], columns["close"]),
        frequency,
    )
    scale = adjusted.quantity_scale
    volumes = volumes * scale
    resolved_vwap = _resolve_vwap_vectorized(
        columns["vwap"] / scale, columns["quote_volume"], columns["base_volume"] * scale
    )
    data = np.empty((len(COLUMNAR_REPLAY_FIELDS), ts_ns.size), dtype=np.float64)
    data[0] = adjusted.close
    data[1] = adjusted.high
    data[2] = adjusted.low
    data[3] = adjusted.open
    data[4] = volumes
    data[5] = columns["quote_volume"]
    data[6] = columns["base_volume"] * scale
    data[7] = resolved_vwap
    return ColumnarInstrumentBars(timestamps_ns=ts_ns, data=data)
