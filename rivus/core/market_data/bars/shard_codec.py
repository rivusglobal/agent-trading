"""Shard naming, calendar period math, Arrow/Feather codec, validation, and bar decoding."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, List, NoReturn, Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as pf

from rivus.core.infra.failures.types import CapturedFailure
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.bar_builder import (
    Bar,
    Frequency,
    resolve_bar_vwap,
)
from rivus.core.market_data.bars.compact_shard import (
    MonthlyShardRef,
    compact_sources,
    compactable,
    compacted_month,
    parse_shard_epoch_token,
    strip_epoch_token,
)
from rivus.core.market_data.bars.coverage_holes import Hole, HoleKind
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text, transport_label
from rivus.core.market_data.bars.price_splits import OhlcColumns, split_adjusted_bars
from rivus.core.market_data.bars.provider_errors import (
    _BAR_CONSOLIDATED_PREFIX,
    _BAR_CONVENTION_GATE_ENV,
    _HOLE_LABELS,
    _LEGACY_DAILY_STAMP_CLASSES,
    _LOCAL_SHARD_READ_ERRORS,
    _LOG_DETAIL_MAX_CHARS,
    _NULL_PRESERVING_BAR_COLUMNS,
    _WRAPPING_KINDS,
    BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT,
    BAR_PROVIDER_LOGGER_NAME,
    InternalGapUnfetchableError,
    LiveHoleFetchError,
    NoBarsAvailableError,
    TailHoleRefusedError,
    _as_utc,
    _attach_prewarm_branch,
    _bar_convention_gate_enabled,
    _EnsureContext,
)
from rivus.core.market_data.bars.strict_decode import decode_bar_columns
from rivus.core.market_data.bars.timestamp_convention import (
    BAR_TIMESTAMP_CONVENTION_VERSION,
    DailyStampClass,
    StampSide,
    classify_daily_stamps,
    ensure_marker_present_and_matches,
    ensure_stamps_clean,
    marker_is_current,
    read_convention,
    read_schema_convention,
    read_schema_series_epoch,
    read_series_epoch,
    read_series_epoch_file,
    stamped_feather_bytes,
)
from rivus.core.market_data.bars.volume_units import (
    VolumeReferenceColumns,
    base_unit_volumes,
    numeric_column_or_none,
)
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.local_file_io import LocalFileIo, require_local_file_io
from rivus.core.market_data.rate_limit_cooldown import (
    BAR_PREWARM_COLD_MISS_RATE_LIMIT_COOLDOWN_EVENT,
    BAR_PREWARM_HEAD_DEPTH_RATE_LIMIT_COOLDOWN_EVENT,
    ColdMissRateLimitCooldownActiveError,
    HeadDepthRateLimitCooldownActiveError,
    RateLimitCooldown,
)
from rivus.core.market_data.series.errors import SeriesVendorMismatchError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import SERIES_SOURCE_COLUMN, check_series_vendor
from rivus.core.market_data.trading_calendar import is_calendar_bound_instrument
from rivus.core.research.features.cold_types import ColdStoreShardCopy

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)


def _month_bounds_of_feather(data: bytes) -> dict[tuple[int, int], tuple[datetime, datetime]]:
    """``{(year, month): (min_ts, max_ts)}`` of a shard's ``timestamp`` column, in UTC.

    Vectorized in Arrow: a pandas ``groupby`` boxes every group into Python objects and
    holds the GIL for seconds on a cold scope. A naive column is UTC,
    as ``pd.to_datetime(utc=True)`` reads it.
    """
    column = pf.read_table(pa.BufferReader(data), columns=["timestamp"]).column("timestamp")
    # A null timestamp has no month; the pandas decode dropped NaT rows, so drop nulls.
    column = column.combine_chunks().drop_null().cast(pa.timestamp(column.type.unit, tz="UTC"))
    grouped = (
        pa.table(
            {
                "year": pc.call_function("year", [column]),
                "month": pc.call_function("month", [column]),
                "ts": column,
            }
        )
        .group_by(["year", "month"])
        .aggregate([("ts", "min"), ("ts", "max")])
    )
    return {
        (year, month): (_as_utc(lo), _as_utc(hi))
        for year, month, lo, hi in zip(
            grouped["year"].to_pylist(),
            grouped["month"].to_pylist(),
            grouped["ts_min"].to_pylist(),
            grouped["ts_max"].to_pylist(),
            strict=True,
        )
    }


def _equity_shard_paths(
    bar_root: Path,
    sid: str,
    frequency: str,
    epoch: int,
    *,
    file_io: LocalFileIo | None = None,
) -> list[Path]:
    """The current-epoch feather shards of one instrument/frequency across both cache tiers.

    A shard of another epoch was written before a basis break: it is stale and read as absent.
    """
    return _equity_shard_paths_for_months(
        bar_root, (sid, frequency), epoch, months=None, file_io=file_io
    )


def _equity_shard_paths_for_months(
    bar_root: Path,
    scope: tuple[str, str],
    epoch: int,
    *,
    months: set[tuple[int, int]] | None = None,
    file_io: LocalFileIo | None = None,
) -> list[Path]:
    """Current-epoch feather shards for ``scope=(sid, frequency)``, optionally filtered by month
    before reading Feather footers."""
    sid, frequency = scope
    pattern = f"{sid}_{frequency}_*.feather"
    glob = (file_io or require_local_file_io()).glob
    paths = sorted([*glob(bar_root, pattern), *glob(bar_root / "consolidated", pattern)])
    if months is not None:
        filtered: list[Path] = []
        for path in paths:
            covered = _shard_covered_months(path.name, sid, frequency)
            # An unparseable name has unknown coverage: keep it rather than miss an overlap.
            if not covered or months.intersection(covered):
                filtered.append(path)
        paths = filtered
    return [path for path in paths if read_series_epoch_file(path) == epoch]


def _fetched_closes_by_date(bars: list[MarketDataBar]) -> dict[date, float]:
    """Close per calendar date from freshly fetched bars (last bar of a date wins)."""
    import pandas as pd

    closes: dict[date, float] = {}
    for bar in bars:
        timestamp = pd.Timestamp(bar.timestamp)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        closes[timestamp.date()] = float(bar.close)
    return closes


def _filter_listed_consolidated_shards(
    listed: Mapping[str, float], sid: str, frequency: str
) -> dict[str, float]:
    """Extract ``.feather`` shards of ``(sid, frequency)`` from pre-listed scope entries."""
    prefix = f"{sid}_{frequency}_"
    return {
        key: modified
        for key, modified in listed.items()
        if key.rsplit("/", 1)[-1].startswith(prefix) and key.endswith(".feather")
    }


def _prefer_explicit_epoch_keys(
    entries: dict[str, float], shard_prefix: str, epoch: int
) -> dict[str, float]:
    """Deduplicate identical period tokens if both ``e<N>_`` and legacy un-prefixed keys exist."""
    if epoch <= 0 or len(entries) <= 1:
        return entries
    by_token: dict[str, tuple[str, float, int]] = {}
    for key, modified in entries.items():
        name = Path(key).name
        if not name.startswith(shard_prefix) or not name.endswith(".feather"):
            continue
        period_token = strip_epoch_token(name[len(shard_prefix) : -len(".feather")])
        priority = 1 if parse_shard_epoch_token(name, shard_prefix) == epoch else 0
        existing = by_token.get(period_token)
        if existing is None or priority > existing[2]:
            by_token[period_token] = (key, modified, priority)
    return {key: modified for key, modified, _prio in by_token.values()}


def _ohlc_by_date_from_frame(frame: "pd.DataFrame", out: dict[date, tuple[float, ...]]) -> None:
    import pandas as pd

    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    columns = [frame[c].astype(float) for c in ("open", "high", "low", "close")]
    for i, timestamp in enumerate(timestamps):
        out[timestamp.date()] = tuple(float(col.iloc[i]) for col in columns)


def _ohlc_by_stamp_from_frame(frame: "pd.DataFrame", out: dict[date, tuple[float, ...]]) -> None:
    """:func:`_ohlc_by_date_from_frame` keyed by the bar's own instant (a ``datetime`` is a
    ``date``), for intraday series."""
    import pandas as pd

    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    columns = [frame[c].astype(float) for c in ("open", "high", "low", "close")]
    for i, timestamp in enumerate(timestamps):
        out[timestamp.to_pydatetime()] = tuple(float(col.iloc[i]) for col in columns)


def _volume_by_date_from_frame(frame: "pd.DataFrame", out: dict[date, tuple[float, ...]]) -> None:
    import pandas as pd

    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    volumes = frame["volume"].astype(float)
    for i, timestamp in enumerate(timestamps):
        out[timestamp.date()] = (float(volumes.iloc[i]),)


def _fetched_ohlc_by_date(bars: list[MarketDataBar]) -> dict[date, tuple[float, ...]]:
    import pandas as pd

    out: dict[date, tuple[float, ...]] = {}
    for bar in bars:
        timestamp = pd.Timestamp(bar.timestamp)
        timestamp = (
            timestamp.tz_localize("UTC")
            if timestamp.tzinfo is None
            else timestamp.tz_convert("UTC")
        )
        out[timestamp.date()] = (
            float(bar.open),
            float(bar.high),
            float(bar.low),
            float(bar.close),
        )
    return out


def _consolidated_shard_filename(
    sid: str, frequency: str, month_key: str, *, epoch: int = 0
) -> str:
    """Canonical monthly consolidated-shard filename — the single format literal.

    Shared by the local-scratch writer (:func:`_write_backfilled_feather_shards`)
    and the cold-store write-back (:func:`_write_back_immutable_bars_to_cold_store`)
    so the ``<safe_id>_<frequency>_[e<N>_]<YYYYMM>_M.feather`` name that
    :func:`_copy_cold_store_shards_to_hot_cache` reads back exists in exactly
    one place. The cold-store caller prepends :data:`_BAR_CONSOLIDATED_PREFIX`;
    the local caller joins it onto the scratch ``consolidated/`` dir.
    """
    epoch_part = f"e{epoch}_" if epoch > 0 else ""
    return f"{sid}_{frequency}_{epoch_part}{month_key}_M.feather"


def _shard_window(month_key: str) -> tuple["pd.Timestamp", "pd.Timestamp"]:
    """Half-open UTC ``[start, end)`` window a shard key names.

    ``month_key`` is the token a consolidated-shard filename carries between
    ``{sid}_{frequency}_`` and ``.feather`` — ``"202401_M"`` (or ``"e1_202401_M"``)
    for a monthly shard, ``"2024_Y"`` (or ``"e1_2024_Y"``) for a yearly one — mirroring
    the suffix parsing :func:`_shard_covered_end` already does for sorting. Used by
    :func:`_merge_bar_rows_into_feather_bytes` to reject any row that does not
    belong in the shard its caller is about to write.
    """
    import pandas as pd

    month_key = strip_epoch_token(month_key)

    if month_key.endswith("_Y"):
        token = month_key[: -len("_Y")]
        if len(token) != 4 or not token.isdigit():
            raise ValueError(
                f"_shard_window: unparseable yearly shard key {safe_log_text(month_key)}"
            )
        start = pd.Timestamp(year=int(token), month=1, day=1, tz="UTC")
        end = start + pd.DateOffset(years=1)
        return start, end
    if month_key.endswith("_M"):
        token = month_key[: -len("_M")]
    else:
        token = month_key
    if len(token) != 6 or not token.isdigit():
        raise ValueError(f"_shard_window: unparseable monthly shard key {safe_log_text(month_key)}")
    start = pd.Timestamp(year=int(token[:4]), month=int(token[4:]), day=1, tz="UTC")
    end = start + pd.DateOffset(months=1)
    return start, end


def _refuse_mixed_vendor_shard(
    existing_frame: "pd.DataFrame", incoming: set[str], instrument_id: str, frequency: str
) -> None:
    """Shard-level guard of "a series never mixes vendors".

    ``incoming`` is the set of serving vendors of the rows about to be written. It is empty only
    for ids that are not generic ``us_equity:`` series (vendor pins, crypto, A-share, prediction
    markets),
    whose rows carry no ``source`` column; nothing is checked for them. Otherwise an existing shard
    with rows is refused unless EVERY row names a ``source`` inside ``incoming``: a shard without a
    ``source`` column, or with a null ``source`` value, is of unknown vendor and counts as foreign
    (after the data copy every row has a ``source``).
    """
    if not incoming or existing_frame.empty:
        return
    if SERIES_SOURCE_COLUMN not in existing_frame.columns:
        foreign = {"unknown"}
    else:
        column = existing_frame[SERIES_SOURCE_COLUMN]
        foreign = set(column.dropna()) - incoming
        if column.isna().any():
            foreign.add("unknown")
    if foreign:
        raise SeriesVendorMismatchError(
            safe_log_text(SeriesId(instrument_id, frequency).slug, _LOG_DETAIL_MAX_CHARS),
            safe_log_text(frequency, _LOG_DETAIL_MAX_CHARS),
            safe_log_text(",".join(sorted(foreign)), _LOG_DETAIL_MAX_CHARS),
            safe_log_text(",".join(sorted(incoming)), _LOG_DETAIL_MAX_CHARS),
        )


def _refuse_foreign_vendor_bytes(
    existing_bytes: bytes | None, source: str | None, instrument_id: str, frequency: str
) -> None:
    """Pre-write form of :func:`_refuse_mixed_vendor_shard` for one existing shard's bytes."""
    if existing_bytes is None or source is None:
        return
    import io

    import pandas as pd

    _refuse_mixed_vendor_shard(
        pd.read_feather(io.BytesIO(existing_bytes)), {source}, instrument_id, frequency
    )


def _dedup_shard_frame_to_feather_bytes(
    frame: "pd.DataFrame", instrument_id: str, epoch: int
) -> bytes:
    """Label, time-sort and de-duplicate a merged shard frame; return its feather bytes, stamped
    with the convention and the series ``epoch``."""

    # Shards are per-instrument, so label every unlabelled row (legacy existing
    # rows AND legacy new rows, e.g. an unlabelled cold shard copied back over a
    # labelled local one) with the caller's instrument_id; otherwise every read
    # warns bar_cache_unlabelled_rows.
    if "instrument_id" not in frame.columns:
        frame["instrument_id"] = instrument_id
    else:
        frame["instrument_id"] = frame["instrument_id"].fillna(instrument_id)
    # ``kind="stable"`` is load-bearing, not a style choice: it is the ONLY
    # thing that makes ``keep="last"`` below mean "the freshest fetch wins".
    # pandas' default ``kind="quicksort"`` does not preserve input order among
    # equal keys, so with an existing row and a re-fetched row at the same
    # timestamp it retains an arbitrary one of the two — measured at 365/744
    # stale survivors on a 1h month and 23616/44640 on a 1m month (pandas
    # 2.3.0). That was latent until a re-fetch first carried CHANGED values for
    # timestamps already on disk (a crypto contract-vs-base volume
    # re-ingest); every earlier overlapping merge wrote back identical OHLCV,
    # so picking the wrong row was invisible.
    frame = frame.sort_values("timestamp", kind="stable")
    # keep="last" is right for OHLCV (freshest fetch wins) but wrong for
    # quote_volume / base_volume: a tail top-up from a source that lacks them (NaN or
    # no key) must not erase a populated value. groupby.last() skips NaN.
    last_non_null = {
        col: frame.groupby("timestamp")[col].last()
        for col in _NULL_PRESERVING_BAR_COLUMNS
        if col in frame.columns
    }
    frame = frame.drop_duplicates(subset=["timestamp"], keep="last")
    for col, series in last_non_null.items():
        frame[col] = frame["timestamp"].map(series).astype("float64")
    return stamped_feather_bytes(frame, epoch=epoch)


def _local_compacts(
    dest_dir: Path,
    series: SeriesId,
    *,
    file_io: LocalFileIo | None = None,
) -> list[Path]:
    if not compactable(series):
        return []
    file_port = file_io or require_local_file_io()
    return file_port.glob(dest_dir, f"{series.shard_prefix}*_R.feather")


def _compacted_month_bytes(
    compacts: list[Path],
    name: str,
    epoch: int,
    *,
    file_io: LocalFileIo | None = None,
) -> bytes | None:
    """Monthly shard ``name`` out of a staged compact file.

    A shard written beside a compact file must start from the whole month: it counts as current
    from then on, so one holding only the fetched bars would hide the rest.
    """
    file_port = file_io or require_local_file_io()
    for path in compacts:
        compact = file_port.read_bytes(path)
        if read_series_epoch(compact) == epoch:
            month = compacted_month(compact, name)
            if month is not None:
                return month
    return None


def _read_valid_local_shard_table(dest: Path) -> pa.Table | None:
    """Read ``dest`` as an Arrow table, returning ``None`` if empty or unreadable.

    Guards :func:`_copy_cold_store_shards_to_hot_cache` and
    :meth:`HistoricalBarProvider.get_bars` against trusting a poisoned/
    zero-byte/truncated/empty local EFS shard purely on ``Path.exists()``.
    The stat and parse both run inside one ``try`` so an unreadable file, or one
    that vanishes mid-check (a concurrent unlink on shared EFS -- e.g.
    :func:`_write_backfilled_feather_shards`'s basis-change invalidation
    path, or a peer container's own re-copy), is logged and treated as absent
    rather than propagating ``OSError`` — a hiccup on one shard must never abort
    processing of the rest.
    """
    try:
        if dest.stat().st_size == 0:
            return None
        table = pf.read_table(str(dest))
    except _LOCAL_SHARD_READ_ERRORS as exc:
        logger.warning(
            "bar_local_shard_unreadable path=%s error_type=%s",
            safe_log_text(str(dest)),
            type(exc).__name__,
            extra={"path": str(dest), "error_type": type(exc).__name__},
        )
        return None
    return table if table.num_rows > 0 else None


def _read_valid_local_shard_epoch(dest: Path) -> int | None:
    """Read ``dest``'s series epoch from its Feather footer, or ``None`` if empty/unreadable."""
    try:
        if dest.stat().st_size == 0:
            return None
        with pa.memory_map(str(dest)) as source, pa.ipc.open_file(source) as reader:
            if reader.num_record_batches == 0:
                return None
            return read_schema_series_epoch(reader.schema)
    except _LOCAL_SHARD_READ_ERRORS as exc:
        logger.warning(
            "bar_local_shard_unreadable path=%s error_type=%s",
            safe_log_text(str(dest)),
            type(exc).__name__,
            extra={"path": str(dest), "error_type": type(exc).__name__},
        )
        return None


def _existing_local_shard_is_valid(dest: Path) -> bool:
    """True only if ``dest`` is a non-empty, parseable Feather file with at least one row."""
    return _read_valid_local_shard_table(dest) is not None


def _superseded_local_shard_incompatibility(
    existing_bytes: bytes,
    cold_bytes: bytes,
    request: ColdStoreShardCopy,
) -> str | None:
    """Why a superseded local hot-cache shard cannot be merged with a newer verified cold shard.

    Returns ``None`` when the local shard satisfies the current contract (normal merge preserves
    any local-only rows), when the cold shard is not verified under the current convention and a
    single non-null source vendor, when any non-null local source differs from the cold vendor (so
    :class:`SeriesVendorMismatchError` still fails loudly), or when local daily/weekly timestamps
    classify as ``DailyStampClass.UNRECOGNIZED`` (so :class:`BarShardStampClassError` fails
    loudly).
    """
    if read_convention(cold_bytes, ".feather") != BAR_TIMESTAMP_CONVENTION_VERSION:
        return None
    if read_series_epoch(existing_bytes) != request.epoch:
        return None
    cold_table = pf.read_table(pa.BufferReader(cold_bytes))
    if (
        SERIES_SOURCE_COLUMN not in cold_table.column_names
        or cold_table[SERIES_SOURCE_COLUMN].null_count > 0
    ):
        return None
    cold_vendors = {
        str(value) for value in cold_table[SERIES_SOURCE_COLUMN].to_pylist() if value is not None
    }
    if len(cold_vendors) != 1 or "" in cold_vendors:
        return None
    existing_table = pf.read_table(pa.BufferReader(existing_bytes))
    if SERIES_SOURCE_COLUMN in existing_table.column_names:
        local_non_null_vendors = {
            str(value)
            for value in existing_table[SERIES_SOURCE_COLUMN].to_pylist()
            if value is not None
        }
        if local_non_null_vendors - cold_vendors:
            return None
    if read_convention(existing_bytes, ".feather") != BAR_TIMESTAMP_CONVENTION_VERSION:
        return "convention_mismatch"
    if request.frequency in SESSION_DATED_FREQUENCIES and is_calendar_bound_instrument(
        request.instrument_id
    ):
        local_stamp_class = classify_daily_stamps(existing_bytes)
        if local_stamp_class in _LEGACY_DAILY_STAMP_CLASSES:
            return "unclean_local_stamps"
        if local_stamp_class is not DailyStampClass.CLEAN:
            return None
    if (
        SERIES_SOURCE_COLUMN not in existing_table.column_names
        or existing_table[SERIES_SOURCE_COLUMN].null_count > 0
    ):
        return "missing_local_source"
    return None


def _ensure_seed_shard_stamps_clean(
    data: bytes, key: str, instrument_id: str, frequency: str
) -> None:
    """Raise :class:`BarShardStampClassError` if a 1d/1w calendar-bound cold shard
    about to be copied verbatim into the hot cache is not UTC-midnight stamped."""
    if frequency in SESSION_DATED_FREQUENCIES and is_calendar_bound_instrument(instrument_id):
        ensure_stamps_clean(key, StampSide.INCOMING, classify_daily_stamps(data))


def _log_cold_store_list_failed(
    instrument_id: str, frequency: str, failure: CapturedFailure | None
) -> None:
    error_type = failure.error_type if failure is not None else "unknown"
    logger.warning(
        "bar_backfill_cold_store_list_failed instrument_id=%s frequency=%s error_type=%s",
        safe_log_text(instrument_id),
        safe_log_text(frequency),
        safe_log_text(error_type),
        extra={"instrument_id": instrument_id, "frequency": frequency, "error_type": error_type},
    )


def _staged_compacts(
    dest_dir: Path,
    series: SeriesId,
    entries: dict[str, float],
    *,
    file_io: LocalFileIo | None = None,
) -> tuple[set[str], list[Path]]:
    """The cold-store shards ``dest_dir``'s compact files stand for, and the compact files that
    no longer match them (a source was rewritten or removed since compaction)."""
    covered: set[str] = set()
    stale: list[Path] = []
    file_port = file_io or require_local_file_io()
    for path in _local_compacts(dest_dir, series, file_io=file_port):
        sources = (
            {
                f"{_BAR_CONSOLIDATED_PREFIX}{s.name}": s.modified
                for s in compact_sources(file_port.read_bytes(path))
            }
            if _existing_local_shard_is_valid(path)
            else {}
        )
        if sources and all(entries.get(key) == modified for key, modified in sources.items()):
            covered.update(sources)
        else:
            stale.append(path)
    return covered, stale


def _log_local_shard_replaced(
    shard_copy: ColdStoreShardCopy, dest_already_present: bool, cold_last_modified: float
) -> None:
    """Warn when a copy is about to overwrite a stale (valid) or poisoned (invalid) local shard."""
    instrument_id, frequency = shard_copy.instrument_id, shard_copy.frequency
    key, dest = shard_copy.key, shard_copy.dest
    if shard_copy.local_is_valid:
        logger.warning(
            BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT,
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "key": key,
                "dest": str(dest),
                "local_mtime": dest.stat().st_mtime,
                "cold_last_modified": cold_last_modified,
            },
        )
    elif dest_already_present:
        logger.warning(
            "bar_backfill_cold_store_poisoned_local_shard instrument_id=%s frequency=%s dest=%s",
            safe_log_text(instrument_id),
            safe_log_text(frequency),
            safe_log_text(str(dest)),
            extra={"instrument_id": instrument_id, "frequency": frequency, "dest": str(dest)},
        )


def _refuse_foreign_vendor(
    backend: StorageBackend,
    series: SeriesId,
    vendor: str | None,
    series_keys: list[str],
    target_keys: list[str],
) -> None:
    """Refuse a foreign vendor for a generic ``us_equity:`` series; read-only, creates nothing.

    Runs FIRST, before any purge, write or record creation, so a refused batch deletes and creates
    nothing. Refuses when the ledger pin names another vendor. With NO pin, every existing
    shard of the series (``series_keys``, yearly shards included) and the target shards are scanned
    and a different or unknown vendor refuses, so a refused batch leaves no pin. With a pin
    only the target shards are scanned: the pin is authoritative, so a foreign-vendor shard in a
    non-target month can coexist (a reader-side check is a follow-up). A listing or read failure
    propagates (fail closed). ``vendor`` is None for other id families: nothing to check. Raises
    :class:`SeriesVendorMismatchError`.
    """
    if vendor is None:
        return
    recorded = check_series_vendor(series, vendor)
    for key in sorted(set(target_keys if recorded is not None else [*series_keys, *target_keys])):
        try:
            existing_bytes: bytes | None = backend.read_bytes(key)
        except FileNotFoundError:
            existing_bytes = None
        _refuse_foreign_vendor_bytes(existing_bytes, vendor, series.instrument_id, series.frequency)


def _compact_uses_explicit_epoch(run: list[MonthlyShardRef], shard_prefix: str, epoch: int) -> bool:
    return epoch > 0 and any(
        parse_shard_epoch_token(Path(shard.key).name, shard_prefix) == epoch for shard in run
    )


def _cold_store_write_month_key(
    listed: dict[str, float],
    backend: StorageBackend,
    series: SeriesId,
    month_key: str,
    epoch: int,
) -> str:
    """Resolve the cold-store shard key for writing ``month_key`` in ``epoch``.

    Reuses un-prefixed keys by default; switches to ``e<epoch>_`` only when the series already has
    explicit ``e<epoch>_`` keys staged or committed in cold storage.
    """
    del backend
    sid, frequency = series.slug, series.frequency
    legacy_key = (
        f"{_BAR_CONSOLIDATED_PREFIX}{_consolidated_shard_filename(sid, frequency, month_key)}"
    )
    if epoch <= 0:
        return legacy_key
    shard_prefix = series.shard_prefix
    if any(parse_shard_epoch_token(Path(k).name, shard_prefix) == epoch for k in listed):
        return (
            f"{_BAR_CONSOLIDATED_PREFIX}"
            f"{_consolidated_shard_filename(sid, frequency, month_key, epoch=epoch)}"
        )
    return legacy_key


def _shard_covered_end(name: str, sid: str, frequency: str) -> tuple[int, int]:
    """Sort key = ``(year, month)`` of the period a consolidated shard covers.

    Yearly shards ``{sid}_{freq}_{YYYY}_Y.feather`` sort as ``(YYYY, 12)``; monthly
    shards ``{sid}_{freq}_{YYYYMM}_M.feather`` as ``(YYYY, MM)``. Unparseable names
    sort lowest so they are never selected as "newest".
    """
    prefix = f"{sid}_{frequency}_"
    if not name.startswith(prefix) or not name.endswith(".feather"):
        return (0, 0)
    remainder = strip_epoch_token(name[len(prefix) : -len(".feather")])
    if remainder.endswith("_Y"):
        token = remainder[: -len("_Y")]
        if len(token) == 4 and token.isdigit():
            return (int(token), 12)
    elif remainder.endswith("_M"):
        token = remainder[: -len("_M")]
        if len(token) == 6 and token.isdigit():
            return (int(token[:4]), int(token[4:]))
    return (0, 0)


def _shard_covered_start(name: str, sid: str, frequency: str) -> tuple[int, int]:
    """Sort key = ``(year, month)`` of the FIRST period a consolidated shard covers.

    Mirrors :func:`_shard_covered_end`'s ``(year, month)`` parsing of the shard
    filename, but keyed on the shard's earliest covered period: a yearly shard
    ``{sid}_{freq}_{YYYY}_Y.feather`` sorts as ``(YYYY, 1)`` (it starts in
    January), a monthly shard ``{sid}_{freq}_{YYYYMM}_M.feather`` as ``(YYYY, MM)``.

    Unlike the sibling — which returns ``(0, 0)`` for an unparseable name so it is
    never chosen as "newest" by ``max()`` — this returns the LARGEST possible tuple
    ``(9999, 12)`` for an unparseable name, because it is selected with ``min()`` to
    find the OLDEST shard and an unparseable name must never be mistaken for the
    oldest.
    """
    prefix = f"{sid}_{frequency}_"
    if not name.startswith(prefix) or not name.endswith(".feather"):
        return (9999, 12)
    remainder = strip_epoch_token(name[len(prefix) : -len(".feather")])
    if remainder.endswith("_Y"):
        token = remainder[: -len("_Y")]
        if len(token) == 4 and token.isdigit():
            return (int(token), 1)
    elif remainder.endswith("_M"):
        token = remainder[: -len("_M")]
        if len(token) == 6 and token.isdigit():
            return (int(token[:4]), int(token[4:]))
    return (9999, 12)


def _calendar_month_add(year_month: tuple[int, int]) -> tuple[int, int]:
    """The calendar month immediately after ``year_month`` — ``(Y, 12) -> (Y+1, 1)``."""
    year, month = year_month
    if month == 12:
        return (year + 1, 1)
    return (year, month + 1)


def _calendar_month_range(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    """Every calendar month from ``start`` to ``end``, inclusive both ends, ascending.

    Returns ``[]`` when ``start > end``. Used both to expand a single shard's
    covered span into its constituent months (:func:`_shard_covered_months`) and to
    walk every month in an instrument's full oldest-to-newest span looking for gaps
    (:func:`_covered_month_runs`).
    """
    months: list[tuple[int, int]] = []
    current = start
    while current <= end:
        months.append(current)
        current = _calendar_month_add(current)
    return months


def _shard_covered_months(name: str, sid: str, frequency: str) -> tuple[tuple[int, int], ...]:
    """Every ``(year, month)`` a single consolidated shard covers.

    A monthly shard (``{sid}_{freq}_{YYYYMM}_M.feather``) covers exactly one month.
    A YEARLY shard (``{sid}_{freq}_{YYYY}_Y.feather``) covers all 12 months of its
    year as ONE file — this expands it to all 12 ``(year, month)`` pairs, not just
    :func:`_shard_covered_start`/:func:`_shard_covered_end`'s two sort-key endpoints,
    so the covered-month runs never misreport a real yearly-shard
    month as missing. An unparseable name contributes no coverage (``()``), mirroring
    how such a name already never wins :func:`_shard_covered_start`/
    :func:`_shard_covered_end`'s own ``min()``/``max()`` selection.
    """
    start = _shard_covered_start(name, sid, frequency)
    end = _shard_covered_end(name, sid, frequency)
    if start == (9999, 12) or end == (0, 0):
        return ()
    return tuple(_calendar_month_range(start, end))


def _covered_month_runs(
    covered_months: Sequence[tuple[int, int]],
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Maximal contiguous covered-month runs, ascending: groups the covered months themselves.

    ``[]`` for an empty input; a single run for a gap-free series. Used by
    ``rivus.entry.api.server._build_ml_training_readiness``
    to trim a gapped instrument's reported ``bar_start``/``bar_end`` to its
    longest continuous run rather than the naive full min/max span.
    """
    if not covered_months:
        return []
    prev_y, prev_m = covered_months[0]
    strictly_sorted = True
    is_contiguous = True
    for y, m in covered_months[1:]:
        if (y == prev_y and m == prev_m + 1) or (y == prev_y + 1 and prev_m == 12 and m == 1):
            prev_y, prev_m = y, m
        elif (y, m) > (prev_y, prev_m):
            is_contiguous = False
            prev_y, prev_m = y, m
        else:
            strictly_sorted = False
            is_contiguous = False
            break
    if strictly_sorted and is_contiguous:
        return [(covered_months[0], covered_months[-1])]
    months = covered_months if strictly_sorted else sorted(set(covered_months))
    runs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    run_start = months[0]
    run_end = months[0]
    end_y, end_m = run_end
    for month in months[1:]:
        y, m = month
        if (y == end_y and m == end_m + 1) or (y == end_y + 1 and end_m == 12 and m == 1):
            run_end = month
            end_y, end_m = y, m
        else:
            runs.append((run_start, run_end))
            run_start = month
            run_end = month
            end_y, end_m = y, m
    runs.append((run_start, run_end))
    return runs


def _raise_cooldown_active(
    kind: HoleKind, cooldown: RateLimitCooldown, instrument_id: str, frequency: str, hole: Hole
) -> NoReturn:
    """Fail loud, at zero venue cost, because a peer was throttled within the cooldown.

    Never tolerated the way a proven-empty head is: the data exists and the venue refused it. The
    message keeps ``bar_provider``'s shared ``Live backfill failed for ...`` template so the
    campaign quota classifies it as vendor exhaustion, and never contains
    ``VendorSymbolFormatRejected``, which that classifier excludes.
    """
    is_head = kind is HoleKind.HEAD_TOPUP
    logger.warning(
        BAR_PREWARM_HEAD_DEPTH_RATE_LIMIT_COOLDOWN_EVENT
        if is_head
        else BAR_PREWARM_COLD_MISS_RATE_LIMIT_COOLDOWN_EVENT,
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "fetch_start": None if hole.start is None else hole.start.isoformat(),
            "fetch_end": hole.end.isoformat(),
            "error_class": cooldown.error_class.value,
            "recorded_at": cooldown.recorded_at.isoformat(),
            "expires_at": cooldown.expires_at.isoformat(),
        },
    )
    error_type = (
        HeadDepthRateLimitCooldownActiveError if is_head else ColdMissRateLimitCooldownActiveError
    )
    failure = error_type(
        f"Live backfill failed for {safe_log_text(instrument_id)} at {safe_log_text(frequency)}: "
        f"{'head-depth top-up' if is_head else 'cold-store-MISS fetch'} suppressed by an active "
        f"rate-limit cooldown (error_class={cooldown.error_class.value}, "
        f"recorded_at={cooldown.recorded_at.isoformat()}, "
        f"expires_at={cooldown.expires_at.isoformat()})"
    )
    _attach_prewarm_branch(failure, kind)
    raise failure


def _fail_hole(
    kind: HoleKind, instrument_id: str, frequency: str, hole: Hole, failure: BaseException
) -> NoReturn:
    """Propagate a failed hole fetch tagged with its remedy.

    A tail or gap hole has no legitimate-absence story, so the vendor error is wrapped in a plain
    ``RuntimeError`` naming the hole (``campaign_quota`` classifies by the ``__cause__`` chain);
    a head or cold-miss error propagates as it is.
    """
    if kind in _WRAPPING_KINDS:
        wrapped = LiveHoleFetchError(
            f"prewarm_bar_cache: {_HOLE_LABELS[kind]} for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} (hole {hole.start} to {hole.end.isoformat()}) and the "
            f"live fetch failed: {transport_label(failure)}: {redact_vendor_text(str(failure))}"
        )
        _attach_prewarm_branch(wrapped, kind)
        raise wrapped from failure
    _attach_prewarm_branch(failure, kind)
    raise failure


def _fail_zero_bar_hole(
    ctx: _EnsureContext, kind: HoleKind, hole: Hole, failure: NoBarsAvailableError
) -> NoReturn:
    """:func:`_fail_hole` for a hole no vendor has bars for: a gap (the series has stored bars
    before it and after it) becomes the one instrument's skippable absence
    (:class:`InternalGapUnfetchableError`), even at the window's head (a trading suspension
    spanning the window start, e.g. 000002.SZ 2016-01-04 to 2016-07-01; the closure records it as
    an untradable span). A delisted name's tail is skippable only after stored window bars; a tail
    hole at the window's head leaves the requested window itself missing, so it fails.
    """
    instrument_id, frequency = ctx.series.instrument_id, ctx.series.frequency
    delisted_tail_after_bars = (
        kind is HoleKind.TAIL_TOPUP
        and ctx.delisted
        and ctx.window_head is not None
        and hole.start is not None
        and hole.start > ctx.window_head
    )
    if hole.start is not None and (kind is HoleKind.GAP_TOPUP or delisted_tail_after_bars):
        unfetchable = InternalGapUnfetchableError(
            instrument_id, frequency, hole.start, hole.end, redact_vendor_text(str(failure))
        )
        _attach_prewarm_branch(unfetchable, kind)
        raise unfetchable from failure
    _fail_hole(kind, instrument_id, frequency, hole, failure)


def _require_contiguous_tail(
    instrument_id: str, frequency: str, current_newest: datetime, bars: list[MarketDataBar]
) -> None:
    """Refuse a tail fetch that skips whole months after the stored newest bar.

    A vendor that dropped a delisted name's history answers a ``[newest, end)`` request with only
    its latest stub bar; writing it would leave an internal hole no later fetch can fill.
    """
    first = min(bar.timestamp for bar in bars)
    first_allowed = _calendar_month_add((current_newest.year, current_newest.month))
    if (first.year, first.month) > first_allowed:
        logger.warning(
            "bar_tail_topup_refused_hole",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "last_stored_month": f"{current_newest.year}-{current_newest.month:02d}",
                "first_refused_bar": first.isoformat(),
            },
        )
        hole = TailHoleRefusedError(
            f"prewarm_bar_cache: tail fetch for {safe_log_text(instrument_id)} starts "
            f"{first.isoformat()}, skipping the months after the stored newest bar "
            f"{current_newest.isoformat()}; refusing to write a hole"
        )
        _attach_prewarm_branch(hole, HoleKind.TAIL_TOPUP)
        raise hole


def _gate_local_shard_convention(
    shard: Path, marker: Optional[str], *, instrument_id: str, frequency: str
) -> None:
    """Convention read-side gate for one local hot-cache shard.

    A shard with a missing or stale per-artifact convention marker may be
    end-labeled (pre-flip) and would be silently mixed into the same panel as
    start-labeled shards — the exact corruption the convention marker exists to make
    impossible.

    With :data:`_BAR_CONVENTION_GATE_ENV` enabled this refuses the shard
    outright (``BarTimestampConventionError``). It never log-and-skips: skipping
    would quietly shrink the evaluated universe, the same class of invisible
    failure the marker exists to prevent.

    With the gate off (the default until the production cold-store backlog is
    remediated) the shard is still served, so production keeps functioning — but
    never quietly: every unverified shard emits a structured warning naming the
    shard, instrument, frequency and the marker it actually carried, on every
    read, not once per process.
    """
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


def staged_bar_days(
    bar_root: Path,
    instrument_id: str,
    frequency: str,
    *,
    file_io: LocalFileIo | None = None,
) -> set[date]:
    """UTC dates with a bar in the shards already under ``bar_root``; reads nothing else."""
    import pandas as pd

    pattern = f"{SeriesId(instrument_id, frequency).shard_prefix}*.feather"
    glob = (file_io or require_local_file_io()).glob
    shards = {*glob(bar_root, pattern), *glob(bar_root, f"consolidated/{pattern}")}
    days: set[date] = set()
    for shard in shards:
        table = _read_valid_local_shard_table(shard)
        if table is not None:
            stamps = table.column("timestamp").to_pandas()
            days.update(pd.to_datetime(stamps, utc=True).dt.date)
    return days


def decode_local_shard_tables(
    shards: list[tuple[Path, pa.Table]],
    instrument_id: str,
    lookback: int,
    frequency: str,
) -> List[Bar]:
    """Gate convention markers and decode loaded shard Arrow tables into ``Bar`` records."""
    import numpy as np
    import pandas as pd

    frames = []
    for shard, table in shards:
        # Convention read-side gate: every local shard must carry the current
        # per-artifact convention marker before a single row of it reaches a
        # caller. Refuses when RIVUS_BAR_CONVENTION_GATE_ENABLED is on;
        # warns loudly per shard and serves while it is off.
        _gate_local_shard_convention(
            shard,
            read_schema_convention(table.schema),
            instrument_id=instrument_id,
            frequency=frequency,
        )
        frames.append(table.to_pandas())

    combined = pd.concat(frames, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    # kind="stable": the default quicksort reorders equal timestamps
    # arbitrarily, so keep="last" below would retain an arbitrary member of
    # each tie rather than the last shard read.
    combined = combined.set_index("timestamp").sort_index(kind="stable")
    combined = combined[~combined.index.duplicated(keep="last")]

    # Truncate to the requested lookback; lookback=0 means every bar.
    if lookback > 0:
        combined = combined.iloc[-lookback:]

    # The one strict decode: a shard without the OHLCV columns (a legacy-schema frame) raises
    # MissingBarColumnsError here, whatever RIVUS_BAR_CONVENTION_GATE_ENABLED says; nothing is
    # filled from close or zero.
    columns = decode_bar_columns(combined.reset_index())
    closes = np.asarray(columns.close, dtype=float)
    # Shard volume is CONTRACT units for some venue derivatives before the per-coin cutover;
    # Bar.volume is base units. base_volume is read first for the guard.
    volumes = base_unit_volumes(
        instrument_id,
        columns.timestamps,
        np.asarray(columns.volume, dtype=float),
        frequency=frequency,
        reference=VolumeReferenceColumns(
            base_volumes=numeric_column_or_none(combined, "base_volume"),
            closes=closes,
            quote_volumes=numeric_column_or_none(combined, "quote_volume"),
        ),
    )
    adjusted = split_adjusted_bars(
        instrument_id,
        columns.timestamps,
        OhlcColumns(
            np.asarray(columns.open, dtype=float),
            np.asarray(columns.high, dtype=float),
            np.asarray(columns.low, dtype=float),
            closes,
        ),
        frequency,
    )
    closes = adjusted.close
    volumes = volumes * adjusted.quantity_scale
    # trade_count is a per-bar flow served as a built-in bar field. No persisted bar source
    # writes the column yet, so it reads 0 until one does.
    trade_counts = (
        combined["trade_count"].to_numpy(dtype=int)
        if "trade_count" in combined.columns
        else np.zeros(len(combined), dtype=int)
    )
    # quote_volume, base_volume and vwap read NaN, NOT 0, for a shard without the column and
    # for a row whose source did not carry them. Persisted finite positive vwap (e.g.
    # Polygon/Massive/Alpaca native ``vw``) wins; otherwise vwap falls back to
    # ``quote_volume / base_volume`` (OKX volCcy, never / volume).
    quote_volumes = np.asarray(columns.quote_volume, dtype=float)
    base_volumes = np.asarray(columns.base_volume, dtype=float) * adjusted.quantity_scale
    vwaps = np.asarray(columns.vwap, dtype=float) / adjusted.quantity_scale
    bar_frequency = Frequency(frequency)
    return [
        Bar(
            instrument_id=instrument_id,
            timestamp=ts,
            frequency=bar_frequency,
            open=float(o),
            high=float(h),
            low=float(lo),
            close=float(c),
            volume=float(v),
            trade_count=int(tc),
            vwap=resolve_bar_vwap(vw, q, bv),
            quote_volume=float(q),
            base_volume=float(bv),
            split_factor=float(sf),
            price_scale_factor=float(psf),
        )
        for ts, o, h, lo, c, v, tc, q, bv, vw, sf, psf in zip(
            columns.timestamps,
            adjusted.open,
            adjusted.high,
            adjusted.low,
            closes,
            volumes,
            trade_counts,
            quote_volumes,
            base_volumes,
            vwaps,
            columns.split_factor,
            columns.price_scale_factor,
            strict=True,
        )
    ]
