"""Pure shard edits for the two modes. Bytes in, bytes out; no I/O, no venue.

Every edit proves before returning that pre-existing rows' price and volume columns are unchanged,
else raises :class:`ShardAbortError` and nothing is written for that month.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from rivus.adapters.okx.bar_range_backfill import constant as c
from rivus.adapters.okx.bar_range_backfill.candle import Candle, bare_symbol, stored_volume
from rivus.adapters.okx.bar_range_backfill.types import ShardSpan
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.provider import _merge_bar_rows_into_feather_bytes, _shard_window
from rivus.core.market_data.bars.timestamp_convention import (
    ensure_data_convention,
    read_series_epoch,
    stamped_feather_bytes,
)
from rivus.core.market_data.constant import BASE_UNIT_FROM_INCEPTION_BAR
from rivus.core.market_data.coverage_ledger_hook import current_series_epoch
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarShardTarget


class ShardAbortError(Exception):
    """The month cannot be edited safely; ``report`` says why (goes into the manifest)."""

    def __init__(self, reason: str, report: dict[str, JsonValue]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.report = report


@dataclass(frozen=True)
class ShardEdit:
    new_bytes: bytes | None  # None: nothing to change
    rows_before: int
    rows_after: int
    rows_added: int
    columns_set: dict[str, int] = field(default_factory=dict)
    digest_before: str = ""
    digest_after: str = ""
    holes_after: int = 0


def month_keys(start: datetime, end: datetime) -> list[str]:
    """``YYYYMM`` of every calendar month overlapping ``[start, end)``."""
    months = pd.period_range(
        start=pd.Timestamp(start), end=pd.Timestamp(end - c.BAR_DELTA), freq="M"
    )
    return [p.strftime("%Y%m") for p in months]


def _read(existing_bytes: bytes) -> pd.DataFrame:
    frame = pd.read_feather(io.BytesIO(existing_bytes))
    frame[c.COL_TIMESTAMP] = pd.to_datetime(frame[c.COL_TIMESTAMP], utc=True)
    return frame


def _digest(frame: pd.DataFrame, timestamps: pd.Series, columns: list[str]) -> str:
    """sha256 over the (timestamp, columns) cells of the rows at ``timestamps``."""
    chosen = frame[frame[c.COL_TIMESTAMP].isin(timestamps)].sort_values(c.COL_TIMESTAMP)
    cells = chosen[[c.COL_TIMESTAMP, *columns]].copy()
    for column in columns:
        cells[column] = pd.to_numeric(cells[column], errors="coerce")
    return hashlib.sha256(cells.to_csv(index=False).encode()).hexdigest()


def _holes(frame: pd.DataFrame, span: ShardSpan) -> int:
    """Missing bars between the first present bar and the end of the touched window."""
    month_start, month_end = _shard_window(span.month_key)
    lo = max(month_start, pd.Timestamp(span.start))
    hi = min(month_end, pd.Timestamp(span.end))
    present = frame[(frame[c.COL_TIMESTAMP] >= lo) & (frame[c.COL_TIMESTAMP] < hi)][c.COL_TIMESTAMP]
    if present.empty:
        return 0
    delta = FREQUENCY_DELTAS[Frequency(span.frequency)]
    grid = pd.date_range(present.min(), hi - delta, freq=delta)
    return int(len(grid.difference(pd.DatetimeIndex(present))))


def _insert_volume(
    candle: Candle, cutover: datetime, stored_in_base: dict[pd.Timestamp, bool]
) -> float:
    """``volume`` for an inserted bar: before the cutover, the unit of the nearest stored row
    (some months were backfilled in base units). Readers take ``base_volume`` there either way."""
    if candle.ts >= cutover or not stored_in_base:
        return stored_volume(candle, cutover)
    nearest = min(stored_in_base, key=lambda ts: abs(ts - candle.ts))
    return candle.base_volume if stored_in_base[nearest] else candle.volume


def _row(candle: Candle, instrument_id: str, volume: float) -> dict[str, object]:
    return {
        c.COL_TIMESTAMP: candle.ts,
        "open": candle.open,
        "high": candle.high,
        "low": candle.low,
        "close": candle.close,
        c.COL_VOLUME: volume,
        c.COL_QUOTE_VOLUME: candle.quote_volume,
        c.COL_BASE_VOLUME: candle.base_volume,
        "instrument_id": instrument_id,
    }


def _other_unit_volume(candle: Candle, cutover: datetime) -> float:
    return candle.volume if candle.ts >= cutover else candle.base_volume


def _assert_overlap_matches(
    existing: pd.DataFrame,
    api: dict[pd.Timestamp, Candle],
    mask: pd.Series,
    cutover: datetime,
    stored_in_base: dict[pd.Timestamp, bool] | None = None,
) -> tuple[int, int]:
    """Every stored row (in ``mask``) that the API also returns must equal it: OHLC exactly,
    volume to a relative 1e-12 in the unit the month is stored in (``stored_volume``).
    Returns how many stored rows were compared before and from the cutover: ``(before, after)``.

    With ``stored_in_base`` (``fill_missing``), a row before the cutover may be in either unit;
    which one is recorded there for every row that can tell them apart.

    This is the data-driven unit guard: when the only disagreement is volume and the stored value
    equals the OTHER unit's value, the cutover table is wrong for this instrument/month and the
    abort reason is ``unit_mismatch`` (writing would put the opposite unit next to stored rows).
    """
    mismatches: list[JsonValue] = []
    mismatch_count = 0
    unit_only = 0
    compared_before = compared_after = 0
    for idx in existing.index[mask]:
        cd = api.get(existing.at[idx, c.COL_TIMESTAMP])
        if cd is None:
            continue
        if existing.at[idx, c.COL_TIMESTAMP] >= cutover:
            compared_after += 1
        else:
            compared_before += 1
        bad = [col for col in c.PRICE_COLUMNS if float(existing.at[idx, col]) != getattr(cd, col)]
        stored = pd.to_numeric(existing.at[idx, c.COL_VOLUME], errors="coerce")
        expected = stored_volume(cd, cutover)
        ts = existing.at[idx, c.COL_TIMESTAMP]
        if stored_in_base is not None and ts < cutover and cd.volume != cd.base_volume:
            stored_in_base[ts] = math.isclose(
                float(stored), cd.base_volume, rel_tol=c.VOLUME_REL_TOL, abs_tol=0.0
            )
            if stored_in_base[ts]:
                expected = cd.base_volume
        if pd.isna(stored) or not math.isclose(
            float(stored), expected, rel_tol=c.VOLUME_REL_TOL, abs_tol=0.0
        ):
            bad.append(c.COL_VOLUME)
            if (
                bad == [c.COL_VOLUME]
                and not pd.isna(stored)
                and math.isclose(
                    float(stored),
                    _other_unit_volume(cd, cutover),
                    rel_tol=c.VOLUME_REL_TOL,
                    abs_tol=0.0,
                )
            ):
                unit_only += 1
        if bad:
            mismatch_count += 1
            if len(mismatches) < c.MAX_MISMATCH_EXAMPLES:
                mismatches.append(
                    {
                        "timestamp": existing.at[idx, c.COL_TIMESTAMP].isoformat(),
                        "columns": [*bad],
                        "stored": {col: str(existing.at[idx, col]) for col in bad},
                        "api": {
                            col: expected if col == c.COL_VOLUME else getattr(cd, col)
                            for col in bad
                        },
                    }
                )
    if mismatch_count:
        reason = (
            c.UNIT_MISMATCH_REASON
            if unit_only == mismatch_count
            else "stored OHLCV differs from the API"
        )
        raise ShardAbortError(reason, {"mismatch_rows": mismatch_count, "examples": mismatches})
    return compared_before, compared_after


def _volume_cutover(instrument_id: str, *, base_unit_from_inception: bool = False) -> datetime:
    if instrument_id.startswith(c.OKX_SPOT_PREFIX):
        return c.SPOT_BASE_UNIT_CUTOVER
    symbol = bare_symbol(instrument_id)
    if base_unit_from_inception and symbol not in c.BASE_UNIT_CUTOVER_BY_SYMBOL:
        return BASE_UNIT_FROM_INCEPTION_BAR
    return c.BASE_UNIT_CUTOVER_BY_SYMBOL[symbol]


def fill_missing(
    existing_bytes: bytes | None,
    candles: list[Candle],
    span: ShardSpan,
    *,
    base_unit_from_inception: bool = False,
) -> ShardEdit:
    """Insert candles whose timestamp is absent from the shard; never touch an existing row."""
    existing = None if existing_bytes is None else _read(existing_bytes)
    api = {pd.Timestamp(cd.ts): cd for cd in candles}
    cutover = _volume_cutover(span.instrument_id, base_unit_from_inception=base_unit_from_inception)
    present = set() if existing is None else set(existing[c.COL_TIMESTAMP])
    absent = [cd for cd in candles if pd.Timestamp(cd.ts) not in present]
    stored_in_base: dict[pd.Timestamp, bool] = {}
    if existing is not None and not existing.empty and absent:
        before, after_cut = _assert_overlap_matches(
            existing, api, existing[c.COL_TIMESTAMP].isin(list(api)), cutover, stored_in_base
        )
        # Inserting on a side of the cutover that no stored row was compared on would trust the
        # table alone there (a month can straddle it).
        inserts_before = any(cd.ts < cutover for cd in absent)
        inserts_after = any(cd.ts >= cutover for cd in absent)
        if (
            (before + after_cut == 0)
            or (inserts_before and not before)
            or (inserts_after and not after_cut)
        ):
            # No stored row to compare against: the unit next to the stored rows cannot be verified.
            raise ShardAbortError(
                c.UNIT_UNVERIFIABLE_REASON,
                {"stored_rows": len(existing), "candles": len(candles)},
            )
    rows_before = 0 if existing is None else len(existing)
    if not absent:
        holes = 0 if existing is None else _holes(existing, span)
        return ShardEdit(None, rows_before, rows_before, 0, holes_after=holes)

    merged = _merge_bar_rows_into_feather_bytes(
        existing_bytes,
        [
            _row(cd, span.instrument_id, _insert_volume(cd, cutover, stored_in_base))
            for cd in absent
        ],
        BarShardTarget(
            span.instrument_id,
            span.frequency,
            span.month_key,
            shard_key=f"{span.instrument_id}/{span.month_key}",
            epoch=current_series_epoch(SeriesId(span.instrument_id, span.frequency).coverage_key),
            keep_out_of_window_rows=True,
        ),
    )
    after = _read(merged)
    digest_before = digest_after = ""
    if existing is not None:
        columns = [col for col in c.UNTOUCHED_COLUMNS if col in existing.columns]
        digest_before = _digest(existing, existing[c.COL_TIMESTAMP], columns)
        digest_after = _digest(after, existing[c.COL_TIMESTAMP], columns)
        if digest_before != digest_after:
            raise ShardAbortError(
                "merge changed an existing row",
                {"digest_before": digest_before, "digest_after": digest_after},
            )
    if len(after) != rows_before + len(absent):
        raise ShardAbortError(
            "row count after merge is not before + inserted",
            {"rows_before": rows_before, "inserted": len(absent), "rows_after": len(after)},
        )
    return ShardEdit(
        merged,
        rows_before,
        len(after),
        len(absent),
        digest_before=digest_before,
        digest_after=digest_after,
        holes_after=_holes(after, span),
    )


def join_columns(
    existing_bytes: bytes,
    candles: list[Candle],
    span: ShardSpan,
    *,
    base_unit_from_inception: bool = False,
) -> ShardEdit:
    """Set quote_volume/base_volume only where null, after asserting OHLCV equals the API."""
    ensure_data_convention(existing_bytes, ".feather", f"{span.instrument_id}/{span.month_key}")
    existing = _read(existing_bytes)
    api = {pd.Timestamp(cd.ts): cd for cd in candles}
    in_range = (existing[c.COL_TIMESTAMP] >= pd.Timestamp(span.start)) & (
        existing[c.COL_TIMESTAMP] < pd.Timestamp(span.end)
    )
    _assert_overlap_matches(
        existing,
        api,
        in_range,
        _volume_cutover(span.instrument_id, base_unit_from_inception=base_unit_from_inception),
    )

    # quote/base legitimately change where null, so the proof covers OHLCV + volume only; the
    # null-only rule for those two is by construction (fill_mask) and asserted in the tests.
    columns_before = [*c.PRICE_COLUMNS, c.COL_VOLUME]
    digest_before = _digest(existing, existing[c.COL_TIMESTAMP], columns_before)
    updated = existing.copy()
    columns_set: dict[str, int] = {}
    for column in (c.COL_QUOTE_VOLUME, c.COL_BASE_VOLUME):
        if column not in updated.columns:
            updated[column] = float("nan")
        updated[column] = pd.to_numeric(updated[column], errors="raise").astype("float64")
        fill_mask = in_range & updated[column].isna() & updated[c.COL_TIMESTAMP].isin(list(api))
        for idx in updated.index[fill_mask]:
            updated.at[idx, column] = getattr(api[updated.at[idx, c.COL_TIMESTAMP]], column)
        columns_set[column] = int(fill_mask.sum())
    rows = len(updated)
    if not any(columns_set.values()):
        return ShardEdit(None, rows, rows, 0, columns_set=columns_set)
    # Untouched-column proof: only the columns that already existed, on every existing row.
    digest_after = _digest(updated, existing[c.COL_TIMESTAMP], columns_before)
    if digest_before != digest_after:
        raise ShardAbortError(
            "join changed an existing column",
            {"digest_before": digest_before, "digest_after": digest_after},
        )
    return ShardEdit(
        # Keep the shard's series epoch: an unstamped shard reads as epoch 0 and the next merge
        # at the series' pinned epoch would discard every stored row.
        stamped_feather_bytes(updated, epoch=read_series_epoch(existing_bytes)),
        rows,
        rows,
        0,
        columns_set=columns_set,
        digest_before=digest_before,
        digest_after=digest_after,
    )
