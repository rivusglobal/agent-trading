"""Price-level dependence of an alpha's scores: ``price_level_corr`` is the mean
cross-sectional Spearman of score vs ``log(close)``. A high value means the alpha
measures the quote unit, not an effect.
"""

from __future__ import annotations

from typing import Final, Mapping, Optional

import numpy as np
import pandas as pd

from rivus.core.contracts.oos_keys import WindowField
from rivus.core.infra.numeric_coerce import to_float
from rivus.core.infra.storage.block_field import require_mapping
from rivus.core.research.analysis.constant import PAIR_CORRELATION_CHUNK_ROWS

PRICE_LEVEL_CORR_FIELD: Final = "price_level_corr"
ABS_PRICE_LEVEL_CORR_FIELD: Final = "abs_price_level_corr"
# A timestamp counts only when at least this many instruments have both a finite
# score and a positive close (a rank correlation over fewer is noise).
MIN_INSTRUMENTS_PER_TIMESTAMP: Final = 5


def cross_sectional_spearman(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    min_instruments: int = MIN_INSTRUMENTS_PER_TIMESTAMP,
) -> tuple[Optional[float], int]:
    """Mean per-timestamp cross-sectional Spearman(a, b) over shared finite cells, and the
    count used. Timestamps under ``min_instruments`` or with a constant side are skipped;
    ``(None, 0)`` when none.
    """
    instruments = a.columns.intersection(b.columns)
    timestamps = a.index.intersection(b.index)
    if len(instruments) < min_instruments or len(timestamps) == 0:
        return None, 0
    per_chunk = [
        _chunk_spearman(
            a,
            b,
            timestamps[start : start + PAIR_CORRELATION_CHUNK_ROWS],
            instruments,
            min_instruments,
        )
        for start in range(0, len(timestamps), PAIR_CORRELATION_CHUNK_ROWS)
    ]
    per_timestamp = pd.concat(per_chunk)
    if per_timestamp.empty:
        return None, 0
    return float(per_timestamp.mean()), int(per_timestamp.size)


def _chunk_spearman(
    a: pd.DataFrame,
    b: pd.DataFrame,
    timestamps: pd.Index,
    instruments: pd.Index,
    min_instruments: int,
) -> pd.Series:
    """Per-timestamp cross-sectional Spearman of ``a`` and ``b`` over one chunk of timestamps."""
    left = a.loc[timestamps, instruments].astype(float)
    right = b.loc[timestamps, instruments].astype(float)
    valid = np.isfinite(left) & np.isfinite(right)
    left_rank = left.where(valid).rank(axis=1)
    right_rank = right.where(valid).rank(axis=1)
    left_dev = left_rank.sub(left_rank.mean(axis=1), axis=0)
    right_dev = right_rank.sub(right_rank.mean(axis=1), axis=0)
    numerator = (left_dev * right_dev).sum(axis=1)
    denominator = np.sqrt((left_dev**2).sum(axis=1) * (right_dev**2).sum(axis=1))
    per_timestamp = numerator / denominator.where(denominator > 0)
    per_timestamp = per_timestamp[valid.sum(axis=1) >= min_instruments]
    return per_timestamp[np.isfinite(per_timestamp)]


def price_level_correlation(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    *,
    min_instruments: int = MIN_INSTRUMENTS_PER_TIMESTAMP,
) -> Optional[float]:
    """Mean per-timestamp cross-sectional Spearman(score, log(close)); None if unmeasurable."""
    closes = close_df.astype(float)
    value, _n = cross_sectional_spearman(
        signal_df, np.log(closes.where(closes > 0)), min_instruments=min_instruments
    )
    return value


def stored_is_price_level(
    row: Optional[Mapping[str, object]],
    *,
    is_start: str,
    is_end: str,
    signal_transform: str,
) -> dict[str, float]:
    """The stored row's IS price-level fields, only when measured on this eval's IS window
    and orientation (for OOS-only evals), else ``{}``.
    """
    if not row or (
        row.get(WindowField.IS_START.value),
        row.get(WindowField.IS_END.value),
        row.get("signal_transform"),
    ) != (
        is_start,
        is_end,
        signal_transform,
    ):
        return {}
    metrics = require_mapping(row.get("metrics") or {}, "metrics")
    if metrics.get(PRICE_LEVEL_CORR_FIELD) is None:
        return {}
    return {
        field: to_float(metrics[field])
        for field in (PRICE_LEVEL_CORR_FIELD, ABS_PRICE_LEVEL_CORR_FIELD)
        if metrics.get(field) is not None
    }


def price_level_fields(
    signal_df: pd.DataFrame, close_df: pd.DataFrame
) -> dict[str, Optional[float]]:
    """``{price_level_corr, abs_price_level_corr}`` for an evaluation result or a row."""
    value = price_level_correlation(signal_df, close_df)
    return {
        PRICE_LEVEL_CORR_FIELD: value,
        ABS_PRICE_LEVEL_CORR_FIELD: None if value is None else abs(value),
    }
