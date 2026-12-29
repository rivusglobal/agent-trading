"""MFS Formula operators for feature engineering.

Every function operates on numpy arrays only (no pandas).
All functions handle: empty arrays, all-NaN arrays, single-element arrays.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from rivus.core.research.analysis.rank import average_ranks


def tsmean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing simple moving average using nanmean. First window-1 values are NaN."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        out[i] = np.nanmean(values[i - window + 1 : i + 1])
    return out


def tsstd(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing standard deviation (ddof=1). First window-1 values are NaN."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        out[i] = np.nanstd(values[i - window + 1 : i + 1], ddof=1)
    return out


def ema_halflife(values: np.ndarray, halflife: int) -> np.ndarray:
    """EMA by halflife. alpha = 1 - exp(-ln(2)/halflife)."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.float64)
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    out = np.full(n, np.nan, dtype=np.float64)
    first_valid = -1
    for i in range(n):
        if not np.isnan(values[i]):
            first_valid = i
            break
    if first_valid < 0:
        return out
    out[first_valid] = values[first_valid]
    for i in range(first_valid + 1, n):
        if np.isnan(values[i]):
            out[i] = out[i - 1]
        else:
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def safediv(num: np.ndarray, denom: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Safe division. Zero denominator -> fill; NaN numerator or denominator -> NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(denom == 0, fill, num / denom)
    result = np.where(np.isnan(num), np.nan, result)
    return result


def rank_pct(values: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1], equal values averaged. NaN stays NaN."""
    if len(values) == 0:
        return np.array([], dtype=np.float64)
    out = np.full_like(values, np.nan, dtype=np.float64)
    valid = ~np.isnan(values)
    n_valid = valid.sum()
    if n_valid == 0:
        return out
    if n_valid == 1:
        out[valid] = 0.5
        return out
    out[valid] = (average_ranks(values[valid]) - 1) / (n_valid - 1)
    return out


def gmask(values: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply mask to values. Mask values set to NaN. NaN in mask ignored."""
    if mask is None:
        return values.copy()
    out = values.copy()
    # Mask where both mask is True and value is valid (not NaN)
    mask_valid = mask & (~np.isnan(values))
    out[mask_valid] = np.nan
    # When mask is True and value is NaN, result should be NaN (masked value stays NaN)
    both_nan = mask & np.isnan(values)
    out[both_nan] = np.nan
    return out


def delta(values: np.ndarray) -> np.ndarray:
    """First difference: values[i] - values[i-1]."""
    return np.append(np.nan, values[1:] - values[:-1])


def ret(values: np.ndarray, base: float = 1.0) -> np.ndarray:
    """Returns log return: log(v / base). Non-positive prices yield NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(values > 0, np.log(values / base), np.nan)
    return result.astype(np.float64)


def clip(
    values: np.ndarray, lower: Optional[float] = None, upper: Optional[float] = None
) -> np.ndarray:
    """Clip values to [lower, upper]. If None, no clipping on that side."""
    with np.errstate(invalid="ignore"):
        if lower is not None:
            values = np.maximum(values, lower)
        if upper is not None:
            values = np.minimum(values, upper)
    return values


def is_valid(values: np.ndarray) -> np.ndarray:
    """Check for non-NaN values."""
    return ~np.isnan(values)


def valid_count(values: np.ndarray) -> int:
    """Count valid (non-NaN) values."""
    return int(np.sum(is_valid(values)))


def normalize(values: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Min-max normalize to [0, 1]. NaN inputs produce NaN outputs."""
    out = np.full_like(values, np.nan, dtype=np.float64)
    valid = ~np.isnan(values)
    if valid.sum() == 0:
        return out
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if vmax - vmin < eps:
        out[valid] = 0.0
        return out
    out[valid] = (values[valid] - vmin) / (vmax - vmin)
    return out
