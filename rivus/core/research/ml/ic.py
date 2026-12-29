"""Shared IC (Information Coefficient) primitives.

* :func:`cross_sectional_rank_ic` — the doctrine **Rank IC**:
  the per-timestamp
  cross-instrument Spearman correlation between predictions and realized targets,
  averaged over timestamps. This is ``val_ic`` / ``train_ic`` / live IC
  (:attr:`~rivus.core.research.ml.types.IcDefinition.CROSS_SECTIONAL_RANK_IC_V2`).
  Training (``fold.trainer._compute_fold_val_ic``) and the live monitor
  (``ic_decay.IcDecayMonitor``) both delegate to it, so they are the same metric
  by construction.
* :func:`per_instrument_spearman_ic` / :func:`mean_per_instrument_spearman_ic` — the
  time-series Spearman within each instrument. **Diagnostic only**: it is NOT
  ``val_ic`` and must never be compared with it.
* :func:`cross_sectional_rank_autocorr` — how much the cross-sectional prediction
  ranking changes over ``lag_bars``. Not an IC (no targets): a value near 1 means
  the model ranks instruments the same way regardless of time — a static basket.
"""

from __future__ import annotations

from enum import StrEnum
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from rivus.core.research.ml.constant import MIN_CROSS_SECTION_INSTRUMENTS
from rivus.core.research.ml.types import CrossSectionalIcResult


class DegeneratePolicy(StrEnum):
    """How to treat an instrument that cannot yield a Spearman correlation."""

    SKIP = "skip"  # exclude the instrument from the returned list entirely
    ZERO = "zero"  # include the instrument with an IC of 0.0


def per_instrument_spearman_ic(
    predictions: np.ndarray,
    targets: np.ndarray,
    instruments: Sequence[str],
    *,
    degenerate: DegeneratePolicy,
) -> List[Tuple[str, float]]:
    """Return ``(instrument_id, spearman_ic)`` for each instrument, in input order.

    Raises:
        ValueError: if the three inputs do not share the same length.
    """
    from scipy.stats import spearmanr

    pred = np.asarray(predictions, dtype=np.float64).ravel()
    tgt = np.asarray(targets, dtype=np.float64).ravel()
    n = len(tgt)
    if len(pred) != n or len(instruments) != n:
        raise ValueError(
            "per_instrument_spearman_ic requires predictions, targets and instruments "
            f"of equal length; got {len(pred)}, {n}, {len(instruments)}."
        )
    if n == 0:
        return []

    inst_arr = np.asarray(instruments, dtype=object)
    unique_inst = list(dict.fromkeys(instruments))
    results: List[Tuple[str, float]] = []
    for inst in unique_inst:
        mask = inst_arr == inst
        y_i = tgt[mask]
        p_i = pred[mask]
        if len(y_i) < 2 or np.std(p_i) == 0 or np.std(y_i) == 0:
            if degenerate is DegeneratePolicy.ZERO:
                results.append((inst, 0.0))
            continue
        r, _ = spearmanr(p_i, y_i)
        if np.isnan(r):
            if degenerate is DegeneratePolicy.ZERO:
                results.append((inst, 0.0))
            continue
        results.append((inst, float(r)))
    return results


def mean_per_instrument_spearman_ic(
    predictions: np.ndarray,
    targets: np.ndarray,
    instruments: Sequence[str],
) -> float:
    """Mean time-series Spearman across instruments; ``nan`` when none qualifies.

    Diagnostic only — NOT ``val_ic`` (see :func:`cross_sectional_rank_ic`). Uses
    :attr:`DegeneratePolicy.SKIP` so undefined instruments do not bias the mean to zero.
    """
    per_inst = per_instrument_spearman_ic(
        predictions, targets, instruments, degenerate=DegeneratePolicy.SKIP
    )
    if not per_inst:
        return float("nan")
    return sum(ic for _, ic in per_inst) / len(per_inst)


def cross_sectional_rank_ic(
    predictions: np.ndarray,
    targets: np.ndarray,
    timestamps: Sequence[object] | np.ndarray | pd.DatetimeIndex,
    instruments: Sequence[str],
    *,
    label_horizon_bars: int,
) -> CrossSectionalIcResult:
    """Per-timestamp cross-sectional Spearman IC, averaged with equal weight per timestamp.

    Rows with a non-finite prediction or target are dropped. Timestamps with fewer than
    :data:`MIN_CROSS_SECTION_INSTRUMENTS` instruments, or with a zero-variance
    prediction or target cross-section, are dropped (not zero-filled). Ties use
    average ranks. A panel with no qualifying timestamp yields ``mean_ic = nan``.

    The t-stat uses ``n_eff = n_timestamps / label_horizon_bars`` because overlapping
    ``label_horizon_bars``-bar targets make adjacent timestamps' ICs dependent. When
    ``n_eff < 1`` (fewer timestamps than one horizon) there is less than one
    independent observation, so the t-stat is ``nan`` rather than an inflated value.
    """
    if label_horizon_bars < 1:
        raise ValueError(f"label_horizon_bars must be >= 1, got {label_horizon_bars}")
    n = len(targets)
    if len(predictions) != n or len(timestamps) != n or len(instruments) != n:
        raise ValueError(
            "cross_sectional_rank_ic requires predictions, targets, timestamps and "
            f"instruments of equal length; got {len(predictions)}, {n}, "
            f"{len(timestamps)}, {len(instruments)}."
        )
    panel = pd.DataFrame(
        {
            "ts": np.asarray(timestamps),
            "inst": np.asarray(instruments, dtype=object),
            "pred": np.asarray(predictions, dtype=np.float64).ravel(),
            "tgt": np.asarray(targets, dtype=np.float64).ravel(),
        }
    )
    if panel.duplicated(["ts", "inst"]).any():
        raise ValueError(
            "cross_sectional_rank_ic requires unique (timestamp, instrument) rows; "
            "duplicates would count one instrument toward the cross-section floor twice."
        )
    panel = panel[np.isfinite(panel["pred"]) & np.isfinite(panel["tgt"])]
    by_ts = panel.groupby("ts", sort=False)
    panel = panel[by_ts["pred"].transform("size") >= MIN_CROSS_SECTION_INSTRUMENTS]
    by_ts = panel.groupby("ts", sort=False)
    # Spearman == Pearson on average-tie ranks; centre each cross-section's ranks.
    rp = by_ts["pred"].rank(method="average")
    rt = by_ts["tgt"].rank(method="average")
    cp = rp - rp.groupby(panel["ts"]).transform("mean")
    ct = rt - rt.groupby(panel["ts"]).transform("mean")
    cov = (cp * ct).groupby(panel["ts"]).sum()
    var_p = (cp * cp).groupby(panel["ts"]).sum()
    var_t = (ct * ct).groupby(panel["ts"]).sum()
    non_degenerate = (var_p > 0) & (var_t > 0)
    ics = (cov / np.sqrt(var_p * var_t))[non_degenerate].to_numpy()

    n_ts = len(ics)
    if n_ts == 0:
        return CrossSectionalIcResult(
            mean_ic=float("nan"),
            ic_std=float("nan"),
            n_timestamps=0,
            label_horizon_bars=label_horizon_bars,
            t_stat=float("nan"),
        )
    mean_ic = float(ics.mean())
    ic_std = float(ics.std(ddof=1)) if n_ts >= 2 else float("nan")
    n_eff = n_ts / label_horizon_bars
    if n_ts >= 2 and ic_std > 0 and n_eff >= 1.0:
        t_stat = mean_ic / (ic_std / np.sqrt(n_eff))
    else:
        t_stat = float("nan")
    return CrossSectionalIcResult(
        mean_ic=mean_ic,
        ic_std=ic_std,
        n_timestamps=n_ts,
        label_horizon_bars=label_horizon_bars,
        t_stat=float(t_stat),
    )


def cross_sectional_rank_autocorr(
    predictions: np.ndarray,
    timestamps: Sequence[object] | np.ndarray | pd.DatetimeIndex,
    instruments: Sequence[str],
    *,
    lag_bars: int,
) -> float:
    """Mean Spearman between each timestamp's prediction ranks and those ``lag_bars`` later.

    Each pair compares only instruments with a finite prediction at both
    timestamps; pairs with fewer than :data:`MIN_CROSS_SECTION_INSTRUMENTS` such
    instruments, or a zero-variance side, are dropped. ``nan`` when no pair qualifies.
    The lag counts distinct timestamps, which equals bars on a dense bar grid (the
    fold trainer's val window); a fully missing bar would shift it by one.
    """
    if lag_bars < 1:
        raise ValueError(f"lag_bars must be >= 1, got {lag_bars}")
    n = len(predictions)
    if len(timestamps) != n or len(instruments) != n:
        raise ValueError(
            "cross_sectional_rank_autocorr requires predictions, timestamps and "
            f"instruments of equal length; got {n}, {len(timestamps)}, {len(instruments)}."
        )
    grid = (
        pd.DataFrame(
            {
                "ts": np.asarray(timestamps),
                "inst": np.asarray(instruments, dtype=object),
                "pred": np.asarray(predictions, dtype=np.float64).ravel(),
            }
        )
        .pivot(index="ts", columns="inst", values="pred")
        .sort_index()
        .to_numpy()
    )
    corrs: List[float] = []
    for now, later in zip(grid[:-lag_bars], grid[lag_bars:], strict=False):
        both = np.isfinite(now) & np.isfinite(later)
        if both.sum() < MIN_CROSS_SECTION_INSTRUMENTS:
            continue
        a = pd.Series(now[both]).rank().to_numpy()
        b = pd.Series(later[both]).rank().to_numpy()
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(corrs)) if corrs else float("nan")
