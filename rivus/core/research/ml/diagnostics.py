"""
ML training diagnostics — target stats, per-instrument IC, feature stability and overfitting.

Used by ml-trainer-reviewer and ml-research loop. No dependency on trainer at import
so tests can run without lightgbm.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from rivus.core.research.ml.ic import DegeneratePolicy, per_instrument_spearman_ic
from rivus.core.research.ml.row_predictor import RowPredictor
from rivus.core.research.ml.types import IcDefinition

OVERFIT_WARN = 0.4
OVERFIT_FAIL = 0.7
IC_MIN_THRESHOLD = 0.02
FEATURE_CV_MAX = 2.0
LOSS_CURVE_MAX_POINTS = 100


@dataclass(frozen=True)
class LossCurvePoint:
    """One subsampled boosting-round / epoch on a fold's training curve."""

    round: int
    train_loss: float
    val_loss: Optional[float] = None


@dataclass(frozen=True)
class FoldDiagnostics:
    """Per-fold training metrics and feature importance."""

    fold_idx: int
    n_train: int
    n_val: Optional[int]  # None when this fold has no OOS val window (not 0-as-success)
    train_loss: float
    val_loss: float
    feature_importance_gain: Tuple[Tuple[str, float], ...]
    feature_importance_split: Tuple[Tuple[str, int], ...]
    # Cross-sectional rank IC (IcDefinition.CROSS_SECTIONAL_RANK_IC_V2) on the OOS val
    # window; nan if not computed. NOT the per-instrument time-series correlation.
    val_ic: float = float("nan")
    val_ic_n_timestamps: Optional[int] = None  # timestamps that qualified for val_ic
    val_ic_t_stat: float = float("nan")  # recorded only, never gated
    label_horizon_bars: Optional[int] = None  # horizon used for the t-stat's n_eff
    train_ic: float = float(
        "nan"
    )  # IC on the training split evaluated over the same fold window; nan if not computed
    best_iteration: Optional[int] = None
    n_estimators_used: Optional[int] = None
    early_stopping: Optional[bool] = None
    train_start_ts: Optional[str] = None  # ISO timestamp of the fold training-window start
    train_end_ts: Optional[str] = None  # ISO timestamp of this fold's retrain boundary
    val_start_ts: Optional[str] = None  # ISO start of OOS window; None if no val
    val_end_ts: Optional[str] = None  # ISO end of OOS window; None if no val
    loss_curve: Tuple[LossCurvePoint, ...] = ()
    elapsed_s: Optional[float] = None
    n_seeds: Optional[int] = None
    seed_val_ics: Tuple[float, ...] = ()
    seed_val_ic_std: Optional[float] = None
    # cross_sectional_rank_autocorr of val predictions at lag label_horizon_bars;
    # ~1.0 means a static basket (same ranking all window). None if not computed.
    val_pred_rank_autocorr: Optional[float] = None
    # (instrument_id, error class name) for per-instrument boosters skipped in this fold
    skipped_instruments: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DiagnosticsReport:
    """Full diagnostics for one model version."""

    model_version: str
    label_type: str
    n_instruments: int
    n_total_samples: int
    target_stats: Tuple[float, ...]  # mean, std, skew, kurtosis, min, max, pct_positive
    fold_diagnostics: Tuple[FoldDiagnostics, ...]
    # DIAGNOSTIC ONLY: time-series Spearman within each instrument; NOT val_ic.
    per_instrument_ic: Tuple[Tuple[str, float], ...]
    feature_stability: Tuple[Tuple[str, float], ...]
    overfitting_score: float
    overfitting_flags: Tuple[str, ...]
    ic_definition: IcDefinition  # which IC metric val_ic values are; never defaulted
    mean_val_ic: float = float("nan")  # Mean validation IC across folds; nan if not computed
    # Lineage: the platform job that wrote this report, and whether its folds reused models a
    # previous job saved under the same content-hashed model_version (and which job that was).
    training_job_id: Optional[str] = None
    model_cache_hit: bool = False
    reused_from_job: Optional[str] = None
    # Skip-loudly accounting (SO-13, ML Audit N1). n_folds_scheduled: folds this run submitted
    # (on a resume, the folds remaining after the resume point, not the walk-forward total).
    # n_folds_completed: folds whose result reached fold_diagnostics and the IC metrics.
    # skipped_folds: (fold_index, reason) for folds whose training raised (the only bucket the
    # skip cap gates). folds_without_metrics: (fold_index, reason) for folds that ran without
    # failing but fed no metrics -- n_folds_below_min_samples of them had fewer rows than
    # min_train_samples, n_folds_unmeasured produced no diagnostics (e.g. booster load failed).
    # When known: scheduled == completed + len(skipped_folds) + len(folds_without_metrics).
    # None means the run did not record it (multi-head, or a report saved earlier).
    n_folds_scheduled: Optional[int] = None
    n_folds_completed: Optional[int] = None
    skipped_folds: Tuple[Tuple[int, str], ...] = ()
    n_folds_below_min_samples: Optional[int] = None
    n_folds_unmeasured: Optional[int] = None
    folds_without_metrics: Tuple[Tuple[int, str], ...] = ()


def subsample_loss_curve(
    train_losses: Sequence[float],
    val_losses: Optional[Sequence[float]] = None,
    *,
    max_points: int = LOSS_CURVE_MAX_POINTS,
) -> Tuple[LossCurvePoint, ...]:
    """Vectorized subsample of a per-round/epoch loss series, capped at ``max_points``."""
    train_arr = np.asarray(train_losses, dtype=np.float64).reshape(-1)
    n = int(train_arr.size)
    if n == 0:
        return ()
    cap = max(1, int(max_points))
    step = max(1, int(ceil(n / cap)))
    idx: np.ndarray = np.arange(0, n, step, dtype=np.int64)
    if int(idx[-1]) != n - 1:
        idx = np.concatenate([idx, np.asarray([n - 1], dtype=np.int64)])
    train_sel = train_arr[idx]
    val_sel: Optional[np.ndarray] = None
    if val_losses is not None:
        val_arr = np.asarray(val_losses, dtype=np.float64).reshape(-1)
        aligned = np.full(n, np.nan, dtype=np.float64)
        m = min(n, int(val_arr.size))
        if m > 0:
            aligned[:m] = val_arr[:m]
        val_sel = aligned[idx]
    points: List[LossCurvePoint] = []
    for i, round_i in enumerate(idx):
        val: Optional[float] = None
        if val_sel is not None:
            v = float(val_sel[i])
            val = None if not np.isfinite(v) else v
        points.append(
            LossCurvePoint(round=int(round_i), train_loss=float(train_sel[i]), val_loss=val)
        )
    return tuple(points)


def loss_curve_from_evals_result(
    evals_result: dict,
    *,
    train_key: str = "train",
    valid_key_prefix: str = "valid",
    max_points: int = LOSS_CURVE_MAX_POINTS,
) -> Tuple[LossCurvePoint, ...]:
    """Build a subsampled loss curve from LightGBM/XGBoost ``evals_result`` dicts."""

    def _series(named: object) -> list[float]:
        if not isinstance(named, dict) or not named:
            return []
        for metric_name in ("rmse", "l2", "l1", "binary_logloss", "logloss"):
            raw = named.get(metric_name)
            if raw is not None:
                return [float(x) for x in raw]
        first = next(iter(named.values()))
        return [float(x) for x in first]

    train_losses = _series(evals_result.get(train_key) or {})
    val_losses: Optional[list[float]] = None
    for key, named in evals_result.items():
        if key == train_key:
            continue
        if str(key).startswith(valid_key_prefix):
            series = _series(named)
            if series:
                val_losses = series
                break
    return subsample_loss_curve(train_losses, val_losses, max_points=max_points)


def _compute_target_stats(y: np.ndarray) -> Tuple[float, ...]:
    """
    Compute distribution stats for the target vector.

    Returns:
        (mean, std, skew, kurtosis, min, max, pct_positive) — 7 elements.
        For empty y, mean/std/skew/kurtosis are NaN; min/max/pct_positive are 0.0 or NaN as needed.
    """
    n = len(y)
    if n == 0:
        return (
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            0.0,
        )

    mean = float(np.mean(y))
    std = float(np.std(y, ddof=0))
    ymin = float(np.min(y))
    ymax = float(np.max(y))
    pct_positive = float(np.sum(y > 0) / n)

    from scipy.stats import kurtosis as scipy_kurtosis
    from scipy.stats import skew as scipy_skew

    skew = float(scipy_skew(y, nan_policy="omit"))
    kurtosis = float(scipy_kurtosis(y, nan_policy="omit", fisher=True))

    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurtosis):
        kurtosis = 0.0
    return (mean, std, skew, kurtosis, ymin, ymax, pct_positive)


def _compute_per_instrument_ic(
    booster: RowPredictor,
    x: np.ndarray,
    y: np.ndarray,
    instruments: List[str],
    timestamps: List[Any],
) -> Tuple[Tuple[str, float], ...]:
    """Per-instrument time-series Spearman correlation between predictions and target.

    DIAGNOSTIC ONLY — this is not ``val_ic`` (the cross-sectional rank IC) and must not
    be compared with it.
    """

    pred = booster.predict(x)
    n = len(y)
    if n == 0 or len(instruments) != n:
        return ()

    # ZERO degenerate policy: this diagnostics view reports an entry for every
    # instrument (degenerate -> 0.0) rather than skipping, then sorts descending.
    results = per_instrument_spearman_ic(pred, y, instruments, degenerate=DegeneratePolicy.ZERO)
    results.sort(key=lambda x: x[1], reverse=True)
    return tuple(results)


def _compute_feature_stability(
    fold_diagnostics: Tuple[FoldDiagnostics, ...],
) -> Tuple[Tuple[str, float], ...]:
    """Coefficient of variation (std/mean) of gain importance across folds per feature."""
    if not fold_diagnostics:
        return ()

    # Collect gain importance per feature across folds
    all_names: set[str] = set()
    for fold in fold_diagnostics:
        for name, _ in fold.feature_importance_gain:
            all_names.add(name)

    result: List[Tuple[str, float]] = []
    for name in sorted(all_names):
        values = []
        for fold in fold_diagnostics:
            d = dict(fold.feature_importance_gain)
            values.append(d.get(name, 0.0))
        arr = np.array(values, dtype=np.float64)
        mean_val = np.mean(arr)
        if mean_val == 0:
            cv = float("inf")
        else:
            std_val = np.std(arr)
            cv = float(std_val / mean_val) if mean_val != 0 else float("inf")
        result.append((name, cv))
    return tuple(result)


def _compute_overfitting_score(
    fold_diagnostics: Tuple[FoldDiagnostics, ...],
) -> Tuple[float, Tuple[str, ...]]:
    """Composite overfitting score in [0, 1] and human-readable flags."""
    flags: List[str] = []
    if not fold_diagnostics:
        return (0.0, ())

    # Loss gap component: mean (val_loss - train_loss) normalized
    # Filter out NaN entries (degenerate folds with insufficient val data)
    gaps = [
        f.val_loss - f.train_loss
        for f in fold_diagnostics
        if f.n_val is not None and not (np.isnan(f.val_loss) or np.isnan(f.train_loss))
    ]
    if not gaps:
        return (0.0, ())
    mean_gap = np.mean(gaps)
    # Normalize to ~[0,1]: assume gap > 0.5 is severe
    loss_component = min(1.0, max(0.0, mean_gap / 0.5))

    # Trend: increasing gap across folds
    if len(gaps) >= 2 and gaps[-1] > gaps[0]:
        trend = (gaps[-1] - gaps[0]) / (max(gaps) - min(gaps) + 1e-12)
        trend_component = min(1.0, max(0.0, trend))
        if trend_component > 0.3:
            flags.append("increasing val-train loss gap across folds")
    else:
        trend_component = 0.0

    # Feature stability: high CV contributes to overfitting
    stability = _compute_feature_stability(fold_diagnostics)
    cv_values = [cv for _, cv in stability if np.isfinite(cv)]
    inst_component = 0.0
    if cv_values:
        max_cv = max(cv_values)
        inst_component = min(1.0, max_cv / (FEATURE_CV_MAX * 2))
        if max_cv > FEATURE_CV_MAX:
            flags.append("unstable feature importance across folds")

    score = loss_component * 0.5 + trend_component * 0.2 + inst_component * 0.3
    score = min(1.0, max(0.0, score))

    if score >= OVERFIT_FAIL:
        flags.append("overfitting score above FAIL threshold")
    elif score >= OVERFIT_WARN:
        flags.append("overfitting score above WARN threshold")

    return (float(score), tuple(flags))
