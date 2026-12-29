"""FoldTrainer — per-fold booster training for MLTrainer."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.research.ml.booster_fit import DEFAULT_BOOSTER_FIT, BoosterFit
from rivus.core.research.ml.constant import (
    MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS,
    MODEL_METADATA_FIELD_TRAINING_JOB_ID,
)
from rivus.core.research.ml.diagnostics import FoldDiagnostics, LossCurvePoint
from rivus.core.research.ml.feature.types import FEATURE_RANK_TIES_FIELD
from rivus.core.research.ml.fold.models import FoldModels
from rivus.core.research.ml.fold.result_collector import below_min_samples_reason
from rivus.core.research.ml.fold.run import FoldFit, FoldRun, FoldTrainRecord, FoldWindow
from rivus.core.research.ml.fold.split import FoldSplit
from rivus.core.research.ml.fold.training_set import FoldTrainingSet
from rivus.core.research.ml.fold.types import FoldInputs, FoldValScores
from rivus.core.research.ml.ic import cross_sectional_rank_autocorr, cross_sectional_rank_ic
from rivus.core.research.ml.label.embargo import required_embargo_bars
from rivus.core.research.ml.model_store import (
    MODEL_METADATA_FIELD_STATUS,
    MODEL_METADATA_FIELD_TRAINING_SAMPLES,
    MODEL_STATUS_COMPLETED,
    ModelSlot,
    compute_model_version_hash,
)
from rivus.core.research.ml.models.backend_registry import create_backend
from rivus.core.research.ml.models.constant import DEFAULT_EARLY_STOPPING_ROUNDS, DEFAULT_XGB_PARAMS
from rivus.core.research.ml.models.protocol import PredictionModel
from rivus.core.research.ml.models.types import ModelBackend
from rivus.core.research.ml.preprocessing import (
    PreprocessConfig,
    SamplePreprocessor,
    apply_saved_feature_transform,
    load_preprocessor,
)
from rivus.core.research.ml.types import CrossSectionalIcResult
from rivus.core.research.ml.version_hash_inputs import (
    fold_hash_hyperparams,
    label_version_key,
)
from rivus.core.research.ml.versioning import build_model_version_tag

if TYPE_CHECKING:  # pragma: no cover — typing only
    from rivus.core.research.ml.trainer import MLTrainer

logger = logging.getLogger(__name__)


def _emit_fold_complete(line: str) -> None:
    """Write one FOLD_COMPLETE progress line to stdout and flush."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _iso_ts(ts: Optional[datetime]) -> Optional[str]:
    """ISO-format a pandas/datetime timestamp; None when missing."""
    return None if ts is None else ts.isoformat()


def _normalize_loss_curve(raw: Optional[Iterable[object]]) -> tuple:
    """Coerce train_info['loss_curve'] into a tuple of LossCurvePoint."""

    if not raw:
        return ()
    points = []
    for item in raw:
        if isinstance(item, LossCurvePoint):
            points.append(item)
        elif isinstance(item, dict):
            val = item.get("val_loss")
            points.append(
                LossCurvePoint(
                    round=int(item.get("round", 0)),
                    train_loss=float(item.get("train_loss", float("nan"))),
                    val_loss=None if val is None else float(val),
                )
            )
    return tuple(points)


# LightGBM's own default metric per objective, made explicit here so passing
# a full params dict through LGBModel (which merges onto DEFAULT_LGB_PARAMS,
# whose "metric": "rmse" would silently override a binary run's true default
# of "binary_logloss") reproduces exactly what a bare `lgb.train()` call with
# no "metric" key would have selected — not LGBModel's unrelated default.
_LGB_DEFAULT_METRIC_BY_OBJECTIVE: dict[str, str] = {
    "regression": "rmse",
    "binary": "binary_logloss",
}


def _resolve_backend_params(
    model_backend: ModelBackend, objective: str, hyperparams: dict, arch_direct: dict
) -> dict:
    """Build the backend-specific hyperparameter dict for ``create_backend(...).fit()``.

    The one addition is an explicit "metric" key matching LightGBM's own per-objective default
    (see ``_LGB_DEFAULT_METRIC_BY_OBJECTIVE``) — required only because ``LGBModel`` merges its
    caller-supplied params onto its own ``DEFAULT_LGB_PARAMS`` (which hardcodes "metric":
    "rmse"), and that default would silently win for non-regression objectives without this
    override.

    XGBoost gets its own, independent params dict built from
    ``DEFAULT_XGB_PARAMS`` — no automatic LightGBM-hyperparam-name translation
    (that would silently produce wrong hyperparameters, e.g. a
    LightGBM-only ``feature_fraction`` silently ignored). Only ``max_depth``
    and ``learning_rate`` are shared concept-for-concept across both presets
    today, so they carry over explicitly; everything else uses XGBoost's
    documented defaults until a config-level ``xgb_*`` override surface is
    needed by a real caller.
    """
    if model_backend is ModelBackend.LIGHTGBM:
        params = dict(hyperparams)
        if objective not in _LGB_DEFAULT_METRIC_BY_OBJECTIVE:
            raise NotImplementedError(
                f"_resolve_backend_params: no default-metric mapping for LightGBM "
                f"objective={objective!r}. Known objectives: "
                f"{sorted(_LGB_DEFAULT_METRIC_BY_OBJECTIVE)}."
            )
        params["objective"] = objective
        params["metric"] = _LGB_DEFAULT_METRIC_BY_OBJECTIVE[objective]
        return {**params, **arch_direct}
    if model_backend is ModelBackend.XGBOOST:
        return {
            **DEFAULT_XGB_PARAMS,
            "max_depth": hyperparams["max_depth"],
            "learning_rate": hyperparams["learning_rate"],
            **arch_direct,
        }
    if model_backend is ModelBackend.TRA:
        # t._hyperparams is always the LightGBM-preset-shaped dict (n_estimators,
        # max_depth, num_leaves, ...) regardless of selected backend — MLTrainer
        # has no TRA-specific hyperparameter surface yet (same situation XGBoost
        # was in: only concept-for-concept-shared knobs carry over explicitly).
        # TRA has no LightGBM-vocabulary concept to share, so this returns
        # TRAConfig's own defaults untouched, only translating "epochs" from
        # the shared notion of "how much to train" (n_estimators) so a config
        # bumping LightGBM's estimator count also trains TRA a comparable
        # amount, until a real TRA-specific config surface exists.
        return {"epochs": hyperparams["n_estimators"]}
    if model_backend is ModelBackend.DOUBLE_ENSEMBLE:
        # Same rationale as TRA above. DoubleEnsemble genuinely is "LightGBM +
        # reweighting," so its underlying LGB knobs translate concept-for-
        # concept from the shared preset the way XGBoost's max_depth/
        # learning_rate do; DoubleEnsemble-specific knobs (n_rounds,
        # reweight_strength, feature_prune_fraction) use their own defaults
        # since MLTrainer has no config surface for them yet.
        return {
            "num_boost_round": hyperparams["n_estimators"],
            "base_lgb_params": {
                "num_leaves": hyperparams["num_leaves"],
                "learning_rate": hyperparams["learning_rate"],
                "feature_fraction": hyperparams["feature_fraction"],
                "bagging_fraction": hyperparams["bagging_fraction"],
            },
            **arch_direct,
        }
    raise NotImplementedError(
        f"_resolve_backend_params: no hyperparameter mapping for model_backend="
        f"{model_backend.value!r}. Only lightgbm, xgboost, tra, and double_ensemble "
        "are wired for the walk-forward training path."
    )


class ModelCacheFeatureMismatchError(ValueError):
    """A cached model's saved ``feature_names`` differ from this run's matrix columns."""


def check_cached_feature_order(
    cached_meta: dict, feature_names: Sequence[str], *, fold_i: int, version_hash: str
) -> None:
    """Refuse to score a cached booster on columns other than its own saved order.

    With ``feature_order_fingerprint`` in the version hash this only trips on a corrupt or
    legacy artifact; it raises (one fold skipped loudly, SO-13) rather than reporting
    importances and val_IC computed on permuted columns.
    """
    saved = cached_meta.get("feature_names")
    if saved is None:
        return
    if [str(n) for n in saved] != [str(n) for n in feature_names]:
        raise ModelCacheFeatureMismatchError(
            f"fold {fold_i}: cached model {version_hash} was trained on columns "
            f"{list(saved)!r}, this run's matrix has {list(feature_names)!r}; "
            "refusing to score it on another column order"
        )


def _relative_volume_per_row(
    feature_dfs: Dict[str, pd.DataFrame], row_ts: List[pd.Timestamp], row_inst: List[str]
) -> np.ndarray:
    """``rel_volume_24h`` per training row; missing entries take the median of the valid ones
    (1.0 when none are valid)."""
    vol_col = "rel_volume_24h"
    raw_vol = np.full(len(row_ts), np.nan, dtype=np.float64)

    for i, (ts, inst) in enumerate(zip(row_ts, row_inst, strict=False)):
        if inst not in feature_dfs:
            continue
        df = feature_dfs[inst]
        if ts not in df.index or vol_col not in df.columns:
            continue
        val = df.at[ts, vol_col]
        if np.isfinite(val):
            raw_vol[i] = val

    # Fill missing entries with median of valid values; fall back to 1.0
    nan_mask = np.isnan(raw_vol)
    if nan_mask.any():
        valid = raw_vol[~nan_mask]
        fill_val = float(np.median(valid)) if len(valid) > 0 else 1.0
        raw_vol[nan_mask] = fill_val
    return raw_vol


def _lgb_knobs(params: dict, num_threads: int, seed: Optional[int]) -> None:
    """LightGBM-vocabulary knobs (bagging, verbosity, thread count, seed variants)."""
    params["bagging_freq"] = 1
    params["verbose"] = -1
    if num_threads > 0:
        params["num_threads"] = num_threads
    if seed is not None:
        params["seed"] = seed
        params["feature_fraction_seed"] = seed
        params["bagging_seed"] = seed


def _train_info(best_iteration: int, early_stopping: bool, metrics: dict) -> dict:
    return {
        "best_iteration": best_iteration,
        "n_estimators_used": best_iteration,
        "early_stopping": early_stopping,
        "loss_curve": metrics.get("loss_curve") or (),
    }


def _feature_importances(
    booster: PredictionModel, eff_feat_names: List[str]
) -> Tuple[Tuple[Tuple[str, float], ...], Tuple[Tuple[str, int], ...]]:
    """Gain and split importances by feature name. A backend without native importance
    (``NotImplementedError``, e.g. TRA) yields an explicit "unsupported" empty-tuple
    marker instead of crashing the fold loop.
    """
    try:
        gain_imp = booster.feature_importance(importance_type="gain")
        split_imp = booster.feature_importance(importance_type="split")
    except NotImplementedError:
        return (), ()
    n_f = min(len(gain_imp), len(eff_feat_names))
    return (
        tuple((eff_feat_names[i], float(gain_imp[i])) for i in range(n_f)),
        tuple((eff_feat_names[i], int(split_imp[i])) for i in range(n_f)),
    )


def _compute_fold_ic(
    booster: "PredictionModel",
    split: FoldSplit,
    label_horizon_bars: int,
) -> CrossSectionalIcResult:
    """Cross-sectional rank IC (with t-stat inputs) of ``booster`` on one fold split."""

    if len(split.y) == 0:
        return CrossSectionalIcResult(
            mean_ic=float("nan"),
            ic_std=float("nan"),
            n_timestamps=0,
            label_horizon_bars=label_horizon_bars,
            t_stat=float("nan"),
        )
    pred = booster.predict(split.x)
    return cross_sectional_rank_ic(
        pred, split.y, split.row_ts, split.row_inst, label_horizon_bars=label_horizon_bars
    )


def _compute_fold_val_ic(
    booster: "PredictionModel",
    split: FoldSplit,
    label_horizon_bars: int,
) -> float:
    """Mean per-timestamp cross-sectional Spearman IC; ``nan`` if no timestamp qualifies."""
    return _compute_fold_ic(booster, split, label_horizon_bars).mean_ic


class FoldTrainer:
    """Per-fold trainer."""

    def __init__(self, trainer: "MLTrainer") -> None:
        self._t = trainer

    def apply_sample_scaling(
        self,
        x: np.ndarray,
        y: np.ndarray,
        column_names: List[str],
    ) -> Tuple[np.ndarray, Optional[object]]:
        """Fit SamplePreprocessor on this fold's matrix when sample_scaling != none.

        ``column_names`` must already match ``X`` (feature-selection mask applied).
        """

        t = self._t
        if t._sample_scaling == "none":
            return x, None
        pp = SamplePreprocessor(
            PreprocessConfig(scaling=t._sample_scaling, clip=t._feature_normalization_clip)
        )
        pp.fit(x, list(column_names), y=y)
        transformed = pp.transform(x)
        logger.info(
            "sample_scaling_applied",
            extra={
                "sample_scaling": t._sample_scaling,
                "n_in": int(x.shape[1]),
                "n_out": int(transformed.shape[1]),
                "scale_kinds": list(pp._scale_kinds or []),
            },
        )
        return transformed, pp

    def compute_sample_weights(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
        bar_ohlc: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Optional[np.ndarray]:
        """Compute per-sample weights from rel_volume_24h or bar OHLC."""
        t = self._t
        if t._sample_weighting == "equal":
            return None

        if t._sample_weighting == "fill_proportion":
            if bar_ohlc is None:
                raise ValueError(
                    "bar_ohlc must be provided when sample_weighting == 'fill_proportion'."
                )
            return self._fill_proportion_weights(bar_ohlc, row_ts, row_inst)

        raw_vol = _relative_volume_per_row(feature_dfs, row_ts, row_inst)
        if t._sample_weighting == "sqrt_volume":
            return np.sqrt(np.maximum(raw_vol, 1e-8))
        elif t._sample_weighting == "log_volume":
            return np.log(np.maximum(raw_vol, 1e-8) * 100 + 1)
        return None  # pragma: no cover — validated in __init__

    def _fill_proportion_weights(
        self,
        bar_ohlc: Dict[str, pd.DataFrame],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
    ) -> np.ndarray:
        t = self._t
        n = len(row_ts)
        raw = np.full(n, np.nan, dtype=np.float64)
        edge = t._fill_edge_bps / 10_000.0
        row_inst_arr = np.array(row_inst, dtype=object)
        row_ts_idx = pd.DatetimeIndex(row_ts)
        for inst, df in bar_ohlc.items():
            mask = row_inst_arr == inst
            if not mask.any():
                continue
            idxs = np.where(mask)[0]
            ts_for_inst = row_ts_idx[idxs]
            sub = df.reindex(ts_for_inst)
            high = sub["high"].to_numpy(dtype=np.float64)
            low = sub["low"].to_numpy(dtype=np.float64)
            close = sub["close"].to_numpy(dtype=np.float64)
            ref_buy = close * (1.0 - edge)
            ref_sell = close * (1.0 + edge)
            denom = np.maximum(high - low, 1e-8)
            prop_buy = np.clip((ref_buy - low) / denom, 0.0, 1.0)
            prop_sell = np.clip((high - ref_sell) / denom, 0.0, 1.0)
            raw[idxs] = 0.5 * (prop_buy + prop_sell)

        nan_mask = np.isnan(raw)
        if nan_mask.any():
            valid = raw[~nan_mask]
            fill = float(np.median(valid)) if len(valid) > 0 else 0.0
            raw[nan_mask] = fill
        mean = float(raw.mean())
        if mean <= 0:
            return np.ones_like(raw)
        return raw / mean

    def transform_labels(
        self,
        y_raw: np.ndarray,
        ts_per_row: List[pd.Timestamp],
        future_closes: Optional[np.ndarray] = None,
        row_inst: Optional[List[str]] = None,
        label_type: Optional[str] = None,
    ) -> np.ndarray:
        """Apply the configured label_type transform to raw forward returns."""
        t = self._t
        label_type = label_type if label_type is not None else t._label_type

        if label_type == "raw_return":
            return y_raw

        if label_type == "log_return":
            return np.log1p(y_raw)

        if label_type == "abs_return":
            return np.abs(y_raw)

        if label_type == "binary":
            return (y_raw > 0).astype(np.float64)

        if label_type == "price_flips":
            assert future_closes is not None, "future_closes required for price_flips label_type"
            n = future_closes.shape[0]
            if future_closes.ndim != 2 or future_closes.shape[1] < 3:
                # horizon < 3: no interior points → all zeros
                return np.zeros(n, dtype=np.float64)
            # diffs shape: (n, H-1); signs shape: (n, H-1)
            diffs = np.diff(future_closes, axis=1)
            signs = np.sign(diffs)
            # Count positions where consecutive signs differ (interior flips)
            flips = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
            return flips.astype(np.float64)

        # cs_rank: cross-sectional percentile rank within the universe at each timestamp.
        # Equal returns share their average rank.
        if label_type == "residual_cs_rank":
            ts_ns = np.array([ts.value for ts in ts_per_row], dtype=np.int64)
            return t._residualize_cs_rank(y_raw, ts_ns, row_inst)

        assert label_type == "cs_rank"
        ts_ns = np.array([ts.value for ts in ts_per_row], dtype=np.int64)
        y_series = pd.Series(y_raw, dtype=np.float64)
        y_out = y_series.groupby(ts_ns).rank(pct=True).to_numpy(dtype=np.float64)
        return y_out

    def compute_y_for_head(
        self,
        close_prices: Dict[str, pd.Series],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
        head: dict,
    ) -> Optional[np.ndarray]:
        """Compute y labels for a specific multi-head target.

        Uses the same row ordering as X (row_ts, row_inst) to ensure alignment.
        Computes forward returns for the head's horizon_bars, then applies
        the head's label_type transform.
        """
        horizon = head["horizon_bars"]
        y_raw: np.ndarray = np.full(len(row_ts), np.nan, dtype=np.float64)

        for i, (ts, inst) in enumerate(zip(row_ts, row_inst, strict=False)):
            if inst not in close_prices:
                continue
            close_series = close_prices[inst]
            if ts not in close_series.index:
                continue
            pos = close_series.index.get_loc(ts)
            pos_h = pos + horizon
            if pos_h >= len(close_series):
                continue
            close_t = float(close_series.iloc[pos])
            close_t_h = float(close_series.iloc[pos_h])
            if close_t <= 0:
                continue
            y_raw[i] = (close_t_h - close_t) / close_t

        # Replace NaN with 0.0 (same as existing label handling for missing)
        y_raw = np.where(np.isfinite(y_raw), y_raw, 0.0)

        # Apply label_type transform — pass explicitly to avoid mutating shared trainer state
        y = self.transform_labels(y_raw, row_ts, label_type=head["label_type"])

        return y

    def train_booster(
        self,
        x: np.ndarray,
        y: np.ndarray,
        row_ts: Sequence[pd.Timestamp],
        fit: BoosterFit = DEFAULT_BOOSTER_FIT,
    ) -> Tuple[PredictionModel, dict]:
        """Train a model on (X, y) with a chronological train/val split, via the
        ``ModelBackend`` registry.

        ``row_ts`` is each row's timestamp; rows must be timestamp-major (non-decreasing). The
        80/20 split falls on a timestamp boundary and the train side is purged by
        ``label_horizon`` distinct timestamps (not rows) before the first eval timestamp, so a
        panel with one row per instrument per timestamp gets the full horizon-wide purge.
        """
        t = self._t
        sample_weight = fit.sample_weight
        model_backend = t._model_backend
        arch_direct = vars(t).get("_arch_direct_params") or {}
        backend_params = _resolve_backend_params(
            model_backend, fit.objective, t._hyperparams, arch_direct
        )
        # LightGBM-vocabulary knobs (bagging_freq, verbose, seed variants) only
        # apply to backends whose params dict is LightGBM's own params dict
        # (LIGHTGBM itself, and DOUBLE_ENSEMBLE's nested base_lgb_params).
        # XGBoost tolerates-but-warns on unused keys (accepted existing
        # precedent); TRA's/DoubleEnsemble's own dataclasses would raise
        # TypeError on an unrecognized kwarg, so these keys must not be
        # injected into their top-level params dict at all.
        if model_backend in (ModelBackend.LIGHTGBM, ModelBackend.XGBOOST):
            _lgb_knobs(backend_params, fit.num_threads, fit.seed)
            backend_params["num_boost_round"] = t._hyperparams["n_estimators"]
            backend_params.setdefault("early_stopping_rounds", DEFAULT_EARLY_STOPPING_ROUNDS)
        elif model_backend is ModelBackend.DOUBLE_ENSEMBLE:
            _lgb_knobs(backend_params.setdefault("base_lgb_params", {}), fit.num_threads, fit.seed)

        n = len(x)
        ts_ord = np.unique(pd.DatetimeIndex(row_ts).asi8, return_inverse=True)[1]
        if len(ts_ord) != n or np.any(np.diff(ts_ord) < 0):
            raise ValueError(
                f"train_booster requires row_ts aligned with X and non-decreasing "
                f"(timestamp-major); got {len(ts_ord)} timestamps for {n} rows"
            )
        # Split and purge on timestamp boundaries: the label horizon counts bars
        # (timestamps), and a panel carries one row per instrument per timestamp.
        split_ts = int((ts_ord[-1] + 1) * 0.8)
        split_idx = int(np.searchsorted(ts_ord, split_ts))
        val_size = n - split_idx

        # If val set too small (< 10 samples), train on all data without early stopping
        if val_size < 10:
            model = create_backend(model_backend, backend_params)
            metrics = model.fit(x, y, sample_weight=sample_weight, eval_set=None)
            return model, _train_info(t._hyperparams["n_estimators"], False, metrics)

        # Purge the last label_horizon + entry_lag timestamps from training to eliminate label
        # leakage. Forward-looking labels at the train boundary extend that many bars into the
        # val window (a next-open label reads one bar further than a close-to-close one) —
        # without purging, early stopping tunes tree count against contaminated val IC,
        # producing systematic overfit (observed train/val IC ratio ~11x).
        purge_bars = required_embargo_bars(int(t._label_horizon), t.entry_lag_bars)
        purge_end = int(np.searchsorted(ts_ord, split_ts - purge_bars))
        if purge_end < 10:
            logger.warning(
                "Purge boundary too small (purge_end=%d, split_idx=%d, label_horizon=%d): "
                "training on full pre-val window (%d rows) without early stopping.",
                purge_end,
                split_idx,
                t._label_horizon,
                split_idx,
            )
            w = sample_weight[:split_idx] if sample_weight is not None else None
            model = create_backend(model_backend, backend_params)
            metrics = model.fit(x[:split_idx], y[:split_idx], sample_weight=w, eval_set=None)
            return model, _train_info(t._hyperparams["n_estimators"], False, metrics)
        x_train, x_val = x[:purge_end], x[split_idx:]
        y_train, y_val = y[:purge_end], y[split_idx:]
        w_train = sample_weight[:purge_end] if sample_weight is not None else None

        model = create_backend(model_backend, backend_params)
        metrics = model.fit(x_train, y_train, sample_weight=w_train, eval_set=[(x_val, y_val)])

        best_iter = metrics["best_iteration"]
        # Guard against degenerate case where early stopping fires on first round
        if best_iter <= 0:
            logger.warning(
                "Early stopping degenerate (best_iteration=%d): using all %d estimators. "
                "This fold's model may be overcomplex or poorly regularized.",
                best_iter,
                t._hyperparams["n_estimators"],
            )
            best_iter = t._hyperparams["n_estimators"]

        return model, _train_info(best_iter, True, metrics)

    def capture_fold_diagnostics(
        self, window: FoldWindow, fit: FoldFit, record: FoldTrainRecord
    ) -> Optional[FoldDiagnostics]:
        """Capture OOS validation diagnostics for one fold's already-trained booster.

        Shared by single-head (``train_fold``, global booster) and multi-head
        (``MLTrainer._train_multi_head``, primary-head booster) training. The
        OOS validation window is ``[fold_end_ts, next_fold_end_ts]`` — data the
        model genuinely never saw at training time. The last fold uses a
        trailing holdout of remaining bars after the last retrain boundary
        when any exist; if none remain it still records train-only metrics
        with ``n_val`` / val timestamps set to ``None``. Returns ``None``
        only when there is no booster to evaluate.
        """

        t = self._t
        fold_i, fold_indices, fold_end_idx = window.fold_i, window.fold_indices, window.fold_end_idx
        feature_dfs, close_prices = window.feature_dfs, window.close_prices
        full_common_ts, training_timestamps = window.full_common_ts, window.training_timestamps
        booster, x_train, y_train = fit.booster, fit.x_train, fit.y_train
        row_ts_train, row_inst_train = fit.row_ts_train, fit.row_inst_train
        selected_indices, preprocessor = fit.selected_indices, fit.preprocessor
        train_info, elapsed_s, n_seeds = record.train_info, record.elapsed_s, record.n_seeds
        seed_boosters, skipped_instruments = record.seed_boosters, record.skipped_instruments

        if booster is None:
            logger.info("fold %d: skipping diagnostics; no booster", fold_i)
            return None

        is_last_fold = fold_i + 1 >= len(fold_indices)
        val_ts = self._oos_val_timestamps(
            fold_i, fold_indices, fold_end_idx, full_common_ts, training_timestamps
        )

        window_timestamps = t._fold_train_timestamps(training_timestamps, fold_end_idx)
        train_start_ts = _iso_ts(window_timestamps[0] if len(window_timestamps) else None)
        train_end_ts = _iso_ts(training_timestamps[fold_end_idx - 1] if fold_end_idx > 0 else None)

        train_loss, train_ic = self._train_fit_metrics(
            booster, x_train, y_train, row_ts_train, row_inst_train
        )

        scores = FoldValScores()
        n_val: Optional[int] = None
        val_start_ts: Optional[str] = None
        val_end_ts: Optional[str] = None
        x_val: Optional[np.ndarray] = None
        y_val: Optional[np.ndarray] = None
        row_inst_val: List[str] = []
        row_ts_val: List[pd.Timestamp] = []

        if len(val_ts) == 0:
            self._log_empty_val_window(fold_i, fold_end_idx, train_end_ts, is_last_fold)
        else:
            val_start_ts = _iso_ts(val_ts[0])
            val_end_ts = _iso_ts(val_ts[-1])
            if is_last_fold:
                logger.debug(
                    "fold %d last fold: trailing holdout n_timestamps=%d val_start=%s val_end=%s",
                    fold_i,
                    len(val_ts),
                    val_start_ts,
                    val_end_ts,
                )
            if len(val_ts) >= 2:
                x_val, y_val, row_ts_val, row_inst_val = self._val_matrix(
                    val_ts, (feature_dfs, close_prices), selected_indices, preprocessor
                )
                n_val = int(len(y_val))
                if len(x_val) >= 2:
                    scores = self._score_val_window(booster, x_val, y_val, row_ts_val, row_inst_val)
                else:
                    logger.debug(
                        "fold %d: val window has timestamps but <2 matrix rows; val metrics nan",
                        fold_i,
                    )
            else:
                n_val = 0
                logger.debug(
                    "fold %d: val window too short (%d timestamps); val metrics nan",
                    fold_i,
                    len(val_ts),
                )

        feature_importance_gain, feature_importance_split = self._fit_importances(
            window, fit, booster
        )

        info = train_info or {}
        seed_val_ics, seed_val_ic_std = self._seed_val_ics(
            seed_boosters, x_val, y_val, row_ts_val, row_inst_val
        )

        return FoldDiagnostics(
            fold_idx=fold_i,
            n_train=len(x_train),
            n_val=n_val,
            train_loss=train_loss,
            val_loss=scores.val_loss,
            feature_importance_gain=feature_importance_gain,
            feature_importance_split=feature_importance_split,
            val_ic=scores.val_ic,
            val_ic_n_timestamps=scores.val_ic_n_timestamps,
            val_ic_t_stat=scores.val_ic_t_stat,
            label_horizon_bars=t._label_horizon,
            train_ic=train_ic,
            best_iteration=info.get("best_iteration"),
            n_estimators_used=info.get("n_estimators_used"),
            early_stopping=info.get("early_stopping"),
            train_start_ts=train_start_ts,
            train_end_ts=train_end_ts,
            val_start_ts=val_start_ts,
            val_end_ts=val_end_ts,
            loss_curve=_normalize_loss_curve(info.get("loss_curve")),
            elapsed_s=elapsed_s,
            n_seeds=n_seeds,
            seed_val_ics=seed_val_ics,
            seed_val_ic_std=seed_val_ic_std,
            val_pred_rank_autocorr=scores.val_pred_rank_autocorr,
            skipped_instruments=skipped_instruments,
        )

    @staticmethod
    def _fit_importances(
        window: FoldWindow, fit: FoldFit, booster: PredictionModel
    ) -> Tuple[Tuple[Tuple[str, float], ...], Tuple[Tuple[str, int], ...]]:
        """Gain and split importances of the fold's booster over the features it was fit on."""
        if fit.selected_indices is not None:
            eff_feat_names = [window.feature_names[i] for i in fit.selected_indices]
        else:
            eff_feat_names = window.feature_names
        return _feature_importances(booster, eff_feat_names)

    def _oos_val_timestamps(
        self,
        fold_i: int,
        fold_indices: List[int],
        fold_end_idx: int,
        full_common_ts: pd.DatetimeIndex,
        training_timestamps: pd.DatetimeIndex,
    ) -> pd.DatetimeIndex:
        """OOS window ``[fold_end_ts, next_fold_end_ts]``, never past the training end."""
        _vs = int(full_common_ts.searchsorted(training_timestamps[fold_end_idx - 1], side="right"))
        _ve = int(full_common_ts.searchsorted(training_timestamps[-1], side="right"))
        if fold_i + 1 >= len(fold_indices):
            return full_common_ts[_vs:_ve]
        _vn = (fold_indices[fold_i + 1] - fold_end_idx) + self._t._label_horizon
        return full_common_ts[_vs : min(_vs + _vn, _ve)]

    def _train_fit_metrics(
        self,
        booster: PredictionModel,
        x_train: np.ndarray,
        y_train: np.ndarray,
        row_ts_train: Sequence[pd.Timestamp],
        row_inst_train: List[str],
    ) -> Tuple[float, float]:
        """In-sample ``(loss, mean IC)``; NaN for both when there are fewer than two rows."""

        if len(x_train) < 2:
            return float("nan"), float("nan")
        train_pred = np.asarray(booster.predict(x_train), dtype=np.float64).ravel()
        train_loss = float(np.mean((y_train - train_pred) ** 2))
        train_ic = _compute_fold_ic(
            booster,
            FoldSplit(x_train, y_train, row_ts_train, list(row_inst_train)),
            self._t._label_horizon,
        ).mean_ic
        return train_loss, train_ic

    @staticmethod
    def _log_empty_val_window(
        fold_i: int, fold_end_idx: int, train_end_ts: Optional[str], is_last_fold: bool
    ) -> None:
        if is_last_fold:
            logger.info(
                "fold %d last fold: no remaining OOS bars after fold_end_ts=%s; "
                "recording train-only diagnostics",
                fold_i,
                train_end_ts,
            )
        else:
            logger.info(
                "fold %d: empty val window (fold_end_idx=%d); n_val=None",
                fold_i,
                fold_end_idx,
            )

    def _val_matrix(
        self,
        val_ts: pd.DatetimeIndex,
        sources: Tuple[Dict[str, pd.DataFrame], Dict[str, pd.Series]],
        selected_indices: Optional[List[int]],
        preprocessor: Optional[object],
    ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], List[str]]:
        """The validation window's matrix with the fold's feature mask and scaling applied."""
        feature_dfs, close_prices = sources
        x_val_full, y_val, row_ts_val, row_inst_val = self._t._build_training_matrix_with_metadata(
            feature_dfs, close_prices, val_ts
        )
        if selected_indices is not None and len(x_val_full) > 0:
            x_val = x_val_full[:, selected_indices]
        else:
            x_val = x_val_full
        if preprocessor is not None and len(x_val) > 0:
            x_val = cast("SamplePreprocessor", preprocessor).transform(x_val)
        return x_val, y_val, row_ts_val, row_inst_val

    def _score_val_window(
        self,
        booster: PredictionModel,
        x_val: np.ndarray,
        y_val: np.ndarray,
        row_ts_val: List[pd.Timestamp],
        row_inst_val: List[str],
    ) -> FoldValScores:

        label_horizon = self._t._label_horizon
        val_pred = np.asarray(booster.predict(x_val), dtype=np.float64).ravel()
        val_result = _compute_fold_ic(
            booster, FoldSplit(x_val, y_val, row_ts_val, list(row_inst_val)), label_horizon
        )
        autocorr = cross_sectional_rank_autocorr(
            val_pred, row_ts_val, list(row_inst_val), lag_bars=label_horizon
        )
        return FoldValScores(
            val_loss=float(np.mean((y_val - val_pred) ** 2)),
            val_ic=val_result.mean_ic,
            val_ic_n_timestamps=val_result.n_timestamps,
            val_ic_t_stat=val_result.t_stat,
            val_pred_rank_autocorr=autocorr if np.isfinite(autocorr) else None,
        )

    def _seed_val_ics(
        self,
        seed_boosters: Optional[Sequence[PredictionModel]],
        x_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        row_ts_val: List[pd.Timestamp],
        row_inst_val: List[str],
    ) -> Tuple[Tuple[float, ...], Optional[float]]:
        """Per-seed validation ICs and their std over the finite ones (``()``/``None`` when no
        seed boosters or no scorable validation window)."""

        if not (seed_boosters and x_val is not None and y_val is not None and len(x_val) >= 2):
            return (), None
        ics = [
            float(
                _compute_fold_val_ic(
                    seed_booster,
                    FoldSplit(x_val, y_val, row_ts_val, list(row_inst_val)),
                    self._t._label_horizon,
                )
            )
            for seed_booster in seed_boosters
        ]
        finite = [v for v in ics if np.isfinite(v)]
        seed_val_ic_std = (
            float(np.std(np.asarray(finite, dtype=np.float64))) if len(finite) >= 2 else None
        )
        return tuple(ics), seed_val_ic_std

    def record_model_cache_hit(self, fold_i: int, version_hash: str, cached_meta: dict) -> None:
        """Record and log that this fold reuses a model saved earlier (never silent)."""

        t = self._t
        reused_from_job = cached_meta.get(MODEL_METADATA_FIELD_TRAINING_JOB_ID)
        job_id = t._config.get("job_id")
        t._record_model_cache_hit(fold_i, version_hash, reused_from_job)
        logger.warning(
            "ml_model_cache_hit",
            extra={
                "fold_idx": fold_i,
                "model_version": version_hash,
                "reused_from_job": reused_from_job,
                "job_id": job_id,
            },
        )

    def train_fold(self, inputs: FoldInputs) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        """Train and save all models for a single walk-forward fold.

        Designed to run inside a ThreadPoolExecutor worker. All inputs are read-only;
        the only shared mutable state is t._model_store (writes are keyed by unique
        version_hash so no locks are needed) and t._selected_indices /
        t._dropped_instruments_for_coverage (both pre-computed before the parallel
        loop, read-only here).
        """
        t = self._t
        panel = inputs.panel

        fold_start_ts = time.monotonic()
        fold_timestamps = t._fold_train_timestamps(panel.training_timestamps, inputs.fold_end_idx)
        fold_end_ts = fold_timestamps[-1]
        version_hash, model_version_tag = self._fold_version(fold_end_ts, panel.feature_names)
        run = FoldRun(
            fold_i=inputs.fold_i,
            fold_end_idx=inputs.fold_end_idx,
            fold_indices=panel.fold_indices,
            feature_dfs=panel.feature_dfs,
            close_prices=panel.close_prices,
            full_common_ts=panel.full_common_ts,
            training_timestamps=panel.training_timestamps,
            feature_names=panel.feature_names,
            objective=inputs.objective,
            capture_diagnostics=inputs.capture_diagnostics,
            n_workers=inputs.n_workers,
            bar_ohlc=panel.bar_ohlc,
            fold_timestamps=fold_timestamps,
            fold_end_ts=fold_end_ts,
            version_hash=version_hash,
            model_version_tag=model_version_tag,
            fold_start_ts=fold_start_ts,
        )

        # Fast-skip when all models already exist
        if self._all_models_cached(version_hash):
            return self._reuse_cached_fold(run)

        # Build full cross-sectional matrix
        x_full, y_full, row_ts, row_inst = t._build_training_matrix_with_metadata(
            panel.feature_dfs, panel.close_prices, fold_timestamps
        )

        if len(x_full) < t._min_train_samples:
            return self._skip_underfilled_fold(run, len(x_full))

        # Record the label distribution for the DiagnosticsReport (widest fold wins).
        t._record_target_stats(y_full)

        data = self._prepare_training_set(run, x_full, y_full, row_ts, row_inst)
        global_booster, global_train_info = self._train_global_model(run, data)
        seed_boosters = self._train_seed_models(run, data)
        skipped_instruments = self._train_instrument_models(run, data)
        return self._finish_fold(
            run,
            data,
            FoldModels(
                global_booster=global_booster,
                global_train_info=global_train_info,
                seed_boosters=tuple(seed_boosters),
                skipped_instruments=tuple(skipped_instruments),
            ),
        )

    def _fold_version(self, fold_end_ts: pd.Timestamp, feature_names: List[str]) -> Tuple[str, str]:
        """``(version_hash, model_version_tag)`` of the fold ending at ``fold_end_ts``."""
        t = self._t
        # 5a. Compute model version hash early
        hash_hp = fold_hash_hyperparams(t, feature_names)
        label_type_hash_key = label_version_key(t._label_type)
        # No alpha-pool distinguisher is spliced into
        # label_type_hash_key: `_spec_hash` hashes the whole
        # feature-source selection (feature_set + alpha_signal_ids + instruments
        # + lookbacks + frequency), which separates these runs strictly better
        # than an `alpha_pool=True|top_n=` suffix did.
        version_hash = compute_model_version_hash(
            feature_spec_version=t._spec_hash,
            hyperparams=hash_hp,
            training_start=t._training_start,
            training_end=str(fold_end_ts.date()),
            label_type=label_type_hash_key,
        )
        model_version_tag = build_model_version_tag(
            version_hash=version_hash,
            label_type=label_type_hash_key,
            training_end=str(fold_end_ts.date()),
            model_version_prefix=t._model_version_prefix,
        )
        return version_hash, model_version_tag

    def _all_models_cached(self, version_hash: str) -> bool:
        t = self._t
        global_done = t._model_store.exists(version_hash)
        per_inst_done = all(
            t._model_store.exists(version_hash, instrument_id=inst) for inst in t._instruments
        )
        return global_done and per_inst_done and t._n_seeds <= 1

    def _reuse_cached_fold(self, run: FoldRun) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        """Every model of this fold is already in the store: record the reuse, never retrain."""
        t = self._t
        cached_header = t._model_store.load_metadata(run.version_hash)
        check_cached_feature_order(
            cached_header, run.feature_names, fold_i=run.fold_i, version_hash=run.version_hash
        )
        self.record_model_cache_hit(run.fold_i, run.version_hash, cached_header)
        elapsed_s = time.monotonic() - run.fold_start_ts
        fold_diag: Optional["FoldDiagnostics"] = None
        best_iter_skip = 0
        val_ic_skip = float("nan")
        train_ic_skip = float("nan")
        if run.capture_diagnostics:
            fold_diag = self._cached_fold_diagnostics(run, elapsed_s)
            if fold_diag is not None:
                val_ic_skip = fold_diag.val_ic
                train_ic_skip = fold_diag.train_ic
                if fold_diag.best_iteration is not None:
                    best_iter_skip = int(fold_diag.best_iteration)
        _emit_fold_complete(
            f"FOLD_COMPLETE fold={run.fold_i} n_folds={len(run.fold_indices)}"
            f" val_ic={val_ic_skip:.4f} train_ic={train_ic_skip:.4f}"
            f" best_iter={best_iter_skip} elapsed_s={elapsed_s:.1f}",
        )
        return run.version_hash, fold_diag

    def _cached_fold_diagnostics(
        self, run: FoldRun, elapsed_s: float
    ) -> "Optional[FoldDiagnostics]":
        t = self._t
        try:
            cached_booster, cached_meta = t._model_store.load(run.version_hash)
            x_skip, y_skip, row_ts_skip, row_inst_skip = t._build_training_matrix_with_metadata(
                run.feature_dfs, run.close_prices, run.fold_timestamps
            )
            sel_idx = cached_meta.get("selected_feature_indices")

            if len(x_skip) > 0:
                x_skip_sel = apply_saved_feature_transform(x_skip, cached_meta)
            else:
                x_skip_sel = x_skip
            skip_pp = load_preprocessor(cached_meta)
            return self.capture_fold_diagnostics(
                run.window,
                FoldFit(
                    cached_booster,
                    x_skip_sel,
                    y_skip,
                    row_ts_skip,
                    list(row_inst_skip),
                    selected_indices=sel_idx,
                    preprocessor=skip_pp,
                ),
                FoldTrainRecord(
                    train_info={
                        "best_iteration": cached_meta.get("best_iteration"),
                        "n_estimators_used": cached_meta.get("n_estimators_used"),
                        "early_stopping": cached_meta.get("early_stopping"),
                    },
                    elapsed_s=elapsed_s,
                    n_seeds=cached_meta.get("n_seeds"),
                ),
            )
        except (FileNotFoundError, IOError, OSError) as e:
            logger.warning(
                "fold %d fast-skip: could not load booster for diagnostics: %s",
                run.fold_i,
                e,
            )
            t._note_fold_without_metrics(
                run.fold_i, f"diagnostics_booster_load_failed: {stored_class_name(e)}: {e}"
            )
            return None

    def _skip_underfilled_fold(
        self, run: FoldRun, n_rows: int
    ) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        t = self._t
        t._offer_fold_rows(n_rows)
        # Explains why the DiagnosticsReport's fold_diagnostics start at a
        # nonzero fold_idx: early folds have too few rows.
        logger.info(
            "fold_skipped_insufficient_samples",
            extra={
                "fold_idx": run.fold_i,
                "n_samples": n_rows,
                "min_train_samples": t._min_train_samples,
            },
        )
        # Counted in the run's folds_without_metrics, never as completed (ML Audit N1).
        t._note_fold_without_metrics(
            run.fold_i, below_min_samples_reason(n_rows, t._min_train_samples)
        )
        # Emit FOLD_COMPLETE even for skipped folds so Rivus can track progress
        elapsed_s = time.monotonic() - run.fold_start_ts
        _emit_fold_complete(
            f"FOLD_COMPLETE fold={run.fold_i} n_folds={len(run.fold_indices)}"
            f" val_ic=nan train_ic=nan best_iter=0 elapsed_s={elapsed_s:.1f}",
        )
        return None, None

    def _prepare_training_set(
        self,
        run: FoldRun,
        x_full: np.ndarray,
        y_full: np.ndarray,
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
    ) -> FoldTrainingSet:
        """Feature-selection mask, sample scaling, thread budget and sample weights."""
        t = self._t
        # Feature selection: use pre-computed indices (set before parallel loop)
        # Apply feature selection column mask if enabled
        if t._fs_enabled and t._selected_indices is not None:
            x_train_global = x_full[:, t._selected_indices]
            names_for_scale = [run.feature_names[i] for i in t._selected_indices]
        else:
            x_train_global = x_full
            names_for_scale = list(run.feature_names)
        x_train_global, fitted_pp = self.apply_sample_scaling(
            x_train_global, y_full, names_for_scale
        )

        # Compute per-worker thread budget to avoid CPU over-subscription
        num_threads = max(1, (os.cpu_count() or 1) // run.n_workers)

        # Compute sample weights (None when equal)
        sample_weights = t._compute_sample_weights(
            run.feature_dfs, row_ts, row_inst, bar_ohlc=run.bar_ohlc
        )
        return FoldTrainingSet(
            x_full=x_full,
            y_full=y_full,
            row_ts=row_ts,
            row_inst=row_inst,
            x_train_global=x_train_global,
            fitted_pp=fitted_pp,
            sample_weights=sample_weights,
            num_threads=num_threads,
        )

    def _metadata_head(self, run: FoldRun) -> Dict[str, object]:
        """The model-metadata fields common to the global, per-seed and per-instrument models."""
        t = self._t
        return {
            "model_version": run.version_hash,
            "model_version_tag": run.model_version_tag,
            "feature_spec_version": t._spec_hash,
            "feature_set": sorted(kind.value for kind in t._feature_set),
            "alpha_signal_ids": (
                list(t._alpha_signal_ids) if t._alpha_signal_ids is not None else None
            ),
            "feature_spec_frequency": t._feature_spec_frequency,
            "lookbacks": t._lookbacks,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_window_start": t._training_start,
            **t._train_window_metadata(run.fold_timestamps),
            "training_window_end": run.fold_end_ts.isoformat(),
            **t._membership_metadata(),
        }

    def _label_weighting_metadata(self) -> Dict[str, object]:
        t = self._t
        return {
            "label_type": t._label_type,
            "sample_weighting": t._sample_weighting,
            "fill_proportion_edge_bps": (
                t._fill_edge_bps if t._sample_weighting == "fill_proportion" else None
            ),
        }

    def _normalization_metadata(self) -> Dict[str, object]:
        t = self._t
        return {
            "cs_rank_normalize_features": t._cs_rank_normalize_features,
            FEATURE_RANK_TIES_FIELD: t._feature_rank_ties.value,
            "feature_normalization": t._feature_normalization,
            "feature_normalization_clip": t._feature_normalization_clip,
            "sample_scaling": t._sample_scaling,
        }

    def _add_selection_and_preprocessor(
        self, metadata: Dict[str, object], data: FoldTrainingSet, feature_names: List[str]
    ) -> None:
        t = self._t
        if t._fs_enabled and t._selected_indices is not None:
            metadata["selected_feature_indices"] = t._selected_indices
            metadata["selected_feature_names"] = [feature_names[i] for i in t._selected_indices]
        if data.fitted_pp is not None:
            metadata["preprocessor"] = cast("SamplePreprocessor", data.fitted_pp).to_dict()

    def _train_global_model(
        self, run: FoldRun, data: FoldTrainingSet
    ) -> Tuple[Optional[PredictionModel], dict]:
        """5b. Train and save the global model unless it already exists."""
        t = self._t
        if t._model_store.exists(run.version_hash):
            return None, {}
        global_booster, global_train_info = t._train_booster(
            data.x_train_global,
            data.y_full,
            data.row_ts,
            BoosterFit(
                objective=run.objective,
                sample_weight=data.sample_weights,
                num_threads=data.num_threads,
            ),
        )
        global_metadata = {
            **self._metadata_head(run),
            "instruments": t._instruments,
            MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS: list(t._dropped_instruments_for_coverage),
            "hyperparams": t._hyperparams,
            "arch_params": t._arch_params,
            "lgb_preset": t._lgb_preset,
            # Resolved via the ModelBackend registry (AC5) — recorded so the
            # backend that produced the artifact is traceable. Not part of the
            # version hash, so LightGBM version identity is unchanged.
            "model_backend": t._model_backend.value,
            MODEL_METADATA_FIELD_TRAINING_SAMPLES: len(data.x_full),
            MODEL_METADATA_FIELD_STATUS: MODEL_STATUS_COMPLETED,
            "feature_names": run.feature_names,
            **self._label_weighting_metadata(),
            "n_seeds": t._n_seeds,
            **self._normalization_metadata(),
            "best_iteration": global_train_info["best_iteration"],
            "n_estimators_used": global_train_info["n_estimators_used"],
            "early_stopping": global_train_info["early_stopping"],
        }
        self._add_selection_and_preprocessor(global_metadata, data, run.feature_names)
        t._inject_spine_fields(global_metadata)
        t._model_store.save(run.version_hash, global_booster, global_metadata, ModelSlot())
        return global_booster, global_train_info

    def _train_seed_models(self, run: FoldRun, data: FoldTrainingSet) -> List[PredictionModel]:
        """5b-seed. Train and save additional seed boosters when n_seeds > 1."""
        t = self._t
        seed_boosters: List[PredictionModel] = []
        if t._n_seeds > 1:
            for seed_i in range(t._n_seeds):
                seed_boosters.append(self._seed_booster(run, data, seed_i))
        return seed_boosters

    def _seed_booster(self, run: FoldRun, data: FoldTrainingSet, seed_i: int) -> PredictionModel:
        """The stored seed booster, or a freshly trained and saved one."""
        t = self._t
        if t._model_store.exists(run.version_hash, seed_idx=seed_i):
            existing, _ = t._model_store.load(run.version_hash, seed_idx=seed_i)
            return existing
        seed_booster, seed_info = t._train_booster(
            data.x_train_global,
            data.y_full,
            data.row_ts,
            BoosterFit(
                objective=run.objective,
                sample_weight=data.sample_weights,
                seed=42 + seed_i,
                num_threads=data.num_threads,
            ),
        )
        seed_meta = {
            **self._metadata_head(run),
            "instruments": t._instruments,
            MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS: list(t._dropped_instruments_for_coverage),
            "hyperparams": t._hyperparams,
            "arch_params": t._arch_params,
            "model_backend": t._model_backend.value,
            MODEL_METADATA_FIELD_TRAINING_SAMPLES: len(data.x_full),
            MODEL_METADATA_FIELD_STATUS: MODEL_STATUS_COMPLETED,
            "feature_names": run.feature_names,
            "n_seeds": t._n_seeds,
            **self._normalization_metadata(),
            "seed_idx": seed_i,
            "seed": 42 + seed_i,
            "best_iteration": seed_info["best_iteration"],
            "n_estimators_used": seed_info["n_estimators_used"],
            "early_stopping": seed_info["early_stopping"],
        }
        t._inject_spine_fields(seed_meta)
        if data.fitted_pp is not None:
            seed_meta["preprocessor"] = cast("SamplePreprocessor", data.fitted_pp).to_dict()
        t._model_store.save(run.version_hash, seed_booster, seed_meta, ModelSlot(seed_idx=seed_i))
        return seed_booster

    def _train_instrument_models(
        self, run: FoldRun, data: FoldTrainingSet
    ) -> List[Tuple[str, str]]:
        """5c. Train and save per-instrument models; returns the instruments skipped on error."""
        from lightgbm.basic import LightGBMError

        t = self._t
        row_inst_arr = np.array(data.row_inst)
        row_ts_idx = pd.DatetimeIndex(data.row_ts)
        skipped_instruments: List[Tuple[str, str]] = []
        last_inst_error: Optional[Exception] = None
        n_inst_trained = 0
        n_inst_existing = 0
        for inst in t._instruments:
            if t._model_store.exists(run.version_hash, instrument_id=inst):
                n_inst_existing += 1
                continue

            mask = row_inst_arr == inst
            x_inst = data.x_full[mask]
            if t._fs_enabled and t._selected_indices is not None:
                x_inst = x_inst[:, t._selected_indices]
            if data.fitted_pp is not None:
                x_inst = cast("SamplePreprocessor", data.fitted_pp).transform(x_inst)
            if len(x_inst) < t._min_train_samples:
                continue
            rows = (
                x_inst,
                data.y_full[mask],
                data.sample_weights[mask] if data.sample_weights is not None else None,
                row_ts_idx[mask],
            )

            try:
                self._fit_and_save_instrument(run, data, inst, rows)
            except (LightGBMError, ValueError, OSError) as exc:
                logger.exception(
                    "fold_instrument_model_skipped",
                    extra={
                        "fold_idx": run.fold_i,
                        "instrument_id": inst,
                        "error_type": stored_class_name(exc),
                    },
                    exc_info=None,
                )
                skipped_instruments.append((inst, stored_class_name(exc)))
                last_inst_error = exc
                continue
            n_inst_trained += 1
        if last_inst_error is not None and n_inst_trained == 0 and n_inst_existing == 0:
            raise last_inst_error
        return skipped_instruments

    def _fit_and_save_instrument(
        self,
        run: FoldRun,
        data: FoldTrainingSet,
        inst: str,
        rows: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], pd.DatetimeIndex],
    ) -> None:
        """``rows`` is ``(x, y, sample_weight, row_ts)`` of this instrument's training rows."""
        t = self._t
        x_inst, y_inst, w_inst, ts_inst = rows
        inst_booster, inst_train_info = t._train_booster(
            x_inst,
            y_inst,
            ts_inst,
            BoosterFit(
                objective=run.objective,
                sample_weight=w_inst,
                num_threads=data.num_threads,
            ),
        )
        inst_metadata = {
            **self._metadata_head(run),
            "instrument_id": inst,
            "instruments": t._instruments,
            MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS: list(t._dropped_instruments_for_coverage),
            "hyperparams": t._hyperparams,
            "arch_params": t._arch_params,
            "lgb_preset": t._lgb_preset,
            "model_backend": t._model_backend.value,
            MODEL_METADATA_FIELD_TRAINING_SAMPLES: int(len(x_inst)),
            MODEL_METADATA_FIELD_STATUS: MODEL_STATUS_COMPLETED,
            "feature_names": run.feature_names,
            **self._label_weighting_metadata(),
            **self._normalization_metadata(),
            "best_iteration": inst_train_info["best_iteration"],
            "n_estimators_used": inst_train_info["n_estimators_used"],
            "early_stopping": inst_train_info["early_stopping"],
        }
        self._add_selection_and_preprocessor(inst_metadata, data, run.feature_names)
        t._inject_spine_fields(inst_metadata)
        t._model_store.save(
            run.version_hash, inst_booster, inst_metadata, ModelSlot(instrument_id=inst)
        )

    def _diagnostics_booster(
        self, run: FoldRun, global_booster: Optional[PredictionModel]
    ) -> Tuple[Optional[PredictionModel], Optional[dict]]:
        """The global booster to score, loading the stored one when this fold did not train it
        (a reuse is recorded, never silent)."""
        t = self._t
        if global_booster is not None:
            return global_booster, None
        cached_meta: Optional[dict] = None
        try:
            global_booster, cached_meta = t._model_store.load(run.version_hash)
        except (FileNotFoundError, IOError, OSError) as e:
            logger.warning("fold %d: could not load booster for diagnostics: %s", run.fold_i, e)
            global_booster = None
            t._note_fold_without_metrics(
                run.fold_i, f"diagnostics_booster_load_failed: {stored_class_name(e)}: {e}"
            )
        if cached_meta:
            check_cached_feature_order(
                cached_meta, run.feature_names, fold_i=run.fold_i, version_hash=run.version_hash
            )
            self.record_model_cache_hit(run.fold_i, run.version_hash, cached_meta)
        return global_booster, cached_meta

    def _finish_fold(
        self, run: FoldRun, data: FoldTrainingSet, models: FoldModels
    ) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        """Capture the fold's OOS diagnostics (or a train IC) and emit the progress line."""

        t = self._t
        global_booster = models.global_booster
        global_train_info = models.global_train_info
        best_iter: int = global_train_info["best_iteration"] if global_train_info else 0

        # Capture per-fold OOS validation IC for diagnostics
        fold_diag: Optional[FoldDiagnostics] = None
        val_ic = float("nan")
        train_ic = float("nan")

        if run.capture_diagnostics:
            global_booster, cached_meta = self._diagnostics_booster(run, global_booster)
            if cached_meta and not global_train_info:
                global_train_info = {
                    "best_iteration": cached_meta.get("best_iteration"),
                    "n_estimators_used": cached_meta.get("n_estimators_used"),
                    "early_stopping": cached_meta.get("early_stopping"),
                }
                if global_train_info.get("best_iteration"):
                    best_iter = int(global_train_info["best_iteration"])
            fold_diag = self.capture_fold_diagnostics(
                run.window,
                FoldFit(
                    global_booster,
                    data.x_train_global,
                    data.y_full,
                    data.row_ts,
                    data.row_inst,
                    selected_indices=(
                        t._selected_indices
                        if t._fs_enabled and t._selected_indices is not None
                        else None
                    ),
                    preprocessor=data.fitted_pp,
                ),
                FoldTrainRecord(
                    train_info=global_train_info or None,
                    elapsed_s=time.monotonic() - run.fold_start_ts,
                    n_seeds=t._n_seeds,
                    seed_boosters=models.seed_boosters or None,
                    skipped_instruments=models.skipped_instruments,
                ),
            )
            if fold_diag is not None:
                val_ic = fold_diag.val_ic
                train_ic = fold_diag.train_ic
        elif global_booster is not None:
            # Compute val_ic / train_ic even when not capturing full diagnostics,
            # so FOLD_COMPLETE has meaningful metrics.
            try:
                train_ic = _compute_fold_val_ic(
                    global_booster,
                    FoldSplit(data.x_train_global, data.y_full, data.row_ts, list(data.row_inst)),
                    t._label_horizon,
                )
            except (ValueError, RuntimeError) as exc:
                logger.debug("fold %d: train_ic computation skipped: %s", run.fold_i, exc)

        # Emit fold progress line — stdout is thread-safe on POSIX/macOS
        elapsed_s = time.monotonic() - run.fold_start_ts
        _emit_fold_complete(
            f"FOLD_COMPLETE fold={run.fold_i} n_folds={len(run.fold_indices)}"
            f" val_ic={val_ic:.4f} train_ic={train_ic:.4f}"
            f" best_iter={best_iter} elapsed_s={elapsed_s:.1f}",
        )
        return run.version_hash, fold_diag
