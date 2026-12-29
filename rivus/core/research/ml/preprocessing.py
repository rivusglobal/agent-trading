"""SamplePreprocessor — MedMAD/z-score scaling and feature selection for ML pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from rivus.core.infra.numeric_coerce import to_float, to_int
from rivus.core.infra.storage.block_field import require_mapping, stored_list
from rivus.core.research.analysis.rank import spearman_correlation
from rivus.core.research.ml.feature.types import FeatureScalePolicy


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for sample preprocessing."""

    scaling: str = "medmad"  # "medmad" | "zscore" | "none" | "auto"
    clip: float = 3.0
    feature_selection: str = "none"  # "none" | "lgb_gain" | "ic_threshold"
    feature_selection_top_k: int = 50
    ic_threshold: float = 0.02


# MedMAD consistency factor: makes MAD comparable to std for normal data
_MEDMAD_CONSISTENCY_FACTOR = 1.4826
# Matches FeatureBuilder.medmad_clip_series and FeatureScalePolicy.constant_std:
# sub-epsilon dispersion is treated as degenerate rather than amplifying float noise.
_MIN_SCALE = 1e-12


def _column_center_and_scale(col: np.ndarray, *, kind: str) -> tuple[float, float]:
    """Finite ``(center, scale)`` for one column; degenerate/all-NaN columns fall back to (0, 1)."""
    finite = np.asarray(col, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    if kind == "zscore":
        center = float(np.mean(finite))
        scale = float(np.std(finite))
    else:
        center = float(np.median(finite))
        scale = _MEDMAD_CONSISTENCY_FACTOR * float(np.median(np.abs(finite - center)))
    if not np.isfinite(center):
        return 0.0, 1.0
    if not np.isfinite(scale) or scale < _MIN_SCALE:
        return center, 1.0
    return center, scale


def _matrix_center_and_scale(x: np.ndarray, *, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise finite ``(center, scale)`` arrays for ``medmad`` or ``zscore``."""
    n_features = x.shape[1]
    center = np.zeros(n_features, dtype=np.float64)
    scale = np.ones(n_features, dtype=np.float64)
    for i in range(n_features):
        center[i], scale[i] = _column_center_and_scale(x[:, i], kind=kind)
    return center, scale


class SamplePreprocessor:
    """Fits scaling parameters and optional feature selection, then transforms data."""

    def __init__(self, config: PreprocessConfig) -> None:
        self._config = config
        self._fitted = False

        # Scaling state (per-feature)
        self._center: Optional[np.ndarray] = None  # median or mean
        self._scale: Optional[np.ndarray] = None  # MAD*1.4826 or std
        self._scale_kinds: Optional[list[str]] = None

        # Feature selection state
        self._selected_indices: Optional[np.ndarray] = None
        self._feature_names: list[str] = []

    def fit(
        self,
        x: np.ndarray,
        feature_names: list[str],
        y: Optional[np.ndarray] = None,
    ) -> SamplePreprocessor:
        """Compute scaling parameters and optional feature selection."""
        self._feature_names = list(feature_names)

        if self._config.scaling == "medmad":
            self._center, self._scale = _matrix_center_and_scale(x, kind="medmad")
            self._scale_kinds = ["medmad"] * x.shape[1]
        elif self._config.scaling == "zscore":
            self._center, self._scale = _matrix_center_and_scale(x, kind="zscore")
            self._scale_kinds = ["zscore"] * x.shape[1]
        elif self._config.scaling == "auto":
            self._fit_auto_scaling(x)
        elif self._config.scaling == "none":
            self._center = None
            self._scale = None
            self._scale_kinds = ["none"] * x.shape[1]
        else:
            raise ValueError(f"Unknown scaling method: {self._config.scaling!r}")

        # Feature selection
        if self._config.feature_selection == "ic_threshold" and y is not None:
            selected = self._select_by_ic(x, y)
        elif self._config.feature_selection == "lgb_gain" and y is not None:
            selected = self._select_by_lgb_gain(x, y)
        else:
            selected = np.arange(x.shape[1])

        if self._config.scaling == "auto":
            kept = np.array(
                [i for i, kind in enumerate(self._scale_kinds or []) if kind != "drop"],
                dtype=int,
            )
            selected = np.array([i for i in selected if i in set(kept.tolist())], dtype=int)
            if selected.size == 0:
                raise ValueError(
                    "SamplePreprocessor auto scaling dropped every feature "
                    "(all columns constant or non-finite)."
                )

        self._selected_indices = selected
        self._fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply fitted scaling and feature selection."""
        if not self._fitted:
            raise RuntimeError("SamplePreprocessor.fit() must be called before transform()")

        result = x.copy()

        # Apply scaling
        if self._center is not None and self._scale is not None:
            result = (result - self._center) / self._scale
            result = np.clip(result, -self._config.clip, self._config.clip)

        # Apply feature selection
        if self._selected_indices is not None:
            result = result[:, self._selected_indices]

        return result

    def get_selected_features(self) -> list[int]:
        """Return indices of selected features (all if no selection)."""
        if self._selected_indices is None:
            return []
        return self._selected_indices.tolist()

    def to_dict(self) -> dict:
        """Serialize fitted state for persistence."""
        d: dict = {
            "config": {
                "scaling": self._config.scaling,
                "clip": self._config.clip,
                "feature_selection": self._config.feature_selection,
                "feature_selection_top_k": self._config.feature_selection_top_k,
                "ic_threshold": self._config.ic_threshold,
            }
        }
        if self._center is not None:
            d["center"] = self._center.tolist()
        if self._scale is not None:
            d["scale"] = self._scale.tolist()
        if self._selected_indices is not None:
            d["selected_indices"] = self._selected_indices.tolist()
        d["feature_names"] = self._feature_names
        d["fitted"] = self._fitted
        if self._config.scaling == "auto" and self._scale_kinds is not None:
            d["scale_kinds"] = list(self._scale_kinds)
        return d

    @classmethod
    def from_dict(cls, d: dict, config: PreprocessConfig) -> SamplePreprocessor:
        """Restore from serialized state."""
        obj = cls(config)
        if "center" in d:
            obj._center = np.array(d["center"])
        if "scale" in d:
            obj._scale = np.array(d["scale"])
        if "selected_indices" in d:
            obj._selected_indices = np.array(d["selected_indices"])
        if "scale_kinds" in d:
            obj._scale_kinds = list(d["scale_kinds"])
        obj._feature_names = d.get("feature_names", [])
        obj._fitted = d.get("fitted", False)
        return obj

    def _fit_auto_scaling(self, x: np.ndarray) -> None:
        """Per-column drop / z-score / MedMAD from FeatureScalePolicy."""
        policy = FeatureScalePolicy()
        n_features = x.shape[1]
        center = np.zeros(n_features, dtype=np.float64)
        scale = np.ones(n_features, dtype=np.float64)
        kinds: list[str] = []
        for i in range(n_features):
            col = x[:, i]
            kind = policy.choose(col)
            kinds.append(kind)
            if kind == "drop":
                continue
            center[i], scale[i] = _column_center_and_scale(col, kind=kind)
        self._center = center
        self._scale = scale
        self._scale_kinds = kinds

    def _select_by_ic(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Select features where |rank IC| >= ic_threshold."""
        n_features = x.shape[1]
        ics = np.zeros(n_features)
        for i in range(n_features):
            col = x[:, i]
            mask = ~(np.isnan(col) | np.isnan(y))
            if mask.sum() < 10:
                ics[i] = 0.0
                continue
            ics[i] = abs(spearman_correlation(col[mask], y[mask]))

        # a constant column has a NaN IC and does not pass the threshold
        selected = np.where(ics >= self._config.ic_threshold)[0]
        if len(selected) == 0:
            return np.arange(n_features)
        return selected

    def _select_by_lgb_gain(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Train quick LGB on 10% sample, select top_k features by gain."""
        import lightgbm as lgb

        # Sample 10% for speed
        n_samples = x.shape[0]
        sample_size = max(100, n_samples // 10)
        rng = np.random.RandomState(42)
        indices = rng.choice(n_samples, size=min(sample_size, n_samples), replace=False)
        x_sample = x[indices]
        y_sample = y[indices]

        # Remove NaN rows
        mask = ~(np.isnan(x_sample).any(axis=1) | np.isnan(y_sample))
        x_sample = x_sample[mask]
        y_sample = y_sample[mask]

        if len(x_sample) < 20:
            return np.arange(x.shape[1])

        ds = lgb.Dataset(x_sample, label=y_sample, free_raw_data=False)
        params = {
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbose": -1,
            "n_jobs": 1,
        }
        booster = lgb.train(params, ds, num_boost_round=50)
        importance = booster.feature_importance(importance_type="gain")

        top_k = min(self._config.feature_selection_top_k, len(importance))
        selected = np.argsort(importance)[::-1][:top_k]
        return np.sort(selected)


def _restore_preprocessor(payload: Mapping[str, object]) -> SamplePreprocessor:
    """The fitted preprocessor a model's metadata stored."""
    stored = require_mapping(payload["config"], "preprocessor.config")
    config = PreprocessConfig(
        scaling=str(stored["scaling"]),
        clip=to_float(stored["clip"]),
        feature_selection=str(stored.get("feature_selection", "none")),
        feature_selection_top_k=to_int(stored.get("feature_selection_top_k", 50)),
        ic_threshold=to_float(stored.get("ic_threshold", 0.02)),
    )
    return SamplePreprocessor.from_dict(dict(payload), config)


def apply_saved_feature_transform(x: np.ndarray, metadata: Mapping[str, object]) -> np.ndarray:
    """Replay train-time column mask + SamplePreprocessor on an inference matrix.

    Order matches FoldTrainer: optional ``selected_feature_indices`` (LGB
    stage-1) then the fitted preprocessor (which may drop constants under
    ``scaling='auto'``). Missing keys are a no-op so models trained before
    this contract still score.
    """
    out = np.asarray(x, dtype=np.float64)
    if out.size == 0:
        return out
    sel = metadata.get("selected_feature_indices")
    if sel is not None:
        out = out[:, [to_int(i) for i in stored_list(sel)]]
    payload = metadata.get("preprocessor")
    if not payload:
        return out
    return _restore_preprocessor(require_mapping(payload, "preprocessor")).transform(out)


def load_preprocessor(metadata: Mapping[str, object]) -> Optional[SamplePreprocessor]:
    """Restore a fitted SamplePreprocessor from model metadata, or None."""
    payload = metadata.get("preprocessor")
    if not payload:
        return None
    return _restore_preprocessor(require_mapping(payload, "preprocessor"))
