"""XGBModel — XGBoost wrapper implementing the PredictionModel protocol."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Optional

import numpy as np

from rivus.core.research.ml.diagnostics import loss_curve_from_evals_result
from rivus.core.research.ml.models.constant import DEFAULT_XGB_PARAMS
from rivus.core.research.ml.models.protocol import ModelArtifacts

if TYPE_CHECKING:
    import xgboost as xgb

logger = logging.getLogger(__name__)

# LightGBM-vocabulary importance_type -> XGBoost-vocabulary importance_type.
# Only names actually used by current call sites are mapped; anything else
# fails loud rather than silently coercing to the nearest XGBoost type.
_IMPORTANCE_TYPE_MAP: dict[str, str] = {
    "gain": "gain",
    "split": "weight",
}


class XGBModel:
    """XGBoost booster wrapper satisfying the PredictionModel protocol."""

    def __init__(
        self,
        params: Optional[dict] = None,
        num_boost_round: int = 200,
        early_stopping_rounds: Optional[int] = 20,
    ) -> None:
        self._params = {**DEFAULT_XGB_PARAMS, **(params or {})}
        self._num_boost_round = num_boost_round
        self._early_stopping_rounds = early_stopping_rounds
        self._booster: Optional[xgb.Booster] = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train XGBoost model. Returns metrics dict."""
        import xgboost as xgb

        dtrain = xgb.DMatrix(x, label=y, weight=sample_weight)

        evals = [(dtrain, "train")]
        if eval_set:
            for i, (x_val, y_val) in enumerate(eval_set):
                evals.append((xgb.DMatrix(x_val, label=y_val), f"valid_{i}"))

        use_early_stopping = bool(self._early_stopping_rounds and eval_set)
        early_stopping = self._early_stopping_rounds if use_early_stopping else None
        evals_result: dict = {}
        self._booster = xgb.train(
            self._params,
            dtrain,
            num_boost_round=self._num_boost_round,
            evals=evals,
            early_stopping_rounds=early_stopping,
            evals_result=evals_result,
            verbose_eval=False,
        )

        num_trees = self._booster.num_boosted_rounds()
        # ``best_iteration`` is only defined by XGBoost when early stopping ran;
        # without it, the last iteration is the effective best.
        best_iteration = self._booster.best_iteration if use_early_stopping else num_trees
        metrics: dict = {
            "best_iteration": best_iteration,
            "num_trees": num_trees,
            "loss_curve": loss_curve_from_evals_result(evals_result),
        }
        return metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predictions from the trained booster."""
        import xgboost as xgb

        if self._booster is None:
            raise RuntimeError("XGBModel.fit() must be called before predict()")
        return self._booster.predict(xgb.DMatrix(x))

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Return per-feature importance, translated to XGBoost's vocabulary.

        XGBoost's ``Booster.get_score()`` returns a sparse dict keyed by
        feature name (``"f0"``, ``"f1"``, ...), omitting features with zero
        importance entirely. This densifies that dict into a full-length,
        index-ordered array with 0.0 for absent/never-split features — that
        is XGBoost's genuine "never used this feature" signal, not a silent
        fallback standing in for missing data.
        """
        if self._booster is None:
            raise RuntimeError("XGBModel.fit() must be called before feature_importance()")
        if importance_type not in _IMPORTANCE_TYPE_MAP:
            raise NotImplementedError(
                f"XGBModel.feature_importance: importance_type={importance_type!r} has no "
                f"XGBoost mapping. Supported: {sorted(_IMPORTANCE_TYPE_MAP)}."
            )
        xgb_importance_type = _IMPORTANCE_TYPE_MAP[importance_type]
        sparse_scores = self._booster.get_score(importance_type=xgb_importance_type)
        num_features = self._booster.num_features()
        dense = np.zeros(num_features, dtype=np.float64)
        for feature_key, score in sparse_scores.items():
            # Default XGBoost feature names are "f{index}".
            idx = int(feature_key[1:])
            dense[idx] = score
        return dense

    def to_artifacts(self) -> ModelArtifacts:
        """Serialize booster and config to in-memory blobs."""
        if self._booster is None:
            raise RuntimeError("XGBModel.fit() must be called before to_artifacts()")
        config = {
            "model_type": self.model_type,
            "params": self._params,
            "num_boost_round": self._num_boost_round,
            "early_stopping_rounds": self._early_stopping_rounds,
        }
        return ModelArtifacts(
            weights=bytes(self._booster.save_raw(raw_format="ubj")),
            config=json.dumps(config, indent=2).encode("utf-8"),
        )

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> XGBModel:
        """Rebuild a model from ``to_artifacts`` bytes."""
        import xgboost as xgb

        config_dict = json.loads(config)
        obj = cls(
            params=config_dict["params"],
            num_boost_round=config_dict["num_boost_round"],
            early_stopping_rounds=config_dict["early_stopping_rounds"],
        )
        booster = xgb.Booster()
        booster.load_model(bytearray(weights))
        obj._booster = booster
        return obj

    @property
    def model_type(self) -> str:
        return "xgboost"
