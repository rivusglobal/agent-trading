"""LGBModel — LightGBM wrapper implementing PredictionModel protocol."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from rivus.core.research.ml.diagnostics import loss_curve_from_evals_result
from rivus.core.research.ml.models.protocol import ModelArtifacts

if TYPE_CHECKING:
    import lightgbm as lgb

logger = logging.getLogger(__name__)

DEFAULT_LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
}


class LGBModel:
    """LightGBM booster wrapper satisfying the PredictionModel protocol."""

    def __init__(
        self,
        params: Optional[dict] = None,
        num_boost_round: int = 200,
        early_stopping_rounds: Optional[int] = 20,
    ) -> None:
        self._params = {**DEFAULT_LGB_PARAMS, **(params or {})}
        self._num_boost_round = num_boost_round
        self._early_stopping_rounds = early_stopping_rounds
        self._booster: Optional[lgb.Booster] = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train LightGBM model. Returns metrics dict."""
        import lightgbm as lgb

        train_ds = lgb.Dataset(x, label=y, weight=sample_weight, free_raw_data=False)

        valid_sets = [train_ds]
        valid_names = ["train"]
        if eval_set:
            for i, (x_val, y_val) in enumerate(eval_set):
                valid_sets.append(lgb.Dataset(x_val, label=y_val, free_raw_data=False))
                valid_names.append(f"valid_{i}")

        callbacks: list[Callable] = []
        if self._early_stopping_rounds and eval_set:
            callbacks.append(lgb.early_stopping(self._early_stopping_rounds))
        callbacks.append(lgb.log_evaluation(period=0))
        evals_result: dict = {}
        callbacks.append(lgb.record_evaluation(evals_result))

        self._booster = lgb.train(
            self._params,
            train_ds,
            num_boost_round=self._num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        metrics: dict = {
            "best_iteration": self._booster.best_iteration,
            "num_trees": self._booster.num_trees(),
            "loss_curve": loss_curve_from_evals_result(evals_result),
        }
        return metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predictions from the trained booster."""
        if self._booster is None:
            raise RuntimeError("LGBModel.fit() must be called before predict()")
        return np.asarray(self._booster.predict(x))

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Return per-feature importance from the underlying LightGBM booster."""
        if self._booster is None:
            raise RuntimeError("LGBModel.fit() must be called before feature_importance()")
        return self._booster.feature_importance(importance_type=importance_type)

    def to_artifacts(self) -> ModelArtifacts:
        """Serialize booster and config to in-memory blobs."""
        if self._booster is None:
            raise RuntimeError("LGBModel.fit() must be called before to_artifacts()")
        config = {
            "model_type": self.model_type,
            "params": self._params,
            "num_boost_round": self._num_boost_round,
            "early_stopping_rounds": self._early_stopping_rounds,
        }
        return ModelArtifacts(
            weights=self._booster.model_to_string().encode("utf-8"),
            config=json.dumps(config, indent=2).encode("utf-8"),
        )

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> LGBModel:
        """Rebuild a model from ``to_artifacts`` bytes."""
        import lightgbm as lgb

        config_dict = json.loads(config)
        obj = cls(
            params=config_dict["params"],
            num_boost_round=config_dict["num_boost_round"],
            early_stopping_rounds=config_dict["early_stopping_rounds"],
        )
        obj._booster = lgb.Booster(model_str=weights.decode("utf-8"))
        return obj

    @classmethod
    def from_booster(cls, booster: "lgb.Booster", params: Optional[dict] = None) -> LGBModel:
        """Wrap an already-constructed ``lgb.Booster`` as a ``PredictionModel``."""
        obj = cls(params=params)
        obj._booster = booster
        return obj

    @property
    def model_type(self) -> str:
        return "lightgbm"
