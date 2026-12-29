"""``DoubleEnsembleModel``: sample/feature-reweighting LightGBM ensemble over ``LGBModel``.

Original implementation of the DoubleEnsemble idea (cf. Microsoft qlib, MIT; no qlib code or
dependency), adapted to the flat ``PredictionModel`` contract.

Confident misses (high residual, low cross-model variance) are the noisy-label signal and are
down-weighted; disagreement-heavy samples are left nearly unchanged:
``weight *= exp(-reweight_strength * z(residual) * (1 - clip(z(variance), 0, 1)))``,
renormalized to mean 1.0 each round. Own formula, no claim of fidelity to qlib. The
prediction is a plain average of sub-models.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from rivus.core.research.ml.models.lgb_model import LGBModel
from rivus.core.research.ml.models.protocol import ModelArtifacts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DoubleEnsembleConfig:
    """Configuration for the DoubleEnsemble model."""

    n_rounds: int = 4
    base_lgb_params: dict = field(default_factory=dict)
    num_boost_round: int = 200
    early_stopping_rounds: int = 20
    reweight_strength: float = 0.5
    feature_prune_fraction: float = 0.0


def _z_score(values: np.ndarray) -> np.ndarray:
    """Return the z-score of ``values``; zero-variance input maps to all zeros."""
    std = float(np.std(values))
    if std < 1e-12:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / std


def compute_reweighted_sample_weights(
    y: np.ndarray,
    submodel_predictions: np.ndarray,
    old_weights: np.ndarray,
    reweight_strength: float,
) -> np.ndarray:
    """Compute the next round's sample weights from cross-submodel disagreement."""
    mean_pred = submodel_predictions.mean(axis=0)
    residual = np.abs(y - mean_pred)
    variance = submodel_predictions.var(axis=0)

    z_r = _z_score(residual)
    z_v = np.clip(_z_score(variance), 0.0, 1.0)

    multiplier = np.exp(-reweight_strength * z_r * (1.0 - z_v))
    new_weights = old_weights * multiplier
    mean_w = float(np.mean(new_weights))
    if mean_w < 1e-12:
        return np.ones_like(new_weights)
    return new_weights / mean_w


class DoubleEnsembleModel:
    """LightGBM sample/feature-reweighting ensemble satisfying PredictionModel."""

    def __init__(self, config: Optional[DoubleEnsembleConfig] = None) -> None:
        self._config = config or DoubleEnsembleConfig()
        if self._config.n_rounds < 2:
            # DoubleEnsemble's entire mechanism is reweighting samples/features
            # based on prior rounds' sub-models; with n_rounds=1 there is no
            # "previous round" to reweight against, so a single round is not a
            # valid ensemble configuration.
            raise ValueError("DoubleEnsembleConfig.n_rounds must be >= 2")
        self._submodels: list[LGBModel] = []
        # Per-round retained feature indices (into the original full feature
        # ordering), populated only when feature_prune_fraction > 0. Empty
        # list at round r means "all features retained" (no pruning active).
        self._round_feature_indices: list[Optional[np.ndarray]] = []
        self._n_features: int = 0
        # Populated inside fit()'s loop when feature_prune_fraction > 0 and
        # there is a next round to prune for; explicitly None otherwise so
        # "not yet computed" is a real state from construction rather than a
        # missing attribute.
        self._next_round_pruned_indices: Optional[np.ndarray] = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train ``n_rounds`` sequential LightGBM sub-models with reweighting."""
        cfg = self._config
        self._n_features = x.shape[1]
        self._submodels = []
        self._round_feature_indices = []

        weights = (
            np.asarray(sample_weight, dtype=np.float64)
            if sample_weight is not None
            else np.ones(len(y), dtype=np.float64)
        )

        last_best_iteration = 0
        last_loss_curve: tuple = ()
        all_predictions: list[np.ndarray] = []

        for r in range(cfg.n_rounds):
            feature_idx = self._round_feature_indices_for_round(r)
            x_round = x if feature_idx is None else x[:, feature_idx]
            self._round_feature_indices.append(feature_idx)

            submodel = LGBModel(
                params=dict(cfg.base_lgb_params) if cfg.base_lgb_params else None,
                num_boost_round=cfg.num_boost_round,
                early_stopping_rounds=cfg.early_stopping_rounds,
            )
            round_eval_set = None
            if eval_set:
                round_eval_set = [
                    (X_val if feature_idx is None else X_val[:, feature_idx], y_val)
                    for X_val, y_val in eval_set
                ]
            metrics = submodel.fit(x_round, y, sample_weight=weights, eval_set=round_eval_set)
            last_best_iteration = metrics["best_iteration"]
            last_loss_curve = tuple(metrics.get("loss_curve") or ())
            self._submodels.append(submodel)

            preds = submodel.predict(x_round)
            all_predictions.append(preds)

            # Reweight for the next round using every sub-model trained so far.
            if r < cfg.n_rounds - 1:
                stacked = np.vstack(all_predictions)
                weights = compute_reweighted_sample_weights(
                    y, stacked, weights, cfg.reweight_strength
                )

            # Optional feature pruning: drop the lowest-importance features
            # before the *next* round, based on this round's gain importance.
            if cfg.feature_prune_fraction > 0 and r < cfg.n_rounds - 1:
                self._next_round_pruned_indices = self._prune_features(
                    submodel, feature_idx, cfg.feature_prune_fraction
                )

        final_predictions = np.mean(np.vstack(all_predictions), axis=0)
        final_train_loss = float(np.mean((y - final_predictions) ** 2))

        return {
            "best_iteration": last_best_iteration,
            "n_rounds_trained": len(self._submodels),
            "final_train_loss": final_train_loss,
            "loss_curve": last_loss_curve,
        }

    def _round_feature_indices_for_round(self, r: int) -> Optional[np.ndarray]:
        """Feature indices to use for round ``r``: None means "use all features"."""
        if r == 0 or self._config.feature_prune_fraction <= 0:
            return None
        return self._next_round_pruned_indices

    def _prune_features(
        self,
        submodel: LGBModel,
        current_feature_idx: Optional[np.ndarray],
        prune_fraction: float,
    ) -> np.ndarray:
        """Return retained-feature indices (into the *original* feature space).

        Drops the bottom ``prune_fraction`` of features by this round's gain
        importance. Indices are always expressed against the original
        full-feature-count ordering so ``predict()``/``feature_importance()``
        can re-align without ever silently reindexing.
        """
        gain = submodel.feature_importance(importance_type="gain")
        base_idx = current_feature_idx if current_feature_idx is not None else np.arange(len(gain))
        n_keep = max(1, int(round(len(gain) * (1.0 - prune_fraction))))
        keep_order = np.argsort(gain)[::-1][:n_keep]
        return np.sort(base_idx[keep_order])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the simple average of all sub-models' predictions."""
        if not self._submodels:
            raise RuntimeError("DoubleEnsembleModel.fit() must be called before predict()")
        predictions = []
        for submodel, feature_idx in zip(
            self._submodels, self._round_feature_indices, strict=False
        ):
            x_round = x if feature_idx is None else x[:, feature_idx]
            predictions.append(submodel.predict(x_round))
        return np.mean(np.vstack(predictions), axis=0)

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Average per-sub-model feature importance, re-aligned to full feature indices; a pruned
        feature contributes 0.0 for the rounds it was absent from.
        """
        if not self._submodels:
            raise RuntimeError(
                "DoubleEnsembleModel.fit() must be called before feature_importance()"
            )
        totals = np.zeros(self._n_features, dtype=np.float64)
        counts = np.zeros(self._n_features, dtype=np.float64)
        for submodel, feature_idx in zip(
            self._submodels, self._round_feature_indices, strict=False
        ):
            round_importance = submodel.feature_importance(importance_type=importance_type)
            idx = feature_idx if feature_idx is not None else np.arange(self._n_features)
            totals[idx] += round_importance
            counts[idx] += 1.0
        safe_counts = np.maximum(counts, 1.0)
        result: np.ndarray = totals / safe_counts
        return result

    def to_artifacts(self) -> ModelArtifacts:
        """Pack the sub-models into the one weights blob plus top-level config that
        ``ModelStore``'s ``PredictionModel`` contract allows.

        Zip entries are ``submodel_{r}/model.lgb`` + ``submodel_{r}/config.json``, in that
        order; stored artifacts depend on this layout. ``from_artifacts()`` reverses it.
        """
        if not self._submodels:
            raise RuntimeError("DoubleEnsembleModel.fit() must be called before to_artifacts()")

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            for r in sorted(range(len(self._submodels)), key=lambda i: f"submodel_{i}"):
                sub = self._submodels[r].to_artifacts()
                zf.writestr(f"submodel_{r}/config.json", sub.config)
                zf.writestr(f"submodel_{r}/model.lgb", sub.weights)

        config_dict = {
            "model_type": self.model_type,
            "n_rounds": self._config.n_rounds,
            "base_lgb_params": self._config.base_lgb_params,
            "num_boost_round": self._config.num_boost_round,
            "early_stopping_rounds": self._config.early_stopping_rounds,
            "reweight_strength": self._config.reweight_strength,
            "feature_prune_fraction": self._config.feature_prune_fraction,
            "n_features": self._n_features,
            "round_feature_indices": [
                idx.tolist() if idx is not None else None for idx in self._round_feature_indices
            ],
        }
        return ModelArtifacts(
            weights=buffer.getvalue(),
            config=json.dumps(config_dict, indent=2).encode("utf-8"),
        )

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> "DoubleEnsembleModel":
        """Rebuild a model from ``to_artifacts`` bytes."""
        config_dict = json.loads(config)
        model_config = DoubleEnsembleConfig(
            n_rounds=config_dict["n_rounds"],
            base_lgb_params=config_dict["base_lgb_params"],
            num_boost_round=config_dict["num_boost_round"],
            early_stopping_rounds=config_dict["early_stopping_rounds"],
            reweight_strength=config_dict["reweight_strength"],
            feature_prune_fraction=config_dict["feature_prune_fraction"],
        )
        obj = cls(model_config)
        obj._n_features = config_dict["n_features"]
        obj._round_feature_indices = [
            np.array(idx, dtype=np.int64) if idx is not None else None
            for idx in config_dict["round_feature_indices"]
        ]

        with zipfile.ZipFile(io.BytesIO(weights)) as zf:
            obj._submodels = [
                LGBModel.from_artifacts(
                    zf.read(f"submodel_{r}/model.lgb"), zf.read(f"submodel_{r}/config.json")
                )
                for r in range(model_config.n_rounds)
            ]
        return obj

    @property
    def model_type(self) -> str:
        return "double_ensemble"
