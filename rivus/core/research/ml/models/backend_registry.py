"""ModelBackend registry — the STRATEGY_REGISTRY analog for ML model architectures.

The torch and XGBoost wrappers defer their third-party ``torch`` / ``xgboost`` imports until
instantiation or training, so importing this registry neither requires ``torch`` nor pays the
``xgboost`` import cost for processes that only inspect specs or load LightGBM models.
"""

from __future__ import annotations

from typing import Callable

from rivus.core.research.ml.models.backend_spec import BackendSpec, HyperparamSpec, HyperparamType
from rivus.core.research.ml.models.double_ensemble_model import (
    DoubleEnsembleConfig,
    DoubleEnsembleModel,
)
from rivus.core.research.ml.models.lgb_model import LGBModel
from rivus.core.research.ml.models.mlp_model import MLPConfig, MLPModel
from rivus.core.research.ml.models.protocol import PredictionModel
from rivus.core.research.ml.models.tra_model import TRAConfig, TRAModel
from rivus.core.research.ml.models.transformer_model import TransformerConfig, TransformerModel
from rivus.core.research.ml.models.types import ModelBackend
from rivus.core.research.ml.models.xgb_model import XGBModel


def _create_lightgbm(params: dict) -> PredictionModel:
    booster_params = dict(params or {})
    num_boost_round = booster_params.pop("num_boost_round", 200)
    early_stopping_rounds = booster_params.pop("early_stopping_rounds", 20)
    return LGBModel(
        params=booster_params or None,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )


def _create_mlp(params: dict) -> PredictionModel:
    config = MLPConfig(**params) if params else None
    return MLPModel(config=config)


def _create_transformer(params: dict) -> PredictionModel:
    config = TransformerConfig(**params) if params else None
    return TransformerModel(config=config)


def _create_xgboost(params: dict) -> PredictionModel:
    booster_params = dict(params or {})
    num_boost_round = booster_params.pop("num_boost_round", 200)
    early_stopping_rounds = booster_params.pop("early_stopping_rounds", 20)
    return XGBModel(
        params=booster_params or None,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )


def _create_tra(params: dict) -> PredictionModel:
    config = TRAConfig(**params) if params else None
    return TRAModel(config=config)


def _create_double_ensemble(params: dict) -> PredictionModel:
    de_params = dict(params or {})
    # LightGBM-vocabulary knobs surfaced by this backend's BackendSpec are
    # forwarded through to each sub-model's base_lgb_params rather than the
    # DoubleEnsembleConfig fields themselves, since they configure the
    # underlying LGBModel, not the reweighting mechanism.
    lgb_knob_names = ("num_leaves", "learning_rate", "feature_fraction", "bagging_fraction")
    base_lgb_params = {k: de_params.pop(k) for k in lgb_knob_names if k in de_params}
    if base_lgb_params:
        de_params["base_lgb_params"] = base_lgb_params
    config = DoubleEnsembleConfig(**de_params) if de_params else None
    return DoubleEnsembleModel(config=config)


_BACKEND_SPECS: dict[ModelBackend, BackendSpec] = {
    ModelBackend.LIGHTGBM: BackendSpec(
        backend_value=ModelBackend.LIGHTGBM.value,
        label="LightGBM",
        hyperparameters=(
            HyperparamSpec(
                "num_leaves",
                HyperparamType.INT,
                31,
                minimum=4,
                maximum=255,
                description="Max leaves per tree; controls model complexity.",
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                0.05,
                minimum=0.001,
                maximum=0.3,
                description="Boosting step size.",
            ),
            HyperparamSpec(
                "feature_fraction",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of features sampled per tree.",
                aliases=("colsample_bytree",),
            ),
            HyperparamSpec(
                "bagging_fraction",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of rows sampled per iteration.",
                aliases=("subsample",),
            ),
            HyperparamSpec(
                "max_depth",
                HyperparamType.INT,
                5,
                minimum=2,
                maximum=12,
                description="Max tree depth.",
            ),
            HyperparamSpec(
                "lambda_l1",
                HyperparamType.FLOAT,
                0.1,
                minimum=0.0,
                maximum=10.0,
                description="L1 regularization on leaf weights.",
                aliases=("reg_alpha",),
            ),
            HyperparamSpec(
                "lambda_l2",
                HyperparamType.FLOAT,
                0.1,
                minimum=0.0,
                maximum=10.0,
                description="L2 regularization on leaf weights.",
                aliases=("reg_lambda",),
            ),
            HyperparamSpec(
                "min_child_samples",
                HyperparamType.INT,
                20,
                minimum=1,
                maximum=500,
                description="Min samples per leaf.",
            ),
            HyperparamSpec(
                "num_boost_round",
                HyperparamType.INT,
                100,
                minimum=10,
                maximum=2000,
                description="Max boosting rounds.",
                aliases=("n_estimators",),
            ),
            HyperparamSpec(
                "early_stopping_rounds",
                HyperparamType.INT,
                20,
                minimum=1,
                maximum=200,
                description="Early stopping patience.",
            ),
        ),
    ),
    ModelBackend.MLP: BackendSpec(
        backend_value=ModelBackend.MLP.value,
        label="MLP",
        hyperparameters=(
            HyperparamSpec(
                "dropout",
                HyperparamType.FLOAT,
                0.5,
                minimum=0.0,
                maximum=0.9,
                description="Dropout probability between hidden layers.",
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                1e-3,
                minimum=1e-5,
                maximum=1e-1,
                description="Adam learning rate.",
            ),
            HyperparamSpec(
                "epochs",
                HyperparamType.INT,
                100,
                minimum=1,
                maximum=1000,
                description="Max training epochs (early stopping may end sooner).",
            ),
            HyperparamSpec(
                "batch_size",
                HyperparamType.INT,
                512,
                minimum=16,
                maximum=4096,
                description="Mini-batch size.",
            ),
        ),
    ),
    ModelBackend.TRANSFORMER: BackendSpec(
        backend_value=ModelBackend.TRANSFORMER.value,
        label="Transformer",
        hyperparameters=(
            HyperparamSpec(
                "d_model",
                HyperparamType.INT,
                64,
                minimum=8,
                maximum=512,
                description="Token embedding dimension.",
            ),
            HyperparamSpec(
                "n_heads",
                HyperparamType.INT,
                4,
                minimum=1,
                maximum=16,
                description="Number of attention heads.",
            ),
            HyperparamSpec(
                "n_layers",
                HyperparamType.INT,
                2,
                minimum=1,
                maximum=8,
                description="Number of transformer-encoder layers.",
            ),
            HyperparamSpec(
                "dropout",
                HyperparamType.FLOAT,
                0.1,
                minimum=0.0,
                maximum=0.9,
                description="Dropout probability inside encoder layers.",
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                1e-3,
                minimum=1e-5,
                maximum=1e-1,
                description="Adam learning rate.",
            ),
        ),
    ),
    ModelBackend.XGBOOST: BackendSpec(
        backend_value=ModelBackend.XGBOOST.value,
        label="XGBoost",
        hyperparameters=(
            HyperparamSpec(
                "max_depth",
                HyperparamType.INT,
                6,
                minimum=2,
                maximum=12,
                description="Max tree depth.",
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                0.05,
                minimum=0.001,
                maximum=0.3,
                description="Boosting step size (eta).",
            ),
            HyperparamSpec(
                "subsample",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of rows sampled per tree.",
                aliases=("bagging_fraction",),
            ),
            HyperparamSpec(
                "colsample_bytree",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of features sampled per tree.",
                aliases=("feature_fraction",),
            ),
            HyperparamSpec(
                "reg_lambda",
                HyperparamType.FLOAT,
                1.0,
                minimum=0.0,
                maximum=10.0,
                description="L2 regularization on leaf weights.",
                aliases=("lambda_l2",),
            ),
            HyperparamSpec(
                "num_boost_round",
                HyperparamType.INT,
                100,
                minimum=10,
                maximum=2000,
                description="Max boosting rounds.",
                aliases=("n_estimators",),
            ),
            HyperparamSpec(
                "early_stopping_rounds",
                HyperparamType.INT,
                20,
                minimum=1,
                maximum=200,
                description="Early stopping patience.",
            ),
        ),
    ),
    ModelBackend.TRA: BackendSpec(
        backend_value=ModelBackend.TRA.value,
        label="TRA (Temporal Routing Adaptor)",
        hyperparameters=(
            HyperparamSpec(
                "n_heads",
                HyperparamType.INT,
                3,
                minimum=2,
                maximum=5,
                description="Number of independent regime-specialized head predictors (K).",
            ),
            HyperparamSpec(
                "router_entropy_weight",
                HyperparamType.FLOAT,
                0.01,
                minimum=0.0,
                maximum=1.0,
                description=(
                    "Weight of the router-entropy penalty; encourages peaked, specialized "
                    "routing over a diffuse blend across heads."
                ),
            ),
            HyperparamSpec(
                "dropout",
                HyperparamType.FLOAT,
                0.5,
                minimum=0.0,
                maximum=0.9,
                description="Dropout probability inside each head MLP.",
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                1e-3,
                minimum=1e-5,
                maximum=1e-1,
                description="Adam learning rate.",
            ),
            HyperparamSpec(
                "epochs",
                HyperparamType.INT,
                100,
                minimum=1,
                maximum=1000,
                description="Max training epochs (early stopping may end sooner).",
            ),
            HyperparamSpec(
                "batch_size",
                HyperparamType.INT,
                512,
                minimum=16,
                maximum=4096,
                description="Mini-batch size.",
            ),
        ),
    ),
    ModelBackend.DOUBLE_ENSEMBLE: BackendSpec(
        backend_value=ModelBackend.DOUBLE_ENSEMBLE.value,
        label="DoubleEnsemble",
        hyperparameters=(
            HyperparamSpec(
                "n_rounds",
                HyperparamType.INT,
                4,
                minimum=2,
                maximum=8,
                description="Number of sequential reweighted LightGBM sub-models.",
            ),
            HyperparamSpec(
                "reweight_strength",
                HyperparamType.FLOAT,
                0.5,
                minimum=0.0,
                maximum=5.0,
                description=(
                    "How aggressively confident-miss samples (high residual, low "
                    "cross-model variance) are down-weighted between rounds."
                ),
            ),
            HyperparamSpec(
                "feature_prune_fraction",
                HyperparamType.FLOAT,
                0.0,
                minimum=0.0,
                maximum=0.5,
                description=(
                    "Fraction of lowest-importance features dropped per round "
                    "(off by default; a secondary mechanism relative to reweighting)."
                ),
            ),
            HyperparamSpec(
                "num_boost_round",
                HyperparamType.INT,
                200,
                minimum=10,
                maximum=2000,
                description="Max boosting rounds per sub-model.",
                aliases=("n_estimators",),
            ),
            HyperparamSpec(
                "early_stopping_rounds",
                HyperparamType.INT,
                20,
                minimum=1,
                maximum=200,
                description="Early stopping patience per sub-model.",
            ),
            HyperparamSpec(
                "num_leaves",
                HyperparamType.INT,
                31,
                minimum=4,
                maximum=255,
                description="Max leaves per tree in each LightGBM sub-model.",
            ),
            HyperparamSpec(
                "feature_fraction",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of features sampled per tree in each sub-model.",
                aliases=("colsample_bytree",),
            ),
            HyperparamSpec(
                "bagging_fraction",
                HyperparamType.FLOAT,
                0.8,
                minimum=0.1,
                maximum=1.0,
                description="Fraction of rows sampled per iteration in each sub-model.",
                aliases=("subsample",),
            ),
            HyperparamSpec(
                "learning_rate",
                HyperparamType.FLOAT,
                0.05,
                minimum=0.001,
                maximum=0.3,
                description="Boosting step size in each sub-model.",
            ),
        ),
    ),
}

_BACKEND_FACTORIES: dict[ModelBackend, Callable[[dict], PredictionModel]] = {
    ModelBackend.LIGHTGBM: _create_lightgbm,
    ModelBackend.MLP: _create_mlp,
    ModelBackend.TRANSFORMER: _create_transformer,
    ModelBackend.XGBOOST: _create_xgboost,
    ModelBackend.TRA: _create_tra,
    ModelBackend.DOUBLE_ENSEMBLE: _create_double_ensemble,
}

# Invariant: every backend has both a spec and a factory. Enforced at import so a
# half-registered backend fails loud immediately rather than at training time.
assert set(_BACKEND_SPECS) == set(ModelBackend), "Every ModelBackend must have a BackendSpec"
assert set(_BACKEND_FACTORIES) == set(ModelBackend), "Every ModelBackend must have a factory"


def create_backend(
    backend: ModelBackend | str,
    params: dict | None = None,
) -> PredictionModel:
    """Instantiate the ``PredictionModel`` for ``backend``.

    Raises:
        ValueError: if ``backend`` is not a registered backend (error names valid set).
    """
    resolved = ModelBackend.resolve(backend)
    factory = _BACKEND_FACTORIES[resolved]
    return factory(params or {})


def get_backend_spec(backend: ModelBackend | str) -> BackendSpec:
    """Return the spec of ``backend`` (raises ValueError naming the valid set)."""
    return _BACKEND_SPECS[ModelBackend.resolve(backend)]


def available_backends() -> list[BackendSpec]:
    """Return the specs of all registered backends, ordered by backend value."""
    return [_BACKEND_SPECS[b] for b in sorted(ModelBackend, key=lambda b: b.value)]
