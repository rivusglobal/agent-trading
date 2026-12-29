"""Model defaults that readers need without loading a model library."""

from __future__ import annotations

DEFAULT_XGB_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbosity": 0,
}

DEFAULT_EARLY_STOPPING_ROUNDS = 20
