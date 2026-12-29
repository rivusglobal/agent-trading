"""Validation and resolution of a training request's ``arch_params``.

The allowlist is the backend's own ``BackendSpec.hyperparameters`` (names, ranges and
cross-library ``aliases``, e.g. ``reg_lambda`` for LightGBM's ``lambda_l2``). Unknown keys,
duplicate spellings of one knob and out-of-range values raise; nothing is ignored.
"""

from __future__ import annotations

import math
from typing import Mapping

from rivus.core.research.ml.models.backend_registry import get_backend_spec
from rivus.core.research.ml.models.backend_spec import HyperparamSpec, HyperparamType
from rivus.core.research.ml.models.types import ModelBackend

# Spec names the trainer keeps in its shared LightGBM-shaped ``_hyperparams`` dict
# (-> that dict's key); every other spec name goes straight to the backend's own params.
SHARED_HYPERPARAM_KEYS: dict[str, str] = {
    "num_boost_round": "n_estimators",
    "learning_rate": "learning_rate",
    "max_depth": "max_depth",
    "num_leaves": "num_leaves",
    "feature_fraction": "feature_fraction",
    "bagging_fraction": "bagging_fraction",
    "lambda_l1": "lambda_l1",
    "lambda_l2": "lambda_l2",
    "min_child_samples": "min_child_samples",
}


def _coerce(spec: HyperparamSpec, key: str, value: object) -> int | float:
    if type(value) is int:
        numeric: int | float = value
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"arch_params[{key!r}] must be finite, got {value!r}")
        numeric = value
    else:
        raise TypeError(f"arch_params[{key!r}] must be a number, got {value!r}")
    if spec.param_type is HyperparamType.INT:
        if int(numeric) != numeric:
            raise ValueError(f"arch_params[{key!r}] must be an integer, got {value!r}")
        numeric = int(numeric)
    else:
        numeric = float(numeric)
    if spec.minimum is not None and numeric < spec.minimum:
        raise ValueError(f"arch_params[{key!r}]={numeric!r} is below the minimum {spec.minimum}")
    if spec.maximum is not None and numeric > spec.maximum:
        raise ValueError(f"arch_params[{key!r}]={numeric!r} is above the maximum {spec.maximum}")
    return numeric


def resolve_arch_params(
    backend: ModelBackend | str, arch_params: Mapping[str, object] | None
) -> dict[str, int | float]:
    """Return ``arch_params`` keyed by the backend's canonical spec names, validated."""
    if not arch_params:
        return {}
    resolved_backend = ModelBackend.resolve(backend)
    specs = get_backend_spec(resolved_backend).hyperparameters
    by_spelling = {name: spec for spec in specs for name in (spec.name, *spec.aliases)}
    resolved: dict[str, int | float] = {}
    for key, value in arch_params.items():
        spec = by_spelling.get(key)
        if spec is None:
            raise ValueError(
                f"Unknown arch_params key {key!r} for model_backend={resolved_backend.value!r}. "
                f"Allowed keys: {sorted(by_spelling)}."
            )
        if spec.name in resolved:
            raise ValueError(
                f"arch_params gives {spec.name!r} twice (spellings {[spec.name, *spec.aliases]})"
            )
        resolved[spec.name] = _coerce(spec, key, value)
    return resolved
