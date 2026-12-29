"""Small value types and enums of ``rivus.core.research.ml.models``."""

from __future__ import annotations

from enum import StrEnum


class ModelBackend(StrEnum):
    """Registered ML model architectures."""

    LIGHTGBM = "lightgbm"
    MLP = "mlp"
    TRANSFORMER = "transformer"
    XGBOOST = "xgboost"
    TRA = "tra"
    DOUBLE_ENSEMBLE = "double_ensemble"

    @classmethod
    def resolve(cls, value: "ModelBackend | str") -> "ModelBackend":
        """Coerce a value to a ``ModelBackend``, failing loud on unknown input.

        Raises:
            ValueError: if ``value`` is not a registered backend. The error names
                the full valid set so the caller can correct the request.
        """
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(sorted(b.value for b in cls))
            raise ValueError(f"Unknown model backend {value!r}. Valid backends: {valid}.") from exc


# Backends with a passing end-to-end walk-forward test (MLTrainer -> FoldTrainer ->
# ModelStore -> diagnostics). Single source of truth shared by both maturity gates
# (rivus/entry/api/server.py's launch_ml_train 400 gate and MLTrainer.__init__'s
# NotImplementedError gate) so they can never drift out of sync — a cross-check
# test asserts both import this exact object.
# TRA is not launchable: it needs torch, which no deployed image installs, so every
# fold fails and the job ends in FoldSkipLimitError after the full label/feature build.
E2E_TESTED_MODEL_BACKENDS: frozenset[ModelBackend] = frozenset(
    {ModelBackend.LIGHTGBM, ModelBackend.XGBOOST, ModelBackend.DOUBLE_ENSEMBLE}
)
