"""An ml_score variant must rebalance at its model's label horizon.

A variant whose cadence differs from the horizon its model was fit on trades a
forecast the model never claimed to predict, so it is refused (naming variant, model
and remedy), never run off-horizon. The horizon is read only from records of the
training run itself, never from the worldview, whose horizon may differ.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.block_field import require_mapping, stored_list
from rivus.core.research.ml.constant import (
    MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS,
    MODEL_METADATA_FIELD_LABEL_HORIZON_BARS,
    MODEL_METADATA_FIELD_TRAINING_JOB_ID,
)

RETRAIN_REMEDY = (
    "retrain the model and re-register the variant via create-from-ml-model, or delete the variant."
)

# A loader for a finished ML job's persisted trainer config (None when it is gone).
TrainingConfigLoader = Callable[[str], Optional[Mapping[str, Any]]]


class StaleMlVariantError(ValueError):
    """An ml_score variant cannot score: off-horizon cadence or an unusable model."""


def require_rebalance_at_label_horizon(
    *,
    rebalance_bars: int,
    label_horizon_bars: int,
    horizon_source: str,
    model_version: str,
    variant: Optional[str],
) -> None:
    """Raise :class:`StaleMlVariantError` unless ``rebalance_bars`` equals the horizon."""
    if rebalance_bars == label_horizon_bars:
        return
    who = f"ml_score variant {variant!r}" if variant else "this ml_score strategy"
    raise StaleMlVariantError(
        f"{who} rebalances every {rebalance_bars} bars but model {model_version!r} was "
        f"trained on a {label_horizon_bars}-bar label horizon ({horizon_source}). Remedy: "
        f"set the variant's rebalance_bars to {label_horizon_bars}, or {RETRAIN_REMEDY}"
    )


def _trainer_config_horizon(config: Mapping[str, Any]) -> Optional[int]:
    """The horizon the trainer resolved from its config (``MLTrainer.__init__``)."""
    if config.get("multi_targets"):
        return int(config["multi_targets"][0]["horizon_bars"])
    if "label_horizon_bars" in config:
        return int(config["label_horizon_bars"])
    if "target_spec" in config:
        return int(config["target_spec"]["horizon_bars"])
    return None


def model_label_horizon(
    model_version: str,
    model_metadata: Mapping[str, object],
    load_training_config: TrainingConfigLoader,
) -> tuple[int, str]:
    """``(horizon_bars, where it was read)`` for the booster ml_score scores."""
    recorded = model_metadata.get(MODEL_METADATA_FIELD_LABEL_HORIZON_BARS)
    if recorded is not None:
        return to_int(recorded), "recorded in the model's metadata"
    heads = stored_list(model_metadata.get("heads") or [])
    if model_metadata.get("multi_head") and heads:
        first = require_mapping(heads[0], "heads")
        if "horizon_bars" in first:
            return to_int(first["horizon_bars"]), "the model's first head, which ml_score scores"
    job_id = model_metadata.get(MODEL_METADATA_FIELD_TRAINING_JOB_ID)
    if job_id:
        config = load_training_config(str(job_id))
        horizon = _trainer_config_horizon(config) if config is not None else None
        if horizon is not None:
            return horizon, f"training job {job_id!r}'s trainer config"
    raise StaleMlVariantError(
        f"model {model_version!r} records no label horizon and no training job config "
        "that states one, so an ml_score cadence cannot be checked against it. Remedy: "
        + RETRAIN_REMEDY
    )


def require_ml_variant_current(
    *,
    variant: str,
    rebalance_bars: Optional[int],
    model_version: str,
    model_metadata: Mapping[str, object],
    load_training_config: TrainingConfigLoader,
) -> None:
    """Refuse a variant whose model cannot score or whose cadence is off its horizon."""
    if rebalance_bars is None:
        raise StaleMlVariantError(
            f"ml_score variant {variant!r} (model {model_version!r}) carries no "
            "rebalance_bars. Remedy: " + RETRAIN_REMEDY
        )
    if MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS not in model_metadata:
        raise StaleMlVariantError(
            f"ml_score variant {variant!r} uses model {model_version!r}, trained before "
            f"2026-08-02 without {MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS!r}; it cannot "
            "score. Remedy: " + RETRAIN_REMEDY
        )
    try:
        horizon, source = model_label_horizon(model_version, model_metadata, load_training_config)
    except StaleMlVariantError as exc:
        raise StaleMlVariantError(f"ml_score variant {variant!r}: {exc}") from exc
    require_rebalance_at_label_horizon(
        rebalance_bars=rebalance_bars,
        label_horizon_bars=horizon,
        horizon_source=source,
        model_version=model_version,
        variant=variant,
    )
