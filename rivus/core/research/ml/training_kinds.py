"""Closed sets an ML training config selects from (source, normalisation, scaling, weighting)."""

from enum import StrEnum


class FeatureSourceKind(StrEnum):
    """Where an ML training-matrix column comes from. The single definition (do not duplicate
    the allowlist); it lives here so worldview CRUD can validate without importing the ML
    stack.
    """

    ALPHA_POOL = "alpha_pool"
    RAW_OHLCV = "raw_ohlcv"


class FeatureNormalizationKind(StrEnum):
    """Per-instrument time-series feature preprocessing before CS-rank normalize.

    ``cs_rank`` is intentionally not a member: CS-rank features are
    ``cs_rank_normalize_features=True`` and a CS-rank label is ``label_type``. Lives here
    so the API validates it without importing LightGBM.
    """

    NONE = "none"
    MEDMAD = "medmad"


class SampleScalingKind(StrEnum):
    """Per-column sample-matrix scaling after tensor assembly (and after FS).

    ``auto`` drops constants, z-scores near-normal columns and MedMAD-scales the rest. The
    trainer constructor defaults to ``none``.
    """

    NONE = "none"
    MEDMAD = "medmad"
    ZSCORE = "zscore"
    AUTO = "auto"


class SampleWeightingKind(StrEnum):
    """How walk-forward training weights each sample row."""

    EQUAL = "equal"
    SQRT_VOLUME = "sqrt_volume"
    LOG_VOLUME = "log_volume"
    FILL_PROPORTION = "fill_proportion"
