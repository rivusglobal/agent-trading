"""Gold-standard ML campaign preprocess / model knobs.

Without cross-sectional rank and MedMAD, ``raw_ohlcv`` jobs train on absolute prices
and trees split on price level, not relative signal (a measured CSM case: val_ic
0.0855 with ``cs_rank_normalize_features`` vs 0.0418 without).

``fill_omitted_preprocess_knobs`` applies only when a key is absent (an explicit
``False`` / ``"none"`` wins: a measured ablation). The ML DAG loop 1 is a normal LLM
``propose_experiment`` turn; the prompt suggests these knobs but does not force them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from rivus.core.research.ml.training_kinds import (
    FeatureNormalizationKind,
    SampleScalingKind,
    SampleWeightingKind,
)


@dataclass(frozen=True)
class MlCampaignPreprocessBaseline:
    """Preprocess + simplified LightGBM contract for ML campaign loop 1.

    Distinct from trainer constructor defaults (which remain ``feature_normalization
    = none`` / ``cs_rank_normalize_features = False`` / ``sample_scaling = none``
    for non-campaign training). Campaign experiments must opt out of this
    contract explicitly.
    """

    cs_rank_normalize_features: bool = True
    feature_normalization: str = FeatureNormalizationKind.MEDMAD.value
    feature_normalization_clip: float = 3.0
    sample_scaling: str = SampleScalingKind.AUTO.value
    sample_weighting: str = SampleWeightingKind.EQUAL.value
    label_type: str = "cs_rank"
    n_seeds: int = 3
    lgb_n_estimators: int = 80
    lgb_learning_rate: float = 0.05
    lgb_max_depth: int = 4
    lgb_num_leaves: int = 15
    lgb_feature_fraction: float = 0.7
    lgb_bagging_fraction: float = 0.8
    lgb_lambda_l1: float = 0.0
    lgb_lambda_l2: float = 1.0
    model_backend: str = "lightgbm"
    feature_lookback_bars: int = 1
    feature_sources: tuple[str, ...] = ("raw_ohlcv",)


ML_CAMPAIGN_PREPROCESS_BASELINE = MlCampaignPreprocessBaseline()

# Filled on experiment launch only when the caller omitted the key.
_PREPROCESS_FILL_KEYS: tuple[str, ...] = (
    "cs_rank_normalize_features",
    "feature_normalization",
    "feature_normalization_clip",
    "sample_scaling",
    "sample_weighting",
)


def fill_omitted_preprocess_knobs(params: Mapping[str, object]) -> dict[str, object]:
    """Copy ``params`` and fill missing preprocess knobs from the campaign baseline."""
    baseline = ML_CAMPAIGN_PREPROCESS_BASELINE
    out = dict(params)
    for key in _PREPROCESS_FILL_KEYS:
        if key not in out or out[key] is None:
            out[key] = getattr(baseline, key)
    return out
