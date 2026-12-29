"""The hyperparameter dicts that feed ``compute_model_version_hash``.

One function per training path, called by the trainer itself, so a test that builds the dict
here guards the dict the trainer really hashes. Run-identity metadata (the launch
``display_name``, the training job id) must not enter these dicts, except ``_training_run_id``.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Final, Mapping, Sequence

if TYPE_CHECKING:
    from rivus.core.research.ml.trainer import MLTrainer


_LABEL_VERSION_KEYS: Final[Mapping[str, str]] = {
    "cs_rank": "cs_rank_v2",
    "residual_cs_rank": "residual_cs_rank_v3",
}
_CS_RANK_FEATURE_RULE: Final[str] = "average_ties"


def label_version_key(label_type: str) -> str:
    """The label type as hashed into ``model_version``: it changes when the label's values do."""
    return _LABEL_VERSION_KEYS.get(label_type) or label_type


def feature_order_fingerprint(feature_names: Sequence[str]) -> str:
    """Hash of the training-matrix column names IN ORDER.

    Mixed into ``model_version`` so a cached booster is only ever reused by a run whose matrix
    has exactly the same columns in exactly the same order. The feature-source hash
    (``_spec_hash``) sorts ``alpha_signal_ids``, but the alpha-pool columns come out in
    IC-descending order (data-dependent) and a skipped alpha narrows the matrix without
    changing the ids, so the source hash alone does not pin the column layout.
    """
    payload = "\x1f".join(str(n) for n in feature_names)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def fold_hash_hyperparams(t: "MLTrainer", feature_names: Sequence[str]) -> dict:
    """Hash inputs of the single-head fold-training path."""

    hash_hp = {
        **t._hyperparams,
        "_model_backend": t._model_backend.value,
        "_sample_weighting": t._sample_weighting,
        "_label_horizon": t._label_horizon,
        "_fs_top_k": t._fs_top_k,
        "_cs_rank": t._cs_rank_normalize_features and _CS_RANK_FEATURE_RULE,
        "_feat_norm": t._feature_normalization,
        "_feat_norm_clip": t._feature_normalization_clip,
        "_sample_scaling": t._sample_scaling,
    }
    hash_hp.update({f"_arch_{k}": v for k, v in t._arch_params.items()})
    if t._n_seeds > 1:
        hash_hp["_n_seeds"] = t._n_seeds
    if t._sample_weighting == "fill_proportion":
        hash_hp["_fill_edge_bps"] = t._fill_edge_bps
    if t._train_window_months is not None:
        hash_hp["_train_window_months"] = t._train_window_months
    # Pin the exact column layout: a cached booster is reused only by a matrix with the
    # same columns in the same order (see feature_order_fingerprint).
    hash_hp["_feature_order"] = feature_order_fingerprint(feature_names)
    hash_hp["_training_run_id"] = t._training_run_id
    return hash_hp


def multi_head_hash_hyperparams(t: "MLTrainer", feature_names: Sequence[str]) -> dict:
    """Hash inputs of the multi-head training path."""

    mt_hash_hp = {
        **t._hyperparams,
        "_model_backend": t._model_backend.value,
        "_sample_weighting": t._sample_weighting,
        "_sample_scaling": t._sample_scaling,
    }
    mt_hash_hp.update({f"_arch_{k}": v for k, v in t._arch_params.items()})
    if t._cs_rank_normalize_features:
        mt_hash_hp["_cs_rank"] = _CS_RANK_FEATURE_RULE
    if t._sample_weighting == "fill_proportion":
        mt_hash_hp["_fill_edge_bps"] = t._fill_edge_bps
    if t._train_window_months is not None:
        mt_hash_hp["_train_window_months"] = t._train_window_months
    mt_hash_hp["_feature_order"] = feature_order_fingerprint(feature_names)
    mt_hash_hp["_training_run_id"] = t._training_run_id
    return mt_hash_hp
