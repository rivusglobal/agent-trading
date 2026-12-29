"""MLTrainer — walk-forward LightGBM training from FeatureStore."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Final,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
)

import numpy as np
import pandas as pd

from rivus.core.infra.wire_adapter import is_mapping, is_str
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.research.ml.bounded_user_ml_exec import (
    BoundedLimits,
    LabelPrices,
    run_user_label_calculator_bounded,
)
from rivus.core.research.ml.diagnostics import _compute_target_stats
from rivus.core.research.ml.errors import InsufficientDataError
from rivus.core.research.ml.fold.run import FoldFit, FoldTrainRecord, FoldWindow
from rivus.core.research.ml.models.arch_params import SHARED_HYPERPARAM_KEYS, resolve_arch_params
from rivus.core.research.ml.models.types import E2E_TESTED_MODEL_BACKENDS, ModelBackend
from rivus.core.research.ml.target.store import TargetStore
from rivus.core.research.ml.user_source_loader import UserSourceReader, materialize_user_source

if TYPE_CHECKING:
    from rivus.core.research.features.alpha.pool_feature_loader import AlphaPoolFeatureLoader
    from rivus.core.research.ml.diagnostics import FoldDiagnostics
    from rivus.core.research.ml.models.protocol import PredictionModel
    from rivus.core.research.ml.preprocessing import SamplePreprocessor


from rivus.core.market_data.catalog.index_membership import (
    UNIVERSE_MEMBERSHIP_KEY,
    UNIVERSE_MEMBERSHIP_VERSION_KEY,
    MembershipSchedule,
)
from rivus.core.market_data.paths import get_user_worldview_alpha_pools_path
from rivus.core.research.ml.booster_fit import DEFAULT_BOOSTER_FIT, BoosterFit
from rivus.core.research.ml.constant import (
    MEDMAD_ROLL_CAP,
    MODEL_METADATA_FIELD_DISPLAY_NAME,
    MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS,
    MODEL_METADATA_FIELD_LABEL_HORIZON_BARS,
    MODEL_METADATA_FIELD_PER_DATE_MEMBERSHIP,
    MODEL_METADATA_FIELD_TRAINING_JOB_ID,
)
from rivus.core.research.ml.feature.builder import FeatureBuilder
from rivus.core.research.ml.feature.types import FEATURE_RANK_TIES_FIELD, FeatureRankTies
from rivus.core.research.ml.fold.result_collector import (
    SkippedFold,
    clip_reason,
    collect_fold_results,
    enforce_skip_limits,
    is_below_min_samples,
)
from rivus.core.research.ml.fold.trainer import FoldTrainer
from rivus.core.research.ml.fold.types import FoldInputs
from rivus.core.research.ml.label.embargo import declared_entry_lag_bars
from rivus.core.research.ml.label.store import LabelStore
from rivus.core.research.ml.label.types import _VALID_LABEL_TYPES
from rivus.core.research.ml.model_store import (
    MODEL_METADATA_FIELD_STATUS,
    MODEL_METADATA_FIELD_TRAINING_SAMPLES,
    MODEL_STATUS_COMPLETED,
    ModelSlot,
    ModelStore,
    compute_model_version_hash,
)
from rivus.core.research.ml.multi_head_fold import MultiHeadFold
from rivus.core.research.ml.target.spec import TargetSpec, build_target_spec_from_config
from rivus.core.research.ml.targets.return_calculator import ReturnCalculator
from rivus.core.research.ml.training_bar_source import TrainingBarSource
from rivus.core.research.ml.training_kinds import (
    FeatureNormalizationKind,
    FeatureSourceKind,
    SampleScalingKind,
    SampleWeightingKind,
)
from rivus.core.research.ml.training_panel import TrainingPanel
from rivus.core.research.ml.types import TrainWindowPolicy
from rivus.core.research.ml.version_hash_inputs import (
    label_version_key,
    multi_head_hash_hyperparams,
)
from rivus.core.research.ml.versioning import build_model_version_tag

logger = logging.getLogger(__name__)


def contiguous_completed_fold_prefix(completed: set[int]) -> int | None:
    """Largest ``k`` such that every fold in ``0..k`` is in ``completed``."""
    prefix = -1
    while prefix + 1 in completed:
        prefix += 1
    return None if prefix < 0 else prefix


LGB_PRESETS: dict = {
    "light": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "min_child_samples": 20,
    },
    "mfs_csa": {
        "n_estimators": 2000,
        "learning_rate": 0.1,
        "max_depth": 5,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "min_child_samples": 20,
    },
    "mfs_ccfx": {
        "n_estimators": 2000,
        "learning_rate": 0.01,
        "max_depth": 5,
        "num_leaves": 31,
        "feature_fraction": 0.2,
        "bagging_fraction": 0.9,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "min_child_samples": 20,
    },
}


_VALID_SAMPLE_WEIGHTINGS: frozenset[str] = frozenset(k.value for k in SampleWeightingKind)
_VALID_FEATURE_NORMALIZATIONS: frozenset[str] = frozenset(k.value for k in FeatureNormalizationKind)
_VALID_SAMPLE_SCALINGS: frozenset[str] = frozenset(k.value for k in SampleScalingKind)


def _select_primary_head(heads: List[dict]) -> dict:
    """Return the head with the highest 'weight'."""
    return max(heads, key=lambda h: h["weight"])


# The single deliberate default on the ML feature path — an absent
# `lookbacks` means "current bar only, no history window". Mirrors
# rivus.application.research.worldviews.worldviews._DEFAULT_ML_LOOKBACKS; the worldview layer is
# what resolves
# the field for a launch, this is the trainer-side floor for a direct config.
_DEFAULT_ML_LOOKBACKS: Final[int] = 1


def _validated_feature_set(raw: object) -> frozenset[FeatureSourceKind]:
    """Resolve the required ``feature_set`` config key.

    Non-empty subset of ``FeatureSourceKind``. No default — a config that does
    not say where its features come from does not train.
    """
    if not raw:
        raise ValueError(
            "MLTrainer config missing required key 'feature_set'. Provide a "
            f"non-empty subset of {sorted(k.value for k in FeatureSourceKind)}."
        )
    if isinstance(raw, str) or not isinstance(raw, (list, tuple, set, frozenset)):
        raise TypeError(f"feature_set must be a list of source kinds, got {raw!r}")
    resolved: set[FeatureSourceKind] = set()
    for entry in raw:
        try:
            resolved.add(FeatureSourceKind(entry))
        except ValueError:
            raise ValueError(
                f"Invalid feature_set entry {entry!r}. Valid kinds: "
                f"{sorted(k.value for k in FeatureSourceKind)}."
            ) from None
    return frozenset(resolved)


def _validated_alpha_signal_ids(
    raw: object,
    feature_set: frozenset[FeatureSourceKind],
) -> list[str] | None:
    """Resolve ``alpha_signal_ids`` against the selected sources.

    Required iff ``ALPHA_POOL`` is selected. An EMPTY list is valid and means
    "every currently accepted signal" — deliberately distinct from absent,
    which raises. Set without ``ALPHA_POOL`` selected also raises, so a stale
    signal list cannot silently survive a feature_set change.
    """
    selects_alpha_pool = FeatureSourceKind.ALPHA_POOL in feature_set
    if raw is None:
        if selects_alpha_pool:
            raise ValueError(
                "feature_set selects 'alpha_pool' but config key 'alpha_signal_ids' is "
                "absent. Pass an explicit list, or [] meaning 'every currently "
                "accepted signal for this worldview'."
            )
        return None
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"alpha_signal_ids must be a list, got {raw!r}")
    if not selects_alpha_pool:
        raise ValueError(
            "alpha_signal_ids is set but feature_set does not select 'alpha_pool' "
            f"(got {sorted(k.value for k in feature_set)}). A stale signal list would "
            "otherwise train nothing."
        )
    return list(dict.fromkeys(str(signal_id) for signal_id in raw))


def _feature_source_config_hash(
    *,
    feature_set: frozenset[FeatureSourceKind],
    alpha_signal_ids: list[str] | None,
    instruments: List[str],
    lookbacks: int,
    frequency: str,
) -> str:
    """Deterministic hash of the feature-source selection."""
    payload = json.dumps(
        {
            "feature_set": sorted(kind.value for kind in feature_set),
            "alpha_signal_ids": sorted(alpha_signal_ids or []),
            "instruments": sorted(instruments),
            "lookbacks": lookbacks,
            "frequency": frequency,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def _declared_entry_lag_bars(config: dict) -> int:
    """The label's declared entry lag. Missing on a user label is an error."""
    declared = config.get("entry_lag_bars")
    if declared is None and not config.get("label_source_ref"):
        declared = ReturnCalculator.entry_lag_bars
    return declared_entry_lag_bars(declared)


def _parse_universe_membership(raw: object) -> Optional[MembershipSchedule]:
    if raw is None:
        return None
    if not is_mapping(raw):
        raise TypeError(
            f"MLTrainer config {UNIVERSE_MEMBERSHIP_KEY!r} must be a serialized "
            f"MembershipSchedule mapping, got {type(raw).__name__}"
        )
    return MembershipSchedule.from_config(
        cast(Mapping[str, Sequence[Sequence[Optional[str]]]], raw)
    )


def _parse_universe_index(raw: object) -> Optional[str]:
    if raw is None:
        return None
    if not is_str(raw):
        raise TypeError(
            f"MLTrainer config 'universe_index' must be a string, got {type(raw).__name__}"
        )
    stripped = raw.strip()
    return stripped or None


def _full_common_timestamps(
    feature_dfs: Dict[str, pd.DataFrame],
    training_timestamps: pd.DatetimeIndex,
    universe_membership: Optional[MembershipSchedule] = None,
) -> pd.DatetimeIndex:
    """Timestamp pool across all instruments (covers [feature_start, feature_end])."""
    if universe_membership is not None:
        panel_idx = FeatureBuilder.membership_panel_timestamps(feature_dfs, universe_membership)
        return panel_idx if len(panel_idx) > 0 else training_timestamps
    full_idx: Optional[pd.DatetimeIndex] = None
    for df in feature_dfs.values():
        full_idx = df.index if full_idx is None else full_idx.intersection(df.index)
    if full_idx is not None and len(full_idx) > 0:
        return full_idx.sort_values()
    return training_timestamps


class MLTrainer:
    """Walk-forward LightGBM trainer."""

    STRATEGY_NAME = "ml_csm_v1"

    def __init__(
        self, config: dict, bar_source: TrainingBarSource, source_reader: UserSourceReader
    ) -> None:
        self._config = config
        self._bar_source = bar_source
        self._source_reader = source_reader
        # A training launch owns its artifacts and diagnostics. A platform job keeps its ID
        # across resume; standalone CLI invocations receive a fresh run identity. Config-only
        # hashes used to alias unrelated jobs, silently reusing models and replacing reports.
        self._training_run_id = str(config.get("job_id") or uuid.uuid4().hex)
        # Spine fields (AC-3): user_id + canonical worldview_id are required.
        user_id = config.get("user_id")
        if not user_id:
            raise ValueError(
                "MLTrainer config missing required key 'user_id'. "
                "Provide a user_id string (e.g. 'system' for system-managed training)."
            )
        worldview_id = config.get("worldview_id")
        if not worldview_id:
            raise ValueError(
                "MLTrainer config missing required key 'worldview_id'. "
                "Provide the canonical worldview id (e.g. 'crypto-17-1d')."
            )
        self._user_id: str = str(user_id)
        self._worldview_id: str = str(worldview_id)

        self._instruments: List[str] = config["instruments"]
        self._universe_membership: Optional[MembershipSchedule] = _parse_universe_membership(
            config.get(UNIVERSE_MEMBERSHIP_KEY)
        )
        self._universe_index: Optional[str] = _parse_universe_index(config.get("universe_index"))

        # A user-authored ml_label source ref. Only its
        # hash-verified (source_code, class_name) is held here: this credentialed
        # process never imports or instantiates it, so module-level code,
        # __init__ and calculate() all run in the bounded child
        # (bounded_user_ml_exec). The feature
        # half of this has been removed.
        self._user_target_dfs: Optional[Dict[str, pd.DataFrame]] = None
        self._user_label_source: Optional[Tuple[str, str]] = None
        self._load_user_ml_sources(config)
        self._init_remaining(config)

    def _init_remaining(self, config: dict) -> None:
        """Second half of __init__, after the user label source is materialized."""
        frequency = self._init_feature_source(config)
        self._init_windows(config)
        self._init_retrain_schedule(config)
        self._init_run_options(config, frequency)
        self._init_shared_state()
        self._init_model_backend(config)
        self._init_hyperparams(config)
        self._init_sample_weighting(config)
        self._init_selection_and_accounting(config)
        self._init_label_type(config)
        self._init_heads(config)
        self._init_stores_and_targets(config)
        self._init_alpha_pool(config)
        self._init_normalization(config)

    def _init_feature_source(self, config: dict) -> str:
        """Feature-source selection and its config hash; returns the frequency."""
        # Feature sourcing is option-based. Every training-matrix column
        # is an accepted alpha-pool signal or a raw OHLCV field — no engineered
        # family. No defaults on this path except `lookbacks` (see below).
        self._feature_set: frozenset[FeatureSourceKind] = _validated_feature_set(
            config.get("feature_set")
        )
        self._alpha_signal_ids: list[str] | None = _validated_alpha_signal_ids(
            config.get("alpha_signal_ids"), self._feature_set
        )
        # The ONE default on this path: absent means "current bar only".
        self._lookbacks: int = int(config.get("lookbacks") or _DEFAULT_ML_LOOKBACKS)
        if self._lookbacks < 1:
            raise ValueError(f"lookbacks must be >= 1, got {self._lookbacks}")
        # Derived solely from bar_frequency — `ml_frequency` no longer
        # exists as an independently-settable field, so the two cannot diverge.
        frequency = config.get("bar_frequency")
        if not frequency:
            raise ValueError(
                "MLTrainer config missing required key 'bar_frequency'. It determines "
                "the feature-compute frequency from it; there is no default."
            )
        frequency = str(frequency)
        if config.get("feature_source_refs"):
            raise ValueError(
                "feature_source_refs is no longer supported: a user-authored "
                "AlphaFamily is an engineered-family source. Use feature_set with "
                "alpha_pool and/or raw_ohlcv. label_source_ref is unaffected."
            )
        base_spec_hash = _feature_source_config_hash(
            feature_set=self._feature_set,
            alpha_signal_ids=self._alpha_signal_ids,
            instruments=self._instruments,
            lookbacks=self._lookbacks,
            frequency=frequency,
        )
        if self._universe_membership is not None:
            combined = f"{base_spec_hash}:{self._universe_membership.version}"
            base_spec_hash = hashlib.sha256(combined.encode()).hexdigest()[:8]
        self._spec_hash: str = base_spec_hash
        # Single source of truth for the resolved feature-compute frequency —
        # metadata writers below read this instead of re-deriving from
        # ``self._config`` so they can never disagree with the frequency the
        # spec hash (and thus the actual feature computation) was built from.
        self._feature_spec_frequency: str = frequency
        return frequency

    def _init_windows(self, config: dict) -> None:
        """Feature/training windows, label horizon and retrain interval."""
        self._feature_start: str = config["feature_start"]
        self._feature_end: str = config["feature_end"]
        self._training_start: str = config["training_start"]
        self._training_end: str = config["training_end"]
        # label_horizon_bars may come from target_spec.horizon_bars when target_spec is present
        if "label_horizon_bars" in config:
            self._label_horizon: int = config["label_horizon_bars"]
        elif "target_spec" in config:
            self._label_horizon = config["target_spec"]["horizon_bars"]
        else:
            raise ValueError("Config must have 'label_horizon_bars' or 'target_spec'")
        self.entry_lag_bars: int = _declared_entry_lag_bars(config)
        self._retrain_interval: int = config["retrain_interval_bars"]
        resume_raw = config.get("ml_resume_after_fold_index")
        self._resume_after_fold_index: int | None = (
            int(resume_raw) if resume_raw is not None else None
        )

    def _init_retrain_schedule(self, config: dict) -> None:
        """Retrain schedule and train-window policy."""
        self._retrain_schedule: str = config.get("retrain_schedule", "bars")
        if self._retrain_schedule not in {"bars", "monthly"}:
            raise ValueError(
                f"Unknown retrain_schedule={self._retrain_schedule!r}. Valid: ['bars', 'monthly']"
            )
        self._retrain_month_day: int = int(config.get("retrain_month_day", 1))
        if self._retrain_month_day < 1 or self._retrain_month_day > 28:
            raise ValueError(
                "retrain_month_day must be between 1 and 28 to avoid short-month skips."
            )
        self._retrain_every_months: int = int(config.get("retrain_every_months", 1))
        if self._retrain_every_months < 1 or 12 % self._retrain_every_months != 0:
            raise ValueError(
                "retrain_every_months must divide 12 (1, 2, 3, 4, 6 or 12) so calendar "
                f"anchors stay evenly spaced. Got {self._retrain_every_months}."
            )
        self._train_window_policy: TrainWindowPolicy = TrainWindowPolicy(
            config.get("train_window_policy", TrainWindowPolicy.EXPANDING)
        )
        self._train_window_months: Optional[int] = None
        if self._train_window_policy is TrainWindowPolicy.TRAILING:
            if "train_window_months" not in config:
                raise ValueError("train_window_policy='trailing' requires train_window_months.")
            self._train_window_months = int(config["train_window_months"])
            if self._train_window_months < 1:
                raise ValueError("train_window_months must be >= 1.")

    def _init_run_options(self, config: dict, frequency: str) -> None:
        """Bar frequency, bar-fetch policy and sample floor."""
        # Validated non-empty above — the feature-source hash is built
        # from it, so a default here would silently disagree with the hash.
        self._bar_frequency: str = frequency
        # Rivus can opt in to hydrating missing bars from public market-data
        # clients before training. Default remains cache-only for reproducible
        # offline research/tests.
        self._allow_bar_fetch_on_cache_miss: bool = bool(
            config.get("allow_bar_fetch_on_cache_miss", False)
        )
        self._require_validation_metrics: bool = bool(
            config.get("require_validation_metrics", False)
        )
        self._model_version_prefix: str = str(config.get("model_version_prefix", "lgb"))
        self._min_train_samples: int = config["min_train_samples"]

    def _init_shared_state(self) -> None:
        """Run state shared with the fold worker threads."""
        # Target (label) distribution stats for the DiagnosticsReport. Each fold
        # worker offers its window's label vector and the widest one wins (the
        # full training set for an expanding window, the largest single window
        # for a trailing one). Guarded by a lock because folds train on a
        # ThreadPoolExecutor.
        self._target_stats: Optional[Tuple[float, ...]] = None
        self._target_stats_n: int = 0
        self._max_fold_rows_seen: int = 0
        self._target_stats_lock = threading.Lock()
        # Folds that reused a model saved by an earlier run instead of training one:
        # (fold_idx, model_version, reused_from_job). Appended from fold workers.
        self._model_cache_hits: List[Tuple[int, str, Optional[str]]] = []
        self._model_cache_hits_lock = threading.Lock()

    def _init_model_backend(self, config: dict) -> None:
        """Resolve the model backend through the registry."""
        # Model backend (the generalized backend registry). This makes
        # config["model_backend"] load-bearing: it is resolved through the
        # ModelBackend registry (single source of truth, fails loud on an unknown
        # value) and gates which training path runs. The walk-forward pipeline
        # persists artifacts through ModelStore's PredictionModel dispatch and
        # FoldTrainer's create_backend(...).fit() call — but only backends with a
        # passing end-to-end walk-forward test are exposed here; everything else
        # (including MLP/TRANSFORMER) still fails loud naming the valid set.

        raw_backend = config.get("model_backend")
        self._model_backend: ModelBackend = (
            ModelBackend.resolve(raw_backend) if raw_backend else ModelBackend.LIGHTGBM
        )
        if self._model_backend not in E2E_TESTED_MODEL_BACKENDS:
            raise NotImplementedError(
                f"model_backend={self._model_backend.value!r} is registered but has no "
                "passing end-to-end walk-forward test yet. Supported backends: "
                f"{', '.join(sorted(b.value for b in E2E_TESTED_MODEL_BACKENDS))}."
            )

    def _init_hyperparams(self, config: dict) -> None:
        """LGB hyperparams: preset-based with per-field overrides."""
        # LGB hyperparams — preset-based with per-field overrides
        preset = config.get("lgb_preset", "light")
        if preset not in LGB_PRESETS:
            raise ValueError(f"Unknown lgb_preset={preset!r}. Valid presets: {sorted(LGB_PRESETS)}")
        self._lgb_preset = preset
        self._hyperparams: dict = dict(LGB_PRESETS[preset])
        _overrides = {
            "n_estimators": config.get("lgb_n_estimators"),
            "learning_rate": config.get("lgb_learning_rate"),
            "max_depth": config.get("lgb_max_depth"),
            "num_leaves": config.get("lgb_num_leaves"),
            "feature_fraction": config.get("lgb_feature_fraction"),
            "bagging_fraction": config.get("lgb_bagging_fraction"),
            "lambda_l1": config.get("lgb_lambda_l1"),
            "lambda_l2": config.get("lgb_lambda_l2"),
            "min_child_samples": config.get("lgb_min_child_samples"),
            # Extended LGB params (silently ignored before this fix)
            "boosting_type": config.get("lgb_boosting_type"),
            "extra_trees": config.get("lgb_extra_trees"),
            "feature_fraction_bynode": config.get("lgb_feature_fraction_bynode"),
            "path_smooth": config.get("lgb_path_smooth"),
            "min_split_gain": config.get("lgb_min_split_gain"),
            "max_bin": config.get("lgb_max_bin"),
            "min_data_in_bin": config.get("lgb_min_data_in_bin"),
            "drop_rate": config.get("lgb_drop_rate"),
            "skip_drop": config.get("lgb_skip_drop"),
            "top_rate": config.get("lgb_top_rate"),
            "other_rate": config.get("lgb_other_rate"),
        }
        for key, val in _overrides.items():
            if val is not None:
                self._hyperparams[key] = val
        # arch_params win over the lgb_* knobs and the preset; validated against the backend.
        self._arch_params: dict = resolve_arch_params(
            self._model_backend, config.get("arch_params")
        )
        for key, val in self._arch_params.items():
            if key in SHARED_HYPERPARAM_KEYS:
                self._hyperparams[SHARED_HYPERPARAM_KEYS[key]] = val
        self._arch_direct_params: dict = {
            k: v for k, v in self._arch_params.items() if k not in SHARED_HYPERPARAM_KEYS
        }

    def _init_sample_weighting(self, config: dict) -> None:
        """Sample weighting and the fill-proportion edge."""
        # Sample weighting (optional — volume-based or fill-proportion training emphasis)
        self._sample_weighting: str = config.get("sample_weighting", "equal")
        if self._sample_weighting not in _VALID_SAMPLE_WEIGHTINGS:
            raise ValueError(
                f"Unknown sample_weighting={self._sample_weighting!r}. "
                f"Valid: {sorted(_VALID_SAMPLE_WEIGHTINGS)}"
            )

        # Fill-proportion edge (bps). Sample weight = how much of bar range fell on
        # executable side of a hypothetical limit price set `fill_edge_bps` from close.
        # Default kept for hash logic, but only parsed/validated when actually used.
        self._fill_edge_bps: int = 5
        if self._sample_weighting == "fill_proportion":
            self._fill_edge_bps = int(config.get("fill_proportion_edge_bps", 5))
            if self._fill_edge_bps <= 0:
                raise ValueError(
                    f"fill_proportion_edge_bps must be a positive integer, "
                    f"got {self._fill_edge_bps!r}."
                )

    def _init_selection_and_accounting(self, config: dict) -> None:
        """Seeds, feature selection and fold accounting."""
        # Seed averaging (optional — train K boosters with different seeds)
        self._n_seeds: int = config.get("n_seeds", 1)

        # Feature selection (optional — two-stage LGB feature pruning)
        self._fs_enabled: bool = config.get("feature_selection_enabled", False)
        self._fs_top_k: int = config.get("feature_selection_top_k", 50)
        self._fs_iterations: int = config.get("feature_selection_iterations", 50)
        self._selected_indices: Optional[List[int]] = None

        # Instruments dropped from this run for insufficient training-window
        # coverage. Assigned by _train_single_head / _train_multi_head right
        # after the coverage partition, then read (read-only) by FoldTrainer
        # when stamping saved-model metadata — same pre-computed-before-the-
        # parallel-loop pattern as _selected_indices above.
        self._dropped_instruments_for_coverage: List[str] = []
        self._skipped_folds: List[SkippedFold] = []
        # Walk-forward fold accounting for this run (single-head). Every scheduled fold is
        # exactly one of: completed (reached the fold metrics), skipped (training raised;
        # gated by the skip cap), or without metrics (ran without failing but fed no metrics:
        # below min_train_samples, or no diagnostics, e.g. the booster failed to load).
        # None when no fold pass ran (multi-head, or before train).
        self._n_folds_scheduled: Optional[int] = None
        self._n_folds_completed: Optional[int] = None
        self._folds_without_metrics: List[SkippedFold] = []
        # fold_index -> why that fold fed no metrics, noted by FoldTrainer (worker threads).
        self._fold_no_metrics_notes: Dict[int, str] = {}

    def _init_label_type(self, config: dict) -> None:
        """Label type."""
        self._label_type: str = config.get("label_type", "raw_return")
        if self._label_type not in _VALID_LABEL_TYPES:
            raise ValueError(
                f"Invalid label_type={self._label_type!r}. "
                f"Must be one of {sorted(_VALID_LABEL_TYPES)}."
            )

    def _init_heads(self, config: dict) -> None:
        """Multi-head configuration."""
        # Multi-head configuration (optional — AC1)
        raw_heads = config.get("multi_targets")
        if raw_heads is not None:
            self._multi_head = True
            self._heads: List[dict] = []
            for h in raw_heads:
                lt = h["label_type"]
                if lt not in _VALID_LABEL_TYPES:
                    raise ValueError(
                        f"Invalid label_type={lt!r} in multi_targets head '{h['name']}'. "
                        f"Must be one of {sorted(_VALID_LABEL_TYPES)}."
                    )
                self._heads.append(
                    {
                        "name": str(h["name"]),
                        "label_type": lt,
                        "horizon_bars": int(h["horizon_bars"]),
                        "weight": float(h["weight"]),
                    }
                )
            # Override label_horizon to max across heads (for fold usable_end computation)
            self._label_horizon = max(h["horizon_bars"] for h in self._heads)
        else:
            self._multi_head = False
            self._heads = []

    def _init_stores_and_targets(self, config: dict) -> None:
        """Model/label/target stores and the target spec."""
        # Optional test-injection roots/backends (underscore-prefixed keys).
        # No FeatureStore/AlphaStore — features are loaded from the
        # alpha pool and raw bars, never from an engineered-feature cache.
        model_backend = config.get("_model_store_backend")

        self._model_store = ModelStore(
            user_id=self._user_id,
            worldview_id=self._worldview_id,
            backend=model_backend,
        )

        # Label cache (AC5)
        self._use_label_cache: bool = config.get("use_label_cache", True)
        self._label_store = LabelStore()

        # TargetSpec-based labels (optional — overrides inline label computation).
        # A user label calculator also routes through this path:
        # its targets are computed in-memory per-run rather than read from
        # TargetStore, so _target_store is only constructed for the disk-backed
        # (non-user) target_spec case.
        self._use_target_spec: bool = "target_spec" in config or self._user_label_source is not None
        self._target_spec: Optional[TargetSpec] = None
        if self._user_label_source is not None:
            if "target_spec" in config:
                self._target_spec = build_target_spec_from_config(config["target_spec"])
            else:
                self._target_spec = TargetSpec(
                    name="user_label",
                    base_type="raw_return",
                    horizon_bars=self._label_horizon,
                )
        elif self._use_target_spec:
            self._target_spec = build_target_spec_from_config(config["target_spec"])
            self._target_store = TargetStore()

    def _init_alpha_pool(self, config: dict) -> None:
        """Alpha pool loader inputs and snapshot hash."""
        # Alpha pool features. Selection lives in `_feature_set`;
        # these are the loader's inputs, read only when ALPHA_POOL is selected.
        # Never take a tenant-supplied ``alpha_pool_path``
        # — resolve the per-user pool from the trusted spine fields only.
        self._alpha_pool_path: str = str(
            get_user_worldview_alpha_pools_path(self._user_id, self._worldview_id)
        )
        raw_alpha_pool_entries = config.get("alpha_pool_entries")
        self._alpha_pool_entries: Optional[list[dict]] = (
            list(raw_alpha_pool_entries) if isinstance(raw_alpha_pool_entries, list) else None
        )
        self._alpha_pool_top_n: Optional[int] = config.get("alpha_pool_top_n")
        self._alpha_pool_loader: Optional[AlphaPoolFeatureLoader] = None  # lazy-initialized
        self._alpha_pool_feature_dfs: Optional[Dict[str, pd.DataFrame]] = None
        self._raw_ohlcv_feature_dfs: Optional[Dict[str, pd.DataFrame]] = None
        self._training_bars_cache: Optional[Dict[str, pd.DataFrame]] = None

        # Snapshot hash of alpha_pools.json file bytes (AC-4). Used to bind
        # this training run to the exact alpha pool revision the model saw.
        self._alpha_pool_snapshot_hash: Optional[str] = self._compute_alpha_pool_snapshot_hash()

    def _init_normalization(self, config: dict) -> None:
        """Feature normalization and sample scaling."""
        # Cross-sectional rank normalization of input features
        self._cs_rank_normalize_features: bool = bool(
            config.get("cs_rank_normalize_features", False)
        )
        # A reader that rebuilds the matrix for a stored model sets that model's own rule.
        self._feature_rank_ties = FeatureRankTies.AVERAGE

        # Per-instrument time-series MedMAD clipping (applied BEFORE cs_rank_normalize)
        self._feature_normalization: str = config.get(
            "feature_normalization", FeatureNormalizationKind.NONE.value
        )
        if self._feature_normalization not in _VALID_FEATURE_NORMALIZATIONS:
            raise ValueError(
                f"Unknown feature_normalization={self._feature_normalization!r}. "
                f"Valid: {sorted(_VALID_FEATURE_NORMALIZATIONS)}"
            )
        self._feature_normalization_clip: float = float(
            config.get("feature_normalization_clip", 3.0)
        )

        # Per-column scaling of the assembled sample matrix (after FS). Campaign
        # loop 1 fills ``auto``; constructor default stays none.
        self._sample_scaling: str = str(config.get("sample_scaling", SampleScalingKind.NONE.value))
        if self._sample_scaling not in _VALID_SAMPLE_SCALINGS:
            raise ValueError(
                f"Unknown sample_scaling={self._sample_scaling!r}. "
                f"Valid: {sorted(_VALID_SAMPLE_SCALINGS)}"
            )

    def _load_user_ml_sources(self, config: dict) -> None:
        """Materialize ``label_source_ref`` for this run, without importing it."""
        label_ref = config.get("label_source_ref")
        if not label_ref:
            return

        self._user_label_source = materialize_user_source(
            label_ref, owner_user_id=self._user_id, source_reader=self._source_reader
        )

    def _compute_user_targets(self) -> Dict[str, pd.DataFrame]:
        """Compute target DataFrames from the user label calculator (cached)."""
        if self._user_target_dfs is not None:
            return self._user_target_dfs

        # Load bars once, derive both close prices and volumes from the same dict
        # (mirrors ml_cli._compute_and_save_targets): a user calculator that gates
        # or weights on volume must receive real per-bar volume, not an empty dict.
        bars_by_instrument = self._load_training_bars()
        close_prices = FeatureBuilder.extract_close_prices(bars_by_instrument)
        volumes = FeatureBuilder.extract_volumes(bars_by_instrument)
        # Security: the user label transform is arbitrary code — run its
        # calculate() over the full panel inside a resource-bounded, env-scrubbed
        # subprocess rather than in-process. _user_label_source is only set when
        # the label came from a user submit_user_code source_ref; built-in
        # target-spec labels never populate it, so they never reach this method.

        if self._user_label_source is None:
            raise ValueError(
                "_compute_user_targets called without a materialized user label source"
            )
        # _target_spec is set alongside _user_label_source in __init__, so it
        # is non-None whenever this method runs; assert it to make that implicit
        # precondition explicit (and satisfy the non-optional spec arg contract).
        if self._target_spec is None:
            raise ValueError(
                "user label calculator present but target spec is None; "
                "trainer __init__ must set _target_spec alongside the calculator"
            )
        results = run_user_label_calculator_bounded(
            source=self._user_label_source,
            prices=LabelPrices(close_prices=close_prices, volumes=volumes),
            instruments=self._instruments,
            spec=self._target_spec,
            limits=BoundedLimits(),
        )
        target_dfs: Dict[str, pd.DataFrame] = {}
        for inst, result in results.items():
            ts_index = pd.DatetimeIndex(result.timestamps)
            # TargetResult.timestamps is a numpy datetime64 array — numpy has no
            # tz concept, so the round-trip through TargetCalculator.calculate()
            # always drops tz info even when close_prices was tz-aware UTC.
            # usable_timestamps in build_labels_tensor is tz-aware UTC, so the
            # index must be re-localized here or the downstream reindex silently
            # produces an all-NaN match.
            ts_index = (
                ts_index.tz_localize("UTC") if ts_index.tz is None else ts_index.tz_convert("UTC")
            )
            target_dfs[inst] = pd.DataFrame(
                {"target": result.target, "valid": result.valid},
                index=ts_index,
            )
        self._user_target_dfs = target_dfs
        return target_dfs

    @property
    def skipped_folds(self) -> List[SkippedFold]:
        """Folds whose training failed and were skipped (SO-13); empty on a clean run."""
        return list(self._skipped_folds)

    @property
    def n_folds_scheduled(self) -> Optional[int]:
        """Folds this run submitted for training; None if unknown.

        On a resume this is the folds remaining, not the walk-forward total.
        """
        return self._n_folds_scheduled

    @property
    def n_folds_completed(self) -> Optional[int]:
        """Scheduled folds whose result reached the fold metrics this run; None if unknown."""
        return self._n_folds_completed

    @property
    def folds_without_metrics(self) -> List[SkippedFold]:
        """Folds that ran without failing but fed no metrics, each with its reason."""
        return list(self._folds_without_metrics)

    @property
    def n_folds_below_min_samples(self) -> Optional[int]:
        """Folds below ``min_train_samples`` this run; None if unknown."""
        if self._n_folds_scheduled is None:
            return None
        return sum(is_below_min_samples(f.reason) for f in self._folds_without_metrics)

    @property
    def n_folds_unmeasured(self) -> Optional[int]:
        """Folds without metrics for any other reason (no model or no diagnostics)."""
        if self._n_folds_scheduled is None:
            return None
        return len(self._folds_without_metrics) - (self.n_folds_below_min_samples or 0)

    def _note_fold_without_metrics(self, fold_i: int, reason: str) -> None:
        """Record why fold ``fold_i`` will feed no metrics (called from fold worker threads)."""
        with self._target_stats_lock:
            self._fold_no_metrics_notes[fold_i] = clip_reason(reason)

    @property
    def alpha_pool_snapshot_hash(self) -> Optional[str]:
        """8-char SHA-256 of alpha_pools.json bytes, or None if file absent."""
        return self._alpha_pool_snapshot_hash

    @property
    def feature_spec_version(self) -> str:
        """8-char hash of this run's feature-source selection."""
        return self._spec_hash

    @property
    def hyperparams(self) -> dict:
        """Resolved LightGBM hyperparameters (preset merged with per-field overrides)."""
        return dict(self._hyperparams)

    @property
    def primary_head_label_type(self) -> str:
        """Label type of the primary (max-weight) multi-head target.

        Falls back to the single-head ``label_type`` when ``multi_targets`` is
        not configured. Single source of truth for ``ml_cli.py``'s
        ``DiagnosticsReport.label_type`` — do not re-derive primary-head
        selection anywhere else.
        """
        if self._multi_head:
            return str(_select_primary_head(self._heads)["label_type"])
        return self._label_type

    @property
    def target_stats(self) -> Optional[Tuple[float, ...]]:
        """(mean, std, skew, kurtosis, min, max, pct_positive) over training labels.

        ``None`` when no fold actually built a training matrix this run (every
        fold fast-skipped on cached models, or every fold fell below
        ``min_train_samples``). Callers MUST surface that absence rather than
        substituting placeholder numbers — see ``ml_cli.run_ml_train_from_config``.
        """
        return self._target_stats

    def _fold_train_timestamps(
        self, training_timestamps: pd.DatetimeIndex, fold_end_idx: int
    ) -> pd.DatetimeIndex:
        """Return the training timestamps a fold ending at ``fold_end_idx`` fits on."""
        upto = training_timestamps[:fold_end_idx]
        if self._train_window_months is None:
            return upto
        window_start = upto[-1] - pd.DateOffset(months=self._train_window_months)
        return upto[int(upto.searchsorted(window_start, side="right")) :]

    def _train_window_metadata(self, fold_timestamps: pd.DatetimeIndex) -> Dict[str, object]:
        """Window policy fields recorded beside ``training_window_start`` in metadata."""
        return {
            "train_window_policy": self._train_window_policy.value,
            "train_window_months": self._train_window_months,
            "train_window_first_ts": fold_timestamps[0].isoformat(),
        }

    def _offer_fold_rows(self, n_rows: int) -> None:
        """Track the largest in-window row count seen, for the zero-folds error."""
        with self._target_stats_lock:
            self._max_fold_rows_seen = max(self._max_fold_rows_seen, n_rows)

    def _no_models_trained_error(self) -> InsufficientDataError:
        return InsufficientDataError(
            "No models were trained - every fold had fewer than "
            f"min_train_samples={self._min_train_samples} rows "
            f"(train_window_policy={self._train_window_policy.value}, "
            f"train_window_months={self._train_window_months}, "
            f"largest in-window row count={self._max_fold_rows_seen}). "
            + (
                "Increase train_window_months or use train_window_policy='expanding'."
                if self._train_window_policy is TrainWindowPolicy.TRAILING
                else "The training range is too short for min_train_samples."
            )
        )

    @property
    def model_cache_hits(self) -> Tuple[Tuple[int, str, Optional[str]], ...]:
        """(fold_idx, model_version, reused_from_job) for every fold that reused a cached model."""
        with self._model_cache_hits_lock:
            return tuple(sorted(self._model_cache_hits))

    def _record_model_cache_hit(
        self, fold_i: int, version_hash: str, reused_from_job: Optional[str]
    ) -> None:
        with self._model_cache_hits_lock:
            job = None if reused_from_job is None else str(reused_from_job)
            self._model_cache_hits.append((int(fold_i), str(version_hash), job))

    def _record_target_stats(self, y: np.ndarray) -> None:
        """Offer one fold's label vector as the run's target-stat sample."""

        n = len(y)
        with self._target_stats_lock:
            if n <= self._target_stats_n:
                return
            self._target_stats_n = n
            self._target_stats = _compute_target_stats(y)

    def _compute_alpha_pool_snapshot_hash(self) -> Optional[str]:
        """Hash the alpha pool file bytes; return None and log a WARNING when missing."""
        if self._alpha_pool_entries is not None:
            payload = json.dumps(self._alpha_pool_entries, sort_keys=True).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()[:8]
        p = Path(self._alpha_pool_path)
        if not p.is_file():
            logger.warning(
                "MLTrainer: alpha pool file not found at %s; "
                "metadata.alpha_pool_snapshot_hash will be null.",
                p,
            )
            return None
        file_port = require_local_file_io()
        return hashlib.sha256(file_port.read_bytes(p)).hexdigest()[:8]

    def _membership_metadata(self) -> Dict[str, Union[bool, str]]:
        """Metadata stamps when fit under per-date index membership."""
        if self._universe_membership is None:
            return {}
        meta: Dict[str, Union[bool, str]] = {
            MODEL_METADATA_FIELD_PER_DATE_MEMBERSHIP: True,
            UNIVERSE_MEMBERSHIP_VERSION_KEY: self._universe_membership.version,
        }
        if self._universe_index is not None:
            meta["universe_index"] = self._universe_index
        return meta

    def _inject_spine_fields(self, d: dict) -> None:
        """Stamp user_id, worldview_id, alpha_pool_snapshot_hash into a metadata dict.

        Also the platform ``training_job_id`` when this run has one.
        Mutates ``d`` in-place; callers should not rely on a return value.
        """
        d["user_id"] = self._user_id
        d["worldview_id"] = self._worldview_id
        d["alpha_pool_snapshot_hash"] = self._alpha_pool_snapshot_hash
        job_id = self._config.get("job_id")
        if job_id:
            d[MODEL_METADATA_FIELD_TRAINING_JOB_ID] = str(job_id)
        display_name = self._config.get("display_name")
        if display_name:
            d[MODEL_METADATA_FIELD_DISPLAY_NAME] = str(display_name)
        # Multi-head: ``_label_horizon`` is only the heads' max. Each head records
        # its own ``horizon_bars`` and the global metadata the first head's.
        if not self._multi_head:
            d[MODEL_METADATA_FIELD_LABEL_HORIZON_BARS] = int(self._label_horizon)

    def _select_features(self, x: np.ndarray, y: np.ndarray) -> List[int]:
        """Stage-1 quick LGB to rank features by gain (delegates to FeatureBuilder)."""

        return FeatureBuilder(self).select_features(x, y)

    def _resolve_n_fold_workers(self, n_folds: int) -> int:
        """Compute number of ThreadPoolExecutor workers for fold-parallel training.

        Defaults to 1 (sequential) because LightGBM's C extension has thread-unsafe
        global state that causes SIGSEGV (EXC_BAD_ACCESS / PAC failure on ARM64) when
        lgb.train() is called concurrently from multiple Python threads, even though LGB
        releases the GIL during tree building. Set n_fold_workers > 1 in config only if
        you have verified thread-safety on your platform.
        """
        configured = int(self._config.get("n_fold_workers", 1))
        cpu = os.cpu_count() or 1
        return max(1, min(configured, n_folds, cpu // 4 or 1))

    def _compute_sample_weights(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
        bar_ohlc: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Optional[np.ndarray]:
        """Compute per-sample weights (delegates to FoldTrainer.compute_sample_weights)."""

        return FoldTrainer(self).compute_sample_weights(
            feature_dfs, row_ts, row_inst, bar_ohlc=bar_ohlc
        )

    def _get_feature_names(self) -> List[str]:
        """Return feature names for the configured spec (delegates to FeatureBuilder)."""

        return FeatureBuilder(self).get_feature_names()

    @overload
    def train(
        self,
        capture_diagnostics: Literal[False] = ...,
        *,
        fold_checkpoint_callback: Callable[[int, int], None] | None = ...,
    ) -> List[str]: ...
    @overload
    def train(
        self,
        capture_diagnostics: Literal[True],
        *,
        fold_checkpoint_callback: Callable[[int, int], None] | None = ...,
    ) -> "Tuple[List[str], List[FoldDiagnostics]]": ...

    def train(
        self,
        capture_diagnostics: bool = False,
        *,
        fold_checkpoint_callback: Callable[[int, int], None] | None = None,
    ) -> "Union[List[str], Tuple[List[str], List[FoldDiagnostics]]]":
        """Train walk-forward models and save to ModelStore.

        Args:
            capture_diagnostics: When False (default), returns List[str] of version
                hashes — identical to the original API, all existing callers unaffected.
                When True, also captures per-fold validation IC (evaluated on
                [fold_end_ts, next_fold_end_ts] — genuinely OOS) and returns
                Tuple[List[str], List[FoldDiagnostics]].
            fold_checkpoint_callback: Optional ``(fold_index, n_folds)`` hook invoked
                with the contiguous completed prefix (not the fold that just finished),
                so resume cannot skip unfinished lower-index folds.
        """
        return self._train(
            capture_diagnostics=capture_diagnostics,
            fold_checkpoint_callback=fold_checkpoint_callback,
        )

    def _train(
        self,
        capture_diagnostics: bool = False,
        *,
        fold_checkpoint_callback: Callable[[int, int], None] | None = None,
    ) -> "Union[List[str], Tuple[List[str], List[FoldDiagnostics]]]":
        if self._multi_head:
            if self._resume_after_fold_index is not None:
                raise ValueError(
                    "ml_resume_after_fold_index is not supported when multi_targets "
                    "is configured; fold checkpoints apply to single-head training only"
                )
            if self._fs_enabled:
                logger.warning(
                    "feature_selection_enabled=True has no effect when multi_targets is "
                    "configured. "
                    "Feature selection is only applied in single-head training."
                )
            versions, fold_diags = self._train_multi_head(capture_diagnostics=capture_diagnostics)
            if capture_diagnostics:
                return versions, fold_diags
            return versions

        versions, fold_diags = self._train_single_head(
            capture_diagnostics=capture_diagnostics,
            fold_checkpoint_callback=fold_checkpoint_callback,
        )
        if capture_diagnostics:
            return versions, fold_diags
        return versions

    def _train_single_head(
        self,
        capture_diagnostics: bool = False,
        *,
        fold_checkpoint_callback: Callable[[int, int], None] | None = None,
    ) -> "Tuple[List[str], List[FoldDiagnostics]]":
        """Single-head training.

        Args:
            capture_diagnostics: When True, captures per-fold validation IC using a
                proper date-boundary split: each fold's val period is
                [fold_end_ts, next_fold_end_ts] — data the model genuinely never saw.
                No extra training; the already-saved production booster is used for
                predictions. Last fold gets val_ic=NaN (no next fold to validate on).
        """

        panel = self._load_training_panel(log_medmad=True)
        fold_indices = panel.fold_indices

        objective = "binary" if self._label_type == "binary" else "regression"

        self._precompute_feature_selection(panel)

        # Resolve parallel worker count (LGB releases GIL so threads are effective)
        n_workers = self._resolve_n_fold_workers(len(fold_indices))

        self._warm_index_caches(panel)

        fold_results = self._run_folds(
            panel, objective, capture_diagnostics, n_workers, fold_checkpoint_callback
        )
        last_version_hash, fold_diagnostics_list = self._summarize_fold_results(
            fold_results, capture_diagnostics
        )

        if last_version_hash is None:
            raise self._no_models_trained_error()

        if self._require_validation_metrics and capture_diagnostics:
            self._enforce_required_validation_metrics(fold_diagnostics_list)

        return [last_version_hash] * len(self._instruments), fold_diagnostics_list

    def _load_training_panel(self, log_medmad: bool) -> TrainingPanel:
        """Load features and bars, drop under-covered instruments and build the fold schedule."""
        feature_names = self._get_feature_names()

        # 1. Load feature DataFrames from FeatureStore
        feature_dfs = self._load_features()

        # 1a. Apply MedMAD outlier clipping globally ONCE before fold training.
        # This runs the vectorized rolling-window implementation (O(N*n) per column,
        # multi-threaded) rather than the O(n²) per-fold path. The saved metadata stamps
        # feature_normalization, and inference (MLModelAlphaFamily) replays it.
        if self._feature_normalization == "medmad":
            if log_medmad:
                logger.info("Applying MedMAD global clipping to feature DataFrames …")
            self._apply_medmad_globally(feature_dfs, self._feature_normalization_clip)
            if log_medmad:
                logger.info("MedMAD global clipping complete.")

        # 2. Load bars ONCE and derive both close prices and (optionally)
        # bar OHLC from the same dict — avoids double-fetching when
        # fill_proportion weighting is enabled.
        bars_by_instrument = self._load_training_bars()
        close_prices = self._extract_close_prices(bars_by_instrument)
        bar_ohlc = (
            self._extract_bar_ohlc(bars_by_instrument)
            if self._sample_weighting == "fill_proportion"
            else None
        )

        # 2a. Drop instruments with insufficient training-window coverage
        # instead of forcing the cross-instrument intersection below to
        # collapse for everyone. Raises if too few instruments qualify.
        qualifying, dropped = self._resolve_qualifying_instruments(feature_dfs)
        self._require_min_qualifying_instruments(qualifying, dropped)
        self._dropped_instruments_for_coverage = dropped
        if dropped:
            qualifying_set = set(qualifying)
            feature_dfs = {k: v for k, v in feature_dfs.items() if k in qualifying_set}
            close_prices = {k: v for k, v in close_prices.items() if k in qualifying_set}
            if bar_ohlc is not None:
                bar_ohlc = {k: v for k, v in bar_ohlc.items() if k in qualifying_set}

        # 3. Get aligned timestamps within the training range
        training_timestamps = self._get_training_timestamps(feature_dfs)

        if len(training_timestamps) == 0:
            raise InsufficientDataError(
                "No feature timestamps found in the training range "
                f"[{self._training_start} → {self._training_end}]."
            )

        # 4. Generate folds (window per train_window_policy)
        full_common_ts = _full_common_timestamps(
            feature_dfs, training_timestamps, self._universe_membership
        )
        return TrainingPanel(
            feature_names=feature_names,
            feature_dfs=feature_dfs,
            close_prices=close_prices,
            bar_ohlc=bar_ohlc,
            training_timestamps=training_timestamps,
            full_common_ts=full_common_ts,
            fold_indices=self._fold_indices_or_raise(training_timestamps),
        )

    def _fold_indices_or_raise(self, training_timestamps: pd.DatetimeIndex) -> List[int]:
        fold_indices = self._build_fold_indices(training_timestamps)
        if not fold_indices:
            if self._retrain_schedule == "bars":
                raise InsufficientDataError(
                    f"Training data ({len(training_timestamps)} bars) is shorter than "
                    f"retrain_interval_bars ({self._retrain_interval}). Cannot create any fold."
                )
            raise InsufficientDataError(
                "No monthly retrain anchor found in training range: only calendar months "
                f"aligned to January every retrain_every_months={self._retrain_every_months} "
                "count. Check retrain_month_day, retrain_every_months and the training window."
            )
        return fold_indices

    def _precompute_feature_selection(self, panel: TrainingPanel) -> None:
        """Pre-compute feature selection on the fold-0 matrix BEFORE launching parallel workers.

        This avoids a race condition where multiple threads would attempt to set
        ``self._selected_indices`` concurrently. A degenerate fold-0 (insufficient data, empty
        matrix) is expected in tests and early training windows: skip it and let per-fold logic
        handle selection.
        """
        if self._fs_enabled and self._selected_indices is None and len(panel.fold_indices) > 0:
            try:
                fold_0_ts = self._fold_train_timestamps(
                    panel.training_timestamps, panel.fold_indices[0]
                )
                x0, y0, _, _ = self._build_training_matrix_with_metadata(
                    panel.feature_dfs, panel.close_prices, fold_0_ts
                )
                if len(x0) >= self._min_train_samples:
                    self._selected_indices = self._select_features(x0, y0)
            except (InsufficientDataError, ValueError, IndexError) as exc:
                logger.warning("fold-0 feature selection pre-compute skipped: %s", exc)

        if self._fs_enabled and self._selected_indices is None:
            logger.warning(
                "feature_selection_enabled=True but fold-0 had insufficient data "
                "(%d < min_train_samples=%d); feature selection disabled for this run",
                0,
                self._min_train_samples,
            )

    @staticmethod
    def _warm_index_caches(panel: TrainingPanel) -> None:
        """Warm pandas index engine caches in the main thread before launching workers.

        pandas lazily initialises the hash-map inside DatetimeEngine in a non-thread-safe
        way; calling get_indexer (which exercises the full hash-map code path) here
        ensures all workers find a fully-built cache instead of racing to build it.
        """
        _probe = panel.training_timestamps[:1]
        for _s in panel.close_prices.values():
            _ = _s.index.get_indexer(_probe)
        for _df in panel.feature_dfs.values():
            _ = _df.index.get_indexer(_probe)

    def _run_folds(
        self,
        panel: TrainingPanel,
        objective: str,
        capture_diagnostics: bool,
        n_workers: int,
        fold_checkpoint_callback: Callable[[int, int], None] | None,
    ) -> Dict[int, object]:
        """Train every scheduled fold on a thread pool; re-raise any worker exception."""
        fold_indices = panel.fold_indices
        resume_after = self._resume_after_fold_index
        n_folds_total = len(fold_indices)
        self._fold_no_metrics_notes = {}

        def _fold_scheduled(fold_i: int) -> bool:
            if resume_after is None:
                return True
            return fold_i > resume_after

        # Submit all folds to ThreadPoolExecutor; re-raise any worker exception
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(
                    self._train_one_fold,
                    FoldInputs(
                        panel=panel,
                        fold_i=fold_i,
                        fold_end_idx=fold_end_idx,
                        objective=objective,
                        capture_diagnostics=capture_diagnostics,
                        n_workers=n_workers,
                    ),
                ): fold_i
                for fold_i, fold_end_idx in enumerate(fold_indices)
                if _fold_scheduled(fold_i)
            }
            if not futures and resume_after is not None:
                raise InsufficientDataError(
                    "No folds remain to train after resume — all folds were already "
                    f"completed (resume_after_fold_index={resume_after}, n_folds={n_folds_total})."
                )
            completed_folds: set[int] = (
                set(range(resume_after + 1)) if resume_after is not None else set()
            )

            def _on_fold_done(fold_i: int) -> None:
                completed_folds.add(fold_i)
                if fold_checkpoint_callback is not None:
                    prefix = contiguous_completed_fold_prefix(completed_folds)
                    if prefix is not None:
                        fold_checkpoint_callback(prefix, n_folds_total)

            # SO-13: a failed fold is skipped loudly (counted in ``skipped_folds``); the run
            # fails below only when no fold produced a model.
            fold_results, self._skipped_folds = collect_fold_results(futures, _on_fold_done)
            self._n_folds_scheduled = len(futures)
            enforce_skip_limits(self._skipped_folds, list(futures.values()))
        return fold_results

    def _summarize_fold_results(
        self,
        fold_results: Dict[int, object],
        capture_diagnostics: bool,
    ) -> "Tuple[Optional[str], List[FoldDiagnostics]]":
        """Reconstruct diagnostics and last_version_hash in sorted fold order."""
        last_version_hash: Optional[str] = None
        fold_diagnostics_list: "List[FoldDiagnostics]" = []
        n_completed = 0
        without_metrics: List[SkippedFold] = []
        for fold_i in sorted(fold_results):
            version_hash_i, fold_diag_i = cast(
                "Tuple[Optional[str], Optional[FoldDiagnostics]]", fold_results[fold_i]
            )
            if version_hash_i is not None:
                last_version_hash = version_hash_i
            if fold_diag_i is not None:
                fold_diagnostics_list.append(fold_diag_i)
            reached = fold_diag_i is not None if capture_diagnostics else version_hash_i is not None
            if reached:
                n_completed += 1
                continue
            default = "no_model_produced" if version_hash_i is None else "no_fold_diagnostics"
            reason = self._fold_no_metrics_notes.get(fold_i, default)
            without_metrics.append(SkippedFold(fold_index=fold_i, reason=reason))
            logger.warning(
                "ml_fold_without_metrics", extra={"fold_index": fold_i, "reason": reason}
            )
        self._n_folds_completed = n_completed
        self._folds_without_metrics = without_metrics
        return last_version_hash, fold_diagnostics_list

    def _enforce_required_validation_metrics(
        self, fold_diagnostics_list: "List[FoldDiagnostics]"
    ) -> None:
        """Reject Rivus launch jobs that train artifacts without validation evidence."""
        valid_fold_count = 0
        for fold_diag in fold_diagnostics_list:
            n_val = fold_diag.n_val
            if n_val is not None and n_val > 0 and np.isfinite(fold_diag.val_ic):
                valid_fold_count += 1
        if valid_fold_count == 0:
            raise InsufficientDataError(
                "No usable validation metrics were produced for this ML training run. "
                "The trainer fitted at least one model, but every diagnostic fold had "
                "zero validation rows or non-finite validation IC. This usually means "
                "the feature/bar window does not extend far enough for the label horizon "
                "or the bar cache/source returned partial coverage."
            )

    def _train_one_fold(
        self, inputs: FoldInputs
    ) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        """Train one walk-forward fold (delegates to FoldTrainer.train_fold)."""

        return FoldTrainer(self).train_fold(inputs)

    def _train_multi_head(
        self, capture_diagnostics: bool = False
    ) -> "Tuple[List[str], List[FoldDiagnostics]]":
        """Multi-head training — one booster per head per fold (AC1, AC2, AC4)."""
        panel = self._load_training_panel(log_medmad=False)

        last_version_hash: Optional[str] = None
        fold_diagnostics_list: "List[FoldDiagnostics]" = []

        for fold_i, fold_end_idx in enumerate(panel.fold_indices):
            version_hash, fold_diag = self._train_multi_head_fold(
                panel, fold_i, fold_end_idx, capture_diagnostics, last_version_hash is None
            )
            if fold_diag is not None:
                fold_diagnostics_list.append(fold_diag)
            if version_hash is not None:
                last_version_hash = version_hash

        if last_version_hash is None:
            raise self._no_models_trained_error()

        return [last_version_hash] * len(self._instruments), fold_diagnostics_list

    def _train_multi_head_fold(
        self,
        panel: TrainingPanel,
        fold_i: int,
        fold_end_idx: int,
        capture_diagnostics: bool,
        no_fold_trained_yet: bool,
    ) -> "Tuple[Optional[str], Optional[FoldDiagnostics]]":
        """Train every head of one fold; ``(None, None)`` when the fold trained nothing."""

        fold_timestamps = self._fold_train_timestamps(panel.training_timestamps, fold_end_idx)
        fold_end_ts = fold_timestamps[-1]

        # Build X using max horizon (self._label_horizon is already set to max)
        x_full, y_full, row_ts, row_inst = self._build_training_matrix_with_metadata(
            panel.feature_dfs, panel.close_prices, fold_timestamps
        )

        if len(x_full) < self._min_train_samples:
            if no_fold_trained_yet and len(x_full) > 0:
                raise InsufficientDataError(
                    f"First fold has {len(x_full)} samples, need >= {self._min_train_samples}."
                )
            self._offer_fold_rows(len(x_full))
            return None, None

        self._record_primary_target_stats(panel.close_prices, row_ts, row_inst, len(x_full))

        # Compute sample weights (None when equal)
        sample_weights = self._compute_sample_weights(
            panel.feature_dfs, row_ts, row_inst, bar_ohlc=panel.bar_ohlc
        )
        x_scaled, mh_pp = FoldTrainer(self).apply_sample_scaling(
            x_full, y_full, panel.feature_names
        )

        _mt_label_key = "|".join(sorted(label_version_key(h["label_type"]) for h in self._heads))
        mt_hash_hp = multi_head_hash_hyperparams(self, panel.feature_names)
        version_hash = compute_model_version_hash(
            feature_spec_version=self._spec_hash,
            hyperparams=mt_hash_hp,
            training_start=self._training_start,
            training_end=str(fold_end_ts.date()),
            label_type=_mt_label_key,
        )
        model_version_tag = build_model_version_tag(
            version_hash=version_hash,
            label_type=_mt_label_key,
            training_end=str(fold_end_ts.date()),
            model_version_prefix=self._model_version_prefix,
        )
        fold = MultiHeadFold(
            fold_i=fold_i,
            fold_end_idx=fold_end_idx,
            fold_timestamps=fold_timestamps,
            fold_end_ts=fold_end_ts,
            version_hash=version_hash,
            model_version_tag=model_version_tag,
            x_full=x_full,
            x_scaled=x_scaled,
            row_ts=row_ts,
            row_inst=row_inst,
            scaler=mh_pp,
            sample_weights=sample_weights,
        )

        heads_meta, head_boosters, head_train_infos = self._train_heads(panel, fold)

        # If no heads were trained or cached, skip this fold entirely
        if not heads_meta:
            return None, None

        fold_diag: Optional[FoldDiagnostics] = None
        if capture_diagnostics:
            fold_diag = self._primary_head_diagnostics(panel, fold, head_boosters, head_train_infos)

        self._save_multi_head_global_metadata(panel, fold, heads_meta)
        return version_hash, fold_diag

    def _record_primary_target_stats(
        self,
        close_prices: Dict[str, pd.Series],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
        n_rows: int,
    ) -> None:
        """Record the label distribution for the DiagnosticsReport. The report's label_type is
        the PRIMARY head's, so its stats must describe that head's labels — not the raw
        max-horizon y built for the fold matrix."""
        if n_rows > self._target_stats_n:
            y_primary = self._compute_y_for_head(
                close_prices, row_ts, row_inst, _select_primary_head(self._heads)
            )
            if y_primary is not None and len(y_primary) == n_rows:
                self._record_target_stats(y_primary)

    def _train_heads(
        self, panel: TrainingPanel, fold: MultiHeadFold
    ) -> "Tuple[List[dict], Dict[str, PredictionModel], Dict[str, dict]]":
        """Train one booster per head; heads already stored are only listed."""
        heads_meta: List[dict] = []
        head_boosters: "Dict[str, PredictionModel]" = {}
        head_train_infos: "Dict[str, dict]" = {}
        for head in self._heads:
            head_name = head["name"]

            if self._model_store.exists(fold.version_hash, head_name=head_name):
                heads_meta.append({"name": head_name, "weight": head["weight"]})
                continue

            trained = self._train_head(panel, fold, head)
            if trained is None:
                continue
            head_booster, head_train_info = trained
            head_train_infos[head_name] = head_train_info
            head_boosters[head_name] = head_booster
            heads_meta.append(
                {
                    "name": head_name,
                    "weight": head["weight"],
                    "label_type": head["label_type"],
                    "horizon_bars": head["horizon_bars"],
                    MODEL_METADATA_FIELD_TRAINING_SAMPLES: len(fold.x_full),
                    "best_iteration": head_train_info["best_iteration"],
                }
            )
        return heads_meta, head_boosters, head_train_infos

    def _train_head(
        self, panel: TrainingPanel, fold: MultiHeadFold, head: dict
    ) -> "Optional[Tuple[PredictionModel, dict]]":
        """Train and save one head's booster; ``None`` when its labels cannot be computed."""
        head_name = head["name"]
        # Compute y for this head
        y_head = self._compute_y_for_head(panel.close_prices, fold.row_ts, fold.row_inst, head)
        if y_head is None or len(y_head) != len(fold.x_full):
            logger.warning(
                "Multi-head: could not compute y for head '%s' in fold ending %s",
                head_name,
                fold.fold_end_ts,
            )
            return None

        objective = "binary" if head["label_type"] == "binary" else "regression"
        head_booster, head_train_info = self._train_booster(
            fold.x_scaled,
            y_head,
            fold.row_ts,
            BoosterFit(objective=objective, sample_weight=fold.sample_weights),
        )

        head_metadata = {
            **self._multi_head_metadata_head(panel, fold),
            "label_type": head["label_type"],
            "sample_weighting": self._sample_weighting,
            "fill_proportion_edge_bps": (
                self._fill_edge_bps if self._sample_weighting == "fill_proportion" else None
            ),
            "horizon_bars": head["horizon_bars"],
            "head_name": head_name,
            "weight": head["weight"],
            "cs_rank_normalize_features": self._cs_rank_normalize_features,
            FEATURE_RANK_TIES_FIELD: self._feature_rank_ties.value,
            "feature_normalization": self._feature_normalization,
            "feature_normalization_clip": self._feature_normalization_clip,
            "sample_scaling": self._sample_scaling,
            "best_iteration": head_train_info["best_iteration"],
            "n_estimators_used": head_train_info["n_estimators_used"],
            "early_stopping": head_train_info["early_stopping"],
        }
        if fold.scaler is not None:
            head_metadata["preprocessor"] = cast("SamplePreprocessor", fold.scaler).to_dict()
        self._inject_spine_fields(head_metadata)
        self._model_store.save(
            fold.version_hash, head_booster, head_metadata, ModelSlot(head_name=head_name)
        )
        return head_booster, head_train_info

    def _multi_head_metadata_head(
        self, panel: TrainingPanel, fold: MultiHeadFold
    ) -> Dict[str, object]:
        """The metadata fields every multi-head document starts with, through ``feature_names``."""
        return {
            "model_version": fold.version_hash,
            "model_version_tag": fold.model_version_tag,
            # feature_spec_version keeps its name (consumers key
            # off it) but now hashes the source SELECTION, not a family
            # spec. Inference reads feature_set/alpha_signal_ids/lookbacks
            # from here so it reproduces exactly what training saw.
            "feature_spec_version": self._spec_hash,
            "feature_set": sorted(kind.value for kind in self._feature_set),
            "alpha_signal_ids": (
                list(self._alpha_signal_ids) if self._alpha_signal_ids is not None else None
            ),
            "feature_spec_frequency": self._feature_spec_frequency,
            "lookbacks": self._lookbacks,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_window_start": self._training_start,
            **self._train_window_metadata(fold.fold_timestamps),
            "training_window_end": fold.fold_end_ts.isoformat(),
            "instruments": self._instruments,
            MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS: list(self._dropped_instruments_for_coverage),
            "hyperparams": self._hyperparams,
            "arch_params": self._arch_params,
            "lgb_preset": self._lgb_preset,
            MODEL_METADATA_FIELD_TRAINING_SAMPLES: len(fold.x_full),
            MODEL_METADATA_FIELD_STATUS: MODEL_STATUS_COMPLETED,
            "feature_names": panel.feature_names,
            **self._membership_metadata(),
        }

    def _primary_head_diagnostics(
        self,
        panel: TrainingPanel,
        fold: MultiHeadFold,
        head_boosters: "Dict[str, PredictionModel]",
        head_train_infos: "Dict[str, dict]",
    ) -> "Optional[FoldDiagnostics]":
        """Capture per-fold OOS validation diagnostics from the primary (max-weight) head's
        booster only, reusing the same FoldTrainer.capture_fold_diagnostics helper single-head
        training uses. A cache-hit head has no in-memory booster reference — fall back to a
        ModelStore reload keyed by head_name."""

        primary_head = _select_primary_head(self._heads)
        primary_name = primary_head["name"]
        primary_booster = head_boosters.get(primary_name)
        if primary_booster is None and self._model_store.exists(
            fold.version_hash, head_name=primary_name
        ):
            try:
                primary_booster, _ = self._model_store.load(
                    fold.version_hash, head_name=primary_name
                )
            except (FileNotFoundError, IOError, OSError) as e:
                logger.warning(
                    "fold %d: could not load primary head '%s' booster for diagnostics: %s",
                    fold.fold_i,
                    primary_name,
                    e,
                )
                primary_booster = None
        if primary_booster is None:
            return None
        primary_y = self._compute_y_for_head(
            panel.close_prices, fold.row_ts, fold.row_inst, primary_head
        )
        if primary_y is None or len(primary_y) != len(fold.x_full):
            return None
        return FoldTrainer(self).capture_fold_diagnostics(
            FoldWindow(
                fold_i=fold.fold_i,
                fold_indices=panel.fold_indices,
                fold_end_idx=fold.fold_end_idx,
                feature_dfs=panel.feature_dfs,
                close_prices=panel.close_prices,
                full_common_ts=panel.full_common_ts,
                training_timestamps=panel.training_timestamps,
                feature_names=panel.feature_names,
            ),
            FoldFit(
                primary_booster,
                fold.x_scaled,
                primary_y,
                fold.row_ts,
                fold.row_inst,
                preprocessor=fold.scaler,
            ),
            FoldTrainRecord(train_info=head_train_infos.get(primary_name)),
        )

    def _save_multi_head_global_metadata(
        self, panel: TrainingPanel, fold: MultiHeadFold, heads_meta: List[dict]
    ) -> None:
        """Save global metadata with the heads list (AC4). The "diagnostics" block itself is
        written later by ml_cli.py from the fold diagnostics captured from the primary head,
        the same code path single-head training already uses."""
        if self._model_store.exists(fold.version_hash):
            return
        global_metadata = {
            **self._multi_head_metadata_head(panel, fold),
            "sample_weighting": self._sample_weighting,
            "fill_proportion_edge_bps": (
                self._fill_edge_bps if self._sample_weighting == "fill_proportion" else None
            ),
            "cs_rank_normalize_features": self._cs_rank_normalize_features,
            FEATURE_RANK_TIES_FIELD: self._feature_rank_ties.value,
            "feature_normalization": self._feature_normalization,
            "feature_normalization_clip": self._feature_normalization_clip,
            "sample_scaling": self._sample_scaling,
            "multi_head": True,
            "heads": heads_meta,
            # The global booster below is the first head's, so its horizon
            # is the one an ml_score cadence must match.
            MODEL_METADATA_FIELD_LABEL_HORIZON_BARS: self._heads[0]["horizon_bars"],
        }
        if fold.scaler is not None:
            global_metadata["preprocessor"] = cast("SamplePreprocessor", fold.scaler).to_dict()
        self._inject_spine_fields(global_metadata)
        # Save global metadata (no model.lgb at global level for multi-head,
        # but we need metadata.json for walk-forward discovery).
        # Use the first head's booster as the global fallback.
        first_head = self._heads[0]["name"]
        if self._model_store.exists(fold.version_hash, head_name=first_head):
            fb, _ = self._model_store.load(fold.version_hash, head_name=first_head)
            self._model_store.save(fold.version_hash, fb, global_metadata, ModelSlot())

    def _compute_y_for_head(
        self,
        close_prices: Dict[str, pd.Series],
        row_ts: List[pd.Timestamp],
        row_inst: List[str],
        head: dict,
    ) -> Optional[np.ndarray]:
        """Delegates to FoldTrainer.compute_y_for_head."""

        return FoldTrainer(self).compute_y_for_head(close_prices, row_ts, row_inst, head)

    def get_diagnostics_matrix(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, List[str]]:
        """Build (X, y) for the full training window with per-row timestamps and instruments."""
        feature_names = self._get_feature_names()

        feature_dfs = self._load_features()
        close_prices = self._extract_close_prices(self._load_training_bars())

        # Drop instruments with insufficient training-window coverage.
        # This entry point never raises on insufficient data (preserved
        # below via the existing empty-arrays return) so the floor check
        # is intentionally not invoked here.
        qualifying, dropped = self._resolve_qualifying_instruments(feature_dfs)
        if dropped:
            qualifying_set = set(qualifying)
            feature_dfs = {k: v for k, v in feature_dfs.items() if k in qualifying_set}
            close_prices = {k: v for k, v in close_prices.items() if k in qualifying_set}

        training_timestamps = self._get_training_timestamps(feature_dfs)
        if len(training_timestamps) == 0:
            return (
                np.empty((0, len(feature_names))),
                np.empty((0,)),
                pd.DatetimeIndex([]),
                [],
            )
        x, y, row_ts, row_inst = self._build_training_matrix_with_metadata(
            feature_dfs, close_prices, training_timestamps
        )
        return x, y, pd.DatetimeIndex(row_ts), row_inst

    def _build_fold_indices(self, training_timestamps: pd.DatetimeIndex) -> List[int]:
        """Return 1-based fold end indices.

        The monthly schedule keeps anchors whose calendar month is aligned to January
        every ``retrain_every_months`` months (3 -> Jan/Apr/Jul/Oct), so cut-offs depend
        only on the calendar, never on where the training range happens to start.
        """
        if self._retrain_schedule == "bars":
            return list(
                range(
                    self._retrain_interval,
                    len(training_timestamps) + 1,
                    self._retrain_interval,
                )
            )

        # Monthly schedule keys off ts.day; tz-naive indexes anchor on local midnight,
        # which silently misclassifies anchor days near UTC boundaries.
        if training_timestamps.tz is None:
            raise ValueError(
                "_build_fold_indices: training_timestamps must be tz-aware for monthly schedule. "
                "Got tz-naive index."
            )
        ts = pd.DatetimeIndex(training_timestamps)
        norm = ts.normalize()
        is_anchor_day = ts.day == self._retrain_month_day
        if not bool(is_anchor_day.any()):
            return []

        fold_indices: List[int] = []
        anchor_dates = pd.DatetimeIndex(norm[is_anchor_day].unique()).sort_values()
        for anchor_date in anchor_dates:
            positions = np.flatnonzero(norm == anchor_date)
            if positions.size == 0:
                continue
            if (anchor_date.month - 1) % self._retrain_every_months != 0:
                continue
            fold_indices.append(int(positions[-1] + 1))

        return sorted(set(fold_indices))

    def _load_alpha_pool_features(self) -> Dict[str, pd.DataFrame]:
        """Delegates to FeatureBuilder.load_alpha_pool_features."""

        return FeatureBuilder(self).load_alpha_pool_features()

    def _load_features(self) -> Dict[str, pd.DataFrame]:
        """Delegates to FeatureBuilder.load_features."""

        return FeatureBuilder(self).load_features()

    def _load_training_bars(self) -> Dict[str, list]:
        """Memoized delegation to FeatureBuilder.load_training_bars."""
        if self._training_bars_cache is not None:
            return self._training_bars_cache

        bars = FeatureBuilder(self).load_training_bars()
        self._training_bars_cache = bars
        return bars

    @staticmethod
    def _extract_close_prices(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.Series]:
        """Delegates to FeatureBuilder.extract_close_prices."""

        return FeatureBuilder.extract_close_prices(bars_by_instrument)

    @staticmethod
    def _extract_bar_ohlc(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.DataFrame]:
        """Delegates to FeatureBuilder.extract_bar_ohlc."""

        return FeatureBuilder.extract_bar_ohlc(bars_by_instrument)

    def _fetch_close_prices(self) -> Dict[str, pd.Series]:
        """Delegates to FeatureBuilder.fetch_close_prices."""

        return FeatureBuilder(self).fetch_close_prices()

    def _fetch_bar_ohlc(self) -> Dict[str, pd.DataFrame]:
        """Delegates to FeatureBuilder.fetch_bar_ohlc."""

        return FeatureBuilder(self).fetch_bar_ohlc()

    def _get_training_timestamps(self, feature_dfs: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        """Delegates to FeatureBuilder.get_training_timestamps."""

        return FeatureBuilder(self).get_training_timestamps(feature_dfs)

    def _resolve_qualifying_instruments(
        self, feature_dfs: Dict[str, pd.DataFrame]
    ) -> "Tuple[List[str], List[str]]":
        """Delegates to FeatureBuilder.resolve_qualifying_instruments."""

        return FeatureBuilder(self).resolve_qualifying_instruments(feature_dfs)

    def _require_min_qualifying_instruments(
        self, qualifying: "List[str]", dropped: "List[str]"
    ) -> None:
        """Delegates to FeatureBuilder.require_min_qualifying_instruments."""

        FeatureBuilder(self).require_min_qualifying_instruments(qualifying, dropped)

    def _build_training_matrix(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Delegates to FeatureBuilder.build_training_matrix."""

        return FeatureBuilder(self).build_training_matrix(
            feature_dfs, close_prices, fold_timestamps
        )

    def _load_target_dfs(self) -> Dict[str, pd.DataFrame]:
        """Delegates to FeatureBuilder.load_target_dfs."""

        return FeatureBuilder(self).load_target_dfs()

    def _build_training_matrix_with_metadata(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], List[str]]:
        """Delegates to FeatureBuilder.build_training_matrix_with_metadata."""

        return FeatureBuilder(self).build_training_matrix_with_metadata(
            feature_dfs, close_prices, fold_timestamps
        )

    def _build_training_matrix_families(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], List[str]]:
        """Delegates to FeatureBuilder.build_training_matrix_families."""

        return FeatureBuilder(self).build_training_matrix_families(
            feature_dfs, close_prices, fold_timestamps
        )

    def _prealign_feature_tensor(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        feature_names: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Delegates to FeatureBuilder.prealign_feature_tensor."""

        return FeatureBuilder(self).prealign_feature_tensor(
            feature_dfs, feature_names, usable_timestamps
        )

    def _apply_medmad_globally(
        self,
        feature_dfs: Dict[str, "pd.DataFrame"],
        clip_factor: float = 3.0,
        roll_cap: int = MEDMAD_ROLL_CAP,
    ) -> None:
        """Delegates to FeatureBuilder.apply_medmad_globally."""

        return FeatureBuilder(self).apply_medmad_globally(feature_dfs, clip_factor, roll_cap)

    @staticmethod
    def _medmad_clip_tensor(f: np.ndarray, feat_ok: np.ndarray, clip_factor: float = 3.0) -> None:
        """Delegates to FeatureBuilder.medmad_clip_tensor."""

        return FeatureBuilder.medmad_clip_tensor(f, feat_ok, clip_factor)

    def _build_labels_tensor(
        self,
        close_prices: Dict[str, pd.Series],
        target_dfs: Optional[Dict[str, pd.DataFrame]],
        instruments_present: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Delegates to FeatureBuilder.build_labels_tensor."""

        return FeatureBuilder(self).build_labels_tensor(
            close_prices, target_dfs, instruments_present, usable_timestamps
        )

    def _residualize_cs_rank(
        self, y_raw: np.ndarray, ts_ns: np.ndarray, row_inst: Optional[List[str]]
    ) -> np.ndarray:
        """Delegates to FeatureBuilder.residualize_cs_rank."""

        return FeatureBuilder(self).residualize_cs_rank(y_raw, ts_ns, row_inst)

    def _transform_labels(
        self,
        y_raw: np.ndarray,
        ts_per_row: List[pd.Timestamp],
        future_closes: Optional[np.ndarray] = None,
        row_inst: Optional[List[str]] = None,
        label_type: Optional[str] = None,
    ) -> np.ndarray:
        """Delegates to FoldTrainer.transform_labels."""

        return FoldTrainer(self).transform_labels(
            y_raw, ts_per_row, future_closes, row_inst, label_type
        )

    def _train_booster(
        self,
        x: np.ndarray,
        y: np.ndarray,
        row_ts: Sequence[pd.Timestamp],
        fit: BoosterFit = DEFAULT_BOOSTER_FIT,
    ) -> Tuple["PredictionModel", dict]:
        """Delegates to FoldTrainer.train_booster."""

        return FoldTrainer(self).train_booster(x, y, row_ts, fit)
