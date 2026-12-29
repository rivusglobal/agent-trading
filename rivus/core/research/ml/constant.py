"""Constants for the ML training / monitoring subsystem.

Coverage is the span ``(end - start).days``, so a full year is 364: never set a floor of 365.
"""

from __future__ import annotations

import re
from typing import Final

# A promoted model is DECAYED when its measured live IC falls at or below this
# absolute floor. Set to the doctrine "is this even a signal" bar
# (IC >= 0.02 minimum economic
# signal). A live IC at or under this floor means the model no longer carries a
# usable cross-sectional signal.
DEFAULT_IC_DECAY_ABS_THRESHOLD: Final[float] = 0.02

# A promoted model is also DECAYED when its live IC has dropped by at least this
# fraction of its training-time IC, even if still above the absolute floor. This
# catches relative erosion of a model that trained with a strong IC.
DEFAULT_IC_DECAY_REL_DROP: Final[float] = 0.5

# Minimum number of scored rows required before a live IC measurement is trusted.
# Below this the monitor reports INSUFFICIENT_DATA rather than a noisy IC.
DEFAULT_IC_DECAY_MIN_SAMPLES: Final[int] = 30

# Minimum number of QUALIFYING TIMESTAMPS (cross-sections with >= 5 instruments)
# behind a cross-sectional live IC before it is classified. Row count alone is not
# enough: 30 rows is only 6 cross-sections of 5 instruments, whose mean IC has a
# standard error of ~0.5/sqrt(6). Simulation (gaussian panels, true rank IC 0.1,
# baseline 0.05, DECAYED iff live <= 0.02 or a >= 50% drop; 400 trials each) gave
# false-DECAYED rates by timestamps T at 5 / 17 instruments:
#   T=6: 42% / 24%   T=30: 24% / 5%   T=60: 20% / 2%   T=120: 9% / 0%   T=200: 6% / 0%
# 120 keeps the worst case (the 5-instrument minimum) at about 10%; a thinner window is
# reported INSUFFICIENT_DATA rather than a noisy DECAYED.
DEFAULT_IC_DECAY_MIN_TIMESTAMPS: Final[int] = 120

# Minimum number of instruments that must have qualifying training-window
# coverage for MLTrainer.train() to proceed. Mirrors alpha autoresearch's
# cross-sectional floor (rivus/core/research/features/alpha/lookback.py:
# MIN_INSTRUMENTS = 3) — same "too few instruments isn't a meaningful
# multi-instrument run" rationale. Duplicated as a VALUE, not logic: ML
# training and the alpha-research eval path must stay decoupled (see
# spec.md Notes), so this is its own named constant, not an import.
MIN_TRAINING_INSTRUMENTS: Final[int] = 3

# Minimum calendar-day span of feature/bar coverage an instrument must have
# inside [training_start, training_end] to be admitted into a training run.
# The advisory readiness/suggestion surface
# (product
# rivus.application.research.ml.readiness.runtime.build_body._shared_ml_coverage_diagnostics)
# applies it for its own suggested-window arithmetic and imports this constant directly rather
# than duplicating the value.
# One calendar year of data. Every consumer measures coverage as the SPAN from the first to the
# last day (``(end - start).days``), so a full year (Nov 6 through the next Nov 5) is 364, never
# 365: a floor of 365 refused exactly-one-year windows with "cover 364 days; need at least 365".
MIN_TRAINING_WINDOW_COVERAGE_DAYS: Final[int] = 364

# Saved-model metadata key recording which configured instruments were dropped
# for insufficient training-window coverage on the run that produced the
# artifact. Additive and orthogonal to the existing "instruments" key, which
# keeps its established meaning (the configured universe). Without this key a
# partial-coverage run is indistinguishable from a full-coverage one during
# promotion review or /ml-diagnostics inspection. Always present, empty list
# when nothing was dropped.
MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS: Final[str] = "dropped_instruments_for_coverage"

# Trailing window (prior bars, per instrument per feature) the MedMAD outlier
# clip measures each value against (FeatureBuilder.medmad_clip_series). Training
# clips every feature series with it; inference replays the same clip on the
# current bar, so it must read this many prior bars plus the current one.
MEDMAD_ROLL_CAP: Final[int] = 50

# Saved-model metadata key naming the platform ML job whose persisted trainer
# config produced the artifact. The model_version hash does not cover the whole
# trainer config (label horizon / target spec are outside it), so this is the
# only way to rebuild the model's exact training matrix over another window —
# which the ML OOS admission IC needs. Present only when the trainer
# ran under a platform job (``config["job_id"]``); a local/CLI run has none.
MODEL_METADATA_FIELD_TRAINING_JOB_ID: Final[str] = "training_job_id"

# Saved-model metadata key holding the model's human-readable name, computed once at launch
# (rivus.application.research.ml.model.display_name) and stamped with the spine fields. Absent on
# models trained
# before it existed and on local/CLI runs; a cache-hit model keeps the first run's name.
MODEL_METADATA_FIELD_DISPLAY_NAME: Final[str] = "display_name"

# Saved-model metadata key recording the forward-return label horizon, in bars,
# of the booster ml_score scores (a multi-head model's global metadata: its first
# head's). An ml_score strategy must rebalance at exactly this cadence
# (MLModelAlphaFamily checks it at load). Already in the version hash's
# hyperparams. Absent on older artifacts, which the backtest
# worker checks from their training job's config instead
# (ml_variant_cadence.model_label_horizon).
MODEL_METADATA_FIELD_LABEL_HORIZON_BARS: Final[str] = "label_horizon_bars"

# Saved-model metadata keys walk-forward fold selection reads: the label type a
# fold was trained on, and when it was trained (deterministic tie-break between
# folds whose training_window_end is identical).
MODEL_METADATA_FIELD_LABEL_TYPE: Final[str] = "label_type"
MODEL_METADATA_FIELD_TRAINED_AT: Final[str] = "trained_at"

# Saved-model metadata keys the walk-forward parent check reads off every fold.
MODEL_METADATA_FIELD_FEATURE_SET: Final[str] = "feature_set"
MODEL_METADATA_FIELD_INSTRUMENTS: Final[str] = "instruments"
MODEL_METADATA_FIELD_MULTI_HEAD: Final[str] = "multi_head"

# Where a walk-forward caller finds the training_job_id to select folds by.
WALK_FORWARD_TRAINING_JOB_ID_HINT: Final[str] = (
    "training_job_id = the job id returned by start_ml_training / get_ml_model.training_job_id"
)

TRAINING_WINDOW_END_DATE_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")

# Number of fields in DiagnosticsReport.target_stats:
# (mean, std, skew, kurtosis, min, max, pct_positive). Consumers index this
# tuple positionally (research/ml_training_log.py::_populate_job_from_diagnostics,
# rivus/core/research/ml/diagnostics_renderer.py), so the width is contractual.
TARGET_STATS_FIELD_COUNT: Final[int] = 7

# The raw OHLCV columns exposed as ML features when
# FeatureSourceKind.RAW_OHLCV is selected. Order is contractual — it fixes the
# training-matrix column order for this source (FeatureBuilder.get_feature_names
# and extract_full_ohlcv both iterate this tuple), so a model's stored feature
# names line up with the matrix it was trained on. Each name must be an
# attribute of Bar.
RAW_OHLCV_FEATURE_NAMES: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")

# Minimum instruments a single timestamp's cross-section must hold to yield an IC
# (same floor as the residual
# evaluator). Thinner timestamps are dropped, never zero-filled.
MIN_CROSS_SECTION_INSTRUMENTS: Final[int] = 5

# Model-metadata / diagnostics / IC-decay-state field naming the IC definition.
IC_DEFINITION_FIELD: Final[str] = "ic_definition"

# Saved-model metadata flag indicating the model was fit under per-date index membership
# (``MembershipSchedule``), so inference filters/ranks strictly over active members on each bar
# rather than requiring the OOS window union to match the training window union identically.
MODEL_METADATA_FIELD_PER_DATE_MEMBERSHIP: Final[str] = "per_date_membership"

# Standing order 13: the run fails when more than this share of scheduled folds failed (and
# always when the LATEST fold failed, which would ship an older fold's model as "latest").
MAX_SKIPPED_FOLD_FRACTION: Final[float] = 0.20
