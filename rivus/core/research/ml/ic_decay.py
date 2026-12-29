"""Live IC-decay monitoring for promoted ML models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from rivus.core.contracts.constant import MlIcDecayStatus
from rivus.core.research.ml.constant import (
    DEFAULT_IC_DECAY_ABS_THRESHOLD,
    DEFAULT_IC_DECAY_MIN_SAMPLES,
    DEFAULT_IC_DECAY_MIN_TIMESTAMPS,
    DEFAULT_IC_DECAY_REL_DROP,
)
from rivus.core.research.ml.ic import cross_sectional_rank_ic
from rivus.core.research.ml.types import IcDefinition, IcMeasurement

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingBaseline:
    """The model's recorded training-time IC and the definition it was recorded under."""

    ic: float
    ic_definition: IcDefinition


@dataclass(frozen=True)
class ScoredRows:
    """Recent scored rows: predictions, realized targets, the cross-section key (bar timestamp)
    and the instrument id per row, aligned row for row."""

    predictions: np.ndarray
    targets: np.ndarray
    timestamps: Sequence[object]
    instruments: Sequence[str]


@dataclass(frozen=True)
class IcDecayThresholds:
    """Explicit decay thresholds (none is defaulted inside :meth:`IcDecayResult.classify`)."""

    abs_threshold: float
    rel_drop: float
    min_samples: int
    min_timestamps: int


@dataclass(frozen=True)
class IcDecayResult:
    """Outcome of one live IC-decay measurement.

    Attributes:
        status: the classified :class:`MlIcDecayStatus`.
        live_ic: the measured live IC (``nan`` when not measurable).
        live_ic_definition: definition of ``live_ic`` (always the current metric).
        training_ic_definition: definition of the ``training_ic`` baseline.
        training_ic: the model's recorded training-time IC used as the baseline.
        n_samples: number of scored rows the live IC was measured over.
        n_timestamps: number of qualifying cross-sections behind ``live_ic``.
        reason: human-readable explanation of the classification.
    """

    status: MlIcDecayStatus
    live_ic: float
    training_ic: float
    n_samples: int
    n_timestamps: int
    reason: str
    live_ic_definition: IcDefinition
    training_ic_definition: IcDefinition

    @property
    def decayed(self) -> bool:
        """True iff the model is classified DECAYED."""
        return self.status is MlIcDecayStatus.DECAYED

    @classmethod
    def definition_mismatch(
        cls,
        measurement: IcMeasurement,
        *,
        live_ic_definition: IcDefinition,
        training_ic_definition: IcDefinition,
    ) -> "IcDecayResult":
        """INSUFFICIENT_DATA result for a baseline under a different IC definition."""
        return cls(
            status=MlIcDecayStatus.INSUFFICIENT_DATA,
            live_ic=measurement.live_ic,
            training_ic=measurement.training_ic,
            n_samples=measurement.n_samples,
            n_timestamps=measurement.n_timestamps,
            reason=(
                f"ic definition mismatch: baseline training_ic is "
                f"{training_ic_definition.value} but live_ic is "
                f"{live_ic_definition.value}; values are not comparable — "
                "retrain the model to record a baseline under the live definition"
            ),
            live_ic_definition=live_ic_definition,
            training_ic_definition=training_ic_definition,
        )

    @classmethod
    def classify(
        cls,
        measurement: IcMeasurement,
        thresholds: IcDecayThresholds,
        *,
        live_ic_definition: IcDefinition,
        training_ic_definition: IcDefinition,
    ) -> "IcDecayResult":
        """Classify a live IC measurement against the decay thresholds.

        Rules (fail loud, no silent defaults — all thresholds are explicit args):
        - ``training_ic_definition != live_ic_definition`` ->
          :attr:`MlIcDecayStatus.INSUFFICIENT_DATA` with a reason naming both
          definitions. The two values are different metrics and are never compared.
        - Fewer than ``min_samples`` scored rows, or a non-finite ``live_ic`` ->
          :attr:`MlIcDecayStatus.INSUFFICIENT_DATA`.
        - Fewer than ``min_timestamps`` qualifying cross-sections ->
          :attr:`MlIcDecayStatus.INSUFFICIENT_DATA` (a mean over a handful of
          cross-sections is too noisy to call decay; see
          ``DEFAULT_IC_DECAY_MIN_TIMESTAMPS``).
        - ``live_ic <= abs_threshold`` -> :attr:`MlIcDecayStatus.DECAYED`
          (absolute-floor breach).
        - When ``training_ic > 0`` and ``live_ic`` has dropped by at least
          ``rel_drop`` fraction of ``training_ic`` -> :attr:`MlIcDecayStatus.DECAYED`
          (relative erosion), even if still above the floor.
        - Otherwise :attr:`MlIcDecayStatus.OK`.
        """
        live_ic, training_ic = measurement.live_ic, measurement.training_ic
        n_samples, n_timestamps = measurement.n_samples, measurement.n_timestamps
        abs_threshold, rel_drop = thresholds.abs_threshold, thresholds.rel_drop
        min_samples, min_timestamps = thresholds.min_samples, thresholds.min_timestamps
        if training_ic_definition is not live_ic_definition:
            return cls.definition_mismatch(
                measurement,
                live_ic_definition=live_ic_definition,
                training_ic_definition=training_ic_definition,
            )
        if n_samples < min_samples or not np.isfinite(live_ic):
            return cls(
                status=MlIcDecayStatus.INSUFFICIENT_DATA,
                live_ic=live_ic,
                training_ic=training_ic,
                n_samples=n_samples,
                n_timestamps=n_timestamps,
                reason=(
                    f"insufficient live data: n_samples={n_samples} "
                    f"(min {min_samples}), live_ic={live_ic}"
                ),
                live_ic_definition=live_ic_definition,
                training_ic_definition=training_ic_definition,
            )
        if n_timestamps < min_timestamps:
            return cls(
                status=MlIcDecayStatus.INSUFFICIENT_DATA,
                live_ic=live_ic,
                training_ic=training_ic,
                n_samples=n_samples,
                n_timestamps=n_timestamps,
                reason=(
                    f"insufficient cross-sections: n_timestamps={n_timestamps} "
                    f"(min {min_timestamps}) qualifying timestamps, live_ic={live_ic:.4f}"
                ),
                live_ic_definition=live_ic_definition,
                training_ic_definition=training_ic_definition,
            )
        if live_ic <= abs_threshold:
            return cls(
                status=MlIcDecayStatus.DECAYED,
                live_ic=live_ic,
                training_ic=training_ic,
                n_samples=n_samples,
                n_timestamps=n_timestamps,
                reason=(
                    f"absolute-floor breach: live_ic={live_ic:.4f} "
                    f"<= abs_threshold={abs_threshold:.4f}"
                ),
                live_ic_definition=live_ic_definition,
                training_ic_definition=training_ic_definition,
            )
        if training_ic > 0.0:
            drop_fraction = (training_ic - live_ic) / training_ic
            if drop_fraction >= rel_drop:
                return cls(
                    status=MlIcDecayStatus.DECAYED,
                    live_ic=live_ic,
                    training_ic=training_ic,
                    n_samples=n_samples,
                    n_timestamps=n_timestamps,
                    reason=(
                        f"relative erosion: live_ic={live_ic:.4f} is a "
                        f"{drop_fraction:.0%} drop from training_ic={training_ic:.4f} "
                        f"(>= {rel_drop:.0%})"
                    ),
                    live_ic_definition=live_ic_definition,
                    training_ic_definition=training_ic_definition,
                )
        return cls(
            status=MlIcDecayStatus.OK,
            live_ic=live_ic,
            training_ic=training_ic,
            n_samples=n_samples,
            n_timestamps=n_timestamps,
            reason=(
                f"live_ic={live_ic:.4f} above abs_threshold={abs_threshold:.4f} "
                f"and within relative tolerance of training_ic={training_ic:.4f}"
            ),
            live_ic_definition=live_ic_definition,
            training_ic_definition=training_ic_definition,
        )


class IcDecayMonitor:
    """Measures live IC on promoted-model predictions and classifies decay."""

    def __init__(
        self,
        *,
        abs_threshold: float = DEFAULT_IC_DECAY_ABS_THRESHOLD,
        rel_drop: float = DEFAULT_IC_DECAY_REL_DROP,
        min_samples: int = DEFAULT_IC_DECAY_MIN_SAMPLES,
        min_timestamps: int = DEFAULT_IC_DECAY_MIN_TIMESTAMPS,
    ) -> None:
        self._thresholds = IcDecayThresholds(abs_threshold, rel_drop, min_samples, min_timestamps)

    def evaluate(
        self, rows: ScoredRows, baseline: TrainingBaseline, model_id: Optional[str] = None
    ) -> IcDecayResult:
        """Compute live IC and classify it, logging a structured warning on decay.

        A baseline recorded under another IC definition is refused.
        """
        # Only the mean IC is consumed here; the t-stat (and so the horizon) is not.
        measured = cross_sectional_rank_ic(
            rows.predictions,
            rows.targets,
            rows.timestamps,
            rows.instruments,
            label_horizon_bars=1,
        )
        result = IcDecayResult.classify(
            IcMeasurement(
                live_ic=measured.mean_ic,
                training_ic=baseline.ic,
                n_samples=len(rows.targets),
                n_timestamps=measured.n_timestamps,
            ),
            self._thresholds,
            live_ic_definition=IcDefinition.CROSS_SECTIONAL_RANK_IC_V2,
            training_ic_definition=baseline.ic_definition,
        )
        if result.status is MlIcDecayStatus.INSUFFICIENT_DATA:
            logger.warning(
                "ml_ic_decay_insufficient_data",
                extra={"model_id": model_id, "reason": result.reason},
            )
        if result.decayed:
            logger.warning(
                "ml_ic_decay_detected",
                extra={
                    "model_id": model_id,
                    "live_ic": result.live_ic,
                    "training_ic": result.training_ic,
                    "n_samples": result.n_samples,
                    "abs_threshold": self._thresholds.abs_threshold,
                    "rel_drop": self._thresholds.rel_drop,
                    "reason": result.reason,
                },
            )
        return result
