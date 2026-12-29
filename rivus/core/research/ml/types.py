"""Small value types and enums of ``rivus.core.research.ml``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class CrossSectionalIcResult:
    """Cross-sectional rank IC over a panel.

    Attributes:
        mean_ic: mean over qualifying timestamps of the cross-instrument Spearman;
            ``nan`` when no timestamp qualifies (never 0.0).
        ic_std: sample std (ddof=1) of the per-timestamp ICs; ``nan`` below 2 timestamps.
        n_timestamps: number of qualifying timestamps.
        label_horizon_bars: label horizon used to shrink the effective sample size.
        t_stat: ``mean_ic / (ic_std / sqrt(n_timestamps / label_horizon_bars))``;
            ``nan`` when undefined. Recorded, never gated.
    """

    mean_ic: float
    ic_std: float
    n_timestamps: int
    label_horizon_bars: int
    t_stat: float


class IcDefinition(StrEnum):
    """Which IC metric a recorded ``val_ic`` / ``training_ic`` value is.

    Values under different definitions are never comparable.
    """

    PER_INSTRUMENT_V1 = "per_instrument_v1"  # mean over instruments of a time-series Spearman
    CROSS_SECTIONAL_RANK_IC_V2 = "cross_sectional_rank_ic_v2"  # mean over timestamps of the
    # cross-instrument Spearman (doctrine Rank IC)

    @classmethod
    def from_record(cls, raw: str | None) -> "IcDefinition":
        """Resolve a persisted ``ic_definition`` field; ABSENT (``None``) means v1."""
        if raw is None:
            return cls.PER_INSTRUMENT_V1
        return cls(raw)


@dataclass(frozen=True)
class IcMeasurement:
    """Live IC, training-time IC baseline and the sample counts behind the live IC."""

    live_ic: float
    training_ic: float
    n_samples: int
    n_timestamps: int


class TrainWindowPolicy(StrEnum):
    """How each walk-forward fold selects its training rows."""

    TRAILING = "trailing"
    EXPANDING = "expanding"
