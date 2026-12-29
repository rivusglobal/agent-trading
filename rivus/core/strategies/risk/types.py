"""Small value types and enums of ``rivus.core.strategies.risk``."""

import math
from dataclasses import dataclass
from enum import StrEnum


class ConstraintKind(StrEnum):
    GROSS = "gross"
    NET = "net"
    PER_INSTRUMENT = "per_instrument"
    TURNOVER = "turnover"
    MAX_TRADE = "max_trade"


@dataclass(frozen=True)
class BindingConstraint:
    """``instrument`` is set for PER_INSTRUMENT and MAX_TRADE, None for portfolio-wide kinds.

    ``value_usd`` is the measured quantity; for an infeasible solve, the smallest value it can take
    given the other limits.
    """

    kind: ConstraintKind
    limit_usd: float
    value_usd: float
    instrument: str | None = None


@dataclass(frozen=True)
class ConstraintSpec:
    """A USD limit on one constraint kind.

    GROSS sum|x|, NET |sum x|, PER_INSTRUMENT |x_i|, TURNOVER sum|x - x0|, MAX_TRADE |x_i - x0_i|,
    each <= a finite non-negative limit; omit the spec for no limit.
    """

    kind: ConstraintKind
    limit_usd: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.limit_usd) or self.limit_usd < 0:
            raise ValueError(f"limit_usd must be finite and >= 0, got {self.limit_usd}")


@dataclass(frozen=True)
class ObjectiveTerms:
    """utility = alpha - risk - turnover_cost, all in alpha units."""

    alpha: float
    risk: float
    turnover_cost: float

    @property
    def utility(self) -> float:
        return self.alpha - self.risk - self.turnover_cost


class OptimizationStatus(StrEnum):
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    SOLVER_FAILED = "solver_failed"
    INVALID_COVARIANCE = "invalid_covariance"
    INVALID_INPUT = "invalid_input"


class SignLock(StrEnum):
    """LONG_ONLY pins a name to x >= 0, SHORT_ONLY to x <= 0."""

    LONG_ONLY = "long_only"
    SHORT_ONLY = "short_only"


@dataclass(frozen=True)
class SuggestedRelaxation:
    """Relaxing only ``kind`` to ``required_limit_usd`` (others unchanged) restores feasibility."""

    kind: ConstraintKind
    current_limit_usd: float
    required_limit_usd: float


@dataclass(frozen=True)
class OptimizationResult:
    """Outcome of ``QPOptimizer.solve_detailed``.

    ``target_weights`` and ``trades`` (USD, aligned with ``instruments``) and ``objective`` are
    populated only when status is OPTIMAL; otherwise they are empty/None so a failed solve can
    never be traded by accident. ``binding_constraints`` lists active limits when OPTIMAL and the
    violated limits when INFEASIBLE. ``suggested_relaxation`` is set only when INFEASIBLE.
    """

    status: OptimizationStatus
    instruments: tuple[str, ...]
    target_weights: tuple[float, ...]
    trades: tuple[float, ...]
    objective: ObjectiveTerms | None
    binding_constraints: tuple[BindingConstraint, ...]
    warnings: tuple[str, ...]
    suggested_relaxation: SuggestedRelaxation | None = None

    def __post_init__(self) -> None:
        if self.status == OptimizationStatus.OPTIMAL:
            if self.objective is None:
                raise ValueError("an optimal result must carry objective terms")
            if not len(self.instruments) == len(self.target_weights) == len(self.trades):
                raise ValueError("an optimal result needs one weight and trade per instrument")
        elif self.target_weights or self.trades or self.objective is not None:
            raise ValueError(f"a {self.status.value} result must not carry weights or objective")

    def weights_by_instrument(self) -> dict[str, float]:
        return dict(zip(self.instruments, self.target_weights, strict=True))
