"""Strategy-level portfolio allocation over aligned net-of-cost out-of-sample return streams.

Objective per period, over long-only strategy weights ``w`` (fractions of capital):
``max mu.w - (risk_aversion / 2) w'Sigma w - kappa |w - w_prev|_1``
subject to ``min_weight <= w_i <= max_weight`` and ``sum(w) <= gross_cap``. ``mu`` is the sample
mean and ``Sigma`` the Ledoit-Wolf covariance of the supplied streams. Pure calculator: no orders,
no broker, no fallback sizing; a non-optimal solve carries no weights.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from rivus.core.strategies.risk.constant import (
    ALLOCATOR_BINDING_TOLERANCE,
    QP_PSD_EIGENVALUE_TOLERANCE,
    QP_SOLVER_ADAPTIVE_RHO_INTERVAL,
    QP_SOLVER_EPS_ABS,
    QP_SOLVER_EPS_REL,
    QP_SOLVER_MAX_ITER,
    QP_SOLVER_STATUS_INFEASIBLE_PREFIX,
    QP_SOLVER_STATUS_SOLVED,
    QP_SOLVER_TIME_LIMIT_S,
)
from rivus.core.strategies.risk.ledoit_wolf import LedoitWolfShrinkage
from rivus.core.strategies.risk.types import OptimizationStatus


class AllocationLimit(StrEnum):
    MAX_WEIGHT = "max_weight"
    MIN_WEIGHT = "min_weight"
    GROSS_CAP = "gross_cap"


@dataclass(frozen=True)
class BindingAllocationLimit:
    """``strategy`` is None for GROSS_CAP."""

    limit: AllocationLimit
    strategy: str | None


@dataclass(frozen=True)
class StrategyReturns:
    """Aligned per-period net-of-cost returns, shape ``(T, N)``, one column per strategy."""

    strategies: tuple[str, ...]
    returns: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.returns.ndim != 2 or self.returns.shape[1] != len(self.strategies):
            raise ValueError(
                f"returns shape {self.returns.shape} does not match "
                f"{len(self.strategies)} strategies"
            )
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategy names must be unique")
        if not np.all(np.isfinite(self.returns)):
            raise ValueError("returns contain non-finite values")
        if np.any(self.returns.std(axis=0) == 0.0):
            raise ValueError("a strategy return stream has zero variance")


@dataclass(frozen=True)
class AllocatorConfig:
    """All fields are required; ``previous_weights`` is all zeros for a first allocation."""

    max_weight: float
    gross_cap: float
    min_weight: float
    risk_aversion: float
    turnover_cost: float
    previous_weights: tuple[float, ...]
    min_obs_per_strategy: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_weight <= self.max_weight:
            raise ValueError("require 0 <= min_weight <= max_weight")
        if self.gross_cap <= 0.0 or self.risk_aversion <= 0.0 or self.turnover_cost < 0.0:
            raise ValueError("require gross_cap > 0, risk_aversion > 0, turnover_cost >= 0")
        if self.min_obs_per_strategy < 1:
            raise ValueError("min_obs_per_strategy must be >= 1")
        if not all(np.isfinite(self.previous_weights)):
            raise ValueError("previous_weights must be finite")


@dataclass(frozen=True)
class AllocationResult:
    """Weights, expected return, and risk contributions exist only when status is OPTIMAL.

    ``risk_contributions`` are ``w_i (Sigma w)_i / sqrt(w' Sigma w)`` and sum to portfolio
    volatility.
    """

    status: OptimizationStatus
    strategies: tuple[str, ...]
    weights: tuple[float, ...]
    expected_return: float | None
    risk_contributions: tuple[float, ...]
    binding: tuple[BindingAllocationLimit, ...]

    def __post_init__(self) -> None:
        if self.status != OptimizationStatus.OPTIMAL and (
            self.weights or self.risk_contributions or self.expected_return is not None
        ):
            raise ValueError(f"a {self.status.value} result must not carry weights")


def _empty(status: OptimizationStatus, strategies: tuple[str, ...]) -> AllocationResult:
    return AllocationResult(status, strategies, (), None, (), ())


def allocate(data: StrategyReturns, config: AllocatorConfig) -> AllocationResult:
    t, n = data.returns.shape
    if len(config.previous_weights) != n:
        raise ValueError("previous_weights needs one entry per strategy")
    if t < config.min_obs_per_strategy * n:
        raise ValueError(
            f"history too short: T={t} < {config.min_obs_per_strategy} * N={n} observations"
        )
    mu = data.returns.mean(axis=0)
    sigma = LedoitWolfShrinkage().estimate(data.returns).matrix
    if np.linalg.eigvalsh(sigma).min() < -QP_PSD_EIGENVALUE_TOLERANCE:
        return _empty(OptimizationStatus.INVALID_COVARIANCE, data.strategies)
    if config.min_weight * n > config.gross_cap:
        return _empty(OptimizationStatus.INFEASIBLE, data.strategies)

    import osqp
    import scipy.sparse as sp

    prev = np.asarray(config.previous_weights, dtype=np.float64)
    eye = sp.identity(n, format="csc")
    zero = sp.csc_matrix((n, n))
    quad = sp.block_diag([config.risk_aversion * sigma, zero], format="csc")
    linear = np.concatenate([-mu, np.full(n, config.turnover_cost)])
    # z = [w, trade]; trade >= w - prev, trade >= prev - w, w in [min, max], sum(w) <= gross.
    rows = sp.vstack(
        [
            sp.hstack([-eye, eye]),
            sp.hstack([eye, eye]),
            sp.hstack([eye, zero]),
            sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, n))]),
        ],
        format="csc",
    )
    lower = np.concatenate([-prev, prev, np.full(n, config.min_weight), [-np.inf]])
    upper = np.concatenate(
        [np.full(2 * n, np.inf), np.full(n, config.max_weight), [config.gross_cap]]
    )

    solver = osqp.OSQP()
    solver.setup(
        sp.triu(quad, format="csc"),
        linear,
        rows,
        lower,
        upper,
        eps_abs=QP_SOLVER_EPS_ABS,
        eps_rel=QP_SOLVER_EPS_REL,
        max_iter=QP_SOLVER_MAX_ITER,
        time_limit=QP_SOLVER_TIME_LIMIT_S,
        adaptive_rho_interval=QP_SOLVER_ADAPTIVE_RHO_INTERVAL,
        polishing=True,
        verbose=False,
    )
    solved = solver.solve(raise_error=False)
    status = solved.info.status
    if status.startswith(QP_SOLVER_STATUS_INFEASIBLE_PREFIX):
        return _empty(OptimizationStatus.INFEASIBLE, data.strategies)
    if status != QP_SOLVER_STATUS_SOLVED:
        return _empty(OptimizationStatus.SOLVER_FAILED, data.strategies)

    w = np.clip(solved.x[:n], config.min_weight, config.max_weight)
    variance = float(w @ sigma @ w)
    contributions = (
        w * (sigma @ w) / np.sqrt(variance) if variance > 0.0 else np.zeros(n, dtype=np.float64)
    )
    binding = tuple(
        BindingAllocationLimit(limit, name)
        for name, wi in zip(data.strategies, w, strict=True)
        for limit, hit in (
            (AllocationLimit.MAX_WEIGHT, wi >= config.max_weight - ALLOCATOR_BINDING_TOLERANCE),
            (AllocationLimit.MIN_WEIGHT, wi <= config.min_weight + ALLOCATOR_BINDING_TOLERANCE),
        )
        if hit
    ) + (
        (BindingAllocationLimit(AllocationLimit.GROSS_CAP, None),)
        if w.sum() >= config.gross_cap - ALLOCATOR_BINDING_TOLERANCE
        else ()
    )
    return AllocationResult(
        OptimizationStatus.OPTIMAL,
        data.strategies,
        tuple(float(x) for x in w),
        float(mu @ w),
        tuple(float(x) for x in contributions),
        binding,
    )


def inverse_volatility_weights(data: StrategyReturns, gross_cap: float) -> tuple[float, ...]:
    """Baseline: weight proportional to 1 / sample volatility, scaled to sum to ``gross_cap``."""
    inverse_vol = 1.0 / data.returns.std(axis=0, ddof=1)
    return tuple(float(x) for x in gross_cap * inverse_vol / inverse_vol.sum())
