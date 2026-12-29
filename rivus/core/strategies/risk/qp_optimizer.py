"""Quadratic Programming Portfolio Optimizer"""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Mapping

import numpy as np

from rivus.core.strategies.risk.constant import (
    QP_BINDING_RELATIVE_TOLERANCE,
    QP_FEASIBILITY_RELATIVE_TOLERANCE,
    QP_LP_STATUS_INFEASIBLE,
    QP_PSD_EIGENVALUE_TOLERANCE,
    QP_RELAXATION_TIE_TOLERANCE,
    QP_SOLVER_MAX_ITER,
    QP_SOLVER_STATUS_INFEASIBLE_PREFIX,
    QP_SOLVER_STATUS_SOLVED,
    QP_SOLVER_TIME_LIMIT_S,
    QP_SYMMETRY_TOLERANCE,
)
from rivus.core.strategies.risk.ledoit_wolf import LedoitWolfShrinkage, ShrinkageTarget
from rivus.core.strategies.risk.osqp_epigraph import EpigraphQP, solve_epigraph
from rivus.core.strategies.risk.types import (
    BindingConstraint,
    ConstraintKind,
    ConstraintSpec,
    ObjectiveTerms,
    OptimizationResult,
    OptimizationStatus,
    SignLock,
    SuggestedRelaxation,
)


class QPOptimizationError(RuntimeError):
    def __init__(self, result: OptimizationResult) -> None:
        super().__init__(f"QP optimization {result.status.value}: {list(result.warnings)}")
        self.result = result


_NO_SIGN_LOCKS: Mapping[str, SignLock] = MappingProxyType({})


@dataclass(frozen=True)
class QPConfig:
    """Configuration for the quadratic programming portfolio optimizer.

    All monetary parameters are USD.
    """

    lambda_risk: float = 0.1
    """Risk aversion: penalizes the variance of the holdings via x^T Σ x."""

    kappa_impact: float = 0.001
    """Transaction cost per unit traded (absolute-value penalty on Δpos)."""

    max_gross_usd: float = 10000.0
    """Maximum total gross exposure in USD (sum of |pos| across instruments)."""

    max_pos_usd: float = 2000.0
    """Maximum absolute notional per instrument in USD."""

    max_net_fraction: float = 0.667
    """Net exposure cap as fraction of max_gross_usd.
    Enforced as |sum(x)| ≤ max_gross_usd * max_net_fraction."""

    solver_max_iter: int = QP_SOLVER_MAX_ITER
    """Iteration limit of one solve; reaching it is SOLVER_FAILED, never a partial result."""

    solver_time_limit_s: float = QP_SOLVER_TIME_LIMIT_S
    """Wall-clock limit of one solve in seconds; reaching it is SOLVER_FAILED."""

    def __post_init__(self) -> None:
        for name in (
            "lambda_risk",
            "kappa_impact",
            "max_gross_usd",
            "max_pos_usd",
            "max_net_fraction",
            "solver_time_limit_s",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        if self.lambda_risk < 0:
            raise ValueError(f"lambda_risk must be >= 0, got {self.lambda_risk}")
        if self.kappa_impact < 0:
            raise ValueError(f"kappa_impact must be >= 0, got {self.kappa_impact}")
        if self.max_gross_usd <= 0:
            raise ValueError(f"max_gross_usd must be > 0, got {self.max_gross_usd}")
        if self.max_pos_usd <= 0:
            raise ValueError(f"max_pos_usd must be > 0, got {self.max_pos_usd}")
        if self.solver_max_iter < 1:
            raise ValueError(f"solver_max_iter must be >= 1, got {self.solver_max_iter}")
        if self.solver_time_limit_s <= 0:
            raise ValueError(f"solver_time_limit_s must be > 0, got {self.solver_time_limit_s}")
        if not (0 < self.max_net_fraction <= 1.0):
            raise ValueError(
                f"max_net_fraction must satisfy 0 < max_net_fraction <= 1.0, "
                f"got {self.max_net_fraction}"
            )


class QPOptimizer:
    """Portfolio optimizer: one convex quadratic program per solve.

    Maximises ``alpha.x - lambda x'Sigma x - kappa |x - x0|`` over signed notional USD targets ``x``
    (risk on holdings, cost on trades). There is no fallback sizing: an invalid covariance,
    infeasible constraints or a solver failure is reported through ``OptimizationStatus``
    (``solve_detailed``) or raised as ``QPOptimizationError`` (``solve``).
    """

    def __init__(self, config: QPConfig) -> None:
        self.config = config

    def solve(
        self,
        scores: Dict[str, float],
        current_positions: Dict[str, float],
        covariance: np.ndarray,
    ) -> Dict[str, float]:
        """Solve for target notional positions.

        Raises:
            QPOptimizationError: the solve was not OPTIMAL; ``.result`` carries the status.
        ``covariance`` rows are ordered by ``scores.keys()``; positions and targets are signed
        notional USD.
        """
        result = self.solve_detailed(scores, current_positions, covariance)
        if result.status != OptimizationStatus.OPTIMAL:
            raise QPOptimizationError(result)
        return result.weights_by_instrument()

    def solve_detailed(
        self,
        scores: Dict[str, float],
        current_positions: Dict[str, float],
        covariance: np.ndarray,
        constraints: tuple[ConstraintSpec, ...] = (),
        sign_locks: Mapping[str, SignLock] = _NO_SIGN_LOCKS,
    ) -> OptimizationResult:
        """Solve and return the full typed result.

        ``constraints`` may add TURNOVER / MAX_TRADE limits and tighten the config's GROSS, NET and
        PER_INSTRUMENT ones (the smaller wins); ``sign_locks`` pins an instrument long or short.
        """
        instruments = tuple(scores.keys())
        n = len(instruments)
        if n == 0:
            return OptimizationResult(
                status=OptimizationStatus.OPTIMAL,
                instruments=(),
                target_weights=(),
                trades=(),
                objective=ObjectiveTerms(alpha=0.0, risk=0.0, turnover_cost=0.0),
                binding_constraints=(),
                warnings=(),
            )

        rejected = self._input_problem(scores, current_positions, covariance, sign_locks)
        if rejected is not None:
            return self._failed(rejected[0], instruments, (rejected[1],))
        alpha = np.array([scores[sym] for sym in instruments], dtype=float)
        current_pos = np.array([current_positions[sym] for sym in instruments], dtype=float)

        limits = self._limits(constraints)
        pos_limit = limits[ConstraintKind.PER_INSTRUMENT]
        lower, upper = self._position_box(instruments, current_pos, limits, sign_locks)

        infeasible = self._infeasibility(
            instruments, current_pos, (lower, upper), limits, joint=False
        )
        if infeasible is not None:
            violated, relaxation = infeasible
            return self._failed(
                OptimizationStatus.INFEASIBLE,
                instruments,
                ("constraints cannot all be satisfied",),
                binding=violated,
                relaxation=relaxation,
            )

        lam = self.config.lambda_risk
        kappa = self.config.kappa_impact

        # Solve in units of the unconstrained-optimum scale (the gross limit when there is no
        # risk term) with the objective divided by its alpha term, so P and q are O(1) and the
        # solver tolerances mean the same at 1 USD and 1e9 USD.
        alpha_scale = float(np.max(np.abs(alpha))) if np.any(alpha != 0.0) else 1.0
        gross_limit = limits[ConstraintKind.GROSS]
        risk_curvature = 2.0 * lam * float(np.max(np.diag(covariance)))
        unit = min(gross_limit, alpha_scale / risk_curvature) if risk_curvature > 0 else gross_limit
        scaled_limits = {kind: value / unit for kind, value in limits.items()}
        scaled_current = current_pos / unit

        # Epigraph form over z = [x, a, t] with a >= |x| and t >= |x - x0|: gross is sum(a),
        # cost and turnover are sum(t). minimise 1/2 z'Pz + q'z, P = blockdiag(2 lam Sigma, 0, 0).
        matrix, offset = self._stack(self._rows(n, scaled_current, scaled_limits))
        z_lower = np.concatenate([lower / unit, np.zeros(2 * n)])
        z_upper = np.concatenate([upper / unit, np.full(n, pos_limit / unit), np.full(n, np.inf)])
        warnings: list[str] = (
            ["current_positions_outside_limits: the target is projected inside the limits"]
            if np.any(np.abs(current_pos) > pos_limit)
            else []
        )

        solved = solve_epigraph(
            EpigraphQP(
                n=n,
                constraint_matrix=matrix,
                constraint_offset=offset,
                z_lower=z_lower,
                z_upper=z_upper,
                covariance=covariance,
                linear=np.concatenate(
                    [-alpha / alpha_scale, np.zeros(n), np.full(n, kappa / alpha_scale)]
                ),
                risk_scale=2.0 * lam * unit / alpha_scale,
                max_iter=self.config.solver_max_iter,
                time_limit_s=self.config.solver_time_limit_s,
            )
        )
        status = solved.status
        if status != QP_SOLVER_STATUS_SOLVED:
            joint = (
                self._infeasibility(instruments, current_pos, (lower, upper), limits, joint=True)
                if status.startswith(QP_SOLVER_STATUS_INFEASIBLE_PREFIX)
                else None
            )
            if joint is None:
                return self._failed(
                    OptimizationStatus.SOLVER_FAILED,
                    instruments,
                    (f"the solve stopped: {solved.status}", *warnings),
                )
            violated, relaxation = joint
            return self._failed(
                OptimizationStatus.INFEASIBLE,
                instruments,
                ("constraints cannot all be satisfied",),
                binding=violated,
                relaxation=relaxation,
            )

        if not np.all(np.isfinite(solved.x)):
            return self._failed(
                OptimizationStatus.SOLVER_FAILED,
                instruments,
                ("the solve returned a non-finite solution", *warnings),
            )
        target = solved.x[:n] * unit
        violation = self._limit_violation(target, target - current_pos, limits)
        if violation is None and self._outside_box(target, lower, upper):
            violation = ConstraintKind.PER_INSTRUMENT
        if violation is not None:
            return self._failed(
                OptimizationStatus.SOLVER_FAILED,
                instruments,
                (f"the solution violates the {violation} limit", *warnings),
            )
        target = self._project(target, lower, upper, limits)
        delta = target - current_pos
        objective_terms = ObjectiveTerms(
            alpha=float(alpha @ target),
            risk=float(lam * target @ covariance @ target),
            turnover_cost=float(kappa * np.sum(np.abs(delta))),
        )
        if not np.isfinite(objective_terms.utility):
            return self._failed(
                OptimizationStatus.SOLVER_FAILED,
                instruments,
                ("objective terms are not finite at the solution", *warnings),
            )
        return OptimizationResult(
            status=OptimizationStatus.OPTIMAL,
            instruments=instruments,
            target_weights=tuple(float(v) for v in target),
            trades=tuple(float(v) for v in delta),
            objective=objective_terms,
            binding_constraints=self._binding(instruments, target, delta, limits),
            warnings=tuple(warnings),
        )

    def solve_from_returns(
        self,
        scores: Dict[str, float],
        current_positions: Dict[str, float],
        returns: np.ndarray,
    ) -> Dict[str, float]:
        """Solve using a Ledoit-Wolf shrunk covariance as Sigma.

        Identical to :meth:`solve` except the risk matrix is derived from a real
        return series via the Ledoit-Wolf constant-correlation shrinkage
        estimator rather than supplied directly. The shrunk covariance is a
        drop-in replacement for the naive sample covariance: it is better
        conditioned and full-rank far more often, so it avoids the
        ``invalid_covariance`` rejection on short return windows. The
        QP objective and constraints are unchanged.
        ``returns`` is (T, N) with N in ``scores`` order.
        """
        n = len(scores)
        if returns.shape[1] != n:
            raise ValueError(
                f"returns has {returns.shape[1]} columns but scores has {n} "
                f"instruments; columns must align with scores order."
            )

        shrunk = LedoitWolfShrinkage(target=ShrinkageTarget.CONSTANT_CORRELATION).estimate(returns)
        return self.solve(scores, current_positions, shrunk.matrix)

    def _input_problem(
        self,
        scores: Dict[str, float],
        current_positions: Dict[str, float],
        covariance: np.ndarray,
        sign_locks: Mapping[str, SignLock],
    ) -> tuple[OptimizationStatus, str] | None:
        """The status and reason of the first invalid input, or None when every input is usable."""
        instruments = tuple(scores.keys())
        missing = [sym for sym in instruments if sym not in current_positions]
        if missing:
            return (
                OptimizationStatus.INVALID_INPUT,
                f"current_positions is missing instruments {missing}; pass 0.0 for a flat book",
            )
        alpha = np.array([scores[sym] for sym in instruments], dtype=float)
        current_pos = np.array([current_positions[sym] for sym in instruments], dtype=float)
        if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(current_pos))):
            return OptimizationStatus.INVALID_INPUT, "scores and current_positions must be finite"
        unknown_locks = sorted(set(sign_locks) - set(instruments))
        if unknown_locks:
            return (
                OptimizationStatus.INVALID_INPUT,
                f"sign_locks names instruments that are not scored: {unknown_locks}",
            )
        covariance_problem = self._covariance_problem(covariance, len(instruments))
        if covariance_problem is not None:
            return OptimizationStatus.INVALID_COVARIANCE, covariance_problem
        return None

    @staticmethod
    def _position_box(
        instruments: tuple[str, ...],
        current_pos: np.ndarray,
        limits: dict[ConstraintKind, float],
        sign_locks: Mapping[str, SignLock],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-instrument [lower, upper] bounds: position limit, max trade and sign locks."""
        pos_limit = limits[ConstraintKind.PER_INSTRUMENT]
        trade_limit = limits.get(ConstraintKind.MAX_TRADE, np.inf)
        lower = np.maximum(-pos_limit, current_pos - trade_limit)
        upper = np.minimum(pos_limit, current_pos + trade_limit)
        for i, sym in enumerate(instruments):
            if sign_locks.get(sym) == SignLock.LONG_ONLY:
                lower[i] = max(lower[i], 0.0)
            elif sign_locks.get(sym) == SignLock.SHORT_ONLY:
                upper[i] = min(upper[i], 0.0)
        return lower, upper

    def _limits(self, constraints: tuple[ConstraintSpec, ...]) -> dict[ConstraintKind, float]:
        limits = {
            ConstraintKind.GROSS: self.config.max_gross_usd,
            ConstraintKind.NET: self.config.max_gross_usd * self.config.max_net_fraction,
            ConstraintKind.PER_INSTRUMENT: self.config.max_pos_usd,
        }
        for spec in constraints:
            limits[spec.kind] = min(limits.get(spec.kind, spec.limit_usd), spec.limit_usd)
        return limits

    @staticmethod
    def _covariance_problem(covariance: np.ndarray, n: int) -> str | None:
        if covariance.shape != (n, n):
            return f"covariance shape {covariance.shape} does not match {n} instruments"
        if not np.all(np.isfinite(covariance)):
            return "covariance contains non-finite values"
        if not np.allclose(covariance, covariance.T, atol=QP_SYMMETRY_TOLERANCE):
            return "covariance is not symmetric"
        if np.linalg.eigvalsh(covariance).min() < -QP_PSD_EIGENVALUE_TOLERANCE:
            return "covariance is not positive semi-definite"
        rank = int(np.linalg.matrix_rank(covariance))
        if rank < n:
            return f"covariance is singular: rank {rank}, expected {n}"
        return None

    @staticmethod
    def _infeasibility(
        instruments: tuple[str, ...],
        current_pos: np.ndarray,
        box: tuple[np.ndarray, np.ndarray],
        limits: dict[ConstraintKind, float],
        *,
        joint: bool,
    ) -> tuple[tuple[BindingConstraint, ...], SuggestedRelaxation | None] | None:
        """Exact feasibility test of every limit, or None when the problem is feasible.

        First the per-instrument box [lower, upper] (per-instrument vs max trade). With ``joint``,
        then one LP over the box with gross, net and turnover together, so joint infeasibility is
        detected exactly. The LP runs only once the solver did not solve: an empty box cannot be
        handed to it, and a joint conflict is diagnosed when it reports one.
        When infeasible, the violated limits are those whose relaxation alone restores feasibility
        (each with the value it would need), and the suggestion is the one chosen by
        ``_choose_relaxation``; if no single relaxation suffices there is no suggestion.
        """
        lower, upper = box
        pos_limit = limits[ConstraintKind.PER_INSTRUMENT]
        trade_limit = limits.get(ConstraintKind.MAX_TRADE, np.inf)

        empty = lower > upper
        if np.any(empty):
            overshoot = np.abs(current_pos) - pos_limit
            violated: list[BindingConstraint] = []
            for i in np.flatnonzero(empty):
                violated.append(
                    BindingConstraint(
                        ConstraintKind.PER_INSTRUMENT,
                        pos_limit,
                        float(abs(current_pos[i])),
                        instruments[i],
                    )
                )
                violated.append(
                    BindingConstraint(
                        ConstraintKind.MAX_TRADE, trade_limit, float(overshoot[i]), instruments[i]
                    )
                )
            return tuple(violated), SuggestedRelaxation(
                ConstraintKind.MAX_TRADE, trade_limit, float(overshoot[empty].max())
            )

        if not joint:
            return None

        n = len(instruments)
        rows = QPOptimizer._rows(n, current_pos, limits)
        bounds = QPOptimizer._bounds(lower, upper, pos_limit)
        if QPOptimizer._solve_lp(np.zeros(3 * n), rows, bounds, frozenset()) is not None:
            return None

        present = [ConstraintKind.GROSS, ConstraintKind.NET]
        if ConstraintKind.TURNOVER in limits:
            present.append(ConstraintKind.TURNOVER)

        def required(kind: ConstraintKind, dropped: frozenset[ConstraintKind]) -> float | None:
            """Smallest value ``kind``'s quantity can take once ``dropped`` limits are removed."""
            if kind == ConstraintKind.GROSS:
                cost = np.concatenate([np.zeros(n), np.ones(n), np.zeros(n)])
            elif kind == ConstraintKind.TURNOVER:
                cost = np.concatenate([np.zeros(2 * n), np.ones(n)])
            else:
                cost = np.concatenate([np.ones(n), np.zeros(2 * n)])
            low = QPOptimizer._solve_lp(cost, rows, bounds, dropped)
            if low is None:
                return None
            if kind != ConstraintKind.NET:
                return low
            high = QPOptimizer._solve_lp(-cost, rows, bounds, dropped)
            if high is None:
                raise RuntimeError("net maximisation infeasible although minimisation was feasible")
            return max(low, high, 0.0)

        single = {k: required(k, frozenset({k})) for k in present}
        fixable = {k: v for k, v in single.items() if v is not None}
        if fixable:
            violated_joint = tuple(BindingConstraint(k, limits[k], v) for k, v in fixable.items())
            kind = QPOptimizer._choose_relaxation(fixable, limits)
            return violated_joint, SuggestedRelaxation(kind, limits[kind], fixable[kind])
        every = frozenset(present)
        box_only = []
        for k in present:
            value = required(k, every)
            if value is None:
                raise RuntimeError(f"{k} has no feasible value although the box is non-empty")
            box_only.append(BindingConstraint(k, limits[k], value))
        return tuple(box_only), None

    @staticmethod
    def _choose_relaxation(
        required: dict[ConstraintKind, float], limits: dict[ConstraintKind, float]
    ) -> ConstraintKind:
        """The kind with the smallest required/limit ratio.

        Ratios within ``QP_RELAXATION_TIE_TOLERANCE`` tie, broken GROSS, NET, TURNOVER; a zero limit
        has an infinite ratio.
        """
        ratios = {k: (v / limits[k] if limits[k] > 0 else np.inf) for k, v in required.items()}
        best = min(ratios.values())
        for kind in (ConstraintKind.GROSS, ConstraintKind.NET, ConstraintKind.TURNOVER):
            if kind in ratios and ratios[kind] <= best * (1.0 + QP_RELAXATION_TIE_TOLERANCE):
                return kind
        raise RuntimeError("no relaxation candidate")

    @staticmethod
    def _rows(
        n: int, current_pos: np.ndarray, limits: dict[ConstraintKind, float]
    ) -> list[tuple[ConstraintKind | None, np.ndarray, np.ndarray]]:
        """Linear constraints ``matrix @ z + offset >= 0`` over z = [x, a, t]."""
        eye, zero, ones = np.eye(n), np.zeros((n, n)), np.ones(n)
        blank = np.zeros(n)
        rows: list[tuple[ConstraintKind | None, np.ndarray, np.ndarray]] = [
            (None, np.hstack([-eye, eye, zero]), np.zeros(n)),  # a - x >= 0
            (None, np.hstack([eye, eye, zero]), np.zeros(n)),  # a + x >= 0
            (None, np.hstack([-eye, zero, eye]), current_pos),  # t - (x - x0) >= 0
            (None, np.hstack([eye, zero, eye]), -current_pos),  # t + (x - x0) >= 0
            (
                ConstraintKind.GROSS,
                np.concatenate([blank, -ones, blank])[None, :],
                np.array([limits[ConstraintKind.GROSS]]),
            ),
            (
                ConstraintKind.NET,
                np.vstack(
                    [
                        np.concatenate([-ones, blank, blank]),
                        np.concatenate([ones, blank, blank]),
                    ]
                ),
                np.full(2, limits[ConstraintKind.NET]),
            ),
        ]
        if ConstraintKind.TURNOVER in limits:
            rows.append(
                (
                    ConstraintKind.TURNOVER,
                    np.concatenate([blank, blank, -ones])[None, :],
                    np.array([limits[ConstraintKind.TURNOVER]]),
                )
            )
        return rows

    @staticmethod
    def _stack(
        rows: list[tuple[ConstraintKind | None, np.ndarray, np.ndarray]],
        dropped: frozenset[ConstraintKind] = frozenset(),
    ) -> tuple[np.ndarray, np.ndarray]:
        kept = [(m, o) for kind, m, o in rows if kind not in dropped]
        return np.vstack([m for m, _ in kept]), np.concatenate([o for _, o in kept])

    @staticmethod
    def _bounds(
        lower: np.ndarray, upper: np.ndarray, pos_limit: float
    ) -> list[tuple[float, float | None]]:
        n = len(lower)
        return [*zip(lower, upper, strict=False), *[(0.0, pos_limit)] * n, *[(0.0, None)] * n]

    @staticmethod
    def _solve_lp(
        cost: np.ndarray,
        rows: list[tuple[ConstraintKind | None, np.ndarray, np.ndarray]],
        bounds: list[tuple[float, float | None]],
        dropped: frozenset[ConstraintKind],
    ) -> float | None:
        """Minimum of ``cost @ z`` over the feasible set, or None when it is empty.

        Every variable is bounded in the direction of every cost used here, so the LP cannot be
        unbounded. Any other non-optimal HiGHS status is a numerical failure of a tiny dense LP,
        not an input condition, and propagates as RuntimeError rather than a typed status.
        """
        from scipy.optimize import linprog

        matrix, offset = QPOptimizer._stack(rows, dropped)
        res = linprog(cost, A_ub=-matrix, b_ub=offset, bounds=bounds, method="highs")
        if res.status == QP_LP_STATUS_INFEASIBLE:
            return None
        if res.status != 0:
            raise RuntimeError(f"feasibility LP failed unexpectedly: {res.message}")
        return float(res.fun)

    @staticmethod
    def _limit_violation(
        target: np.ndarray, delta: np.ndarray, limits: dict[ConstraintKind, float]
    ) -> ConstraintKind | None:
        """First limit the solution breaks beyond the relative feasibility tolerance."""
        measured = {
            ConstraintKind.GROSS: float(np.sum(np.abs(target))),
            ConstraintKind.NET: float(abs(np.sum(target))),
            ConstraintKind.PER_INSTRUMENT: float(np.max(np.abs(target))),
        }
        if ConstraintKind.TURNOVER in limits:
            measured[ConstraintKind.TURNOVER] = float(np.sum(np.abs(delta)))
        if ConstraintKind.MAX_TRADE in limits:
            measured[ConstraintKind.MAX_TRADE] = float(np.max(np.abs(delta)))
        for kind, value in measured.items():
            if value > limits[kind] + QP_FEASIBILITY_RELATIVE_TOLERANCE * max(1.0, limits[kind]):
                return kind
        return None

    @staticmethod
    def _outside_box(target: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> bool:
        """True when a position leaves its sign-locked box beyond the relative tolerance."""
        slack = QP_FEASIBILITY_RELATIVE_TOLERANCE * max(1.0, float(np.max(np.abs(upper - lower))))
        return bool(np.any(target < lower - slack) or np.any(target > upper + slack))

    @staticmethod
    def _project(
        target: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        limits: dict[ConstraintKind, float],
    ) -> np.ndarray:
        """Clip solver round-off off the box, then bring net and gross inside their limits.

        Called only after ``_limit_violation`` and ``_outside_box`` accepted the solution, so every
        correction is
        below the relative feasibility tolerance. A boundary that checks a limit exactly
        (gross ceiling) then never sees a 1e-8 overshoot.
        """
        projected = np.clip(target, lower, upper)
        net = float(np.sum(projected))
        excess = abs(net) - limits[ConstraintKind.NET]
        if excess > 0:
            # Shave the side that carries the excess; a scale of the whole book would flatten
            # a net-neutral book whose round-off net is 1e-12.
            heavy = projected * np.sign(net) > 0
            projected[heavy] *= max(0.0, 1.0 - excess / abs(float(np.sum(projected[heavy]))))
        gross = float(np.sum(np.abs(projected)))
        if gross > limits[ConstraintKind.GROSS]:
            projected = projected * (limits[ConstraintKind.GROSS] / gross)
        return projected

    @staticmethod
    def _binding(
        instruments: tuple[str, ...],
        target: np.ndarray,
        delta: np.ndarray,
        limits: dict[ConstraintKind, float],
    ) -> tuple[BindingConstraint, ...]:
        binding: list[BindingConstraint] = []

        def add(kind: ConstraintKind, value: float, instrument: str | None = None) -> None:
            limit = limits[kind]
            if limit - value <= QP_BINDING_RELATIVE_TOLERANCE * max(1.0, limit):
                binding.append(BindingConstraint(kind, limit, value, instrument))

        add(ConstraintKind.GROSS, float(np.sum(np.abs(target))))
        add(ConstraintKind.NET, float(abs(np.sum(target))))
        if ConstraintKind.TURNOVER in limits:
            add(ConstraintKind.TURNOVER, float(np.sum(np.abs(delta))))
        for i, sym in enumerate(instruments):
            add(ConstraintKind.PER_INSTRUMENT, float(abs(target[i])), sym)
            if ConstraintKind.MAX_TRADE in limits:
                add(ConstraintKind.MAX_TRADE, float(abs(delta[i])), sym)
        return tuple(binding)

    @staticmethod
    def _failed(
        status: OptimizationStatus,
        instruments: tuple[str, ...],
        warnings: tuple[str, ...],
        binding: tuple[BindingConstraint, ...] = (),
        relaxation: SuggestedRelaxation | None = None,
    ) -> OptimizationResult:
        return OptimizationResult(
            status=status,
            instruments=instruments,
            target_weights=(),
            trades=(),
            objective=None,
            binding_constraints=binding,
            warnings=warnings,
            suggested_relaxation=relaxation,
        )
