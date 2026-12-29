"""The OSQP solve of the optimizer's epigraph QP; ``osqp`` and scipy load at first use."""

from dataclasses import dataclass

import numpy as np

from rivus.core.strategies.risk.constant import (
    QP_SOLVER_ADAPTIVE_RHO_INTERVAL,
    QP_SOLVER_EPS_ABS,
    QP_SOLVER_EPS_REL,
)


@dataclass(frozen=True)
class EpigraphQP:
    """minimise 1/2 z'Pz + q'z over z = [x, a, t], P = blockdiag(risk_scale * covariance, 0, 0)."""

    n: int
    constraint_matrix: np.ndarray
    constraint_offset: np.ndarray
    z_lower: np.ndarray
    z_upper: np.ndarray
    covariance: np.ndarray
    linear: np.ndarray
    risk_scale: float
    max_iter: int
    time_limit_s: float


@dataclass(frozen=True)
class EpigraphSolution:
    status: str
    x: np.ndarray


def solve_epigraph(problem: EpigraphQP) -> EpigraphSolution:
    import osqp
    import scipy.sparse as sp

    n = problem.n
    problem_matrix = sp.vstack(
        [sp.csc_matrix(problem.constraint_matrix), sp.identity(3 * n, format="csc")]
    ).tocsc()
    row_lower = np.concatenate([-problem.constraint_offset, problem.z_lower])
    row_upper = np.concatenate([np.full(len(problem.constraint_offset), np.inf), problem.z_upper])
    quadratic = sp.block_diag(
        [problem.risk_scale * problem.covariance, sp.csc_matrix((2 * n, 2 * n))]
    )
    # Cold start with a fixed rho schedule: the result depends on this problem alone.
    solver = osqp.OSQP()
    solver.setup(
        sp.triu(quadratic, format="csc"),
        problem.linear,
        problem_matrix,
        row_lower,
        row_upper,
        eps_abs=QP_SOLVER_EPS_ABS,
        eps_rel=QP_SOLVER_EPS_REL,
        max_iter=problem.max_iter,
        time_limit=problem.time_limit_s,
        adaptive_rho_interval=QP_SOLVER_ADAPTIVE_RHO_INTERVAL,
        polishing=True,
        verbose=False,
    )
    solved = solver.solve(raise_error=False)
    return EpigraphSolution(status=solved.info.status, x=solved.x)
