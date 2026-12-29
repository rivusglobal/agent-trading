"""Constants for the risk package."""

QP_BINDING_RELATIVE_TOLERANCE = 1e-4
"""A limit is reported binding when its slack is at most this fraction of max(1, limit)."""

QP_FEASIBILITY_RELATIVE_TOLERANCE = 1e-6
"""A solver solution breaking a limit by more than this fraction of max(1, limit) is rejected."""

QP_RELAXATION_TIE_TOLERANCE = 1e-9
"""Relative tolerance under which two required/limit ratios count as tied."""

QP_LP_STATUS_INFEASIBLE = 2
"""scipy.optimize.linprog status code for an infeasible problem."""

QP_PSD_EIGENVALUE_TOLERANCE = 1e-12
"""Eigenvalues below -tolerance mark a covariance matrix as not positive semi-definite."""

QP_SYMMETRY_TOLERANCE = 1e-10

QP_SOLVER_EPS_ABS = 1e-9
QP_SOLVER_EPS_REL = 1e-9
QP_SOLVER_MAX_ITER = 10_000
QP_SOLVER_TIME_LIMIT_S = 1.0
QP_SOLVER_ADAPTIVE_RHO_INTERVAL = 50
QP_SOLVER_STATUS_SOLVED = "solved"
QP_SOLVER_STATUS_INFEASIBLE_PREFIX = "primal infeasible"
"""Fixed solver settings. A fixed rho interval (not timing based) keeps a solve reproducible.
The iteration and wall-clock limits bound the cost of one solve (the hosted tool caps a request
at 40 instruments and 2 concurrent solves): a solve that reaches either is SOLVER_FAILED."""

ALLOCATOR_BINDING_TOLERANCE = 1e-6
"""A strategy weight within this of a limit counts as binding in the strategy allocator."""
