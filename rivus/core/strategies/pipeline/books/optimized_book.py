"""Optimizer weighting for ``ConstructedBookStrategy`` (``weighting='optimized'``).

One quadratic program per decision bar over the names the ranking already selected
(``select_legs``): each keeps the side of its leg (a long-only spec can never short).
Maximizes ``mu.w - risk_aversion/2 w'Sigma w - (trade_cost_bps/1e4) |w - w0|_1`` with ``w``
fractions of equity, Ledoit-Wolf ``Sigma`` of log returns and ``mu = expected_ic * sigma * zscore``.
Stateless, so a restart decides identically.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Mapping, cast

import numpy as np

from rivus.core.strategies.pipeline.books.exceptional_book import SELECTION_TOP_N
from rivus.core.strategies.pipeline.books.types import OptimizedBookProblem
from rivus.core.strategies.pipeline.constraint_resolver import ConstraintError
from rivus.core.strategies.pipeline.optimizer_options_input import OptimizerOptionsInput
from rivus.core.strategies.risk.ledoit_wolf import LedoitWolfShrinkage
from rivus.core.strategies.risk.qp_optimizer import QPConfig, QPOptimizer
from rivus.core.strategies.risk.types import (
    ConstraintKind,
    ConstraintSpec,
    OptimizationResult,
    SignLock,
)

WEIGHTING_OPTIMIZED = "optimized"
MAX_RISK_AVERSION = Decimal("1000")
MAX_EXPECTED_IC = Decimal("1")
MIN_COVARIANCE_LOOKBACK_BARS = 20
MAX_COVARIANCE_LOOKBACK_BARS = 2000
MAX_TRADE_COST_BPS = Decimal("1000")
MAX_OPTIMIZED_NAMES = 100
_BPS = 1e4
# Per-bar solve limits of the strategy path (the hosted tool keeps the tighter QPConfig defaults).
STRATEGY_SOLVER_MAX_ITER = 100_000
STRATEGY_SOLVER_TIME_LIMIT_S = 30.0
_SCORE_TIE_TOLERANCE = 1e-12


def check_optimizer_options(inputs: OptimizerOptionsInput) -> None:
    """The structural rules of the optimizer options. Raises ``ConstraintError``."""
    weighting = inputs.weighting
    mode = inputs.mode
    selection = inputs.selection
    neutrality = inputs.neutrality
    n_long = inputs.n_long
    n_short = inputs.n_short
    risk_aversion = inputs.risk_aversion
    expected_ic = inputs.expected_ic
    covariance_lookback_bars = inputs.covariance_lookback_bars
    trade_cost_bps = inputs.trade_cost_bps
    options = {
        "risk_aversion": risk_aversion,
        "expected_ic": expected_ic,
        "covariance_lookback_bars": covariance_lookback_bars,
        "trade_cost_bps": trade_cost_bps,
    }
    if weighting != WEIGHTING_OPTIMIZED:
        if any(v is not None for v in options.values()):
            raise ConstraintError(
                "construction.risk_aversion/expected_ic/covariance_lookback_bars/trade_cost_bps",
                "set",
                "only with weighting optimized",
                "they are read only by weighting='optimized'",
                "remove them or set weighting to optimized",
            )
        return
    missing = [name for name, value in options.items() if value is None]
    if missing:
        raise ConstraintError(
            f"construction.{'/'.join(missing)}",
            "missing",
            "all four optimizer options set",
            "weighting optimized has no default for a modelling input",
            "set risk_aversion, expected_ic, covariance_lookback_bars and trade_cost_bps",
        )
    risk_aversion = cast(Decimal, risk_aversion)
    expected_ic = cast(Decimal, expected_ic)
    covariance_lookback_bars = cast(int, covariance_lookback_bars)
    trade_cost_bps = cast(Decimal, trade_cost_bps)
    if neutrality != "none":
        raise ConstraintError(
            "construction.neutrality",
            neutrality,
            "none",
            "the optimizer balances the book itself; a side-balance rule would be ignored",
            "set neutrality to none; bound net with portfolio.net_exposure",
        )
    if mode != "long_short" or selection != SELECTION_TOP_N:
        raise ConstraintError(
            "construction.weighting",
            weighting,
            "mode long_short with selection top_n",
            "the optimizer sizes the top-n candidates of a long/short book",
            "set mode long_short and selection top_n, or choose another weighting",
        )
    if not (0 < risk_aversion <= MAX_RISK_AVERSION) or float(risk_aversion) <= 0.0:
        raise ConstraintError(
            "construction.risk_aversion",
            risk_aversion,
            f"(0, {MAX_RISK_AVERSION}]",
            "risk aversion must be positive to bound the book",
            "set a positive risk_aversion",
        )
    if not (0 < expected_ic <= MAX_EXPECTED_IC):
        raise ConstraintError(
            "construction.expected_ic",
            expected_ic,
            f"(0, {MAX_EXPECTED_IC}]",
            "expected_ic scales the score into an expected return",
            "set expected_ic to the alpha's measured IC, e.g. 0.03",
        )
    if not (
        MIN_COVARIANCE_LOOKBACK_BARS <= covariance_lookback_bars <= MAX_COVARIANCE_LOOKBACK_BARS
    ):
        raise ConstraintError(
            "construction.covariance_lookback_bars",
            covariance_lookback_bars,
            f"[{MIN_COVARIANCE_LOOKBACK_BARS}, {MAX_COVARIANCE_LOOKBACK_BARS}]",
            "the covariance needs a bounded, sufficient history",
            "set covariance_lookback_bars in range",
        )
    if n_long + n_short > MAX_OPTIMIZED_NAMES:
        raise ConstraintError(
            "construction.n_long + construction.n_short",
            n_long + n_short,
            f"<= {MAX_OPTIMIZED_NAMES}",
            "the optimizer solves a dense program per bar; its cost grows with the name count",
            "lower n_long / n_short",
        )
    floor = 2 * (n_long + n_short)
    if covariance_lookback_bars < floor:
        raise ConstraintError(
            "construction.covariance_lookback_bars",
            covariance_lookback_bars,
            f">= 2 * (n_long + n_short) = {floor}",
            "fewer return observations than twice the names gives a noisy covariance",
            "raise covariance_lookback_bars or lower n_long / n_short",
        )
    if not (0 <= trade_cost_bps <= MAX_TRADE_COST_BPS):
        raise ConstraintError(
            "construction.trade_cost_bps",
            trade_cost_bps,
            f"[0, {MAX_TRADE_COST_BPS}]",
            "a trade cost is a non-negative basis-point charge on traded weight",
            "set trade_cost_bps (0 means turnover-blind)",
        )


def score_rounding(scores: np.ndarray, median: float) -> np.ndarray:
    """How far each score may lie from ``median`` by rounding alone, so the two are equal.

    Measured by the two values themselves: one huge score must not make the others equal.
    """
    return _SCORE_TIE_TOLERANCE * np.maximum(np.abs(scores), abs(median))


def score_z(scores: Mapping[str, float]) -> dict[str, float] | None:
    """Cross-sectional z-score (population std), or None when every score is equal."""
    values = np.array(list(scores.values()), dtype=float)
    if values.size and np.ptp(values) <= _SCORE_TIE_TOLERANCE * np.abs(values).max() < np.inf:
        return None
    return dict(zip(scores, ((values - values.mean()) / values.std()).tolist(), strict=False))


def _check_problem(problem: OptimizedBookProblem) -> None:
    """Bounds user code cannot skip: ``solve_optimized_book`` is exported by ``rivus_sdk``."""
    ids = [*problem.longs, *problem.shorts]
    if not 0 < len(ids) <= MAX_OPTIMIZED_NAMES or len(set(ids)) != len(ids):
        raise ValueError(f"need 1..{MAX_OPTIMIZED_NAMES} distinct names in longs + shorts")
    sizes = {len(problem.closes[i]) for i in ids}
    floor = max(MIN_COVARIANCE_LOOKBACK_BARS, 2 * len(ids))
    if len(sizes) != 1 or not floor <= min(sizes) - 1 <= MAX_COVARIANCE_LOOKBACK_BARS:
        raise ValueError(
            f"closes must share one length of {floor}..{MAX_COVARIANCE_LOOKBACK_BARS} returns + 1"
        )
    prices = np.array([problem.closes[i] for i in ids], dtype=float)
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("closes must be finite and positive")
    if not 0 < problem.risk_aversion <= MAX_RISK_AVERSION:
        raise ValueError(f"risk_aversion must be in (0, {MAX_RISK_AVERSION}]")
    if not 0 < problem.expected_ic <= MAX_EXPECTED_IC:
        raise ValueError(f"expected_ic must be in (0, {MAX_EXPECTED_IC}]")
    if not 0 <= problem.trade_cost_bps <= MAX_TRADE_COST_BPS:
        raise ValueError(f"trade_cost_bps must be in [0, {MAX_TRADE_COST_BPS}]")


def solve_optimized_book(problem: OptimizedBookProblem) -> OptimizationResult:
    """Solve one bar."""
    _check_problem(problem)
    ids = [*problem.longs, *problem.shorts]
    prices = np.vstack([problem.closes[i] for i in ids]).T
    returns = np.diff(np.log(prices), axis=0)
    covariance = LedoitWolfShrinkage().estimate(returns).matrix
    mu = problem.expected_ic * np.sqrt(np.diag(covariance)) * np.array([problem.z[i] for i in ids])
    locks = {
        **{i: SignLock.LONG_ONLY for i in problem.longs},
        **{i: SignLock.SHORT_ONLY for i in problem.shorts},
    }
    config = QPConfig(
        lambda_risk=problem.risk_aversion / 2.0,
        kappa_impact=problem.trade_cost_bps / _BPS,
        max_gross_usd=problem.gross,
        max_pos_usd=problem.gross if problem.max_weight is None else problem.max_weight,
        max_net_fraction=1.0,
        solver_max_iter=STRATEGY_SOLVER_MAX_ITER,
        solver_time_limit_s=STRATEGY_SOLVER_TIME_LIMIT_S,
    )
    constraints = (
        ()
        if problem.net_ceiling is None
        else (ConstraintSpec(ConstraintKind.NET, abs(problem.net_ceiling)),)
    )
    return QPOptimizer(config).solve_detailed(
        dict(zip(ids, mu.tolist(), strict=False)),
        {i: problem.current.get(i, 0.0) for i in ids},
        covariance,
        constraints,
        sign_locks=locks,
    )
