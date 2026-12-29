"""Opt-in book construction: weighting, side neutrality, cadence, no-trade band.

A strategy rather than a ``PortfolioConstructor`` because vol and beta need bar history.
numpy only (strategy source may import nothing heavier). Deterministic and restart-safe.

- weighting ``equal`` | ``inverse_vol`` | ``score_proportional``: shapes weights within a
  side; each side sums to its budget exactly.
- weighting ``optimized``: QP (``optimized_book``) on ``expected_ic * sigma * z`` vs
  Ledoit-Wolf covariance (``covariance_lookback_bars``) with ``trade_cost_bps``; gross <=
  ``gross_exposure``, |net| <= |``net_exposure``| (ceiling, not target), |w| <=
  ``max_weight``. Needs ``neutrality='none'``, ``long_short``, ``top_n``. Infeasible bar holds
  the last book (``BookInfeasibleError``); other solver failures raise.
- A bar whose scores are all equal carries no signal: ``score_proportional``,
  ``long_only_score`` and ``optimized`` hold the last book, however many such bars follow.
- neutrality ``vol`` | ``beta`` | ``vol_beta`` (needs ``inverse_vol``), beta against
  ``beta_benchmark`` (``equal_weight``, ``btc``, ``eth``, ``cap_weighted`` dollar-volume
  proxy), EWMA half-life ``BETA_EWMA_HALF_LIFE_BARS`` with Vasicek shrinkage. Per-name cap
  first, then the long/short split is solved so book beta is within
  ``BETA_NEUTRAL_TOLERANCE``; needs ``net_exposure == 0``; infeasible raises.
- cadence: decides when ``epoch_bar_index % decision_every_bars == 0``, else emits nothing.
  Continuous grids only; ``> 1`` on a calendar-bound grid raises.
- A name without a FULL vol/beta window is excluded that bar (logged); too few raises.
- no-trade band: a leg with |target - current| below it is omitted (hold); exits to 0 are
  never gated.

Modes (``mode``):

- ``long_short`` (default): top ``n_long`` / bottom ``n_short``. ``net_exposure`` (|net| <=
  gross) sets the split, else n_long : n_short.
- ``long_only_score``: top ``n_long``, proportional to score above the universe median
  (``inverse_vol``: over trailing vol). Names not above it get zero; when none is above it, the
  selected names on it share the book.
  ``max_weight`` water-fills. Net == gross.
- ``benchmark_tilt``: equal-weight long EVERY eligible name (``n_long`` is minimum breadth)
  plus a zero-sum tilt on the score z-score, total ``active_budget``, per name
  ``active_cap``, never below 0 or above ``max_weight``; gross == net == gross_exposure.

Scaling, past data only, applied before band/turnover cap:

- ``target_vol`` (annualised, bars/yr = 365 * 86400 / bar seconds, or 252 for daily
  exchange-calendar instruments, whose lookback counts sessions; continuous grids only):
  scale ``min(vol_target_max_scale, target_vol / realised_vol)``, realised vol over
  ``vol_target_lookback_bars`` simple returns (sample std) of the equal-weight ``basket`` or
  today's weights (``book``). Zero vol means the cap.
- ``exposure_filter``: scale by ``filter_scale`` when the equal-weight basket index is below
  its ``filter_lookback_bars`` average (``trend``) or more than ``filter_drawdown`` under peak
  (``drawdown``). Scales multiply.

``max_weight`` applies to the unscaled book; a scale above 1 can exceed it, bounded by
``vol_target_max_scale`` (clamped to 1/max_weight and risk.leverage/gross).

Limit breaches are clamped and recorded as ``ConstraintAdjustment`` (active_cap, max scale,
filter_scale outside [0, 1], gross that names cannot carry under max_weight); structural
mismatches raise ``ConstraintError``. With no ``construction`` options nothing here is
imported and rendered source matches the TopN template byte for byte.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from datetime import datetime
from decimal import ROUND_DOWN, Decimal
from typing import Mapping, TypeVar, cast

import numpy as np

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.trading_calendar import MarketCalendar, is_calendar_bound_instrument
from rivus.core.research.analysis.instrument_key import InstrumentSkip
from rivus.core.strategies.pipeline.alpha.coverage_checking import CoverageChecking
from rivus.core.strategies.pipeline.alpha.inline_alpha_timing_reporting import (
    collect_inline_alpha_timings,
)
from rivus.core.strategies.pipeline.books.exceptional_book import (
    SELECTION_TOP_N,
    cap_net,
    check_selection_options,
    exceptional_legs,
)
from rivus.core.strategies.pipeline.books.optimized_book import (
    WEIGHTING_OPTIMIZED,
    check_optimizer_options,
    score_rounding,
    score_z,
    solve_optimized_book,
)
from rivus.core.strategies.pipeline.books.types import OptimizedBookProblem
from rivus.core.strategies.pipeline.constraint_resolver import (
    ACK_REDUCTION_FRACTION,
    AdjustmentLayer,
    AdjustmentSeverity,
    BookHold,
    ConstraintAdjustment,
    ConstraintError,
    ExposureLimitsInput,
    ExposureOptionsInput,
    ModeStructureInput,
    PortfolioLimitsInput,
    check_exposure_options,
    check_mode_structure,
    fit_legs_to_universe,
    leg_count_adjustment,
    merge_adjustments,
    resolve_exposure,
    resolve_portfolio,
    weight_unit_adjustment,
)
from rivus.core.strategies.pipeline.coverage_verdict import CoverageVerdict
from rivus.core.strategies.pipeline.declaring.lookback_declaring import (
    collect_required_lookback_bars,
)
from rivus.core.strategies.pipeline.exceptional_band import ExceptionalBand
from rivus.core.strategies.pipeline.family_protocol import AlphaFamilyLike
from rivus.core.strategies.pipeline.held_sides import HeldSides
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.optimizer_options_input import OptimizerOptionsInput
from rivus.core.strategies.pipeline.portfolio_constructor import select_ranked_legs
from rivus.core.strategies.pipeline.selection_options_input import SelectionOptionsInput
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.side_risk_metrics import SideRiskMetrics
from rivus.core.strategies.pipeline.signal_frame_skip_reporting import collect_signal_frame_skips
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.strategies.pipeline.warmup.hold_ledger import WarmupHoldLedger
from rivus.core.strategies.pipeline.warmup.ledger_declaring import collect_warmup_ledgers
from rivus.core.strategies.risk.types import OptimizationStatus
from rivus.core.trading.engine.constant import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

WEIGHTINGS = ("equal", "inverse_vol", "score_proportional", WEIGHTING_OPTIMIZED)
MODE_LONG_ONLY = "long_only_score"
MODES = ("long_short", MODE_LONG_ONLY, "benchmark_tilt")
NEUTRALITIES = ("none", "vol", "beta", "vol_beta")
# Values match rivus.application.strategies.spec.enums.BetaBenchmark. rivus.core does not
# import rivus.application; tests/v3/pipeline/test_construction.py cross-checks the two.
BETA_BENCHMARKS = ("equal_weight", "btc", "eth", "cap_weighted")
# ~100-125 day half-life from the construction playbook, in bars.
BETA_EWMA_HALF_LIFE_BARS = 120.0
# Absolute tolerance on sum(signed weight * beta) after the post-cap rebalance.
BETA_NEUTRAL_TOLERANCE = 1e-8
_BETA_BISECTION_STEPS = 80
_BAR_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
_PRICE_FIELD = "close"
_VOLUME_FIELD = "volume"
_Q = Decimal("0.0000000001")
_REASON = "constructed_book"


class BookInfeasibleError(ValueError):
    """This bar's book cannot be built (too few names, unsatisfiable side split)."""


class NoSignalError(ValueError):
    """This bar's scores tie so that they shape no book: a normal bar, not a failure."""


def bar_seconds(bar_frequency: str) -> int:
    try:
        return _BAR_SECONDS[bar_frequency]
    except KeyError:
        raise ValueError(f"unknown bar_frequency {bar_frequency!r}") from None


def is_decision_bar(ts: datetime, bar_frequency: str, every: int) -> bool:
    """True when ``ts``'s epoch bar index is a multiple of ``every`` (stateless)."""
    if every < 1:
        raise ValueError(f"decision_every_bars must be >= 1, got {every}")
    return (int(ts.timestamp()) // bar_seconds(bar_frequency)) % every == 0


def trailing_vol(closes: list[float]) -> float:
    """Sample std of log returns; NaN unless every close is finite and positive."""
    arr = np.asarray(closes, dtype=float)
    if arr.size < 3 or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        return float("nan")
    return float(np.std(np.diff(np.log(arr)), ddof=1))


def _instrument_base_token(instrument_id: str) -> str:
    """Hyphenated base asset, or ``""`` when the id is not ``BASE-QUOTE``.

    ``<venue>_perp:BTC-USDT-SWAP`` is ``BTC``. ``BTCDOM-USDT`` and ``BTCUSDT`` are
    not: a substring match would select the wrong instrument.
    """
    symbol = instrument_id.split(":", 1)[-1]
    base, sep, _rest = symbol.partition("-")
    if sep != "-":
        return ""
    return base


def _ewma_weights(n: int, half_life: float) -> np.ndarray:
    """Normalized EWMA weights, oldest to newest. The newest bar has the largest weight."""
    if half_life <= 0.0:
        raise ValueError(f"beta EWMA half_life must be positive, got {half_life}")
    if n < 3:
        raise ValueError(f"beta window must have at least 3 returns, got {n}")
    decay = 0.5 ** (1.0 / half_life)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    weights = decay**ages
    return weights / weights.sum()


def benchmark_return_series(
    returns: Mapping[str, np.ndarray],
    benchmark: str,
    dollar_volume: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Benchmark return aligned to ``returns`` (one value per bar)."""
    if benchmark not in BETA_BENCHMARKS:
        raise ValueError(f"unknown beta benchmark {benchmark!r}")
    ids = list(returns)
    mat = np.vstack([returns[i] for i in ids])
    if benchmark == "equal_weight":
        return mat.mean(axis=0)
    if benchmark == "cap_weighted":
        if dollar_volume is None:
            raise ValueError("cap_weighted beta benchmark requires dollar volume")
        missing = [i for i in ids if i not in dollar_volume]
        if missing:
            raise ValueError(f"cap_weighted beta benchmark missing dollar volume for {missing}")
        dv = np.vstack([dollar_volume[i] for i in ids])
        if dv.shape != mat.shape:
            raise ValueError("dollar volume must align with returns")
        if np.any(dv < 0.0) or not np.all(np.isfinite(dv)):
            raise ValueError("dollar volume must be finite and non-negative")
        total = dv.sum(axis=0)
        if np.any(total <= 0.0):
            raise ValueError("cap-weighted benchmark has a bar with zero dollar volume")
        return (dv * mat).sum(axis=0) / total
    base = "BTC" if benchmark == "btc" else "ETH"
    matches = [i for i in ids if _instrument_base_token(i) == base]
    if len(matches) != 1:
        raise ValueError(
            f"beta benchmark {benchmark} needs exactly one {base}-* instrument, found {matches}"
        )
    return np.asarray(returns[matches[0]], dtype=float)


def ewma_vasicek_betas(
    returns: Mapping[str, np.ndarray],
    benchmark_returns: np.ndarray,
    *,
    half_life: float = BETA_EWMA_HALF_LIFE_BARS,
) -> dict[str, float]:
    """EWMA beta of each name to ``benchmark_returns``, Vasicek-shrunk."""
    ids = list(returns)
    if len(ids) < 2:
        raise ValueError("beta needs at least 2 names with complete return history")
    mat = np.vstack([returns[i] for i in ids])
    bench = np.asarray(benchmark_returns, dtype=float)
    if bench.shape != (mat.shape[1],):
        raise ValueError(
            f"benchmark length {bench.shape[0]} does not match return length {mat.shape[1]}"
        )
    if not np.all(np.isfinite(bench)):
        raise ValueError("benchmark return has a non-finite value")
    weights = _ewma_weights(mat.shape[1], half_life)
    x_bar = float(weights @ bench)
    xc = bench - x_bar
    var_x = float(weights @ (xc * xc))
    if var_x <= 0.0:
        raise ValueError("benchmark return has zero variance over the beta window")
    y_bar = mat @ weights
    yc = mat - y_bar[:, None]
    cov = (yc * xc) @ weights
    beta = cov / var_x
    resid = yc - beta[:, None] * xc
    n_eff = 1.0 / float(weights @ weights)
    if n_eff <= 1.0:
        raise ValueError(f"beta EWMA effective sample size must exceed 1, got {n_eff}")
    s2 = ((resid * resid) @ weights) * n_eff / (n_eff - 1.0)
    se2 = s2 / (n_eff * var_x)
    prior = float(beta.mean())
    prior_var = float(np.var(beta, ddof=1) - se2.mean())
    if prior_var < 0.0:
        prior_var = 0.0
    precision = prior_var + se2
    shrink = np.ones_like(beta)
    movable = precision > 0.0
    shrink[movable] = prior_var / precision[movable]
    shrunk = shrink * beta + (1.0 - shrink) * prior
    return {i: float(b) for i, b in zip(ids, shrunk, strict=False)}


def trailing_betas(
    returns: Mapping[str, np.ndarray],
    *,
    benchmark: str = "equal_weight",
    dollar_volume: Mapping[str, np.ndarray] | None = None,
    half_life: float = BETA_EWMA_HALF_LIFE_BARS,
    benchmark_returns: np.ndarray | None = None,
) -> dict[str, float]:
    """EWMA + Vasicek beta of each name to the selected benchmark.

    ``returns`` rows must be the same length (aligned bars). Names with any
    non-finite return are omitted. ``benchmark_returns``, when given, is the
    series the names are regressed on; otherwise it is built from ``benchmark``.
    Raises when the benchmark has zero variance or the cross-section is too small.
    """
    clean = {k: np.asarray(v, dtype=float) for k, v in returns.items() if np.all(np.isfinite(v))}
    if len(clean) < 2:
        raise ValueError("beta needs at least 2 names with complete return history")
    lengths = {int(v.shape[0]) for v in clean.values()}
    if len(lengths) != 1:
        raise ValueError(f"beta returns must be aligned, got lengths {sorted(lengths)}")
    series = (
        np.asarray(benchmark_returns, dtype=float)
        if benchmark_returns is not None
        else benchmark_return_series(clean, benchmark, dollar_volume)
    )
    return ewma_vasicek_betas(clean, series, half_life=half_life)


def select_legs(
    scores: Mapping[str, float], n_long: int, n_short: int
) -> tuple[list[str], list[str]]:
    """Top ``n_long`` / bottom ``n_short`` by score, ties by instrument id; flat when equal
    scores leave the name to choose who enters or which side."""
    if len(scores) < n_long + n_short:
        raise BookInfeasibleError(
            f"construction needs {n_long + n_short} instruments but only "
            f"{len(scores)} have a usable score/vol/beta"
        )
    return select_ranked_legs(scores, n_long, n_short)


def unit_weights(
    ids: list[str],
    scores: Mapping[str, float],
    vols: Mapping[str, float],
    weighting: str,
) -> dict[str, float]:
    """Within-side weights summing to 1, only the names that carry weight.

    ``score_proportional``: a leg on the universe median gets none, unless the whole side is on
    it; then the side is shared equally.
    """
    if not ids:
        return {}
    if weighting == "equal":
        raw: np.ndarray = np.ones(len(ids))
    elif weighting == "inverse_vol":
        v = np.array([vols[i] for i in ids], dtype=float)
        if np.any(~np.isfinite(v)) or np.any(v <= 0):
            raise ValueError("inverse_vol weighting needs positive finite volatility")
        raw = 1.0 / v
    elif weighting == "score_proportional":
        s = np.array([scores[i] for i in ids], dtype=float)
        med = float(np.median(list(scores.values())))
        raw = np.abs(s - med)
        raw[raw <= score_rounding(s, med)] = 0.0
        if not raw.any():
            raw = np.ones(len(ids))
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    raw = raw / raw.sum()
    return {i: w for i, w in zip(ids, raw.tolist(), strict=True) if w > 0}


def side_budgets(
    gross: float,
    neutrality: str,
    long_u: Mapping[str, float],
    short_u: Mapping[str, float],
    metrics: SideRiskMetrics,
) -> tuple[float, float]:
    """(long_budget, short_budget) summing to ``gross``; even split when ``none``."""
    if neutrality == "none":
        return gross / 2.0, gross / 2.0
    if neutrality == "vol":
        metric: Mapping[str, float] = metrics.vols
    elif neutrality in ("beta", "vol_beta"):
        metric = metrics.betas
    else:
        raise ValueError(f"unknown neutrality {neutrality!r}")
    a = sum(w * metric[i] for i, w in long_u.items())
    b = sum(w * metric[i] for i, w in short_u.items())
    if a <= 0 or b <= 0:
        raise BookInfeasibleError(
            f"neutrality={neutrality!r} infeasible: long-side metric {a:.6g}, "
            f"short-side metric {b:.6g} must both be positive"
        )
    # L*a == S*b with L + S == gross.
    return gross * b / (a + b), gross * a / (a + b)


def long_only_weights(
    ids: list[str],
    scores: Mapping[str, float],
    vols: Mapping[str, float],
    weighting: str,
) -> dict[str, float]:
    """Unit weights over ``ids`` proportional to score above the universe median; when none is
    above it, the names on it share equally before any vol scaling."""
    med = float(np.median(list(scores.values())))
    s = np.array([scores[i] for i in ids], dtype=float)
    above = s - med
    rounding = score_rounding(s, med)
    raw = np.where(above > rounding, above, 0.0)
    if not raw.any():
        raw = (above >= -rounding).astype(float)
    if weighting == "inverse_vol":
        v = np.array([vols[i] for i in ids], dtype=float)
        if np.any(~np.isfinite(v)) or np.any(v <= 0):
            raise ValueError("inverse_vol weighting needs positive finite volatility")
        raw = raw / v
    elif weighting != "score_proportional":
        raise ValueError(
            "long_only_score weighting must be score_proportional or inverse_vol, got "
            f"{weighting!r}"
        )
    return dict(zip(ids, (raw / raw.sum()).tolist(), strict=False))


def tilt_weights(
    scores: Mapping[str, float],
    gross: float,
    active_budget: float,
    active_cap: float,
    max_weight: float | None,
) -> dict[str, float]:
    """Equal-weight base ``gross / N`` plus a bounded active tilt that sums to 0."""
    ids = sorted(scores)
    s = np.array([scores[i] for i in ids], dtype=float)
    base = gross / len(ids)
    if max_weight is not None and base > max_weight + 1e-12:
        raise ValueError(
            f"benchmark weight {base:.6g} over {len(ids)} names exceeds max_weight={max_weight}"
        )
    sd = float(np.std(s))
    if sd < 1e-12:
        return {i: base for i in ids}
    z = (s - s.mean()) / sd
    raw = active_budget * z / np.abs(z).sum()
    lo = -min(active_cap, base)
    hi = active_cap if max_weight is None else min(active_cap, max_weight - base)
    # sum(clip(raw + shift)) is monotone in shift and spans [N*lo, N*hi] around 0.
    a, b = float(raw.min() - hi), float(raw.max() - lo)
    for _ in range(200):
        mid = (a + b) / 2.0
        if np.clip(raw + mid, lo, hi).sum() > 0:
            b = mid
        else:
            a = mid
    active = np.clip(raw + (a + b) / 2.0, lo, hi)
    return dict(zip(ids, (base + active).tolist(), strict=False))


_T = TypeVar("_T")


def _required_option(value: _T | None, option: str) -> _T:
    """``value``, which the constructor's option checks guarantee is set when its feature is on."""
    if value is None:
        raise CandidateContractViolationError(
            f"{option} is required by the configured construction options"
        )
    return value


def full_window(closes: list[float], n: int) -> np.ndarray | None:
    """The last ``n + 1`` closes, or None unless they are all present, finite, positive."""
    if len(closes) < n + 1:
        return None
    arr = np.asarray(closes[-(n + 1) :], dtype=float)
    return arr if np.all(np.isfinite(arr)) and np.all(arr > 0) else None


def awaiting_history(closes: list[float], n: int) -> bool:
    """True when the last ``n + 1`` closes are short only because history has not begun.

    The window lacks a LEADING run (before the first observation, never
    back-filled) and everything after it is finite and positive. A hole inside
    the window, or a non-positive close, is a data defect and is NOT awaiting.
    """
    tail = np.asarray(closes[-(n + 1) :], dtype=float)
    if tail.size == 0 or np.isnan(tail).all():
        # No observation at all in the window: a dead feed, not unstarted history.
        return False
    seen = tail[int(np.argmin(np.isnan(tail))) :]
    complete = not np.isnan(tail[0]) and len(tail) == n + 1
    return not complete and bool(np.isfinite(seen).all()) and bool(np.all(seen > 0))


def _full_volume_window(volumes: list[float], n: int) -> np.ndarray | None:
    """The last ``n + 1`` volumes, or None unless they are finite and non-negative."""
    if len(volumes) < n + 1:
        return None
    arr = np.asarray(volumes[-(n + 1) :], dtype=float)
    return arr if np.all(np.isfinite(arr)) and np.all(arr >= 0.0) else None


def realised_vol(returns: np.ndarray, periods_per_year: float) -> float:
    """Annualised sample std of a return series."""
    return float(np.std(returns, ddof=1) * math.sqrt(periods_per_year))


def basket_levels(windows: Mapping[str, np.ndarray]) -> np.ndarray:
    """Equal-weight daily-rebalanced basket index (starts at 1) from aligned close windows."""
    mat = np.vstack(list(windows.values()))
    r = (mat[:, 1:] / mat[:, :-1] - 1.0).mean(axis=0)
    return np.concatenate([[1.0], np.cumprod(1.0 + r)])


def cap_side(
    weights: Mapping[str, float], budget: float, max_weight: float | None
) -> dict[str, float]:
    """Scale ``weights`` (sum 1) to ``budget``, water-filling any leg above the cap."""
    out = {i: w * budget for i, w in weights.items()}
    if max_weight is None or not out:
        return out
    if budget > max_weight * len(out) + 1e-12:
        raise BookInfeasibleError(
            f"side budget {budget:.6g} over {len(out)} legs exceeds max_weight={max_weight}"
        )
    free = set(out)
    fixed: dict[str, float] = {}
    remaining = budget
    while free:
        total = sum(weights[i] for i in free)
        trial = {i: remaining * weights[i] / total for i in free}
        over = [i for i, w in trial.items() if w > max_weight + 1e-15]
        if not over:
            fixed.update(trial)
            break
        for i in over:
            fixed[i] = max_weight
            remaining -= max_weight
            free.discard(i)
    return fixed


def portfolio_beta(
    long_weights: Mapping[str, float],
    short_weights: Mapping[str, float],
    betas: Mapping[str, float],
) -> float:
    """Signed book beta. Short weights are positive magnitudes."""
    long_ids = list(long_weights)
    short_ids = list(short_weights)
    long_beta = (
        float(np.dot([long_weights[i] for i in long_ids], [betas[i] for i in long_ids]))
        if long_ids
        else 0.0
    )
    short_beta = (
        float(np.dot([short_weights[i] for i in short_ids], [betas[i] for i in short_ids]))
        if short_ids
        else 0.0
    )
    return long_beta - short_beta


def _bisect_beta_budget(
    beta_of: Callable[[float], float], lo: float, hi: float, flo: float
) -> tuple[float, float]:
    """Bisect ``[lo, hi]`` (``flo`` = beta at ``lo``) for the long budget with book beta ~ 0."""
    for _ in range(_BETA_BISECTION_STEPS):
        mid = (lo + hi) / 2.0
        fm = beta_of(mid)
        if abs(fm) <= BETA_NEUTRAL_TOLERANCE:
            return mid, fm
        if (flo < 0.0 and fm < 0.0) or (flo > 0.0 and fm > 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    mid = (lo + hi) / 2.0
    return mid, beta_of(mid)


def beta_neutral_after_cap(
    long_u: Mapping[str, float],
    short_u: Mapping[str, float],
    betas: Mapping[str, float],
    gross: float,
    max_weight: float | None,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Beta-balanced side budgets, then the cap, then a rebalance back to neutrality."""
    lb, sb = side_budgets(gross, "beta", long_u, short_u, SideRiskMetrics({}, betas))
    if max_weight is None:
        return (
            {i: w * lb for i, w in long_u.items()},
            {i: w * sb for i, w in short_u.items()},
            lb,
            sb,
        )
    n_long = len(long_u)
    n_short = len(short_u)
    if n_long < 1 or n_short < 1:
        raise ValueError("beta neutrality needs a long side and a short side")
    lo = max(0.0, gross - max_weight * n_short)
    hi = min(gross, max_weight * n_long)
    if hi < lo:
        raise BookInfeasibleError(
            f"side budgets over {n_long}+{n_short} legs cannot carry gross={gross:.6g} "
            f"under max_weight={max_weight}"
        )

    def at(long_budget: float) -> tuple[dict[str, float], dict[str, float], float, float]:
        short_budget = gross - long_budget
        return (
            cap_side(long_u, long_budget, max_weight),
            cap_side(short_u, short_budget, max_weight),
            long_budget,
            short_budget,
        )

    if lo <= lb <= hi:
        trial = at(lb)
        if abs(portfolio_beta(trial[0], trial[1], betas)) <= BETA_NEUTRAL_TOLERANCE:
            return trial

    def beta_of(long_budget: float) -> float:
        long_w, short_w, _lb, _sb = at(long_budget)
        return portfolio_beta(long_w, short_w, betas)

    flo = beta_of(lo)
    fhi = beta_of(hi)
    if abs(flo) <= BETA_NEUTRAL_TOLERANCE:
        return at(lo)
    if abs(fhi) <= BETA_NEUTRAL_TOLERANCE:
        return at(hi)
    if flo * fhi > 0.0:
        raise BookInfeasibleError(
            f"neutrality='beta' infeasible after max_weight={max_weight}: "
            f"capped book beta is {flo:.6g} at long budget {lo:.6g} and {fhi:.6g} "
            f"at long budget {hi:.6g}, and the range does not cross 0"
        )
    mid, fm = _bisect_beta_budget(beta_of, lo, hi, flo)
    if abs(fm) <= BETA_NEUTRAL_TOLERANCE:
        return at(mid)
    raise BookInfeasibleError(
        f"neutrality='beta' did not reach book beta within {BETA_NEUTRAL_TOLERANCE} "
        f"after capping (residual {fm:.6g})"
    )


def _to_decimals(weights: Mapping[str, float], budget: float) -> dict[str, Decimal]:
    """Quantise; put the rounding residual on the heaviest leg so the sum is exact."""
    if not weights:
        return {}
    out = {i: Decimal(repr(w)).quantize(_Q) for i, w in weights.items()}
    residual = Decimal(repr(budget)).quantize(_Q) - sum(out.values())
    lightest = min(out, key=lambda i: (out[i], i))  # most headroom under max_weight
    out[lightest] += residual
    return out


def apply_no_trade_band(
    targets: Mapping[str, Decimal], current: Mapping[str, Decimal], band: Decimal
) -> dict[str, Decimal]:
    """Drop legs whose move is below ``band``; the engine holds an omitted leg."""
    if band <= 0:
        return dict(targets)
    # A target of exactly 0 is an exit: never band-gated, so a dropped name's
    # dust position cannot be held forever.
    return {
        i: t for i, t in targets.items() if t == 0 or abs(t - current.get(i, Decimal("0"))) >= band
    }


def cap_turnover(
    targets: Mapping[str, Decimal],
    current: Mapping[str, Decimal],
    cap: Decimal,
    gross: Decimal,
) -> dict[str, Decimal]:
    """Move every leg the same fraction toward target so sum|move| <= cap * gross."""
    moves = {i: t - current.get(i, Decimal("0")) for i, t in targets.items()}
    total = sum(abs(m) for m in moves.values())
    limit = cap * gross
    if total <= limit or total == 0:
        return dict(targets)
    frac = limit / total
    # Quantise the MOVE toward zero so sum|move| can never exceed the limit.
    return {
        i: current.get(i, Decimal("0")) + (moves[i] * frac).quantize(_Q, rounding=ROUND_DOWN)
        for i in targets
    }


def check_construction_options(
    mode_structure: ModeStructureInput,
    optimizer: OptimizerOptionsInput,
    selection: SelectionOptionsInput,
) -> None:
    """The one structural check of construction options."""
    mode = mode_structure.mode
    weighting = mode_structure.weighting
    neutrality = mode_structure.neutrality
    if mode not in MODES:
        raise CandidateContractViolationError(f"mode must be one of {MODES}, got {mode!r}")
    if weighting not in WEIGHTINGS:
        raise CandidateContractViolationError(
            f"weighting must be one of {WEIGHTINGS}, got {weighting!r}"
        )
    if neutrality not in NEUTRALITIES:
        raise CandidateContractViolationError(
            f"neutrality must be one of {NEUTRALITIES}, got {neutrality!r}"
        )
    if neutrality == "vol_beta" and weighting != "inverse_vol":
        raise CandidateContractViolationError(
            "neutrality='vol_beta' requires weighting='inverse_vol'"
        )
    check_mode_structure(mode_structure)
    check_optimizer_options(optimizer)
    check_selection_options(selection)


def check_lookback_bars(vol_lookback_bars: int, beta_lookback_bars: int) -> None:
    """Minimum lookbacks, enforced even when no neutrality/weighting reads them."""
    if vol_lookback_bars < 5 or beta_lookback_bars < 20:
        raise CandidateContractViolationError(
            f"vol_lookback_bars >= 5 and beta_lookback_bars >= 20 required, got "
            f"vol_lookback_bars={vol_lookback_bars}, beta_lookback_bars={beta_lookback_bars}"
        )


def _check_naming(feature_name: str, bar_frequency: str, beta_benchmark: str) -> None:
    """Refuse an empty feature name, an unknown bar frequency or beta benchmark."""
    if not feature_name:
        raise CandidateContractViolationError("feature_name must be non-empty")
    bar_seconds(bar_frequency)
    if beta_benchmark not in BETA_BENCHMARKS:
        raise CandidateContractViolationError(
            f"beta_benchmark must be one of {BETA_BENCHMARKS}, got {beta_benchmark!r}"
        )


def _check_book_scalars(
    gross_exposure: Decimal, decision_every_bars: int, no_trade_band: Decimal
) -> None:
    """Refuse a non-Decimal gross exposure, a cadence below one bar or a negative band."""
    if not isinstance(gross_exposure, Decimal):
        raise ConstraintError(
            "portfolio.gross_exposure",
            gross_exposure,
            "a positive Decimal",
            f"gross_exposure is a {type(gross_exposure).__name__}, not a Decimal",
            "pass a Decimal such as Decimal('1.0')",
        )
    if decision_every_bars < 1:
        raise CandidateContractViolationError("decision_every_bars must be >= 1")
    if no_trade_band < 0:
        raise CandidateContractViolationError("no_trade_band must be >= 0")


@dataclass(eq=False, repr=False)
class ConstructedBookStrategy:
    """Family -> shaped book. Pipeline ``Strategy`` (``target_intents``)."""

    family: AlphaFamilyLike
    feature_name: str
    _: KW_ONLY
    bar_frequency: str
    n_long: int
    n_short: int
    gross_exposure: Decimal
    max_weight: Decimal | None = None
    net_exposure: Decimal | None = None
    turnover_cap: Decimal | None = None
    weighting: str = "equal"
    neutrality: str = "none"
    decision_every_bars: int = 1
    no_trade_band: Decimal = Decimal("0")
    vol_lookback_bars: int = 20
    beta_lookback_bars: int = 60
    beta_benchmark: str = "equal_weight"
    mode: str = "long_short"
    active_budget: Decimal | None = None
    active_cap: Decimal | None = None
    target_vol: Decimal | None = None
    vol_target_basis: str | None = None
    vol_target_lookback_bars: int | None = None
    vol_target_max_scale: Decimal | None = None
    exposure_filter: str = "none"
    filter_lookback_bars: int | None = None
    filter_scale: Decimal | None = None
    filter_drawdown: Decimal | None = None
    selection: str = SELECTION_TOP_N
    entry_z: Decimal | None = None
    exit_z: Decimal | None = None
    max_net_exposure: Decimal | None = None
    risk_aversion: Decimal | None = None
    expected_ic: Decimal | None = None
    covariance_lookback_bars: int | None = None
    trade_cost_bps: Decimal | None = None

    def __post_init__(self) -> None:
        _check_naming(self.feature_name, self.bar_frequency, self.beta_benchmark)
        _check_book_scalars(self.gross_exposure, self.decision_every_bars, self.no_trade_band)
        check_construction_options(
            ModeStructureInput(
                mode=self.mode,
                weighting=self.weighting,
                neutrality=self.neutrality,
                n_long=self.n_long,
                n_short=self.n_short,
                active_budget=self.active_budget,
                active_cap=self.active_cap,
            ),
            OptimizerOptionsInput(
                weighting=self.weighting,
                mode=self.mode,
                selection=self.selection,
                neutrality=self.neutrality,
                n_long=self.n_long,
                n_short=self.n_short,
                risk_aversion=self.risk_aversion,
                expected_ic=self.expected_ic,
                covariance_lookback_bars=self.covariance_lookback_bars,
                trade_cost_bps=self.trade_cost_bps,
            ),
            SelectionOptionsInput(
                selection=self.selection,
                entry_z=self.entry_z,
                exit_z=self.exit_z,
                max_net_exposure=self.max_net_exposure,
                no_trade_band=self.no_trade_band,
                n_long=self.n_long,
                n_short=self.n_short,
                gross_exposure=self.gross_exposure,
                net_exposure=self.net_exposure,
                mode=self.mode,
                weighting=self.weighting,
                neutrality=self.neutrality,
                target_vol=self.target_vol,
            ),
        )
        resolved = resolve_portfolio(
            PortfolioLimitsInput(
                n_long=self.n_long,
                n_short=self.n_short,
                gross_exposure=self.gross_exposure,
                net_exposure=self.net_exposure,
                max_weight=self.max_weight,
                turnover_cap=self.turnover_cap,
                no_trade_band=self.no_trade_band,
                neutral=self.neutrality != "none",
                breadth_is_minimum=self.mode == "benchmark_tilt",
            ),
            AdjustmentLayer.CONSTRUCTOR,
        )
        gross_exposure, net_exposure = resolved.gross_exposure, resolved.net_exposure
        no_trade_band = (
            resolved.no_trade_band if resolved.no_trade_band is not None else self.no_trade_band
        )
        exposure = resolve_exposure(
            ExposureLimitsInput(
                gross_exposure=gross_exposure,
                max_weight=self.max_weight,
                leverage=None,  # risk.leverage is a spec-boundary limit
                active_cap=self.active_cap,
                vol_target_max_scale=self.vol_target_max_scale,
                filter_scale=self.filter_scale,
            ),
            AdjustmentLayer.CONSTRUCTOR,
        )
        self._adjustments: dict[tuple[str, str], ConstraintAdjustment] = {}
        for adjustment in (*resolved.adjustments, *exposure.adjustments):
            merge_adjustments(self._adjustments, adjustment)
        active_cap = exposure.active_cap
        vol_target_max_scale = exposure.vol_target_max_scale
        filter_scale = exposure.filter_scale
        check_lookback_bars(self.vol_lookback_bars, self.beta_lookback_bars)
        check_exposure_options(
            ExposureOptionsInput(
                target_vol=self.target_vol,
                vol_target_basis=self.vol_target_basis,
                vol_target_lookback_bars=self.vol_target_lookback_bars,
                vol_target_max_scale=vol_target_max_scale,
                exposure_filter=self.exposure_filter,
                filter_lookback_bars=self.filter_lookback_bars,
                filter_scale=filter_scale,
                filter_drawdown=self.filter_drawdown,
            )
        )
        # None for top_n selection.
        self._exceptional = ExceptionalBand.from_options(
            self.entry_z, self.exit_z, self.max_net_exposure
        )
        self._family = self.family
        self._feature = self.feature_name
        self._freq = self.bar_frequency
        self._n_long = self.n_long
        self._n_short = self.n_short
        self._gross = gross_exposure
        self._max_weight = self.max_weight
        self._net = net_exposure
        self._hold = BookHold()
        # Lookback-history holds vs built books; the engine fails a run that only held.
        self.warmup_ledger = WarmupHoldLedger(f"constructed book ({self.feature_name})")
        self._turnover_cap = self.turnover_cap
        # vol_beta neutrality requires weighting=inverse_vol explicitly (an omitted
        # weighting defaults to equal and is rejected at the boundary).
        self._weighting = self.weighting
        self._neutrality = self.neutrality
        self._every = self.decision_every_bars
        self._band = no_trade_band
        self._vol_n = self.vol_lookback_bars
        self._beta_n = self.beta_lookback_bars
        self._beta_benchmark = self.beta_benchmark
        self._mode = self.mode
        self._active_budget = self.active_budget
        self._active_cap = active_cap
        self._target_vol = self.target_vol
        self._vt_basis = self.vol_target_basis
        self._vt_n = self.vol_target_lookback_bars
        self._vt_max = vol_target_max_scale
        self._filter = self.exposure_filter
        self._filter_n = self.filter_lookback_bars
        self._filter_scale = filter_scale
        self._filter_dd = self.filter_drawdown
        self._risk_aversion = self.risk_aversion
        self._expected_ic = self.expected_ic
        self._cov_n = self.covariance_lookback_bars
        self._trade_cost_bps = self.trade_cost_bps
        self._needs_vol = self._weighting == "inverse_vol" or self.neutrality in ("vol", "vol_beta")
        self._needs_beta = self.neutrality in ("beta", "vol_beta")

    @property
    def constraint_adjustments(self) -> tuple[ConstraintAdjustment, ...]:
        """Every limit this strategy clamped (init-time and per-rebalance, aggregated)."""
        return tuple(self._adjustments.values())

    def recorded_signal_frame_skips(self) -> tuple[InstrumentSkip, ...]:
        """The family's instrument skips for the run."""
        return collect_signal_frame_skips(self._family)

    def recorded_inline_alpha_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """The family's inline alpha compute timings for the run."""
        return collect_inline_alpha_timings(self._family)

    def warmup_ledgers(self) -> tuple[WarmupHoldLedger, ...]:
        """This book's price-history ledger plus the family's alpha-blend ledger."""
        return (self.warmup_ledger, *collect_warmup_ledgers(self._family))

    def required_warmup_bars(self) -> dict[str, int]:
        need = collect_required_lookback_bars(self._family)
        if self._needs_vol:
            need = max(need, self._vol_n + 1)
        if self._needs_beta:
            need = max(need, self._beta_n + 1)
        if self._target_vol is not None:
            need = max(need, _required_option(self._vt_n, "vol_target_lookback_bars") + 1)
        if self._cov_n is not None:
            need = max(need, self._cov_n + 1)
        if self._filter != "none":
            need = max(need, _required_option(self._filter_n, "filter_lookback_bars") + 1)
        return {self._freq: need}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self._check_calendar(ctx)
        if not is_decision_bar(ctx.timestamp, self._freq, self._every):
            return []
        panel = self._family.compute(ctx)
        if isinstance(self._family, CoverageChecking):
            verdict = self._family.require_scored(ctx, self._n_long + self._n_short)
            if verdict is CoverageVerdict.AWAITING_WARMUP:
                # Blended alphas have not begun scoring (leading warmup): hold flat.
                return []
        scores = {
            i: float(f[self._feature])
            for i, f in panel.items()
            if self._feature in f and math.isfinite(float(f[self._feature]))
        }
        closes, volumes, window = self._load_history(ctx, scores)
        if window and self._holds_awaiting_history(ctx, scores, closes, window):
            return []
        scores, vols, betas = self._usable_with_history(scores, closes, volumes)
        equity = portfolio.total_equity
        if equity <= 0:
            raise ValueError(f"construction needs positive total_equity, got {equity}")
        current = portfolio.position_weights()
        try:
            long_w, short_w, lb, sb = self._book(scores, vols, betas, current, closes)
        except NoSignalError as exc:
            return self._hold.hold_without_signal(self._adjustments, str(exc))
        except BookInfeasibleError as exc:
            return self._hold.hold(
                self._adjustments,
                constraint="construction.book",
                reason=str(exc),
                fix="widen the universe, lower n_long / n_short, or relax max_weight / neutrality",
            )
        scale = self._vol_scale(closes, scores, long_w, short_w)
        scale *= self._filter_factor(closes, scores)
        target = self._target_weights(portfolio, (long_w, short_w, lb, sb), scale)
        target = apply_no_trade_band(target, current, self._band)
        if self._turnover_cap is not None:
            target = self._capped_turnover(target, current, self._turnover_cap)
        one = Decimal("1")
        intents = []
        for i in sorted(target):
            w = max(-one, min(one, target[i]))
            side = Side.FLAT if w == 0 else (Side.LONG if w > 0 else Side.SHORT)
            intents.append(
                TradingIntent(instrument_id=i, side=side, target_weight=w, reason=_REASON)
            )
        self._hold.ok(intents)
        return intents

    def _check_calendar(self, ctx: DataContext) -> None:
        continuous = ctx.bar_grid.market_calendar is MarketCalendar.CONTINUOUS
        if self._every > 1 and not continuous:
            raise ValueError(
                "decision_every_bars > 1 is supported on continuous (24/7) calendars only; "
                f"this grid is {ctx.bar_grid.market_calendar!r}"
            )
        if self._target_vol is not None and not continuous:
            raise ValueError(
                "target_vol is supported on continuous (24/7) calendars only (365-day "
                f"annualisation); this grid is {ctx.bar_grid.market_calendar!r}"
            )

    def _load_history(
        self, ctx: DataContext, scores: Mapping[str, float]
    ) -> tuple[dict[str, list[float]], dict[str, list[float]] | None, int]:
        """Trailing closes (and volumes for a cap-weighted beta benchmark) plus the window."""
        window = max(
            self._vol_n if self._needs_vol else 0,
            self._beta_n if self._needs_beta else 0,
            self._vt_n or 0,
            self._filter_n or 0,
            self._cov_n or 0,
        )
        closes: dict[str, list[float]] = {}
        volumes: dict[str, list[float]] | None = None
        if window:
            closes = {i: ctx.get_field(i, _PRICE_FIELD, window + 1) for i in scores}
            if self._needs_beta and self._beta_benchmark == "cap_weighted":
                volumes = {i: ctx.get_field(i, _VOLUME_FIELD, window + 1) for i in scores}
        return closes, volumes, window

    def _holds_awaiting_history(
        self,
        ctx: DataContext,
        scores: Mapping[str, float],
        closes: Mapping[str, list[float]],
        window: int,
    ) -> bool:
        """True (and the ledger records a hold) while too few names have lookback history."""
        awaiting = {i for i in scores if awaiting_history(closes[i], window)}
        needed = max(self._n_long + self._n_short, 2 if self._needs_beta else 0)
        if awaiting and len(scores) - len(awaiting) < needed:
            # Lookback history has not begun for enough names (the first bars of
            # a run, or a young universe): hold, don't raise.
            logger.info(
                "constructed_book.awaiting_history",
                extra={"awaiting": sorted(awaiting), "needed": needed, "window": window},
            )
            self.warmup_ledger.record_hold(
                ctx.timestamp,
                {
                    i: f"{int(np.isfinite(np.asarray(closes[i][-(window + 1) :])).sum())} "
                    f"of {window + 1} lookback closes present"
                    for i in awaiting
                },
            )
            return True
        if scores:
            self.warmup_ledger.record_built()
        return False

    def _usable_with_history(
        self,
        scores: dict[str, float],
        closes: Mapping[str, list[float]],
        volumes: Mapping[str, list[float]] | None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """(scores, vols, betas) restricted to names with every history the book needs."""
        vols: dict[str, float] = {}
        betas: dict[str, float] = {}
        keep = set(scores)
        if self._needs_vol:
            vols = self._vols(closes)
            keep &= set(vols)
        if self._needs_beta:
            betas = self._betas(closes, volumes)
            keep &= set(betas)
        if self._target_vol is not None:
            vt_n = _required_option(self._vt_n, "vol_target_lookback_bars")
            keep &= {i for i, c in closes.items() if full_window(c, vt_n) is not None}
        if self._cov_n is not None:
            keep &= {i for i, c in closes.items() if full_window(c, self._cov_n) is not None}
        if len(keep) < len(scores):
            logger.warning("constructed_book.dropped_no_history: %s", sorted(set(scores) - keep))
            scores = {i: s for i, s in scores.items() if i in keep}
        return scores, vols, betas

    def _target_weights(
        self,
        portfolio: Portfolio,
        book: tuple[Mapping[str, float], Mapping[str, float], float, float],
        scale: float,
    ) -> dict[str, Decimal]:
        """Signed Decimal targets: the scaled book, exits for dropped names, unit-clamped."""
        long_w, short_w, lb, sb = book
        target: dict[str, Decimal] = {}
        for i, w in _to_decimals({k: v * scale for k, v in long_w.items()}, lb * scale).items():
            target[i] = w
        for i, w in _to_decimals({k: v * scale for k, v in short_w.items()}, sb * scale).items():
            target[i] = -w
        for i, p in portfolio.positions.items():
            if i not in target and not p.is_flat:
                target[i] = Decimal("0")
        for i, w in list(target.items()):
            if abs(w) > 1:
                clamped = Decimal(1) if w > 0 else Decimal(-1)
                merge_adjustments(
                    self._adjustments,
                    weight_unit_adjustment(w, clamped, AdjustmentLayer.CONSTRUCTOR),
                )
                target[i] = clamped
        return target

    def _capped_turnover(
        self, target: dict[str, Decimal], current: Mapping[str, Decimal], cap: Decimal
    ) -> dict[str, Decimal]:
        """``cap_turnover`` plus the ``CLAMP_TURNOVER`` row when the rebalance exceeded it."""
        moves = set(target) | set(current)
        naive = sum(
            (abs(target.get(i, Decimal("0")) - current.get(i, Decimal("0"))) for i in moves),
            start=Decimal("0"),
        )
        if naive > cap * self._gross:
            merge_adjustments(
                self._adjustments,
                ConstraintAdjustment(
                    code="CLAMP_TURNOVER",
                    constraint="portfolio.turnover_cap",
                    requested=str(naive / self._gross),
                    applied=str(cap),
                    reason="rebalance turnover exceeded turnover_cap * gross_exposure; "
                    "every leg moved the same fraction toward its target",
                    layer=AdjustmentLayer.CONSTRUCTOR,
                    severity=AdjustmentSeverity.INFO,
                ),
            )
        return cap_turnover(target, current, cap, self._gross)

    def _book(
        self,
        scores: Mapping[str, float],
        vols: Mapping[str, float],
        betas: Mapping[str, float],
        current: Mapping[str, Decimal],
        closes: Mapping[str, list[float]],
    ) -> tuple[dict[str, float], dict[str, float], float, float]:
        """Unscaled (long weights, short weights, long budget, short budget)."""
        gross = float(self._gross)
        cap = float(self._max_weight) if self._max_weight is not None else None
        if self._exceptional is not None:
            return self._exceptional_book(scores, current, gross, self._exceptional)
        if self._mode == "benchmark_tilt":
            if len(scores) < self._n_long:
                raise BookInfeasibleError(
                    f"benchmark_tilt needs {self._n_long} instruments but only "
                    f"{len(scores)} have a usable score"
                )
            gross = self._gross_for_breadth(gross, len(scores))
            w = tilt_weights(
                scores,
                gross,
                float(_required_option(self._active_budget, "active_budget")),
                float(_required_option(self._active_cap, "active_cap")),
                cap,
            )
            return w, {}, gross, 0.0
        n_long, n_short, gross = self._fit_legs(len(scores), gross)
        self._require_signal(scores)
        longs, shorts = select_legs(scores, n_long, n_short)
        if not longs and not shorts:
            return {}, {}, 0.0, 0.0
        if self._weighting == WEIGHTING_OPTIMIZED:
            return self._optimized_book((longs, shorts), scores, closes, current, gross)
        if self._mode == "long_only_score":
            long_u = long_only_weights(longs, scores, vols, self._weighting)
            long_u = {i: w for i, w in long_u.items() if w > 0}
            gross = self._gross_for_breadth(gross, len(long_u))
            return cap_side(long_u, gross, cap), {}, gross, 0.0
        long_u = unit_weights(longs, scores, vols, self._weighting)
        short_u = unit_weights(shorts, scores, vols, self._weighting)
        if self._neutrality in ("beta", "vol_beta"):
            return self._beta_neutral_book((long_u, short_u), (longs, shorts), betas, gross)
        if self._neutrality != "none":
            lb, sb = side_budgets(
                gross, self._neutrality, long_u, short_u, SideRiskMetrics(vols, betas)
            )
        elif self._net is not None:
            lb, sb = (gross + float(self._net)) / 2.0, (gross - float(self._net)) / 2.0
        else:
            n = n_long + n_short
            lb, sb = gross * n_long / n, gross * n_short / n
        if cap is not None:
            lb, sb = self._clamp_sides_for_max_weight(
                (lb, sb), (len(long_u), len(short_u)), gross, cap
            )
        return cap_side(long_u, lb, cap), cap_side(short_u, sb, cap), lb, sb

    def _require_signal(self, scores: Mapping[str, float]) -> None:
        """A book sized by score distance needs two scores that differ."""
        sized_by_score = self._weighting in ("score_proportional", WEIGHTING_OPTIMIZED)
        if not sized_by_score and self._mode != MODE_LONG_ONLY:
            return
        if len(scores) < 2:
            raise BookInfeasibleError("one usable score has no distance to size a book by")
        if score_z(scores) is None:
            raise NoSignalError("every score is equal")

    def _beta_neutral_book(
        self,
        sides: tuple[dict[str, float], dict[str, float]],
        legs: tuple[list[str], list[str]],
        betas: Mapping[str, float],
        gross: float,
    ) -> tuple[dict[str, float], dict[str, float], float, float]:
        """:func:`beta_neutral_after_cap`; infeasible only for want of the ``legs`` that sit on
        the median is a tie, not a failure."""
        cap = float(self._max_weight) if self._max_weight is not None else None
        try:
            return beta_neutral_after_cap(*sides, betas, gross, cap)
        except BookInfeasibleError as exc:
            tied_out = sum(map(len, legs)) - sum(map(len, sides))
            if not tied_out:
                raise
            longs, shorts = (dict.fromkeys(side, 1.0 / len(side)) for side in legs)
            # Raises when even every leg at equal weight fits no book: then the bar counts.
            beta_neutral_after_cap(longs, shorts, betas, gross, cap)
            raise NoSignalError(f"{tied_out} legs on the median carry no weight: {exc}") from exc

    def _fit_legs(self, n_scored: int, gross: float) -> tuple[int, int, float]:
        """(n_long, n_short, gross) shrunk to the scored universe, recording the clamp."""
        n_long, n_short = self._n_long, self._n_short
        fit = fit_legs_to_universe(n_long, n_short, n_scored)
        if fit is None:
            raise BookInfeasibleError(
                f"{n_scored} usable names cannot carry n_long={n_long}, n_short={n_short}"
            )
        if fit != (n_long, n_short):
            merge_adjustments(
                self._adjustments,
                leg_count_adjustment((n_long, n_short), fit, n_scored, AdjustmentLayer.CONSTRUCTOR),
            )
            n_long, n_short = fit
            resolved = resolve_portfolio(
                PortfolioLimitsInput(
                    n_long=n_long,
                    n_short=n_short,
                    gross_exposure=self._gross,
                    net_exposure=self._net,
                    max_weight=self._max_weight,
                    neutral=self._neutrality != "none",
                ),
                AdjustmentLayer.CONSTRUCTOR,
            )
            for adjustment in resolved.adjustments:
                merge_adjustments(self._adjustments, adjustment)
            gross = float(resolved.gross_exposure)
        return n_long, n_short, gross

    def _clamp_sides_for_max_weight(
        self,
        budgets: tuple[float, float],
        leg_counts: tuple[int, int],
        gross: float,
        cap: float,
    ) -> tuple[float, float]:
        """Shrink both side budgets by one factor when a side cannot fit ``max_weight``."""
        lb, sb = budgets
        scale = min(
            1.0,
            cap * leg_counts[0] / lb if lb > 0 else 1.0,
            cap * leg_counts[1] / sb if sb > 0 else 1.0,
        )
        if scale < 1.0 - 1e-12:
            merge_adjustments(
                self._adjustments,
                ConstraintAdjustment(
                    code="CLAMP_GROSS_FOR_MAX_WEIGHT",
                    constraint="portfolio.gross_exposure",
                    requested=str(self._gross),
                    applied=str(round(gross * scale, 6)),
                    reason=f"a side budget exceeds max_weight={self._max_weight} over its "
                    "legs; both sides scaled down together to keep the side ratio",
                    layer=AdjustmentLayer.CONSTRUCTOR,
                    requires_ack=(1.0 - scale) > float(ACK_REDUCTION_FRACTION),
                ),
            )
            return lb * scale, sb * scale
        return lb, sb

    def _optimized_book(
        self,
        legs: tuple[list[str], list[str]],
        scores: Mapping[str, float],
        closes: Mapping[str, list[float]],
        current: Mapping[str, Decimal],
        gross: float,
    ) -> tuple[dict[str, float], dict[str, float], float, float]:
        """The optimizer's weights for the selected ``(longs, shorts)`` legs, split by side.

        Only the selected names are in the program: the exit trades of held-but-unselected
        names are outside the objective and are not counted in the gross and net budgets.
        """
        longs, shorts = legs
        cov_n = cast(int, self._cov_n)
        risk_aversion = cast(Decimal, self._risk_aversion)
        expected_ic = cast(Decimal, self._expected_ic)
        trade_cost_bps = cast(Decimal, self._trade_cost_bps)
        z = score_z(scores)
        if z is None:
            raise BookInfeasibleError(
                "optimized weighting needs score dispersion; every score is equal"
            )
        windows: dict[str, np.ndarray] = {}
        for i in (*longs, *shorts):
            window = full_window(closes[i], cov_n)
            if window is None:
                raise ValueError(f"{i} has no full covariance window after the history filter")
            windows[i] = window
        result = solve_optimized_book(
            OptimizedBookProblem(
                longs=longs,
                shorts=shorts,
                z=z,
                closes=windows,
                current={i: float(w) for i, w in current.items()},
                gross=gross,
                max_weight=float(self._max_weight) if self._max_weight is not None else None,
                net_ceiling=float(self._net) if self._net is not None else None,
                risk_aversion=float(risk_aversion),
                expected_ic=float(expected_ic),
                trade_cost_bps=float(trade_cost_bps),
            )
        )
        if result.status is OptimizationStatus.INFEASIBLE:
            violated = ", ".join(
                f"{b.kind.value} limit {b.limit_usd:.6g} needs {b.value_usd:.6g}"
                for b in result.binding_constraints
            )
            relaxation = result.suggested_relaxation
            hint = (
                ""
                if relaxation is None
                else f"; relax {relaxation.kind.value} from {relaxation.current_limit_usd:.6g} "
                f"to {relaxation.required_limit_usd:.6g}"
            )
            raise BookInfeasibleError(f"optimizer infeasible: {violated}{hint}")
        if result.status is not OptimizationStatus.OPTIMAL:
            raise ValueError(f"optimizer {result.status.value}: {'; '.join(result.warnings)}")
        weights = result.weights_by_instrument()
        floor = float(_Q)
        long_w = {i: weights[i] for i in longs if weights[i] > floor}
        short_w = {i: -weights[i] for i in shorts if weights[i] < -floor}
        return long_w, short_w, sum(long_w.values()), sum(short_w.values())

    def _exceptional_book(
        self,
        scores: Mapping[str, float],
        current: Mapping[str, Decimal],
        gross: float,
        band: ExceptionalBand,
    ) -> tuple[dict[str, float], dict[str, float], float, float]:
        """Fixed-slot book over the exceptional names only; flat when there are none."""
        longs, shorts = exceptional_legs(
            scores,
            HeldSides(
                frozenset(i for i, w in current.items() if w > 0),
                frozenset(i for i, w in current.items() if w < 0),
            ),
            band,
            n_long=self._n_long,
            n_short=self._n_short,
        )
        slot = gross / (self._n_long + self._n_short)
        long_w, short_w = cap_net(
            {i: slot for i in longs}, {i: slot for i in shorts}, band.max_net_exposure
        )
        return long_w, short_w, sum(long_w.values()), sum(short_w.values())

    def _gross_for_breadth(self, gross: float, held: int) -> float:
        """Gross that ``held`` equal legs can carry under max_weight; clamp and record."""
        if self._max_weight is None or gross <= float(self._max_weight) * held + 1e-12:
            return gross
        fitted = float(self._max_weight) * held
        merge_adjustments(
            self._adjustments,
            ConstraintAdjustment(
                code="CLAMP_GROSS_FOR_MAX_WEIGHT",
                constraint="portfolio.gross_exposure",
                requested=str(self._gross),
                applied=str(round(fitted, 9)),
                reason=f"{held} held names at max_weight={self._max_weight} carry at most "
                f"{fitted} gross in mode={self._mode!r}; gross_exposure reduced for the bar",
                layer=AdjustmentLayer.CONSTRUCTOR,
                requires_ack=(gross - fitted) / gross > float(ACK_REDUCTION_FRACTION),
            ),
        )
        return fitted

    def _vol_scale(
        self,
        closes: Mapping[str, list[float]],
        scores: Mapping[str, float],
        long_w: Mapping[str, float],
        short_w: Mapping[str, float],
    ) -> float:
        if self._target_vol is None or (not long_w and not short_w):
            return 1.0
        vt_n = _required_option(self._vt_n, "vol_target_lookback_bars")
        wins = {i: w for i in scores if (w := full_window(closes[i], vt_n)) is not None}
        if self._vt_basis == "basket":
            if not wins:
                raise ValueError("target_vol: no name has a full trailing window")
            levels = basket_levels(wins)
            rets = levels[1:] / levels[:-1] - 1.0
        else:
            held = {**long_w, **{i: -w for i, w in short_w.items()}}
            rets = sum(w * (wins[i][1:] / wins[i][:-1] - 1.0) for i, w in held.items())
        per_year = 365.0 * 86400.0 / bar_seconds(self._freq)
        if bar_seconds(self._freq) == 86400 and all(map(is_calendar_bound_instrument, wins)):
            per_year = TRADING_DAYS_PER_YEAR
        vol = realised_vol(np.asarray(rets), per_year)
        cap = float(_required_option(self._vt_max, "vol_target_max_scale"))
        return cap if vol < 1e-12 else min(cap, float(self._target_vol) / vol)

    def _filter_factor(
        self, closes: Mapping[str, list[float]], scores: Mapping[str, float]
    ) -> float:
        if self._filter == "none":
            return 1.0
        filter_n = _required_option(self._filter_n, "filter_lookback_bars")
        wins = {i: w for i in scores if (w := full_window(closes[i], filter_n)) is not None}
        if not wins:
            raise ValueError("exposure_filter: no name has a full trailing window")
        levels = basket_levels(wins)
        if self._filter == "trend":
            active = levels[-1] < levels.mean()
        else:
            active = 1.0 - levels[-1] / levels.max() > float(
                _required_option(self._filter_dd, "filter_drawdown")
            )
        return float(_required_option(self._filter_scale, "filter_scale")) if active else 1.0

    def _vols(self, closes: Mapping[str, list[float]]) -> dict[str, float]:
        vols = {}
        for i, c in closes.items():
            v = trailing_vol(c[-(self._vol_n + 1) :]) if len(c) >= self._vol_n + 1 else float("nan")
            if math.isfinite(v) and v > 0:
                vols[i] = v
        return vols

    def _betas(
        self,
        closes: Mapping[str, list[float]],
        volumes: Mapping[str, list[float]] | None,
    ) -> dict[str, float]:
        rets: dict[str, np.ndarray] = {}
        dollar_volume: dict[str, np.ndarray] = {}
        for i, c in closes.items():
            arr = full_window(c, self._beta_n)
            if arr is None:
                continue
            if self._beta_benchmark == "cap_weighted":
                if volumes is None or i not in volumes:
                    continue
                vol = _full_volume_window(volumes[i], self._beta_n)
                if vol is None:
                    continue
                dollar_volume[i] = vol[1:] * arr[1:]
            rets[i] = np.diff(np.log(arr))
        return trailing_betas(
            rets,
            benchmark=self._beta_benchmark,
            dollar_volume=dollar_volume if self._beta_benchmark == "cap_weighted" else None,
        )
