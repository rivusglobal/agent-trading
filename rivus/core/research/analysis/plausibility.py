"""Tier-2 statistical plausibility screening for backtest runs and alpha evaluations.

Unlike Tier-1 fill-integrity violations (which hard-reject physically impossible fills),
Tier-2 flags statistically implausible performance metrics that strongly indicate
look-ahead bias, target leakage, timestamp misalignment, or simulator exploitation.

On OOS strategy/ML validation, any Tier-2 flag caps validation at
``OOS_PASSED_PLAUSIBILITY_FLAGGED`` (blocking automatic ``OOS_VALIDATED`` and live/model
promotion, matching ``OOS_PASSED_SURVIVORSHIP_BIASED``). On standalone backtests,
``ResultReview``, UI, and alpha classification, flags are surfaced loudly alongside the
metrics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Optional

from rivus.core.infra.wire_adapter import (
    JsonMapping,
    float_or_none,
    is_bool,
    is_int,
    is_list,
    is_mapping,
    is_str,
)
from rivus.core.research.analysis.constant import (
    DECIDED_WINDOW_SUMMARY_KEY,
    OUTCOME_METRICS_SUMMARY_KEY,
    PLAUSIBILITY_FLAGS_SUMMARY_KEY,
)

# ---- Backtest run Tier-2 thresholds ----
# Conservative ceilings calibrated so honest strong strategies (Sharpe 1-4, win rate 55-75%,
# strong CAGR) pass cleanly while look-ahead / fill-exploit artifacts flag loudly.
MAX_PLAUSIBLE_SHARPE: Final[float] = 8.0
EXTREME_SHARPE_UNCONDITIONAL: Final[float] = 15.0
MIN_ROUND_TRIPS_FOR_SHARPE: Final[int] = 10

MAX_PLAUSIBLE_WIN_RATE_PCT: Final[float] = 92.0
EXTREME_WIN_RATE_UNCONDITIONAL_PCT: Final[float] = 98.0
MIN_PROFIT_FACTOR_FOR_WIN_RATE: Final[float] = 2.0
MIN_ROUND_TRIPS_FOR_WIN_RATE: Final[int] = 20

MAX_PLAUSIBLE_PROFIT_FACTOR: Final[float] = 20.0
MIN_ROUND_TRIPS_FOR_PROFIT_FACTOR: Final[int] = 20

MAX_PLAUSIBLE_ANNUALIZED_RETURN_PCT: Final[float] = 1000.0
MIN_WINDOW_DAYS_FOR_CAGR: Final[float] = 90.0
MIN_TOTAL_RETURN_PCT_FOR_CAGR: Final[float] = 100.0

MAX_PLAUSIBLE_RETURN_TO_DD: Final[float] = 100.0
MIN_RETURN_PCT_FOR_DD_CHECK: Final[float] = 50.0
MAX_DD_PCT_FOR_MONOTONIC_CHECK: Final[float] = 0.5
MIN_ROUND_TRIPS_FOR_DD_CHECK: Final[int] = 15

# ---- Alpha evaluation Tier-2 thresholds ----
MAX_PLAUSIBLE_ALPHA_IC: Final[float] = 0.40
EXTREME_ALPHA_IC_UNCONDITIONAL: Final[float] = 0.60
MAX_PLAUSIBLE_ALPHA_IR: Final[float] = 10.0
MAX_PLAUSIBLE_OBSERVATION_HIT_RATE: Final[float] = 0.95
MIN_IC_FOR_HIT_RATE: Final[float] = 0.15
MIN_OBS_FOR_ALPHA_PLAUSIBILITY: Final[int] = 20
MIN_OBS_FOR_HIT_RATE: Final[int] = 30

_DAYS_PER_YEAR: Final[float] = 365.25
_SECONDS_PER_DAY: Final[float] = 86400.0


class PlausibilityFlagCode(StrEnum):
    """Typed reason code for a Tier-2 statistical plausibility flag."""

    EXTREME_SHARPE = "extreme_sharpe"
    EXTREME_WIN_RATE = "extreme_win_rate"
    EXTREME_PROFIT_FACTOR = "extreme_profit_factor"
    EXTREME_ANNUALIZED_RETURN = "extreme_annualized_return"
    EXTREME_RETURN_TO_DRAWDOWN = "extreme_return_to_drawdown"
    EXTREME_ALPHA_IC = "extreme_alpha_ic"
    EXTREME_ALPHA_IR = "extreme_alpha_ir"
    EXTREME_OBSERVATION_HIT_RATE = "extreme_observation_hit_rate"


@dataclass(frozen=True)
class PlausibilityFlag:
    """One triggered statistical plausibility warning."""

    code: PlausibilityFlagCode
    metric: str
    value: float
    threshold: float
    detail: str

    def to_block(self) -> dict[str, str | float]:
        return {
            "code": self.code.value,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "detail": self.detail,
        }

    @classmethod
    def from_block(cls, raw: JsonMapping) -> PlausibilityFlag:
        return cls(
            code=PlausibilityFlagCode(str(raw["code"])),
            metric=str(raw["metric"]),
            value=float(str(raw["value"])),
            threshold=float(str(raw["threshold"])),
            detail=str(raw["detail"]),
        )


@dataclass(frozen=True)
class PlausibilityReport:
    """Immutable Tier-2 plausibility evaluation result."""

    flags: tuple[PlausibilityFlag, ...] = ()

    @property
    def is_flagged(self) -> bool:
        return bool(self.flags)

    def to_causes_map(self) -> dict[str, str]:
        """``{code: detail}`` mapping suitable for ``derive_research_validation``."""
        return {flag.code.value: flag.detail for flag in self.flags}

    def describe(self) -> str:
        """One-line human-readable summary of all triggered flags, or ``""`` when clean."""
        if not self.flags:
            return ""
        return "; ".join(f"{flag.code.value}: {flag.detail}" for flag in self.flags)

    def to_block(self) -> list[dict[str, str | float]]:
        return [flag.to_block() for flag in self.flags]

    @classmethod
    def from_block(cls, raw: object) -> PlausibilityReport:
        if not is_list(raw):
            return cls()
        parsed: list[PlausibilityFlag] = []
        for item in raw:
            if is_mapping(item):
                parsed.append(PlausibilityFlag.from_block(item))
        return cls(flags=tuple(parsed))


@dataclass(frozen=True)
class RunPlausibilityInput:
    """Typed metric inputs for Tier-2 backtest-run plausibility screening."""

    sharpe_ratio: Optional[float] = None
    total_return_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    rt_win_rate_pct: Optional[float] = None
    round_trips: Optional[int] = None
    rt_profit_factor: Optional[float] = None
    window_days: Optional[float] = None


@dataclass(frozen=True)
class AlphaPlausibilityInput:
    """Typed metric inputs for Tier-2 alpha-evaluation plausibility screening.

    ``sim_hit_rate`` / ``oos_sim_hit_rate`` are per-observation simulated period hit rates
    (paired with ``sim_observations`` / ``oos_sim_observations``), never the horizon-level
    ``positive_ic_ratio`` (which only counts 2-5 evaluated horizons).
    """

    ic: Optional[float] = None
    oos_ic: Optional[float] = None
    ir: Optional[float] = None
    oos_ir: Optional[float] = None
    sim_hit_rate: Optional[float] = None
    oos_sim_hit_rate: Optional[float] = None
    sim_observations: Optional[int] = None
    oos_sim_observations: Optional[int] = None
    n_observations: Optional[int] = None
    oos_n_observations: Optional[int] = None


def _finite(value: Optional[float]) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return value


def _annualized_return_pct(total_return_pct: float, window_days: float) -> Optional[float]:
    if window_days < MIN_WINDOW_DAYS_FOR_CAGR:
        return None
    growth = 1.0 + total_return_pct / 100.0
    if growth <= 0.0:
        return None
    years = window_days / _DAYS_PER_YEAR
    exponent = math.log(growth) / years
    # Cap overflow before math.exp so extreme multi-order-of-magnitude returns stay finite.
    if exponent > 20.0:
        return 1e9
    return (math.exp(exponent) - 1.0) * 100.0


def _check_sharpe(
    flags: list[PlausibilityFlag], sharpe: Optional[float], rt_count: Optional[int]
) -> None:
    if sharpe is None:
        return
    if sharpe >= EXTREME_SHARPE_UNCONDITIONAL:
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_SHARPE,
                metric="sharpe_ratio",
                value=sharpe,
                threshold=EXTREME_SHARPE_UNCONDITIONAL,
                detail=(
                    f"annualized Sharpe {sharpe:.2f} >= {EXTREME_SHARPE_UNCONDITIONAL:.1f} "
                    "(unconditional plausibility ceiling; check for look-ahead or fill bugs)"
                ),
            )
        )
    elif sharpe >= MAX_PLAUSIBLE_SHARPE and (
        rt_count is not None and rt_count >= MIN_ROUND_TRIPS_FOR_SHARPE
    ):
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_SHARPE,
                metric="sharpe_ratio",
                value=sharpe,
                threshold=MAX_PLAUSIBLE_SHARPE,
                detail=(
                    f"annualized Sharpe {sharpe:.2f} >= {MAX_PLAUSIBLE_SHARPE:.1f} "
                    f"over {rt_count} round trips (check for look-ahead or fill bugs)"
                ),
            )
        )


def _check_win_rate(
    flags: list[PlausibilityFlag],
    inputs: RunPlausibilityInput,
    win_rate_pct: Optional[float],
    total_return_pct: Optional[float],
    profit_factor: Optional[float],
) -> None:
    rt_count = inputs.round_trips
    if win_rate_pct is None or rt_count is None or rt_count < MIN_ROUND_TRIPS_FOR_WIN_RATE:
        return
    if win_rate_pct >= EXTREME_WIN_RATE_UNCONDITIONAL_PCT and (
        total_return_pct is None or total_return_pct > 0.0
    ):
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_WIN_RATE,
                metric="rt_win_rate",
                value=win_rate_pct,
                threshold=EXTREME_WIN_RATE_UNCONDITIONAL_PCT,
                detail=(
                    f"round-trip win rate {win_rate_pct:.1f}% >= "
                    f"{EXTREME_WIN_RATE_UNCONDITIONAL_PCT:.1f}% over {rt_count} round trips"
                ),
            )
        )
    elif win_rate_pct >= MAX_PLAUSIBLE_WIN_RATE_PCT and (
        profit_factor is None or profit_factor >= MIN_PROFIT_FACTOR_FOR_WIN_RATE
    ):
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_WIN_RATE,
                metric="rt_win_rate",
                value=win_rate_pct,
                threshold=MAX_PLAUSIBLE_WIN_RATE_PCT,
                detail=(
                    f"round-trip win rate {win_rate_pct:.1f}% >= "
                    f"{MAX_PLAUSIBLE_WIN_RATE_PCT:.1f}% over {rt_count} round trips"
                ),
            )
        )


def _check_return_to_dd(
    flags: list[PlausibilityFlag],
    total_return_pct: Optional[float],
    max_dd_pct: Optional[float],
    rt_count: Optional[int],
) -> None:
    if (
        total_return_pct is None
        or max_dd_pct is None
        or rt_count is None
        or rt_count < MIN_ROUND_TRIPS_FOR_DD_CHECK
        or total_return_pct < MIN_RETURN_PCT_FOR_DD_CHECK
    ):
        return
    if max_dd_pct <= MAX_DD_PCT_FOR_MONOTONIC_CHECK:
        ratio = total_return_pct / max(max_dd_pct, 0.01)
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_RETURN_TO_DRAWDOWN,
                metric="return_to_max_dd",
                value=ratio,
                threshold=MAX_PLAUSIBLE_RETURN_TO_DD,
                detail=(
                    f"total return {total_return_pct:.1f}% with max drawdown "
                    f"{max_dd_pct:.2f}% over {rt_count} round trips (near-monotonic curve)"
                ),
            )
        )
        return
    ratio = total_return_pct / max_dd_pct
    if ratio >= MAX_PLAUSIBLE_RETURN_TO_DD:
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_RETURN_TO_DRAWDOWN,
                metric="return_to_max_dd",
                value=ratio,
                threshold=MAX_PLAUSIBLE_RETURN_TO_DD,
                detail=(
                    f"return-to-max-drawdown ratio {ratio:.1f}x >= "
                    f"{MAX_PLAUSIBLE_RETURN_TO_DD:.1f}x over {rt_count} round trips "
                    f"(return {total_return_pct:.1f}%, max_dd {max_dd_pct:.2f}%)"
                ),
            )
        )


def evaluate_run_plausibility(inputs: RunPlausibilityInput) -> PlausibilityReport:
    """Evaluate Tier-2 statistical plausibility rules for one backtest run."""
    flags: list[PlausibilityFlag] = []
    rt_count = inputs.round_trips
    sharpe = _finite(inputs.sharpe_ratio)
    total_return_pct = _finite(inputs.total_return_pct)
    max_dd_raw = _finite(inputs.max_drawdown_pct)
    max_dd_pct = None if max_dd_raw is None else abs(max_dd_raw)
    win_rate_pct = _finite(inputs.rt_win_rate_pct)
    profit_factor = _finite(inputs.rt_profit_factor)
    window_days = _finite(inputs.window_days)

    _check_sharpe(flags, sharpe, rt_count)
    _check_win_rate(flags, inputs, win_rate_pct, total_return_pct, profit_factor)
    if (
        profit_factor is not None
        and rt_count is not None
        and rt_count >= MIN_ROUND_TRIPS_FOR_PROFIT_FACTOR
        and profit_factor >= MAX_PLAUSIBLE_PROFIT_FACTOR
    ):
        flags.append(
            PlausibilityFlag(
                code=PlausibilityFlagCode.EXTREME_PROFIT_FACTOR,
                metric="rt_profit_factor",
                value=profit_factor,
                threshold=MAX_PLAUSIBLE_PROFIT_FACTOR,
                detail=(
                    f"round-trip profit factor {profit_factor:.2f} >= "
                    f"{MAX_PLAUSIBLE_PROFIT_FACTOR:.1f} over {rt_count} round trips"
                ),
            )
        )
    if (
        total_return_pct is not None
        and total_return_pct >= MIN_TOTAL_RETURN_PCT_FOR_CAGR
        and window_days is not None
    ):
        cagr_pct = _annualized_return_pct(total_return_pct, window_days)
        if cagr_pct is not None and cagr_pct >= MAX_PLAUSIBLE_ANNUALIZED_RETURN_PCT:
            flags.append(
                PlausibilityFlag(
                    code=PlausibilityFlagCode.EXTREME_ANNUALIZED_RETURN,
                    metric="annualized_return_pct",
                    value=cagr_pct,
                    threshold=MAX_PLAUSIBLE_ANNUALIZED_RETURN_PCT,
                    detail=(
                        f"annualized return {cagr_pct:.1f}% >= "
                        f"{MAX_PLAUSIBLE_ANNUALIZED_RETURN_PCT:.1f}% over {window_days:.0f} days "
                        f"(total return {total_return_pct:.1f}%)"
                    ),
                )
            )
    _check_return_to_dd(flags, total_return_pct, max_dd_pct, rt_count)
    return PlausibilityReport(flags=tuple(flags))


@dataclass(frozen=True)
class _AlphaLeg:
    prefix: str
    ic: Optional[float]
    ir: Optional[float]
    sim_hit_rate: Optional[float]
    sim_obs: Optional[int]
    n_obs: Optional[int]


def _check_alpha_leg(flags: list[PlausibilityFlag], leg: _AlphaLeg) -> None:
    prefix = leg.prefix
    n_obs = leg.n_obs
    ic_val = _finite(leg.ic)
    ir_val = _finite(leg.ir)
    hit_val = _finite(leg.sim_hit_rate)
    sim_obs = leg.sim_obs

    if ic_val is not None:
        abs_ic = abs(ic_val)
        if abs_ic >= EXTREME_ALPHA_IC_UNCONDITIONAL:
            flags.append(
                PlausibilityFlag(
                    code=PlausibilityFlagCode.EXTREME_ALPHA_IC,
                    metric=f"{prefix}ic",
                    value=ic_val,
                    threshold=EXTREME_ALPHA_IC_UNCONDITIONAL,
                    detail=(
                        f"|{prefix}ic| = {abs_ic:.4f} >= {EXTREME_ALPHA_IC_UNCONDITIONAL:.2f} "
                        "(check for forward-return leakage or timestamp misalignment)"
                    ),
                )
            )
        elif abs_ic >= MAX_PLAUSIBLE_ALPHA_IC and (
            n_obs is None or n_obs >= MIN_OBS_FOR_ALPHA_PLAUSIBILITY
        ):
            obs_note = "" if n_obs is None else f" over {n_obs} observations"
            flags.append(
                PlausibilityFlag(
                    code=PlausibilityFlagCode.EXTREME_ALPHA_IC,
                    metric=f"{prefix}ic",
                    value=ic_val,
                    threshold=MAX_PLAUSIBLE_ALPHA_IC,
                    detail=(
                        f"|{prefix}ic| = {abs_ic:.4f} >= {MAX_PLAUSIBLE_ALPHA_IC:.2f}{obs_note} "
                        "(check for forward-return leakage or timestamp misalignment)"
                    ),
                )
            )

    if ir_val is not None:
        abs_ir = abs(ir_val)
        if abs_ir >= MAX_PLAUSIBLE_ALPHA_IR and (
            n_obs is None or n_obs >= MIN_OBS_FOR_ALPHA_PLAUSIBILITY
        ):
            obs_note = "" if n_obs is None else f" over {n_obs} observations"
            flags.append(
                PlausibilityFlag(
                    code=PlausibilityFlagCode.EXTREME_ALPHA_IR,
                    metric=f"{prefix}ir",
                    value=ir_val,
                    threshold=MAX_PLAUSIBLE_ALPHA_IR,
                    detail=(
                        f"|{prefix}ir| = {abs_ir:.2f} >= {MAX_PLAUSIBLE_ALPHA_IR:.1f}{obs_note}"
                    ),
                )
            )

    if (
        hit_val is not None
        and sim_obs is not None
        and sim_obs >= MIN_OBS_FOR_HIT_RATE
        and ic_val is not None
        and abs(ic_val) >= MIN_IC_FOR_HIT_RATE
    ):
        dominance = max(hit_val, 1.0 - hit_val)
        if dominance >= MAX_PLAUSIBLE_OBSERVATION_HIT_RATE:
            flags.append(
                PlausibilityFlag(
                    code=PlausibilityFlagCode.EXTREME_OBSERVATION_HIT_RATE,
                    metric=f"{prefix}sim_hit_rate",
                    value=hit_val,
                    threshold=MAX_PLAUSIBLE_OBSERVATION_HIT_RATE,
                    detail=(
                        f"{prefix}sim_hit_rate = {hit_val:.3f} (dominance {dominance:.3f} >= "
                        f"{MAX_PLAUSIBLE_OBSERVATION_HIT_RATE:.2f}) over {sim_obs} observations"
                    ),
                )
            )


def evaluate_alpha_plausibility(inputs: AlphaPlausibilityInput) -> PlausibilityReport:
    """Evaluate Tier-2 statistical plausibility rules for an alpha IC/IR evaluation."""
    flags: list[PlausibilityFlag] = []
    _check_alpha_leg(
        flags,
        _AlphaLeg(
            prefix="",
            ic=inputs.ic,
            ir=inputs.ir,
            sim_hit_rate=inputs.sim_hit_rate,
            sim_obs=inputs.sim_observations,
            n_obs=inputs.n_observations,
        ),
    )
    _check_alpha_leg(
        flags,
        _AlphaLeg(
            prefix="oos_",
            ic=inputs.oos_ic,
            ir=inputs.oos_ir,
            sim_hit_rate=inputs.oos_sim_hit_rate,
            sim_obs=inputs.oos_sim_observations,
            n_obs=inputs.oos_n_observations,
        ),
    )
    return PlausibilityReport(flags=tuple(flags))


_INT_RE: Final[re.Pattern[str]] = re.compile(r"^[+-]?\d+$")
_ISO_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)


def _opt_float(raw: JsonMapping, *keys: str) -> Optional[float]:
    for key in keys:
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if is_bool(val):
            continue
        parsed = float_or_none(val)
        if parsed is not None:
            return parsed
    return None


def _opt_int(raw: JsonMapping, *keys: str) -> Optional[int]:
    for key in keys:
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if is_bool(val):
            continue
        if is_int(val):
            return val
        if is_str(val):
            text = val.strip()
            if _INT_RE.match(text):
                return int(text)
    return None


def _parse_iso_datetime(raw: object) -> Optional[datetime]:
    if not is_str(raw):
        return None
    text = raw.strip()
    if not _ISO_PREFIX_RE.match(text):
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _span_days(start_dt: datetime, end_dt: datetime) -> Optional[float]:
    if (start_dt.tzinfo is None) != (end_dt.tzinfo is None):
        start_dt = start_dt.replace(tzinfo=None)
        end_dt = end_dt.replace(tzinfo=None)
    delta = (end_dt - start_dt).total_seconds() / _SECONDS_PER_DAY
    return delta if delta > 0 else None


def _window_days_from_summary(summary: JsonMapping) -> Optional[float]:
    start_dt = _parse_iso_datetime(
        summary.get("backtest_start") or summary.get("window_start") or summary.get("start_date")
    )
    trading_start_dt = _parse_iso_datetime(summary.get("start_trading_date"))
    if trading_start_dt is not None:
        if start_dt is None:
            start_dt = trading_start_dt
        else:
            cmp_start = (
                start_dt.replace(tzinfo=None)
                if (start_dt.tzinfo is None) != (trading_start_dt.tzinfo is None)
                else start_dt
            )
            cmp_trade = (
                trading_start_dt.replace(tzinfo=None)
                if (start_dt.tzinfo is None) != (trading_start_dt.tzinfo is None)
                else trading_start_dt
            )
            if cmp_trade > cmp_start:
                start_dt = trading_start_dt
    end_dt = _parse_iso_datetime(
        summary.get("backtest_end") or summary.get("window_end") or summary.get("end_date")
    )
    if start_dt is not None and end_dt is not None:
        return _span_days(start_dt, end_dt)
    decided = summary.get(DECIDED_WINDOW_SUMMARY_KEY)
    if is_mapping(decided):
        dec_start = _parse_iso_datetime(decided.get("first_bar_close"))
        dec_end = _parse_iso_datetime(decided.get("last_bar_close"))
        if dec_start is not None and dec_end is not None:
            return _span_days(dec_start, dec_end)
    return None


def _profit_factor_from_outcome_metrics(summary: JsonMapping) -> Optional[float]:
    outcome = summary.get(OUTCOME_METRICS_SUMMARY_KEY)
    if not is_mapping(outcome):
        return None
    win_pnl = _opt_float(outcome, "sum_win_pnl")
    loss_pnl = _opt_float(outcome, "sum_loss_pnl")
    if win_pnl is None or loss_pnl is None or loss_pnl >= 0.0:
        return None
    return win_pnl / (-loss_pnl)


def evaluate_run_plausibility_from_summary(summary: JsonMapping) -> PlausibilityReport:
    """Boundary adapter reading backtest summary dicts into :func:`evaluate_run_plausibility`.

    Prefers ``rt_win_rate`` on raw persisted summaries (never falling back to per-fill
    ``win_rate`` when the ``rt_win_rate`` key is present, even if ``None``). On projected
    single-window results and batched aggregates where ``rt_win_rate`` is absent, reads
    ``win_rate`` (which is the projected/position-weighted round-trip win rate). Reads both
    persisted summary keys (``sharpe_ratio``/``total_return_pct``/``max_drawdown_pct``/
    ``rt_count``) and compact job result keys (``sharpe``/``total_return``/``max_dd``/
    ``round_trips``). Unions any persisted ``plausibility_flags`` with recomputed flags.
    """
    win_rate_pct = (
        _opt_float(summary, "rt_win_rate")
        if "rt_win_rate" in summary
        else _opt_float(summary, "win_rate")
    )
    profit_factor = _opt_float(summary, "rt_profit_factor", "profit_factor")
    if profit_factor is None:
        profit_factor = _profit_factor_from_outcome_metrics(summary)
    recomputed = evaluate_run_plausibility(
        RunPlausibilityInput(
            sharpe_ratio=_opt_float(summary, "sharpe_ratio", "sharpe"),
            total_return_pct=_opt_float(summary, "total_return_pct", "total_return"),
            max_drawdown_pct=_opt_float(summary, "max_drawdown_pct", "max_dd"),
            rt_win_rate_pct=win_rate_pct,
            round_trips=_opt_int(summary, "rt_count", "round_trips"),
            rt_profit_factor=profit_factor,
            window_days=_window_days_from_summary(summary),
        )
    )
    stored = PlausibilityReport.from_block(summary.get(PLAUSIBILITY_FLAGS_SUMMARY_KEY))
    if not stored.is_flagged:
        return recomputed
    if not recomputed.is_flagged:
        return stored
    by_code: dict[PlausibilityFlagCode, PlausibilityFlag] = {
        flag.code: flag for flag in stored.flags
    }
    for flag in recomputed.flags:
        by_code.setdefault(flag.code, flag)
    return PlausibilityReport(flags=tuple(by_code.values()))


def _sim_hit_rate_and_obs(
    metrics: JsonMapping,
    *,
    hit_keys: tuple[str, ...],
    obs_keys: tuple[str, ...],
    by_horizon_key: str,
    horizon_keys: tuple[str, ...],
) -> tuple[Optional[float], Optional[int]]:
    hit = _opt_float(metrics, *hit_keys)
    obs = _opt_int(metrics, *obs_keys)
    if hit is not None and obs is not None:
        return hit, obs
    sim_map = metrics.get(by_horizon_key)
    if not is_mapping(sim_map):
        return hit, obs
    horizon = _opt_int(metrics, *horizon_keys)
    entry: object = None
    if horizon is not None:
        horizon_str = str(horizon)
        entry = sim_map.get(horizon_str)
        if entry is None:
            for key, value in sim_map.items():
                if str(key) == horizon_str:
                    entry = value
                    break
    if is_mapping(entry):
        if hit is None:
            hit = _opt_float(entry, "sim_hit_rate")
        if obs is None:
            obs = _opt_int(entry, "sim_observations")
    return hit, obs


def evaluate_alpha_plausibility_from_metrics(metrics: JsonMapping) -> PlausibilityReport:
    """Boundary adapter reading alpha metric dicts into :func:`evaluate_alpha_plausibility`."""
    is_hit, is_sim_obs = _sim_hit_rate_and_obs(
        metrics,
        hit_keys=("sim_hit_rate", "is_sim_hit_rate"),
        obs_keys=("sim_observations", "is_sim_observations"),
        by_horizon_key="sim_by_horizon",
        horizon_keys=("ic_horizon", "gate_horizon_bars"),
    )
    oos_hit, oos_sim_obs = _sim_hit_rate_and_obs(
        metrics,
        hit_keys=("oos_sim_hit_rate",),
        obs_keys=("oos_sim_observations",),
        by_horizon_key="oos_sim_by_horizon",
        horizon_keys=("oos_ic_horizon", "ic_horizon", "gate_horizon_bars"),
    )
    return evaluate_alpha_plausibility(
        AlphaPlausibilityInput(
            ic=_opt_float(metrics, "ic", "is_ic", "mean_ic"),
            oos_ic=_opt_float(metrics, "oos_ic"),
            ir=_opt_float(metrics, "peak_ir", "ir", "is_ir", "icir"),
            oos_ir=_opt_float(metrics, "oos_ir", "oos_peak_ir", "oos_icir"),
            sim_hit_rate=is_hit,
            oos_sim_hit_rate=oos_hit,
            sim_observations=is_sim_obs,
            oos_sim_observations=oos_sim_obs,
            n_observations=_opt_int(metrics, "ic_n_observations", "n_ic_observations"),
            oos_n_observations=_opt_int(metrics, "oos_ic_n_observations"),
        )
    )
