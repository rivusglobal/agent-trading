"""Buy-and-hold return of the run's reference instrument and the run's beta to it.

Informational only, never a gate. The benchmark is the single configured reference
instrument; none or several states why instead of guessing. Sampled at the strategy's
snapshots. ``beta`` is the OLS slope of per-snapshot simple returns;
``beta_adjusted_return_pct`` is total return minus beta times benchmark. Percentages
are in percent, like ``total_return_pct``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import numpy as np

from rivus.core.backtesting.beta_net_exposure import universe_close_panel
from rivus.core.backtesting.constant import BENCHMARK_MIN_SNAPSHOTS

if TYPE_CHECKING:
    from rivus.core.trading.engine.result import EngineResult


class BenchmarkUnavailable(StrEnum):
    NO_REFERENCE_INSTRUMENT = "no_reference_instrument"
    MULTIPLE_REFERENCE_INSTRUMENTS = "multiple_reference_instruments"
    NO_REFERENCE_BARS = "no_reference_bars"
    TOO_FEW_SNAPSHOTS = "too_few_snapshots"
    NON_POSITIVE_EQUITY = "non_positive_equity"
    ZERO_BENCHMARK_VARIANCE = "zero_benchmark_variance"


@dataclass(frozen=True)
class BenchmarkReturn:
    """Either the benchmark figures (``unavailable is None``) or the reason there are none."""

    unavailable: Optional[BenchmarkUnavailable]
    instrument_id: Optional[str] = None
    total_return_pct: Optional[float] = None
    beta: Optional[float] = None
    beta_adjusted_return_pct: Optional[float] = None


def _none(reason: BenchmarkUnavailable, instrument_id: Optional[str] = None) -> BenchmarkReturn:
    return BenchmarkReturn(unavailable=reason, instrument_id=instrument_id)


def _reference_problem(
    reference_ids: Sequence[str], bars: Mapping[str, Mapping[str, list]], frequency: str
) -> Optional[BenchmarkUnavailable]:
    if not reference_ids:
        return BenchmarkUnavailable.NO_REFERENCE_INSTRUMENT
    if len(reference_ids) > 1:
        return BenchmarkUnavailable.MULTIPLE_REFERENCE_INSTRUMENTS
    if reference_ids[0] not in bars or frequency not in bars[reference_ids[0]]:
        return BenchmarkUnavailable.NO_REFERENCE_BARS
    return None


def compute_benchmark_return(
    reference_ids: Sequence[str],
    bars: Mapping[str, Mapping[str, list]],
    warmup_seed_bars: Mapping[str, Mapping[str, list]],
    frequency: str,
    equity_by_time: Mapping[datetime, float],
) -> BenchmarkReturn:
    """``equity_by_time``: total equity at each tz-aware snapshot instant."""
    problem = _reference_problem(reference_ids, bars, frequency)
    if problem is not None:
        return _none(problem, reference_ids[0] if len(reference_ids) == 1 else None)
    ref = reference_ids[0]
    panel = universe_close_panel(bars, warmup_seed_bars, frequency, [ref])
    close_times = panel.index.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]")
    close_values = panel[ref].to_numpy(dtype=float)
    times = sorted(equity_by_time)
    stamps = np.array([t.astimezone(timezone.utc).replace(tzinfo=None) for t in times])
    stamps = stamps.astype("datetime64[ns]")
    at = np.searchsorted(close_times, stamps, side="right") - 1
    held = at >= 0
    bench = close_values[at[held]]
    strat = np.array([equity_by_time[t] for t in times], dtype=float)[held]
    finite = np.isfinite(bench)
    bench, strat = bench[finite], strat[finite]
    if len(bench) < BENCHMARK_MIN_SNAPSHOTS:
        return _none(BenchmarkUnavailable.TOO_FEW_SNAPSHOTS, ref)
    if not np.all(np.isfinite(strat)) or np.any(strat <= 0.0):
        return _none(BenchmarkUnavailable.NON_POSITIVE_EQUITY, ref)
    bench_ret, strat_ret = bench[1:] / bench[:-1] - 1.0, strat[1:] / strat[:-1] - 1.0
    variance = float(np.var(bench_ret, ddof=1))
    if variance <= 0.0:
        return _none(BenchmarkUnavailable.ZERO_BENCHMARK_VARIANCE, ref)
    beta = float(np.cov(strat_ret, bench_ret, ddof=1)[0, 1]) / variance
    bench_total = (bench[-1] / bench[0] - 1.0) * 100.0
    strat_total = (strat[-1] / strat[0] - 1.0) * 100.0
    if not np.all(np.isfinite([beta, bench_total, strat_total])):
        raise ValueError("benchmark figures are not finite")
    return BenchmarkReturn(
        unavailable=None,
        instrument_id=ref,
        total_return_pct=float(bench_total),
        beta=beta,
        beta_adjusted_return_pct=float(strat_total - beta * bench_total),
    )


def attach_benchmark_return(
    result: EngineResult,
    bars: Mapping[str, Mapping[str, list]],
    warmup_seed_bars: Mapping[str, Mapping[str, list]],
    frequency: Optional[str],
    reference_ids: Sequence[str],
) -> EngineResult:
    """``result`` carrying its benchmark figures, or the stated reason it has none."""
    if frequency is None:
        raise ValueError("benchmark return needs the run's primary_frequency")
    # Warmup snapshots are excluded, as for Sharpe and drawdown. The engine's final snapshot may
    # repeat or precede a periodic one: last per instant wins.
    equity_by_time = {
        s.timestamp: float(s.portfolio.total_equity) for s in result.trading_snapshots()
    }
    outcome = compute_benchmark_return(
        reference_ids, bars, warmup_seed_bars, frequency, equity_by_time
    )
    return replace(result, benchmark_return=outcome)


def benchmark_summary_fields(benchmark: Optional[BenchmarkReturn]) -> dict[str, object]:
    """Scalar summary keys; ``{}`` when the run never attached one (streaming run)."""
    if benchmark is None:
        return {}
    if benchmark.unavailable is not None:
        return {
            "benchmark_instrument": benchmark.instrument_id,
            "benchmark_unavailable_reason": benchmark.unavailable.value,
        }
    return {
        "benchmark_instrument": benchmark.instrument_id,
        "benchmark_total_return_pct": benchmark.total_return_pct,
        "benchmark_beta": benchmark.beta,
        "benchmark_beta_adjusted_return_pct": benchmark.beta_adjusted_return_pct,
    }
