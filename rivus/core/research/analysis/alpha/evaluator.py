"""Alpha Evaluator — IC/IR Multi-Horizon Signal Quality Analysis"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from rivus.core.market_data.bars.bar_builder import Bar, Numeric
from rivus.core.research.analysis.alpha.signal_stats import AlphaSignalStats, compute_signal_stats
from rivus.core.research.analysis.ic_shape_metrics import (
    compute_ic_halflife,
    compute_ic_spread,
    compute_ic_stability,
)
from rivus.core.research.analysis.rank import average_ranks, spearman_correlation
from rivus.core.research.features.alpha.horizons import STANDARD_HORIZONS as _WALL_CLOCK_HORIZONS
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import RecordedStreamKind, ScoreRow

logger = logging.getLogger(__name__)

# The horizon this path measures its gate metrics at is the strategy's
# own rebalance cadence, which is a per-strategy bar count rather than a member
# of the wall-clock vocabulary. This label names it in ``ic_horizon``.
_REBALANCE_HORIZON_LABEL: str = "rebalance"

# Standard horizons: label -> number of 1h bars. Derived from the one wall-clock
# horizon vocabulary (``alpha_horizons.STANDARD_HORIZONS``) so this path and the
# AlphaIcRunner/FieldIcEvaluator path cannot drift to different horizon sets.
#
# This path counts in WHOLE 1h-equivalent bars, so sub-hour entries of that
# vocabulary have no representation in its unit and are excluded rather than
# rounded to a 0-bar horizon. They are still one vocabulary: the exclusion is
# derived from the shared table, not a second list maintained by hand.
STANDARD_HORIZONS: Dict[str, int] = {
    label: int(span.total_seconds() // 3600)
    for label, span in _WALL_CLOCK_HORIZONS.items()
    if span >= timedelta(hours=1)
}


# Map frequency string -> wall-clock hours per bar.
# Used to scale ``STANDARD_HORIZONS`` (which counts in 1h-equivalent bars)
# by the evaluator's ``primary_frequency``. For ``primary_frequency="1d"``,
# a "7d" horizon resolves to 7 bars (168 / 24), not 168.
_FREQ_TO_HOURS: Dict[str, float] = {
    "1s": 1.0 / 3600.0,
    "5s": 5.0 / 3600.0,
    "15s": 15.0 / 3600.0,
    "60s": 1.0 / 60.0,  # alias for prediction-market 60-second bars (same as 1m)
    "1m": 1.0 / 60.0,
    "3m": 3.0 / 60.0,
    "5m": 5.0 / 60.0,
    "15m": 0.25,
    "30m": 0.5,
    "1h": 1.0,
    "2h": 2.0,
    "4h": 4.0,
    "6h": 6.0,
    "12h": 12.0,
    "1d": 24.0,
    "1w": 168.0,
    "1W": 168.0,
}


def _freq_to_hours(freq: str) -> float:
    """Convert a frequency string to wall-clock hours per bar.

    Raises ``ValueError`` for unrecognised frequency tokens so the caller
    fails fast — silently defaulting to 1.0 would reintroduce the
    horizon-mis-scaling bug this helper exists to fix.
    """
    if freq in _FREQ_TO_HOURS:
        return _FREQ_TO_HOURS[freq]
    raise ValueError(f"Unknown frequency token: {freq!r}; expected one of {sorted(_FREQ_TO_HOURS)}")


# NOTE: this module's "residual IC" has no
# beta factor and no regression intercept (see ``_compute_factors``/
# ``_compute_residual_ic`` below) -- it does not neutralise market exposure and
# is NOT the calibrated residual-IC estimator the alpha gate reads
# (``rivus/core/research/features/alpha/metric_session.py::_residual_ic_by_horizon``).
# Its output is deliberately named ``naive_factor_residual_ic_by_horizon``
# (not ``residual_ic_by_horizon``) on ``AlphaEvalResult`` and in
# ``report_writer.py`` summaries so no consumer can read it as the gated
# ``residual_ic``/``is_residual_ic`` field. Never rename it back.
MIN_INSTRUMENTS_FOR_RESIDUAL: int = 5
MOMENTUM_LOOKBACK: int = 120
LIQUIDITY_LOOKBACK: int = 24
VOLATILITY_LOOKBACK: int = 24

SINGULAR_THRESHOLD: float = 1e-12


def _invert_matrix(m: List[List[float]], k: int) -> Optional[List[List[float]]]:
    """Invert a k x k matrix using Gauss-Jordan elimination. Pure Python."""
    # Augment with identity
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(k)] for i, row in enumerate(m)]

    for col in range(k):
        # Partial pivoting
        max_row = col
        max_val = abs(aug[col][col])
        for row in range(col + 1, k):
            if abs(aug[row][col]) > max_val:
                max_val = abs(aug[row][col])
                max_row = row
        if max_val < SINGULAR_THRESHOLD:
            return None
        aug[col], aug[max_row] = aug[max_row], aug[col]

        # Scale pivot row
        pivot = aug[col][col]
        for j in range(2 * k):
            aug[col][j] /= pivot

        # Eliminate column
        for row in range(k):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(2 * k):
                aug[row][j] -= factor * aug[col][j]

    # Extract inverse
    return [row[k:] for row in aug]


def _vectorized_cross_sectional_ic(
    s: np.ndarray,  # [T, N] signal scores
    f: np.ndarray,  # [T, N] forward returns
) -> np.ndarray:  # [T] IC per timestamp, NaN where insufficient data
    """Compute cross-sectional Spearman IC for all timestamps at once.

    Returns an array of length T with IC values; NaN where < 2 valid instruments or where
    the scores or the returns are all equal.
    """
    n_ts, n = s.shape
    ic = np.full(n_ts, np.nan, dtype=np.float64)

    # Valid mask: both score and forward return are non-NaN
    valid = ~np.isnan(s) & ~np.isnan(f)

    for t in range(n_ts):
        mask = valid[t]
        n_valid = int(mask.sum())
        if n_valid < 2:
            continue
        ic[t] = spearman_correlation(s[t, mask], f[t, mask])

    return ic


def _forward_return_matrix(
    ts_list: List[datetime],
    instruments: List[str],
    ts_to_idx: Dict[str, Dict[datetime, int]],
    close_arr: Dict[str, np.ndarray],
    horizon_bars: int,
) -> np.ndarray:
    """Build F[T, N]: forward return from each (ts, inst) over ``horizon_bars``."""
    f = np.full((len(ts_list), len(instruments)), np.nan, dtype=np.float64)
    for t_idx, ts in enumerate(ts_list):
        for col_idx, inst in enumerate(instruments):
            idx = ts_to_idx[inst].get(ts)
            if idx is None:
                continue
            target = idx + horizon_bars
            closes = close_arr[inst]
            if target >= len(closes):
                continue
            c0 = closes[idx]
            c1 = closes[target]
            if not np.isnan(c0) and c0 > 0 and not np.isnan(c1):
                f[t_idx, col_idx] = (c1 - c0) / c0
    return f


def _aggregate_ic_series(
    ic_series: Dict[str, List[float]],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Mean IC, IR and IC std per standard horizon from the per-timestamp series."""
    ic_by_horizon: Dict[str, float] = {}
    ir_by_horizon: Dict[str, float] = {}
    ic_std_by_horizon: Dict[str, float] = {}

    for h in STANDARD_HORIZONS:
        series = ic_series[h]
        if not series:
            ic_by_horizon[h] = 0.0
            ir_by_horizon[h] = 0.0
            ic_std_by_horizon[h] = 0.0
        else:
            arr = np.array(series)
            mean_ic = float(np.mean(arr))
            std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ic_by_horizon[h] = mean_ic
            ic_std_by_horizon[h] = std_ic
            ir_by_horizon[h] = mean_ic / std_ic if std_ic > 0 else 0.0
    return ic_by_horizon, ir_by_horizon, ic_std_by_horizon


def _simple_return(close_0: Numeric, close_1: Numeric) -> float:
    """``(close_1 - close_0) / close_0`` in float, the unit of every IC statistic here."""
    base = float(close_0)
    return (float(close_1) - base) / base


@dataclass(frozen=True)
class AlphaEvalResult:
    """Rich signal quality profile from alpha evaluation."""

    ic_by_horizon: Mapping[str, float]
    ir_by_horizon: Mapping[str, float]
    ic_std_by_horizon: Mapping[str, float]
    ic_series_by_horizon: Mapping[str, Tuple[float, ...]]
    n_rebalances_with_ic: int
    ic_horizon: str
    ic: float
    peak_ir: float
    mean_ic: float
    # Naive factor-only "residual" IC (momentum/volatility/liquidity, no beta,
    # no intercept) -- NOT the calibrated gate estimator. See the module-level
    # note above ``MIN_INSTRUMENTS_FOR_RESIDUAL``. Never rename these back to
    # ``residual_ic_by_horizon``/``residual_ir_by_horizon``.
    naive_factor_residual_ic_by_horizon: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    naive_factor_residual_ir_by_horizon: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    naive_factor_loadings: Optional[Mapping[str, float]] = None
    signal_stats: Optional[AlphaSignalStats] = field(default=None)
    ic_halflife: Optional[float] = None
    ic_stability: Optional[float] = None
    ic_spread: Optional[float] = None


class AlphaEvaluator:
    """Evaluates alpha signal quality via IC/IR at multiple horizons."""

    def __init__(
        self,
        bars: Dict[str, Dict[str, List[Bar]]],
        primary_frequency: str,
    ):
        self._bars = bars
        self._primary_frequency = primary_frequency
        # Wall-clock hours per bar at the evaluator's native cadence. Used to
        # scale ``STANDARD_HORIZONS`` (1h-equivalent bar counts) into bar-list
        # index steps. For ``primary_frequency="1h"`` this is 1.0 and every
        # scaling is a no-op (legacy behaviour preserved).
        self._primary_freq_hours: float = _freq_to_hours(primary_frequency)
        # Pre-sort bars by timestamp for each instrument
        self._sorted_bars: Dict[str, List[Bar]] = {}
        for inst, freq_bars in bars.items():
            if primary_frequency in freq_bars:
                self._sorted_bars[inst] = sorted(
                    freq_bars[primary_frequency], key=lambda b: b.timestamp
                )

    def _scale_horizon(self, horizon_bars_1h: int) -> int:
        """Scale a 1h-equivalent horizon bar count to native bar steps.

        Input is in 1h-bar units. Clamps to 1: the caller must skip a horizon shorter than one
        primary bar.
        """
        scaled = int(round(horizon_bars_1h / self._primary_freq_hours))
        return max(1, scaled)

    def evaluate(
        self,
        rebalance_rankings: Optional[RecordedStream[ScoreRow]] = None,
        rebalance_bars: int = 120,
        signal_scores: Optional[RecordedStream[ScoreRow]] = None,
        skip_residual_ic: bool = False,
    ) -> AlphaEvalResult:
        """Compute IC and IR at all standard horizons.

        Both inputs must be RE-ITERABLE: they are walked several times, and a one-shot
        iterator would yield an all-zero IC that looks real.
        """
        # Resolve which stream to use: signal_scores takes precedence when it
        # actually carries rows. Spelled out rather than ``a or b``, which
        # cannot distinguish absent from empty and which ``RecordedStream``
        # rejects outright (AC6).
        if signal_scores is not None and not signal_scores.is_empty():
            scores_data = signal_scores
        elif rebalance_rankings is not None and not rebalance_rankings.is_empty():
            scores_data = rebalance_rankings
        else:
            scores_data = RecordedStream.from_rows(RecordedStreamKind.SIGNAL_SCORES, [])

        signal_stats = compute_signal_stats(scores_data)

        # Detect mode: single-instrument vs cross-sectional
        if self._is_single_instrument(scores_data):
            return self._evaluate_timeseries(scores_data, rebalance_bars, signal_stats=signal_stats)

        # Cross-sectional mode (original path)
        return self._evaluate_cross_sectional(
            scores_data,
            rebalance_bars,
            skip_residual_ic=skip_residual_ic,
            signal_stats=signal_stats,
        )

    def _is_single_instrument(self, scores_data: RecordedStream[ScoreRow]) -> bool:
        """Detect if every row scores exactly 1 instrument, always the same id."""
        instruments = set()
        for row in scores_data:
            if len(row.scores) != 1:
                return False
            instruments.add(row.scores[0].instrument_id)
        return len(instruments) == 1

    def _evaluate_timeseries(
        self,
        scores_data: RecordedStream[ScoreRow],
        rebalance_bars: int,
        signal_stats: Optional[AlphaSignalStats] = None,
    ) -> AlphaEvalResult:
        """Compute time-series IC for single-instrument signals."""
        # Extract the single instrument id. ``_is_single_instrument`` has
        # already proven every row carries exactly this one.
        inst = scores_data.first().scores[0].instrument_id

        ic_series: Dict[str, List[float]] = {h: [] for h in STANDARD_HORIZONS}
        rebalance_ic_list: List[float] = []

        # For each horizon, collect (signal_value, forward_return) pairs
        # then compute Pearson correlation. Scale 1h-equivalent horizon bar
        # counts to native bar steps; sub-bar horizons keep IC=0.0.
        for horizon_label, horizon_bars in STANDARD_HORIZONS.items():
            if horizon_bars < self._primary_freq_hours:
                # Sub-bar horizon (e.g. "1h" under a 1d evaluator): cannot
                # resolve a meaningful IC at a horizon shorter than one bar.
                continue
            ic = self._single_instrument_ic(scores_data, inst, self._scale_horizon(horizon_bars))
            if ic is not None:
                ic_series[horizon_label].append(ic)

        # IC at rebalance_bars horizon.
        # ``rebalance_bars`` is interpreted in 1h-equivalent bars (the existing
        # contract); scale it to the evaluator's native cadence.
        n_valid = 0
        compat_ic = self._single_instrument_ic(
            scores_data, inst, self._scale_horizon(rebalance_bars)
        )
        if compat_ic is not None:
            rebalance_ic_list.append(compat_ic)
            n_valid = 1

        # Aggregate per horizon
        ic_by_horizon: Dict[str, float] = {}
        ir_by_horizon: Dict[str, float] = {}
        ic_std_by_horizon: Dict[str, float] = {}

        for h in STANDARD_HORIZONS:
            series = ic_series[h]
            if not series:
                ic_by_horizon[h] = 0.0
                ir_by_horizon[h] = 0.0
                ic_std_by_horizon[h] = 0.0
            else:
                # For single-instrument time-series, we have exactly 1 IC value
                # per horizon (the Pearson correlation across all data points)
                ic_by_horizon[h] = series[0]
                ic_std_by_horizon[h] = 0.0
                ir_by_horizon[h] = 0.0

        # The reported IC is measured at THE strategy's own rebalance
        # horizon, which is what this path declares. It is not
        # ``max(ic_by_horizon, key=abs)`` -- both a max over horizons and a
        # choice of sign by magnitude, so a strategy trading a 5-day cadence
        # could be reported on its 1h IC because that one happened to be larger.
        compat_mean_ic = rebalance_ic_list[0] if rebalance_ic_list else 0.0
        ic_horizon = _REBALANCE_HORIZON_LABEL
        # A single-instrument time series yields exactly one IC per horizon, so
        # there is no dispersion to form an IR from.
        peak_ir = 0.0

        ic_halflife = compute_ic_halflife(ic_by_horizon)
        ic_stability = compute_ic_stability(ic_by_horizon)
        ic_spread = compute_ic_spread(ic_by_horizon)
        return AlphaEvalResult(
            ic_by_horizon=MappingProxyType(ic_by_horizon),
            ir_by_horizon=MappingProxyType(ir_by_horizon),
            ic_std_by_horizon=MappingProxyType(ic_std_by_horizon),
            ic_series_by_horizon=MappingProxyType({h: tuple(v) for h, v in ic_series.items()}),
            n_rebalances_with_ic=n_valid,
            ic_horizon=ic_horizon,
            ic=compat_mean_ic,
            peak_ir=peak_ir,
            mean_ic=compat_mean_ic,
            # No residual IC for single-instrument (needs cross-section)
            naive_factor_residual_ic_by_horizon=MappingProxyType({}),
            naive_factor_residual_ir_by_horizon=MappingProxyType({}),
            naive_factor_loadings=None,
            signal_stats=signal_stats,
            ic_halflife=ic_halflife,
            ic_stability=ic_stability,
            ic_spread=ic_spread,
        )

    def _single_instrument_ic(
        self,
        scores_data: RecordedStream[ScoreRow],
        inst: str,
        horizon_bars: int,
    ) -> Optional[float]:
        """Pearson IC of the single instrument's scores against forward returns."""
        signal_vals: List[float] = []
        fwd_rets: List[float] = []
        for row in scores_data:
            fwd_ret = self._get_forward_return(inst, row.timestamp, horizon_bars)
            if fwd_ret is not None:
                signal_vals.append(row.scores[0].score)
                fwd_rets.append(fwd_ret)
        if len(signal_vals) >= 2:
            return self._pearson_correlation(signal_vals, fwd_rets)
        return None

    def _get_forward_return(self, inst: str, ts: datetime, horizon_bars: int) -> Optional[float]:
        """Get forward return for an instrument from ts over horizon_bars."""
        if inst not in self._sorted_bars:
            return None
        bars_list = self._sorted_bars[inst]
        idx = self._find_bar_index(bars_list, ts)
        if idx is None or idx + horizon_bars >= len(bars_list):
            return None
        close_0 = bars_list[idx].close
        close_1 = bars_list[idx + horizon_bars].close
        if close_0 and close_0 > 0:
            return _simple_return(close_0, close_1)
        return None

    @staticmethod
    def _pearson_correlation(x: List[float], y: List[float]) -> Optional[float]:
        """Compute Pearson correlation coefficient between two lists."""
        n = len(x)
        if n < 2:
            return None
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        var_x = sum((xi - mean_x) ** 2 for xi in x)
        var_y = sum((yi - mean_y) ** 2 for yi in y)
        denom = (var_x * var_y) ** 0.5
        if denom < 1e-15:
            return 0.0
        return cov / denom

    def _empty_result(self, signal_stats: Optional[AlphaSignalStats] = None) -> AlphaEvalResult:
        """Return an AlphaEvalResult with all-zero IC values."""
        zeros = MappingProxyType({h: 0.0 for h in STANDARD_HORIZONS})
        empty_series = MappingProxyType({h: () for h in STANDARD_HORIZONS})
        return AlphaEvalResult(
            ic_by_horizon=zeros,
            ir_by_horizon=zeros,
            ic_std_by_horizon=zeros,
            ic_series_by_horizon=empty_series,
            n_rebalances_with_ic=0,
            # This path reports at the strategy's own rebalance horizon,
            # so an empty result names that horizon too. "1h" was the old argmax
            # fallback and now makes the short-circuit disagree with the dense
            # path's own degenerate output.
            ic_horizon=_REBALANCE_HORIZON_LABEL,
            ic=0.0,
            peak_ir=0.0,
            mean_ic=0.0,
            signal_stats=signal_stats,
            ic_halflife=None,
            ic_stability=None,
            ic_spread=None,
        )

    def _evaluate_cross_sectional(
        self,
        scores_data: RecordedStream[ScoreRow],
        rebalance_bars: int,
        skip_residual_ic: bool = False,
        signal_stats: Optional[AlphaSignalStats] = None,
    ) -> AlphaEvalResult:
        """Vectorized cross-sectional Spearman IC evaluation."""
        # Callers may still hand a plain list of ScoreRow rows (legacy /
        # test paths); normalize to the RecordedStream contract before the
        # is_empty() guard, so the vectorized path behaves identically for
        # both shapes.
        if isinstance(scores_data, list):
            scores_data = RecordedStream.from_rows(RecordedStreamKind.SIGNAL_SCORES, scores_data)
        if scores_data.is_empty():
            return self._empty_result(signal_stats=signal_stats)

        # Short-circuit the dense [T, N] allocation for sparse/one-hot score
        # series. Cross-sectional Spearman IC needs >= 2 valid instruments in a
        # single timestamp (see ``_vectorized_cross_sectional_ic``: rows with
        # ``n_valid < 2`` are skipped). When no timestamp carries >= 2
        # instruments, every per-timestamp IC is NaN by construction, so the
        # dense result is degenerate and independent of the score values: all
        # IC/IR/std horizons are 0.0, every IC series is empty, ``mean_ic`` is
        # 0.0, the residual branch finds nothing (each dict has <
        # ``MIN_INSTRUMENTS_FOR_RESIDUAL`` instruments), and the shape metrics
        # collapse to None. That is exactly ``_empty_result``. Returning it here
        # avoids building the [T, N] score matrix and per-horizon forward-return
        # matrices for the rolling single-active-instrument case (each timestamp
        # has one instrument, but the instrument changes over time, so
        # ``_is_single_instrument`` does not route it to the timeseries path).
        max_instruments_per_timestamp = max(len(row.scores) for row in scores_data)
        if max_instruments_per_timestamp < 2:
            return self._empty_result(signal_stats=signal_stats)

        ic_series, rebalance_ic_list, n_rebalances_valid = self._dense_ic_series(
            scores_data, rebalance_bars
        )
        ic_by_horizon, ir_by_horizon, ic_std_by_horizon = _aggregate_ic_series(ic_series)

        # Measured at the strategy's own rebalance horizon (the
        # ``_compat`` series above), never selected as the largest |IC| in the
        # curve. ``ic_by_horizon`` stays published in full as a diagnostic.
        compat_mean_ic = float(np.mean(rebalance_ic_list)) if rebalance_ic_list else 0.0
        ic_horizon = _REBALANCE_HORIZON_LABEL
        _compat_std = (
            float(np.std(np.asarray(rebalance_ic_list), ddof=1))
            if len(rebalance_ic_list) > 1
            else 0.0
        )
        peak_ir = compat_mean_ic / _compat_std if _compat_std > 0 else 0.0

        # Compute IC shape descriptors once.
        ic_halflife = compute_ic_halflife(ic_by_horizon)
        ic_stability = compute_ic_stability(ic_by_horizon)
        ic_spread = compute_ic_spread(ic_by_horizon)

        # Residual IC is skipped for dense signals in alpha-eval mode; the
        # original per-timestamp path is only reached in full backtest mode.
        residual_ic_by_horizon: Dict[str, float] = {}
        residual_ir_by_horizon: Dict[str, float] = {}
        agg_loadings: Optional[Dict[str, float]] = None
        if not skip_residual_ic:
            residual_ic_by_horizon, residual_ir_by_horizon, agg_loadings = (
                self._residual_ic_summary(scores_data)
            )

        return AlphaEvalResult(
            ic_by_horizon=MappingProxyType(ic_by_horizon),
            ir_by_horizon=MappingProxyType(ir_by_horizon),
            ic_std_by_horizon=MappingProxyType(ic_std_by_horizon),
            ic_series_by_horizon=MappingProxyType(
                {h: tuple(ic_series[h]) for h in STANDARD_HORIZONS}
            ),
            n_rebalances_with_ic=n_rebalances_valid,
            ic_horizon=ic_horizon,
            ic=compat_mean_ic,
            peak_ir=peak_ir,
            mean_ic=compat_mean_ic,
            naive_factor_residual_ic_by_horizon=MappingProxyType(residual_ic_by_horizon),
            naive_factor_residual_ir_by_horizon=MappingProxyType(residual_ir_by_horizon),
            naive_factor_loadings=(MappingProxyType(agg_loadings) if agg_loadings else None),
            signal_stats=signal_stats,
            ic_halflife=ic_halflife,
            ic_stability=ic_stability,
            ic_spread=ic_spread,
        )

    def _dense_ic_series(
        self,
        scores_data: RecordedStream[ScoreRow],
        rebalance_bars: int,
    ) -> Tuple[Dict[str, List[float]], List[float], int]:
        """Per-horizon cross-sectional IC series plus the rebalance-horizon series."""
        instruments = sorted(self._sorted_bars.keys())
        n = len(instruments)
        inst_to_col = {inst: i for i, inst in enumerate(instruments)}

        # ts_to_idx[inst] = dict from end/actionable instant (end_ts) to bar
        # index -- O(T) per instrument; score-row timestamps are end instants.
        ts_to_idx: Dict[str, Dict[datetime, int]] = {}
        for inst in instruments:
            ts_to_idx[inst] = {bar.end_ts: idx for idx, bar in enumerate(self._sorted_bars[inst])}

        # close_arr[inst] = numpy array of close prices indexed by bar position
        close_arr: Dict[str, np.ndarray] = {}
        for inst in instruments:
            close_arr[inst] = np.array(
                [
                    float(b.close) if b.close and b.close > 0 else np.nan
                    for b in self._sorted_bars[inst]
                ],
                dtype=np.float64,
            )

        t = len(scores_data)

        s = np.full((t, n), np.nan, dtype=np.float64)
        ts_list = []
        for t_idx, row in enumerate(scores_data):
            ts_list.append(row.timestamp)
            for entry in row.scores:
                col = inst_to_col.get(entry.instrument_id)
                if col is not None:
                    s[t_idx, col] = float(entry.score)

        ic_series: Dict[str, List[float]] = {h: [] for h in STANDARD_HORIZONS}
        rebalance_ic_list: List[float] = []
        n_rebalances_valid = 0

        for horizon_label, horizon_bars in self._scaled_horizons(rebalance_bars).items():
            f = _forward_return_matrix(ts_list, instruments, ts_to_idx, close_arr, horizon_bars)

            # Compute cross-sectional Spearman IC per timestamp row
            ic_vals = _vectorized_cross_sectional_ic(s, f)

            valid_ic = ic_vals[~np.isnan(ic_vals)]

            if horizon_label == "_compat":
                if len(valid_ic) > 0:
                    rebalance_ic_list = valid_ic.tolist()
                    n_rebalances_valid = len(valid_ic)
            else:
                ic_series[horizon_label] = valid_ic.tolist()

        return ic_series, rebalance_ic_list, n_rebalances_valid

    def _scaled_horizons(self, rebalance_bars: int) -> Dict[str, int]:
        """Standard horizons plus the ``_compat`` rebalance slot, in native bar steps."""
        # ``STANDARD_HORIZONS`` lists 1h-equivalent bar counts. Skip sub-bar
        # horizons (e.g. "1h" under a 1d evaluator) and scale the rest to
        # native bar steps via ``_scale_horizon``.
        scaled_horizons: Dict[str, int] = {}
        for horizon_label, horizon_bars in STANDARD_HORIZONS.items():
            if horizon_bars < self._primary_freq_hours:
                # Sub-bar — IC stays at the 0.0 default in the result dict.
                continue
            scaled_horizons[horizon_label] = self._scale_horizon(horizon_bars)

        # The rebalance-horizon slot, also scaled. Always computed, even when it
        # coincides with a standard horizon's bar count: this is the
        # slot ``ic``/``peak_ir`` are read from, and skipping it on a
        # collision (e.g. rebalance_bars=4 under a 1h panel, which equals "4h")
        # left ``rebalance_ic_list`` empty and reported ic == 0.0 for a
        # genuinely predictive alpha.
        scaled_horizons["_compat"] = self._scale_horizon(rebalance_bars)
        return scaled_horizons

    def _residual_ic_summary(
        self,
        scores_data: RecordedStream[ScoreRow],
    ) -> Tuple[Dict[str, float], Dict[str, float], Optional[Dict[str, float]]]:
        """Mean residual IC, residual IR and aggregated factor loadings per horizon."""
        residual_ic_series: Dict[str, List[float]] = {h: [] for h in STANDARD_HORIZONS}
        all_factor_loadings: List[Dict[str, float]] = []

        for row in scores_data:
            if len(row.scores) < MIN_INSTRUMENTS_FOR_RESIDUAL:
                continue
            score_dict = row.as_mapping()
            for horizon_label, horizon_bars in STANDARD_HORIZONS.items():
                if horizon_bars < self._primary_freq_hours:
                    continue
                scaled_bars = self._scale_horizon(horizon_bars)
                res = self._compute_residual_ic(row.timestamp, score_dict, scaled_bars)
                if res is not None:
                    resid_ic, loadings = res
                    residual_ic_series[horizon_label].append(resid_ic)
                    all_factor_loadings.append(loadings)

        residual_ic_by_horizon: Dict[str, float] = {}
        residual_ir_by_horizon: Dict[str, float] = {}
        for h in STANDARD_HORIZONS:
            series = residual_ic_series[h]
            if not series:
                continue
            arr = np.array(series)
            mean_resid = float(np.mean(arr))
            residual_ic_by_horizon[h] = mean_resid
            if len(arr) > 1:
                std = float(np.std(arr, ddof=1))
                residual_ir_by_horizon[h] = mean_resid / std if std > 0 else 0.0
            else:
                residual_ir_by_horizon[h] = 0.0

        agg_loadings: Optional[Dict[str, float]] = None
        if all_factor_loadings:
            keys = all_factor_loadings[0].keys()
            agg_loadings = {
                k: float(np.mean([d[k] for d in all_factor_loadings if k in d])) for k in keys
            }
        return residual_ic_by_horizon, residual_ir_by_horizon, agg_loadings

    def _compute_residual_ic(
        self,
        ts: datetime,
        score_dict: Dict[str, float],
        horizon_bars: int,
    ) -> Optional[Tuple[float, Dict[str, float]]]:
        """Compute residual IC after removing factor exposures."""
        fwd_ret: Dict[str, float] = {}
        factors: Dict[str, Dict[str, Optional[float]]] = {}  # {inst: {factor: value}}

        for inst in score_dict:
            if inst not in self._sorted_bars:
                continue
            bars_list = self._sorted_bars[inst]
            idx = self._find_bar_index(bars_list, ts)
            if idx is None or idx + horizon_bars >= len(bars_list):
                continue

            close_0 = bars_list[idx].close
            close_1 = bars_list[idx + horizon_bars].close
            if not close_0 or close_0 <= 0:
                continue
            fwd_ret[inst] = _simple_return(close_0, close_1)

            # Compute factor values
            inst_factors = self._compute_factors(bars_list, idx)
            if inst_factors is not None:
                factors[inst] = inst_factors

        common = set(score_dict) & set(fwd_ret) & set(factors)
        if len(common) < MIN_INSTRUMENTS_FOR_RESIDUAL:
            return None

        instruments = sorted(common)

        # Determine which factor columns to use
        # Check if liquidity data exists (any non-None liquidity value)
        has_liquidity = any(factors[inst].get("liquidity") is not None for inst in instruments)

        factor_names: List[str] = []
        if has_liquidity:
            factor_names.append("liquidity")
        factor_names.append("momentum")
        factor_names.append("volatility")

        k = len(factor_names)

        # Cross-sectional rank transform for factors
        ranked: Dict[str, Dict[str, float]] = {inst: {} for inst in instruments}
        for fname in factor_names:
            raw_vals = np.array([factors[inst].get(fname, 0.0) or 0.0 for inst in instruments])
            for inst, rank in zip(instruments, average_ranks(raw_vals) - 1.0, strict=True):
                ranked[inst][fname] = float(rank)

        # Build design (n x k) and y (n x 1) as lists
        y = [fwd_ret[inst] for inst in instruments]
        design = [[ranked[inst][fname] for fname in factor_names] for inst in instruments]

        # OLS: beta = (design'design)^{-1} design'y
        beta = self._ols_solve(design, y, k)
        if beta is None:
            return None

        # Compute residuals
        residuals: Dict[str, float] = {}
        for i, inst in enumerate(instruments):
            predicted = sum(design[i][j] * beta[j] for j in range(k))
            residuals[inst] = y[i] - predicted

        # Spearman IC between signal scores and residuals
        spearman = spearman_correlation(
            np.array([score_dict[inst] for inst in instruments], dtype=np.float64),
            np.array([residuals[inst] for inst in instruments], dtype=np.float64),
        )
        if np.isnan(spearman):
            return None

        loadings = {fname: beta[i] for i, fname in enumerate(factor_names)}
        return spearman, loadings

    def _compute_factors(
        self,
        bars_list: List[Bar],
        idx: int,
    ) -> Optional[Dict[str, Optional[float]]]:
        """Compute factor values for an instrument at a given bar index."""
        result: Dict[str, Optional[float]] = {}

        # Momentum: 120-bar cumulative return
        if idx >= MOMENTUM_LOOKBACK:
            close_past = bars_list[idx - MOMENTUM_LOOKBACK].close
            close_now = bars_list[idx].close
            if close_past and close_past > 0:
                result["momentum"] = _simple_return(close_past, close_now)
            else:
                result["momentum"] = 0.0
        else:
            # Use whatever lookback is available
            lookback = max(1, idx)
            close_past = bars_list[idx - lookback].close
            close_now = bars_list[idx].close
            if close_past and close_past > 0:
                result["momentum"] = _simple_return(close_past, close_now)
            else:
                result["momentum"] = 0.0

        # Volatility: 24-bar rolling std of returns
        vol_start = max(0, idx - VOLATILITY_LOOKBACK)
        returns: List[float] = []
        for i in range(vol_start + 1, idx + 1):
            prev_close = bars_list[i - 1].close
            if prev_close and prev_close > 0:
                returns.append(_simple_return(prev_close, bars_list[i].close))
        if len(returns) >= 2:
            mean_r = sum(returns) / len(returns)
            var_r = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
            result["volatility"] = var_r**0.5
        else:
            result["volatility"] = 0.0

        # Liquidity: 24-bar rolling sum of volume
        liq_start = max(0, idx - LIQUIDITY_LOOKBACK)
        total_vol = float(sum(bars_list[i].volume for i in range(liq_start, idx + 1)))
        if total_vol > 0:
            result["liquidity"] = total_vol
        else:
            result["liquidity"] = None  # No volume data

        return result

    @staticmethod
    def _ols_solve(x: List[List[float]], y: List[float], k: int) -> Optional[List[float]]:
        """Solve OLS via explicit (X'X)^{-1} X'y for small k."""
        n = len(y)

        # Compute X'X (k x k)
        xtx = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(k):
                xtx[i][j] = sum(x[r][i] * x[r][j] for r in range(n))

        # Compute X'y (k x 1)
        xty = [sum(x[r][i] * y[r] for r in range(n)) for i in range(k)]

        # Invert X'X
        inv = _invert_matrix(xtx, k)
        if inv is None:
            return None

        # beta is the matrix-vector product of inv and xty
        beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
        return beta

    @staticmethod
    def _find_bar_index(bars_list: List[Bar], ts: datetime) -> Optional[int]:
        """Binary search for first bar whose END/actionable instant is at or
        after ``ts`` (start-aligned bars: ``end_ts``, not the interval-start
        ``timestamp``, is the close instant score timestamps are keyed to)."""
        lo, hi = 0, len(bars_list)
        while lo < hi:
            mid = (lo + hi) // 2
            if bars_list[mid].end_ts < ts:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo < len(bars_list) else None
