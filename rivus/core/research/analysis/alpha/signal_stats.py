"""
Alpha Signal Statistics — MFS-style feature quality checks for alpha signals.

Computes distribution stats (mean, std, skewness, kurtosis), NaN/Inf coverage,
discrete vs continuous detection, outlier ratios, and quality flags
(FAIL/WARN messages) for raw alpha signal scores before IC evaluation.
"""

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import ScoreRow

NAN_RATE_FAIL_THRESHOLD: float = 0.1
INF_RATE_FAIL_THRESHOLD: float = 0.0
MAX_ABS_FAIL_THRESHOLD: float = 1e4
STD_OVER_IQR_FAIL_LOW: float = 0.01
STD_OVER_IQR_FAIL_HIGH: float = 10.0
TS_EXCESS_NAN_FAIL_THRESHOLD: float = 0.1
TS_NAN_INSTRUMENT_THRESHOLD: float = 0.1

# Warn when std falls outside [STD_LOWER_BOUND, STD_UPPER_BOUND]
STD_UPPER_BOUND: float = 1e3
STD_LOWER_BOUND: float = 0.01
SKEWNESS_WARN_THRESHOLD: float = 20.0
# Excess kurtosis threshold; 50 matches MFS empirical sensitivity for heavy-tailed regimes
EXCESS_KURTOSIS_WARN_THRESHOLD: float = 50.0
CLIP_RATIO_WARN_THRESHOLD: float = 0.1

DISCRETE_UNIQUE_COUNT_THRESHOLD: int = 10
# Absolute unique-count threshold only applies when n_valid >= DISCRETE_MIN_SAMPLES
DISCRETE_MIN_SAMPLES: int = 100
DISCRETE_UNIQUE_RATIO_THRESHOLD: float = 0.01

MAD_CLIP_MULTIPLIER: float = 3.0


@dataclass(frozen=True)
class AlphaSignalStats:
    """Distribution and quality statistics for raw alpha signal scores."""

    n_total: int
    n_nan: int
    n_inf: int
    nan_rate: float
    inf_rate: float
    mean: float
    std: float
    skewness: float
    excess_kurtosis: float
    min_val: float
    max_val: float
    p25: float
    p50: float
    p75: float
    n_unique: int
    unique_ratio: float
    is_discrete: bool
    std_over_iqr: float
    clip_ratio: float
    ts_with_excess_nan_rate: float
    quality_flags: Tuple[str, ...]

    @property
    def has_fail(self) -> bool:
        return any(f.startswith("[FAIL]") for f in self.quality_flags)

    @property
    def has_warn(self) -> bool:
        return any(f.startswith("[WARN]") for f in self.quality_flags)

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dict with all field values."""
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        d["quality_flags"] = list(d["quality_flags"])
        return d


def _scan_rows(signal_scores: RecordedStream[ScoreRow]) -> Tuple[List[float], float]:
    """Walk the stream once; return all scores and the share of NaN-heavy timestamps."""
    all_values: List[float] = []
    ts_excess_nan_count = 0
    n_timestamps = 0

    for row in signal_scores:
        if not row.scores:
            continue
        n_timestamps += 1
        ts_values = [entry.score for entry in row.scores]
        all_values.extend(ts_values)

        ts_arr = np.array(ts_values, dtype=np.float64)
        ts_n = len(ts_arr)
        ts_nan = int(np.isnan(ts_arr).sum())
        if ts_n > 0 and (ts_nan / ts_n) > TS_NAN_INSTRUMENT_THRESHOLD:
            ts_excess_nan_count += 1

    ts_rate = ts_excess_nan_count / n_timestamps if n_timestamps > 0 else 0.0
    return all_values, ts_rate


def _nan_inf_flags(nan_rate: float, inf_rate: float) -> List[str]:
    flags: List[str] = []
    if nan_rate >= NAN_RATE_FAIL_THRESHOLD:
        flags.append(f"[FAIL] NaN rate {nan_rate * 100:.1f}% exceeds 10%")
    if inf_rate > INF_RATE_FAIL_THRESHOLD:
        flags.append(f"[FAIL] Inf rate {inf_rate * 100:.1f}% > 0%")
    return flags


def _range_flags(max_abs: float, iqr: float, std_over_iqr: float) -> List[str]:
    flags: List[str] = []
    if max_abs >= MAX_ABS_FAIL_THRESHOLD:
        flags.append(f"[FAIL] Max abs value {max_abs:.2e} exceeds {MAX_ABS_FAIL_THRESHOLD:.0e}")
    if iqr > 0 and (std_over_iqr < STD_OVER_IQR_FAIL_LOW or std_over_iqr > STD_OVER_IQR_FAIL_HIGH):
        flags.append(
            f"[FAIL] std/IQR {std_over_iqr:.3f} outside "
            f"[{STD_OVER_IQR_FAIL_LOW}, {STD_OVER_IQR_FAIL_HIGH}]"
        )
    return flags


def _shape_flags(
    std: float, skewness: float, excess_kurtosis: float, clip_ratio: float
) -> List[str]:
    flags: List[str] = []
    if std >= STD_UPPER_BOUND or std <= STD_LOWER_BOUND:
        flags.append(f"[WARN] Std {std:.4g} extreme (high or low)")
    if abs(skewness) >= SKEWNESS_WARN_THRESHOLD:
        flags.append(f"[WARN] Skewness {skewness:.2f} extreme (highly asymmetric)")
    if excess_kurtosis >= EXCESS_KURTOSIS_WARN_THRESHOLD:
        flags.append(f"[WARN] Excess kurtosis {excess_kurtosis:.2f} extreme (heavy tails)")
    if clip_ratio >= CLIP_RATIO_WARN_THRESHOLD:
        flags.append(f"[WARN] Clip ratio {clip_ratio * 100:.1f}% beyond 3 MAD from median")
    return flags


def _skew_kurtosis(valid: np.ndarray, mean: float, std: float) -> Tuple[float, float]:
    if std > 0:
        centered = (valid - mean) / std
        return float(np.mean(centered**3)), float(np.mean(centered**4) - 3.0)
    return 0.0, 0.0


def _discreteness(valid: np.ndarray) -> Tuple[int, float, bool]:
    n_valid = len(valid)
    n_unique = int(len(np.unique(valid)))
    unique_ratio = n_unique / n_valid
    is_discrete = (
        n_unique <= DISCRETE_UNIQUE_COUNT_THRESHOLD and n_valid >= DISCRETE_MIN_SAMPLES
    ) or unique_ratio < DISCRETE_UNIQUE_RATIO_THRESHOLD
    return n_unique, unique_ratio, is_discrete


def _clip_ratio(valid: np.ndarray, median: float) -> float:
    mad = float(np.median(np.abs(valid - median)))
    if mad > 0:
        clip_threshold = MAD_CLIP_MULTIPLIER * mad
        return float(np.mean(np.abs(valid - median) > clip_threshold))
    return 0.0


def compute_signal_stats(
    signal_scores: RecordedStream[ScoreRow],
) -> Optional[AlphaSignalStats]:
    """Distribution stats and quality flags for raw alpha scores; walks the lazy handle once."""
    all_values, ts_with_excess_nan_rate = _scan_rows(signal_scores)

    n_total = len(all_values)
    if n_total == 0:
        return None

    arr = np.array(all_values, dtype=np.float64)
    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)
    n_nan = int(nan_mask.sum())
    n_inf = int(inf_mask.sum())
    nan_rate = n_nan / n_total
    inf_rate = n_inf / n_total

    valid = arr[~nan_mask & ~inf_mask]
    n_valid = len(valid)

    if n_valid == 0:
        return AlphaSignalStats(
            n_total=n_total,
            n_nan=n_nan,
            n_inf=n_inf,
            nan_rate=nan_rate,
            inf_rate=inf_rate,
            mean=0.0,
            std=0.0,
            skewness=0.0,
            excess_kurtosis=0.0,
            min_val=0.0,
            max_val=0.0,
            p25=0.0,
            p50=0.0,
            p75=0.0,
            n_unique=0,
            unique_ratio=0.0,
            is_discrete=False,
            std_over_iqr=0.0,
            clip_ratio=0.0,
            ts_with_excess_nan_rate=ts_with_excess_nan_rate,
            quality_flags=tuple(_nan_inf_flags(nan_rate, inf_rate)),
        )

    mean = float(np.mean(valid))
    std = float(np.std(valid))
    min_val = float(np.min(valid))
    max_val = float(np.max(valid))
    p25 = float(np.percentile(valid, 25))
    p50 = float(np.percentile(valid, 50))
    p75 = float(np.percentile(valid, 75))

    skewness, excess_kurtosis = _skew_kurtosis(valid, mean, std)
    n_unique, unique_ratio, is_discrete = _discreteness(valid)

    iqr = p75 - p25
    std_over_iqr = std / iqr if iqr > 0 else 0.0
    clip_ratio = _clip_ratio(valid, p50)

    flags = _nan_inf_flags(nan_rate, inf_rate)
    flags.extend(_range_flags(max(abs(min_val), abs(max_val)), iqr, std_over_iqr))
    if ts_with_excess_nan_rate >= TS_EXCESS_NAN_FAIL_THRESHOLD:
        flags.append(
            f"[FAIL] {ts_with_excess_nan_rate * 100:.1f}% of timestamps have >10% NaN instruments"
        )
    flags.extend(_shape_flags(std, skewness, excess_kurtosis, clip_ratio))

    return AlphaSignalStats(
        n_total=n_total,
        n_nan=n_nan,
        n_inf=n_inf,
        nan_rate=nan_rate,
        inf_rate=inf_rate,
        mean=mean,
        std=std,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        min_val=min_val,
        max_val=max_val,
        p25=p25,
        p50=p50,
        p75=p75,
        n_unique=n_unique,
        unique_ratio=unique_ratio,
        is_discrete=is_discrete,
        std_over_iqr=std_over_iqr,
        clip_ratio=clip_ratio,
        ts_with_excess_nan_rate=ts_with_excess_nan_rate,
        quality_flags=tuple(flags),
    )


def format_signal_stats_oneliner(ss: AlphaSignalStats) -> str:
    """One-line signal quality summary for backtest output."""
    sig_type = "discrete" if ss.is_discrete else "continuous"
    quality_tag = "FAIL" if ss.has_fail else ("WARN" if ss.has_warn else "PASS")
    return (
        f"  Signal: type={sig_type}  NaN={ss.nan_rate * 100:.1f}%  "
        f"mean={ss.mean:.4f}  std={ss.std:.4f}  "
        f"ExKurt={ss.excess_kurtosis:.2f}  [{quality_tag}]"
    )


def format_signal_stats_section(ss: AlphaSignalStats) -> str:
    """Full Alpha Signal Quality section for evaluate-alpha-only output."""
    sig_type = "discrete" if ss.is_discrete else "continuous"
    lines = [
        "",
        "-" * 40,
        "  Alpha Signal Quality",
        "-" * 40,
        (
            f"  Type     : {sig_type}  ({ss.n_unique} unique / {ss.n_total} values = "
            f"{ss.unique_ratio * 100:.1f}%)"
        ),
        (
            f"  Coverage : {ss.n_total} total  |  "
            f"NaN={ss.nan_rate * 100:.1f}%  Inf={ss.inf_rate * 100:.1f}%"
        ),
        (
            f"  TS NaN   : {ss.ts_with_excess_nan_rate * 100:.1f}% of timestamps "
            f"have >10% NaN instruments"
        ),
        "",
        "  Distribution",
        (
            f"  Mean: {ss.mean:.4f}  Std: {ss.std:.4f}  "
            f"Skew: {ss.skewness:.2f}  ExKurt: {ss.excess_kurtosis:.2f}"
        ),
        (
            f"  Min:  {ss.min_val:.3f}  P25: {ss.p25:.3f}  P50: {ss.p50:.3f}  "
            f"P75: {ss.p75:.3f}  Max: {ss.max_val:.3f}"
        ),
        "",
        (
            f"  Outlier Ratio (std/IQR): {ss.std_over_iqr:.2f}  |  "
            f"Clip ratio (3 MAD): {ss.clip_ratio * 100:.1f}%"
        ),
        "",
    ]
    if not ss.quality_flags:
        lines.append("  Quality: PASS (no flags)")
    else:
        lines.append("  Quality flags:")
        for flag in ss.quality_flags:
            lines.append(f"    {flag}")
    return "\n".join(lines)
