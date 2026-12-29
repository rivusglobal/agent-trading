"""TransformPipeline — cross-sectional transforms and sample weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from rivus.core.research.ml.target.result import TargetResult
from rivus.core.research.ml.target.spec import ResidualizeConfig, TargetSpec


class TransformPipeline:
    """Applies cross-sectional transforms to per-instrument TargetResults."""

    def apply(
        self,
        targets: Dict[str, TargetResult],
        spec: TargetSpec,
        close_prices: Optional[Dict[str, pd.Series]] = None,
        volumes: Optional[Dict[str, pd.Series]] = None,
    ) -> Dict[str, TargetResult]:
        result = dict(targets)

        for transform in spec.transforms:
            if transform == "demean":
                result = _demean(result)
            elif transform == "zscore":
                result = _zscore(result, spec.outlier_clip)
            elif transform == "residualize":
                if close_prices is None:
                    raise ValueError("close_prices required for residualize transform")
                result = _residualize(
                    result, close_prices, spec.residualize_config, spec.horizon_bars
                )

        # Apply validity_min_instruments gate
        if spec.validity_min_instruments > 1:
            result = _apply_min_instruments(result, spec.validity_min_instruments)

        # Apply sample weighting
        if spec.weighting != "equal" and volumes is not None:
            result = _compute_sample_weights(result, spec.weighting, volumes)

        return result


def _entries_by_timestamp(targets: Dict[str, TargetResult]) -> Dict:
    """Aligned timestamp -> [(inst, idx, target_val, valid)] map."""
    ts_map: Dict = {}
    for inst, tr in targets.items():
        for i, ts in enumerate(tr.timestamps):
            key = ts
            if key not in ts_map:
                ts_map[key] = []
            ts_map[key].append((inst, i, tr.target[i], tr.valid[i]))
    return ts_map


def _demean(targets: Dict[str, TargetResult]) -> Dict[str, TargetResult]:
    """Remove cross-sectional mean per timestamp."""
    if not targets:
        return targets

    ts_map = _entries_by_timestamp(targets)

    # Compute cs_mean per timestamp
    cs_mean: Dict = {}
    for ts, entries in ts_map.items():
        valid_vals = [val for _, _, val, v in entries if v]
        if valid_vals:
            cs_mean[ts] = np.mean(valid_vals)
        else:
            cs_mean[ts] = 0.0

    # Subtract cs_mean
    result: Dict[str, TargetResult] = {}
    for inst, tr in targets.items():
        new_target = tr.target.copy()
        for i, ts in enumerate(tr.timestamps):
            if tr.valid[i]:
                new_target[i] -= cs_mean[ts]
        result[inst] = TargetResult(
            target=new_target,
            valid=tr.valid.copy(),
            sample_weight=tr.sample_weight.copy(),
            timestamps=tr.timestamps.copy(),
            instrument_ids=tr.instrument_ids.copy(),
        )
    return result


def _zscore_stats(entries: list) -> tuple:
    """(mean, std) of the valid values at one timestamp; (0, 0) when none."""
    valid_vals = [val for _, _, val, v in entries if v]
    if len(valid_vals) >= 2:
        return (np.mean(valid_vals), np.std(valid_vals, ddof=0))
    if len(valid_vals) == 1:
        return (np.mean(valid_vals), 0.0)
    return (0.0, 0.0)


def _zscore(targets: Dict[str, TargetResult], clip: float) -> Dict[str, TargetResult]:
    """Cross-sectional z-score with clipping."""
    if not targets:
        return targets

    cs_stats = {
        ts: _zscore_stats(entries) for ts, entries in _entries_by_timestamp(targets).items()
    }

    result: Dict[str, TargetResult] = {}
    for inst, tr in targets.items():
        new_target = tr.target.copy()
        for i, ts in enumerate(tr.timestamps):
            if tr.valid[i]:
                mean, std = cs_stats[ts]
                if std > 0:
                    new_target[i] = (new_target[i] - mean) / std
                    new_target[i] = np.clip(new_target[i], -clip, clip)
                else:
                    new_target[i] = 0.0
        result[inst] = TargetResult(
            target=new_target,
            valid=tr.valid.copy(),
            sample_weight=tr.sample_weight.copy(),
            timestamps=tr.timestamps.copy(),
            instrument_ids=tr.instrument_ids.copy(),
        )
    return result


@dataclass(frozen=True)
class _FactorContext:
    """Equal-weighted factor close, its per-bar returns, and the residualize parameters."""

    factor_close: pd.Series
    factor_bar_ret: pd.Series
    window: int
    horizon_bars: int


def _rolling_beta(
    inst_ret: pd.Series, price_index: pd.Index, ts_loc: int, ctx: _FactorContext
) -> Optional[float]:
    """OLS beta of the instrument against the factor over the prior window; None if too thin."""
    window = ctx.window
    if ts_loc < window:
        return None
    inst_window = inst_ret.iloc[ts_loc - window : ts_loc].values
    factor_window = ctx.factor_bar_ret.reindex(price_index[ts_loc - window : ts_loc]).values

    mask = ~(np.isnan(inst_window) | np.isnan(factor_window))
    if mask.sum() < window // 2:
        return None

    iw = inst_window[mask]
    fw = factor_window[mask]

    # OLS beta: cov(inst, factor) / var(factor)
    f_var = np.var(fw)
    if f_var > 0:
        return np.cov(iw, fw)[0, 1] / f_var
    return 0.0


def _factor_horizon_return(ts: object, ctx: _FactorContext) -> Tuple[bool, Optional[float]]:
    """``(invalidate, return)``: the factor's h-bar return from ``ts``, if it exists.

    ``(False, None)``: ``ts`` is not on the factor index or the factor price is not positive,
    so the target stays as is. ``(True, None)``: the horizon runs past the factor series.
    """
    factor_close = ctx.factor_close
    if ts not in factor_close.index:
        return False, None
    fc_loc = factor_close.index.get_loc(ts)
    fc_end = fc_loc + ctx.horizon_bars
    if fc_end >= len(factor_close):
        return True, None
    fc_t = factor_close.iloc[fc_loc]
    fc_t_h = factor_close.iloc[fc_end]
    if fc_t > 0:
        return False, (fc_t_h - fc_t) / fc_t
    return False, None


def _residualize_instrument(
    tr: TargetResult, close: pd.Series, ctx: _FactorContext
) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract beta * factor horizon return from one instrument's targets."""
    new_target = tr.target.copy()
    new_valid = tr.valid.copy()
    inst_ret = close.pct_change()

    for i, ts in enumerate(tr.timestamps):
        if not tr.valid[i]:
            continue

        beta = _rolling_beta(inst_ret, close.index, close.index.get_loc(ts), ctx)
        if beta is None:
            new_valid[i] = False
            continue

        # Compute factor h-bar horizon return to match the target's horizon
        invalidate, factor_h_return = _factor_horizon_return(ts, ctx)
        if invalidate:
            new_valid[i] = False
        elif factor_h_return is not None:
            new_target[i] = tr.target[i] - beta * factor_h_return
    return new_target, new_valid


def _residualize(
    targets: Dict[str, TargetResult],
    close_prices: Dict[str, pd.Series],
    config: Optional[ResidualizeConfig],
    horizon_bars: int = 1,
) -> Dict[str, TargetResult]:
    """Rolling beta subtraction against a factor portfolio."""
    if config is None:
        return targets

    factor_insts = [fi for fi in config.factor_instruments if fi in close_prices]
    if not factor_insts:
        return targets

    # Equal-weighted factor close price series
    factor_close_df = pd.DataFrame({fi: close_prices[fi] for fi in factor_insts})
    factor_close = factor_close_df.mean(axis=1)
    ctx = _FactorContext(
        factor_close=factor_close,
        factor_bar_ret=factor_close.pct_change(),
        window=config.rolling_window,
        horizon_bars=horizon_bars,
    )

    result: Dict[str, TargetResult] = {}
    for inst, tr in targets.items():
        if inst in close_prices:
            new_target, new_valid = _residualize_instrument(tr, close_prices[inst], ctx)
        else:
            new_target, new_valid = tr.target.copy(), tr.valid.copy()
        result[inst] = TargetResult(
            target=new_target,
            valid=new_valid,
            sample_weight=tr.sample_weight.copy(),
            timestamps=tr.timestamps.copy(),
            instrument_ids=tr.instrument_ids.copy(),
        )
    return result


def _apply_min_instruments(
    targets: Dict[str, TargetResult], min_instruments: int
) -> Dict[str, TargetResult]:
    """Invalidate timestamps with fewer than min_instruments valid samples."""
    # Count valid instruments per timestamp
    ts_count: Dict = {}
    for tr in targets.values():
        for i, ts in enumerate(tr.timestamps):
            key = ts
            if key not in ts_count:
                ts_count[key] = 0
            if tr.valid[i]:
                ts_count[key] += 1

    result: Dict[str, TargetResult] = {}
    for inst, tr in targets.items():
        new_valid = tr.valid.copy()
        for i, ts in enumerate(tr.timestamps):
            if ts_count.get(ts, 0) < min_instruments:
                new_valid[i] = False
        result[inst] = TargetResult(
            target=tr.target.copy(),
            valid=new_valid,
            sample_weight=tr.sample_weight.copy(),
            timestamps=tr.timestamps.copy(),
            instrument_ids=tr.instrument_ids.copy(),
        )
    return result


def _compute_sample_weights(
    targets: Dict[str, TargetResult],
    weighting: str,
    volumes: Dict[str, pd.Series],
) -> Dict[str, TargetResult]:
    """Compute sample weights based on weighting scheme."""
    result: Dict[str, TargetResult] = {}
    for inst, tr in targets.items():
        weights = tr.sample_weight.copy()
        if weighting == "sqrt_volume" and inst in volumes:
            vol = volumes[inst].values[: len(weights)].astype(np.float64)
            vol = np.maximum(vol, 0.0)
            weights = np.sqrt(vol)
            # Normalize: zero out invalid, then normalize valid to mean=1
            weights[~tr.valid] = 0.0
            valid_weights = weights[tr.valid]
            if len(valid_weights) > 0 and valid_weights.mean() > 0:
                weights[tr.valid] = weights[tr.valid] / valid_weights.mean()
        result[inst] = TargetResult(
            target=tr.target.copy(),
            valid=tr.valid.copy(),
            sample_weight=weights,
            timestamps=tr.timestamps.copy(),
            instrument_ids=tr.instrument_ids.copy(),
        )
    return result
