"""Alpha Decay Curve

``peak_ic`` here is deliberately NOT the gate's ``ic``: it is the max-|IC| point
of this diagnostic curve, so it keeps the ``peak_`` name.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def compute_alpha_decay_curve(
    signals: pd.Series,
    returns: pd.Series,
    horizons: Optional[List[int]] = None,
) -> dict:
    """Compute IC at multiple forward-return horizons to map signal decay."""
    from scipy import stats

    if horizons is None:
        horizons = [1, 2, 4, 8, 12, 24, 48]

    # Align on common index
    common_idx = signals.index.intersection(returns.index)
    signals = signals.loc[common_idx]
    returns = returns.loc[common_idx]

    ic_by_horizon: List[float] = []

    for h in horizons:
        # Forward returns: sum of returns from t+1 to t+h
        fwd_returns = returns.shift(-1).rolling(window=h).sum().shift(-(h - 1))

        # Align valid observations
        valid = ~(signals.isna() | fwd_returns.isna())
        s = signals[valid].values
        f = fwd_returns[valid].values

        if len(s) < 10:
            ic_by_horizon.append(0.0)
            continue

        # Spearman rank IC
        rho, _ = stats.spearmanr(s, f)
        ic_by_horizon.append(float(rho) if not np.isnan(rho) else 0.0)

    # Find peak IC (max absolute value)
    abs_ics = [abs(ic) for ic in ic_by_horizon]
    peak_idx = int(np.argmax(abs_ics))
    peak_horizon = horizons[peak_idx]
    ic = ic_by_horizon[peak_idx]

    # Half-life: horizon where |IC| drops to 50% of peak
    half_life = _compute_half_life(horizons, ic_by_horizon, peak_idx)

    # Decay fit
    decay_fit = _fit_decay(horizons, ic_by_horizon)

    return {
        "horizons": horizons,
        "ic_by_horizon": [round(ic, 6) for ic in ic_by_horizon],
        "half_life_hours": round(half_life, 2) if half_life is not None else None,
        "peak_horizon": peak_horizon,
        "peak_ic": round(ic, 6),
        "decay_fit": decay_fit,
    }


def _compute_half_life(
    horizons: List[int],
    ic_values: List[float],
    peak_idx: int,
) -> Optional[float]:
    """Find the horizon where |IC| drops to 50% of peak |IC|."""
    peak_abs_ic = abs(ic_values[peak_idx])
    if peak_abs_ic < 1e-10:
        return None

    half_threshold = peak_abs_ic / 2.0

    # Search after the peak for the crossing point
    for i in range(peak_idx + 1, len(horizons)):
        if abs(ic_values[i]) <= half_threshold:
            # Linear interpolation between i-1 and i
            if i > 0:
                ic_prev = abs(ic_values[i - 1])
                ic_curr = abs(ic_values[i])
                h_prev = horizons[i - 1]
                h_curr = horizons[i]
                if ic_prev - ic_curr > 1e-15:
                    frac = (ic_prev - half_threshold) / (ic_prev - ic_curr)
                    return h_prev + frac * (h_curr - h_prev)
            return float(horizons[i])

    return None


def _fit_decay(horizons: List[int], ic_values: List[float]) -> Dict:
    """Fit exponential and linear decay models, return the better fit."""
    from scipy import stats

    abs_ics = np.array([abs(ic) for ic in ic_values])
    h = np.array(horizons, dtype=float)

    if len(h) < 3 or np.max(abs_ics) < 1e-10:
        return {"type": "none", "r2": 0.0}

    # Linear fit: |IC| = a + b*h
    try:
        slope, intercept, r_lin, _, _ = stats.linregress(h, abs_ics)
        r2_lin = r_lin**2
    except ValueError:
        r2_lin = 0.0

    # Exponential fit: |IC| = a * exp(-b * h)
    # Take log: log(|IC|) = log(a) - b*h
    r2_exp = 0.0
    try:
        positive_mask = abs_ics > 1e-10
        if positive_mask.sum() >= 3:
            log_ics = np.log(abs_ics[positive_mask])
            h_pos = h[positive_mask]
            slope_exp, intercept_exp, r_exp, _, _ = stats.linregress(h_pos, log_ics)
            r2_exp = r_exp**2
    except ValueError:
        r2_exp = 0.0

    if r2_exp > r2_lin and r2_exp > 0.3:
        return {"type": "exponential", "r2": round(r2_exp, 4)}
    elif r2_lin > 0.3:
        return {"type": "linear", "r2": round(r2_lin, 4)}
    else:
        return {"type": "none", "r2": round(max(r2_lin, r2_exp), 4)}
