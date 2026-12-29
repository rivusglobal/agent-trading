"""Corwin-Schultz high-low bid-ask spread estimator."""

from __future__ import annotations

import math

# Normalization constant 3 - 2*sqrt(2) from the Corwin-Schultz alpha formula.
_CS_CONST: float = 3.0 - 2.0 * math.sqrt(2)


def _cs_spread(h1: float, l1: float, h2: float, l2: float) -> float:
    """Corwin-Schultz two-day high-low spread estimate."""
    if h1 <= 0 or l1 <= 0 or h2 <= 0 or l2 <= 0 or h1 < l1 or h2 < l2:
        return 0.0
    ln1 = math.log(h1 / l1)
    ln2 = math.log(h2 / l2)
    beta = ln1**2 + ln2**2
    hc, lc = max(h1, h2), min(l1, l2)
    if hc <= 0 or lc <= 0 or hc < lc:
        return 0.0
    gamma = math.log(hc / lc) ** 2
    alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / _CS_CONST - math.sqrt(gamma / _CS_CONST)
    ea = math.exp(alpha)
    return max(0.0, 2 * (ea - 1) / (1 + ea))
