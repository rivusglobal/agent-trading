"""IC shape metrics: how IC varies across forecast horizons. ``parse_horizon_hours``
returns ``None`` (skipped) for unknown horizon strings.
"""

from __future__ import annotations

import re
from typing import Mapping, Optional, Tuple

import numpy as np

__all__ = [
    "compute_ic_halflife",
    "compute_ic_stability",
    "compute_ic_spread",
    "parse_horizon_hours",
]


_HORIZON_RE = re.compile(r"^(\d+)([hd])$")


def parse_horizon_hours(label: str) -> Optional[float]:
    """Parse a horizon label like ``"1h"`` / ``"7d"`` into hours.

    Returns ``None`` for unrecognised labels rather than raising — IC dicts may
    contain odd keys (e.g. ``"_compat"``) that should be silently skipped.
    """
    if not isinstance(label, str):
        return None
    m = _HORIZON_RE.fullmatch(label.strip())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2)
    if unit == "h":
        return float(n)
    if unit == "d":
        return float(n) * 24.0
    return None


def _clean_pairs(
    ic_by_horizon: Mapping[str, Optional[float]],
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Return parallel tuples of (hours, ic_value), filtering bad rows.

    Rows are dropped when:
    - the key cannot be parsed by ``parse_horizon_hours``
    - the value is ``None`` or not finite (NaN / inf)
    """
    hours: list = []
    ics: list = []
    for key, val in ic_by_horizon.items():
        h = parse_horizon_hours(key)
        if h is None:
            continue
        if val is None:
            continue
        v = float(val)
        if not np.isfinite(v):
            continue
        hours.append(h)
        ics.append(v)
    return tuple(hours), tuple(ics)


def compute_ic_halflife(
    ic_by_horizon: Mapping[str, Optional[float]],
) -> Optional[float]:
    """Fit log-linear decay ``log(|IC|) = log(IC_peak) - h / halflife``.

    Uses ``np.polyfit`` on (hours, log(|IC|)) over horizons where ``|IC| > 0``.
    The fitted slope must be negative (IC decaying); otherwise ``None`` is
    returned. The returned halflife is in hours.
    """
    hours, ics = _clean_pairs(ic_by_horizon)
    # Drop zero / near-zero values: log(0) is undefined.
    pairs = [(h, abs(v)) for h, v in zip(hours, ics, strict=False) if abs(v) > 0.0]
    if len(pairs) < 2:
        return None
    h_arr = np.array([p[0] for p in pairs], dtype=np.float64)
    log_ic = np.log(np.array([p[1] for p in pairs], dtype=np.float64))
    # Degenerate input: all hours equal -> polyfit ill-defined.
    if np.all(h_arr == h_arr[0]):
        return None
    slope, _intercept = np.polyfit(h_arr, log_ic, 1)
    if not np.isfinite(slope) or slope >= 0.0:
        return None
    halflife = -1.0 / float(slope)
    if not np.isfinite(halflife) or halflife <= 0.0:
        return None
    # Guard: a flat IC line yields a near-zero slope that produces an absurdly
    # large halflife driven by floating-point noise. Cap at 1e6 x the longest
    # observed horizon -- anything beyond is not meaningful decay information.
    if halflife > float(h_arr.max()) * 1e6:
        return None
    return halflife


def compute_ic_stability(
    ic_by_horizon: Mapping[str, Optional[float]],
) -> Optional[float]:
    """Coefficient of variation: ``std(IC) / |mean(IC)|`` across horizons."""
    _hours, ics = _clean_pairs(ic_by_horizon)
    if len(ics) < 2:
        return None
    arr = np.asarray(ics, dtype=np.float64)
    mean = float(np.mean(arr))
    if mean == 0.0:
        return None
    std = float(np.std(arr))  # ddof=0
    return std / abs(mean)


def compute_ic_spread(
    ic_by_horizon: Mapping[str, Optional[float]],
) -> Optional[float]:
    """Ratio of ``|IC_shortest|`` over ``|IC_longest|`` across horizons."""
    hours, ics = _clean_pairs(ic_by_horizon)
    if len(hours) < 2:
        return None
    # Pair and sort by hours ascending.
    paired = sorted(zip(hours, ics, strict=False), key=lambda p: p[0])
    shortest_ic = abs(paired[0][1])
    longest_ic = abs(paired[-1][1])
    if longest_ic == 0.0:
        return None
    return shortest_ic / longest_ic
