"""Opt-in stale-bar guard shared by the formula alpha families.

A halted or stale feed repeats its last close. A formula that is zero in exact arithmetic on such
a window (``tsmean($close, 1) - tsmean($close, 20)``) comes out as rounding noise of about 1e-17,
which a cross-sectional ``zscore_s`` then rescales into a ranked score. The operators cannot tell:
they see only the difference, not the price level that produced it. The families can, so they drop
the instrument from the panel before evaluation when ``stale_bars`` is set.
Not covered: a formula that is zero only in exact arithmetic on live data.
"""

from __future__ import annotations

import numpy as np

# Fewer than two bars cannot show a close that did not move: one bar is trivially constant.
MIN_STALE_BARS = 2


def validate_stale_bars(stale_bars: int | None, lookback: int) -> None:
    """Raise unless ``stale_bars`` is ``None`` (guard off) or in ``[MIN_STALE_BARS, lookback]``."""
    if stale_bars is None:
        return
    if isinstance(stale_bars, bool) or not isinstance(stale_bars, int):
        raise TypeError(f"stale_bars must be an int or None, got {stale_bars!r}")
    if not MIN_STALE_BARS <= stale_bars <= lookback:
        raise ValueError(
            f"stale_bars must be between {MIN_STALE_BARS} and the lookback ({lookback}), "
            f"got {stale_bars}"
        )


def stale_mask(close: np.ndarray, stale_bars: int) -> np.ndarray:
    """Which rows of an ``(n_inst, n_bars)`` close panel repeat one value over the last bars.

    A row is stale when its last ``stale_bars`` closes are exactly equal (``==``). A NaN anywhere in
    those bars makes the row not stale (``NaN == NaN`` is False): missing data is not a halt, and
    the families' own missing-data rules apply to it.
    """
    tail = close[:, -stale_bars:]
    return np.all(tail == tail[:, :1], axis=1)


def stale_name_suffix(stale_bars: int | None) -> str:
    """Suffix for family and feature names, so a guarded family never shares a name with an
    unguarded one of the same formula (their scores differ). Empty when the guard is off, so
    existing names are unchanged."""
    return "" if stale_bars is None else f"_stale{stale_bars}"
