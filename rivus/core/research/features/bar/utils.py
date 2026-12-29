"""Canonical bars-to-numpy conversion utilities."""

from __future__ import annotations

from itertools import repeat
from typing import Any, NamedTuple, Sequence

import numpy as np

from rivus.core.market_data.bars.bar_builder import Bar


def _field_array(bars: Sequence[Any], field: str) -> np.ndarray:
    out = np.array(list(map(getattr, bars, repeat(field), repeat(None))), dtype=np.float64)
    if out.shape != (len(bars),):
        raise ValueError(f"bar field {field!r} must be scalar per bar; got array shape {out.shape}")
    return out


class BarArrays(NamedTuple):
    """Per-field numpy arrays extracted from a sequence of Bar objects.

    All numeric arrays are float64. ``timestamps`` is an object array of
    Python ``datetime`` instances (preserving timezone info).
    """

    closes: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    opens: np.ndarray
    volumes: np.ndarray
    timestamps: np.ndarray
    # NaN where the bar carries no quote volume (never 0 / close).
    quote_volumes: np.ndarray
    base_volumes: np.ndarray
    vwaps: np.ndarray


def _object_field_array(bars: Sequence[Bar], field: str) -> np.ndarray:
    """Extract a field from each bar into an object-dtype ndarray."""
    n = len(bars)
    out = np.empty(n, dtype=object)
    for i, b in enumerate(bars):
        out[i] = getattr(b, field)
    return out


def bars_to_arrays(bars: Sequence[Bar]) -> BarArrays:
    """Convert a sequence of Bar objects to per-field numpy arrays."""
    if len(bars) == 0:
        empty = np.empty(0, dtype=np.float64)
        return BarArrays(
            closes=empty,
            highs=empty,
            lows=empty,
            opens=empty,
            volumes=empty,
            timestamps=np.empty(0, dtype=object),
            quote_volumes=empty,
            base_volumes=empty,
            vwaps=empty,
        )

    return BarArrays(
        closes=_field_array(bars, "close"),
        highs=_field_array(bars, "high"),
        lows=_field_array(bars, "low"),
        opens=_field_array(bars, "open"),
        volumes=_field_array(bars, "volume"),
        timestamps=_object_field_array(bars, "timestamp"),
        quote_volumes=_field_array(bars, "quote_volume"),
        base_volumes=_field_array(bars, "base_volume"),
        vwaps=_field_array(bars, "vwap"),
    )
