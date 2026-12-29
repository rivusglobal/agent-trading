"""The thresholds that turn per-instrument warm-up gaps into flags."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass(frozen=True)
class WarmupThresholds:
    """Gap and breadth limits ``summarize_warmup`` raises its flags against."""

    max_interior_gap_bars: int
    min_valid_instruments: int
    large_gap: timedelta
    large_gap_span_fraction: float
