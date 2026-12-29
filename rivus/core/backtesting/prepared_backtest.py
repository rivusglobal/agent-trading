"""Immutable snapshot of the external state ``BacktestExecutor.prepare()`` fetched.

An in-process handoff only: another process runs its own ``prepare()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from rivus.core.backtesting.windowed_bar_source import WindowedBarSource


@dataclass(frozen=True)
class PreparedBacktest:
    """Fetched/cached backtest inputs produced by ``BacktestExecutor.prepare()``.

    Attributes:
        bars: Engine ``Bar`` objects keyed by instrument then frequency, already
            converted from REST bars — the exact structure the engine consumes.
            Empty ``{}`` in streaming mode (bars arrive per-day from ``source``).
        start: Resolved backtest window start (inclusive, UTC).
        end: Resolved backtest window end (exclusive, UTC).
        source: Day-slice bar source for streaming replay. ``None`` for the eager
            path (the default); set only when ``prepare`` selected streaming, in
            which case ``bars`` is empty and ``run`` calls
            ``UnifiedBacktestEngine.run_streaming`` instead of ``run``.
        warmup_seed_bars: Eager path only. Pre-``start``
            lookback bars for every non-prediction-trade-bar key (the primary
            frequency included), fetched
            from the closure's resolved ``prewarm_start``. Deliberately outside
            ``bars`` (which stays exactly ``[start, end)``) so this data seeds
            ``UnifiedBacktestEngine``'s context history only, never
            ``self.bars``/trade simulation. Empty ``{}`` when nothing widened.
        warmup_seed_start: Streaming path only. The single earliest resolved
            ``prewarm_start`` across every non-primary, non-prediction-trade-bar
            key -- the widened lower bound ``replay_streaming``'s day loop uses.
            ``None`` when nothing widens.
        primary_warmup_seed_start: Streaming path only. The earliest
            resolved ``prewarm_start`` across the primary-frequency keys; primary
            bars ending in ``[primary_warmup_seed_start, start)`` seed context
            history and are never replayed. ``None`` when nothing widens.
    """

    bars: Dict[str, Dict[str, list]]
    start: datetime
    end: datetime
    source: Optional["WindowedBarSource"] = None
    warmup_seed_bars: Dict[str, Dict[str, list]] = field(default_factory=dict)
    warmup_seed_start: Optional[datetime] = None
    primary_warmup_seed_start: Optional[datetime] = None


@dataclass(frozen=True)
class ReplayWindow:
    """Streaming replay bounds: ``[start, end)`` plus the warm-up seed lower bounds."""

    start: datetime
    end: datetime
    warmup_seed_start: Optional[datetime] = None
    primary_warmup_seed_start: Optional[datetime] = None
