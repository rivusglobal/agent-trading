"""The outcome of seeding warmup history: the bars and the instruments skipped."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from rivus.core.trading.engine.skipped.item import SkippedItem


@dataclass(frozen=True)
class WarmupSeedResult:
    """``bars`` is instrument -> frequency -> bars; a skipped instrument seeds ``[]``.

    ``skipped`` is returned, never stored on the seeder: ``V3Runner._seed_history``
    builds a fresh ``RealtimeRunner`` per call, so any attribute set there is lost
    to the run loop (standing order 13: a skip must reach the engine status).
    """

    bars: Dict[str, Dict[str, list]]
    skipped: tuple[SkippedItem, ...]
