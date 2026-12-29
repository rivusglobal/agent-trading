"""Small value types and enums of ``rivus.core.trading.engine.life``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class ExtendedLifeRow:
    """``extension`` is ``life_end - endDate``; ``carried_from`` is the last bar with volume.

    ``carried_from`` None means unknown (no volume bar seen, or none since a checkpoint restore).
    """

    instrument_id: str
    extension: timedelta
    life_end: datetime
    carried_from: datetime | None
    carried: timedelta | None


@dataclass(frozen=True)
class LifeFidelityRun:
    traded_instrument_ids: tuple[str, ...]
    last_volume_bar: Mapping[str, datetime]
    run_end: datetime
    settled_at_payout_in_window: int
    settled_at_payout_after_window: int
    settled_at_mark: int
    carried_partial: bool
