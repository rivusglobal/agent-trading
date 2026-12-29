"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional, Tuple

from rivus.adapters.espn.market_data.constant import CaptureReason
from rivus.adapters.espn.market_data.types import EspnScheduledGame
from rivus.core.prediction_markets.data.constant import CaptureState, RealTimeQuality, RepairKind


@dataclass(frozen=True)
class ForwardComponentStatus:
    """``reason`` is None exactly when ``state`` is CAPTURED; ``count`` is rows / trades / ticks."""

    state: CaptureState
    reason: Optional[CaptureReason]
    count: int
    detail: str

    def __post_init__(self) -> None:
        if (self.state == CaptureState.CAPTURED) != (self.reason is None):
            raise ValueError(f"reason must be None iff CAPTURED: {self.state} / {self.reason}")


@dataclass(frozen=True)
class ForwardGameStatus:
    game_id: str
    game_date: str
    home: str
    away: str
    pbp: ForwardComponentStatus
    tape: ForwardComponentStatus
    prices: ForwardComponentStatus

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=1, default=str)


@dataclass(frozen=True)
class ForwardScheduledGame:
    game_id: str
    game_date: str
    home: str
    away: str
    espn: Optional[EspnScheduledGame]


@dataclass(frozen=True)
class RealTimeRepair:
    """Which plays and cached rows were moved, and by how much.

    ``first_shifted_play``/``plays_shifted`` index ESPN's play list;
    ``first_shifted_row``/``rows_shifted`` index the cached NBA rows (conservative count).
    ``shift_seconds`` is SUBTRACTED from the wallclock.
    ``seam_gap_seconds`` is the repaired time from the play before the seam to the first shifted
    play.
    """

    kind: RepairKind
    shift_seconds: int
    first_shifted_play: int
    plays_shifted: int
    seam_gap_seconds: int
    first_shifted_row: int
    rows_shifted: int


@dataclass(frozen=True)
class RealTimeJoin:
    """Per-row real times (same order as the cached rows) plus the join's quality figures.

    ``shot_rows`` counts made/missed FG and FT rows; ``score_agreement`` is the share of matched
    made-shot rows whose running score equals ESPN's; ``repair`` is ``None`` when none was needed.
    """

    real_times: Tuple[datetime, ...]
    qualities: Tuple[RealTimeQuality, ...]
    rows: int
    rows_matched: int
    shot_rows: int
    shot_rows_matched: int
    score_agreement: float
    repair: Optional[RealTimeRepair]
