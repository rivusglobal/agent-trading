"""Game Event Contracts"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class PlayType(Enum):
    """NBA play-by-play event types."""

    FIELD_GOAL_MADE = "field_goal_made"
    FIELD_GOAL_MISSED = "field_goal_missed"
    FREE_THROW_MADE = "free_throw_made"
    FREE_THROW_MISSED = "free_throw_missed"
    THREE_POINTER_MADE = "three_pointer_made"
    THREE_POINTER_MISSED = "three_pointer_missed"
    REBOUND = "rebound"
    TURNOVER = "turnover"
    FOUL = "foul"
    TIMEOUT = "timeout"
    SUBSTITUTION = "substitution"
    JUMP_BALL = "jump_ball"
    PERIOD_START = "period_start"
    PERIOD_END = "period_end"
    GAME_END = "game_end"
    VIOLATION = "violation"


class GamePhase(Enum):
    """Current phase of the NBA game."""

    PRE_GAME = "pre_game"
    Q1 = "q1"
    Q2 = "q2"
    HALFTIME = "halftime"
    Q3 = "q3"
    Q4 = "q4"
    OT = "overtime"
    FINAL = "final"


@dataclass(frozen=True)
class GameState:
    """Immutable snapshot of NBA game state at a point in time."""

    game_id: str
    timestamp: datetime
    phase: GamePhase
    clock_seconds: Decimal  # Seconds remaining in period
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    possession: str  # "home" | "away" | ""
    home_timeouts_remaining: int
    away_timeouts_remaining: int

    @property
    def score_differential(self) -> int:
        """Home score minus away score."""
        return self.home_score - self.away_score

    @property
    def total_score(self) -> int:
        return self.home_score + self.away_score

    @property
    def is_close_game(self) -> bool:
        return abs(self.score_differential) <= 10


@dataclass(frozen=True)
class GameEvent:
    """Single play-by-play event from an NBA game."""

    event_id: str  # Content-addressable hash
    game_id: str
    timestamp: datetime
    play_type: PlayType
    period: int  # 1-4 for regulation, 5+ for OT
    clock_seconds: Decimal  # Clock at event time
    team: str  # Team involved
    player_name: Optional[str]
    player_id: Optional[str]
    description: str  # Raw play description
    points_scored: int = 0  # 0, 1, 2, or 3
    home_score: int = 0
    away_score: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayerOnCourt:
    """Player currently on the court."""

    player_id: str
    player_name: str
    team: str
    fouls: int
    points: int
    plus_minus: int
    minutes_played: Decimal


@dataclass(frozen=True)
class LineupSnapshot:
    """Current on-court lineup for both teams."""

    timestamp: datetime
    game_id: str
    home_players: Tuple[PlayerOnCourt, ...]  # 5 players
    away_players: Tuple[PlayerOnCourt, ...]  # 5 players
