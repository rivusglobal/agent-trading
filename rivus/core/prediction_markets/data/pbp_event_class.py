"""The event class both PBP sources are aligned on (scoreboard plays and cached NBA rows)."""

from __future__ import annotations

from enum import StrEnum


class PbpEventClass(StrEnum):
    """Source-neutral class of one play-by-play event.

    The real-time join matches a cached NBA row to a scoreboard play on (period, clock seconds,
    class). Shot classes carry the score and the FG/FT tallies; the others only carry the
    period and game clock the sidecar reports.
    """

    FG_MADE = "fg_made"
    FG_MISSED = "fg_missed"
    FT_MADE = "ft_made"
    FT_MISSED = "ft_missed"
    REBOUND = "rebound"
    TURNOVER = "turnover"
    FOUL = "foul"
    VIOLATION = "violation"
    SUBSTITUTION = "substitution"
    JUMP_BALL = "jump_ball"
    PERIOD_START = "period_start"
    PERIOD_END = "period_end"
    GAME_END = "game_end"
    OTHER = "other"

    @property
    def is_shot(self) -> bool:
        return self in SHOT_CLASSES


SHOT_CLASSES = frozenset(
    {
        PbpEventClass.FG_MADE,
        PbpEventClass.FG_MISSED,
        PbpEventClass.FT_MADE,
        PbpEventClass.FT_MISSED,
    }
)
