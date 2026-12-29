"""Small value types and enums of the skipped scoreboard units."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SkippedUnitKind(StrEnum):
    GAME = "game"
    DAY = "day"
    INSTRUMENT = "instrument"
    PBP_EVENT = "pbp_event"
    POSITION_OUTCOME = "position_outcome"


@dataclass(frozen=True)
class SkippedScoreboardUnit:
    """``event_id`` is None exactly when ``unit_kind`` is DAY (the whole ``et_date``)."""

    unit_kind: SkippedUnitKind
    et_date: str
    event_id: str | None
    reason: str

    @classmethod
    def game(cls, et_date: str, event_id: str, reason: str) -> SkippedScoreboardUnit:
        return cls(SkippedUnitKind.GAME, et_date, event_id, reason)

    @classmethod
    def pbp_event(cls, et_date: str, event_id: str, reason: str) -> SkippedScoreboardUnit:
        return cls(SkippedUnitKind.PBP_EVENT, et_date, event_id, reason)

    @classmethod
    def day(cls, et_date: str, reason: str) -> SkippedScoreboardUnit:
        return cls(SkippedUnitKind.DAY, et_date, None, reason)
