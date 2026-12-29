"""Typed domain models for nflverse weekly NFL injury ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from rivus.adapters.nflverse.constant import (
    NFLVERSE_STATUS_DOUBTFUL,
    NFLVERSE_STATUS_OUT,
    NFLVERSE_STATUS_QUESTIONABLE,
)


class NflverseReportStatus(StrEnum):
    """Normalized nflverse ``report_status`` category."""

    OUT = NFLVERSE_STATUS_OUT
    DOUBTFUL = NFLVERSE_STATUS_DOUBTFUL
    QUESTIONABLE = NFLVERSE_STATUS_QUESTIONABLE
    NOTE = "Note"
    NONE = ""
    OTHER = "other"

    @classmethod
    def from_raw(cls, raw: str) -> NflverseReportStatus:
        """Normalize raw CSV ``report_status`` text."""
        cleaned = raw.strip()
        for member in (cls.OUT, cls.DOUBTFUL, cls.QUESTIONABLE, cls.NOTE, cls.NONE):
            if member.value == cleaned:
                return member
        return cls.OTHER


class NflverseGameType(StrEnum):
    """Normalized nflverse ``game_type`` segment."""

    REG = "REG"
    WC = "WC"
    DIV = "DIV"
    CON = "CON"
    SB = "SB"
    OTHER = "other"

    @classmethod
    def from_raw(cls, raw: str) -> NflverseGameType:
        """Normalize raw CSV ``game_type`` text."""
        cleaned = raw.strip().upper()
        for member in (cls.REG, cls.WC, cls.DIV, cls.CON, cls.SB):
            if member.value == cleaned:
                return member
        return cls.OTHER


@dataclass(frozen=True)
class NflverseInjuryRow:
    """One parsed row from an nflverse ``injuries_<season>.csv`` release file."""

    season: int
    game_type: NflverseGameType
    team: str
    week: int
    player_key: str
    position: str
    report_status: NflverseReportStatus
    practice_status: str
    date_modified: datetime | None


@dataclass(frozen=True)
class NflverseTeamCounts:
    """Pre-kickoff injury report counts for one NFL team and game week."""

    qb_out: int
    qb_questionable: int
    ol_out: int
    skill_out: int
    def_out: int
    total_out: int
    total_doubtful: int
    total_questionable: int


@dataclass(frozen=True)
class NflverseInjuryTarget:
    """One Polymarket NFL game-market target linked to its ESPN schedule metadata."""

    instrument_id: str
    slug: str
    espn_event_id: str
    away_team: str
    home_team: str
    kickoff_utc: datetime
    season_year: int | None
    season_type: int | None
    week: int | None
