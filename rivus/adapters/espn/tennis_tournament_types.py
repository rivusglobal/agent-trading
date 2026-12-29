"""Value types of the Gamma-title tennis tournament table."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

STANDARD_FINAL_SET_TIEBREAK_POINTS = 7


class UnmappedTennisTournamentError(ValueError):
    """A Gamma title whose tournament is not in the tournament table."""


class TennisTier(IntEnum):
    SLAM = 1
    MASTERS_1000 = 2
    TOUR_500 = 3
    TOUR_250 = 4
    TOUR_FINALS = 5
    CHALLENGER = 6
    JUNIORS = 7
    EXHIBITION = 8


class TennisSurface(IntEnum):
    HARD = 1
    CLAY = 2
    GRASS = 3


@dataclass(frozen=True)
class TournamentRow:
    tour: str
    name: str
    tier: TennisTier
    surface: TennisSurface | None
    indoor: bool | None
    best_of_five: bool = False
    final_set_tiebreak_points: int | None = STANDARD_FINAL_SET_TIEBREAK_POINTS


@dataclass(frozen=True)
class TournamentInfo:
    tier: TennisTier
    surface: TennisSurface | None
    indoor: bool | None
    qualifying: bool
    best_of: int
    final_set_tiebreak_points: int | None
    is_wta_125: bool
