"""Small value types and enums of ``rivus.adapters.espn.market_data``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from rivus.core.prediction_markets.data.pbp_event_class import PbpEventClass
from rivus.core.prediction_markets.game_market.types import FetchFailureKind


@dataclass(frozen=True)
class EspnDayFailure:
    """``description`` is typed (kind, exception class, HTTP status), never the exception text."""

    day: date
    kind: FetchFailureKind
    description: str


@dataclass(frozen=True)
class EspnGame:
    """``scoreboard_day`` is the ``dates=`` day the event was listed under, not its kickoff date."""

    event_id: str
    scoreboard_day: date
    team_names: frozenset[str]
    home_name: str  # the ``homeAway == "home"`` competitor's displayName; one of ``team_names``


@dataclass(frozen=True)
class EspnPbpPlay:
    """An ESPN play: period, game clock (whole seconds remaining), class, running score and
    the play's real UTC wallclock at one-second resolution."""

    period: int
    clock_seconds: int
    event_class: PbpEventClass
    home_score: int
    away_score: int
    real_time: datetime


@dataclass(frozen=True)
class EspnScheduledGame:
    """``home``/``away`` are NBA tricodes (ESPN's abbreviations mapped); ``tip_utc`` is aware."""

    event_id: str
    home: str
    away: str
    tip_utc: datetime
