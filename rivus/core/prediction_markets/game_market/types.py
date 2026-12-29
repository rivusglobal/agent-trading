"""Small value types and enums of ``rivus.core.prediction_markets.game_market``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from rivus.core.infra.storage.json_value import JsonValue


class CoverageStep(StrEnum):
    """Resolve the universe, stage the declared objects, seed the gamestate, resolve the venue;
    ``RESULT`` is the whole run's tally over every step, as the job status reports it."""

    RESOLVE = "resolve"
    STAGE = "stage"
    GAMESTATE = "gamestate"
    VENUE = "venue"
    RESULT = "result"


class DailyBarsSource(StrEnum):
    """The scheduled ingestion source that keeps a league's game bars current."""

    SPORTS_GAME_BARS = "sports_game_bars"
    NBA_GAME_BARS = "nba_game_bars"


@dataclass(frozen=True)
class DailyBars:
    """A league's daily bar refresh. Every week inside ``[season_start, season_end]``
    (``(month, day)``, may wrap the year) holds games, so an empty one is a failure."""

    source: DailyBarsSource
    season_start: tuple[int, int]
    season_end: tuple[int, int]

    def in_season(self, start: date, end: date) -> bool:
        return all(self._holds((day.month, day.day)) for day in (start, end))

    def _holds(self, day: tuple[int, int]) -> bool:
        if self.season_start <= self.season_end:
            return self.season_start <= day <= self.season_end
        return day >= self.season_start or day <= self.season_end


class FetchFailureKind(StrEnum):
    """Resolve and backfill classify every failed fetch with this one enum."""

    UNAVAILABLE = "unavailable"
    # CONFIG_ERROR: refused URL or 3xx/4xx other than 429, systematic. INVALID_PAYLOAD: a 200 with
    # an unusable body, specific to that day or game.
    CONFIG_ERROR = "config_error"
    INVALID_PAYLOAD = "invalid_payload"


class GamestateParserKey(StrEnum):
    """A league is table-only to add only if it shares one of these parsers."""

    CBB_PLAYS = "cbb_plays"
    NBA_PLAYS = "nba_plays"
    NFL_SUMMARY = "nfl_summary"
    NHL_PLAYS = "nhl_plays"


class GammaDiscoveryMode(StrEnum):
    """How Gamma ``/events`` lists individual games for a league.

    ``PRIMARY_TAG`` pages by ``primaryTagId`` (spans past seasons for pro leagues).
    ``SERIES`` chunks by ``series_id`` (required when ``primaryTagId`` holds futures only).
    """

    PRIMARY_TAG = "primary_tag"
    SERIES = "series"


@dataclass(frozen=True)
class MoneylineTokens:
    """YES is the scoreboard home team's token and NO the away team's, picked by outcome label."""

    condition_id: str
    yes_token_id: str
    no_token_id: str
    home_label: str
    away_label: str


@dataclass(frozen=True)
class LiveGame:
    """``kickoff`` is Gamma's ``gameStartTime``; ``closed`` is the moneyline market's own flag."""

    slug: str
    instrument_id: str
    tokens: MoneylineTokens
    kickoff: datetime
    tick_size: Decimal
    neg_risk: bool
    closed: bool
    #: The moneyline's raw Gamma row: where its fee schedule is read from.
    gamma_market_row: Mapping[str, JsonValue]


class GameMarketType(StrEnum):
    """Market families a ``game_market`` filter can resolve for matched games."""

    MONEYLINE = "moneyline"
    SPREADS = "spreads"
    TOTALS = "totals"


class ScoreboardTeamNameKey(StrEnum):
    """The ESPN team field that equals the name Gamma lists a league's teams under.

    Gamma names NBA teams by nickname ("Hawks") and NFL teams by full name ("Atlanta Falcons").
    """

    DISPLAY_NAME = "displayName"
    SHORT_DISPLAY_NAME = "shortDisplayName"
