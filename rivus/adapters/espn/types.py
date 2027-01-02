"""Small value types and enums of ``rivus.adapters.espn``.

The ``Espn*`` TypedDicts name the fields of ESPN's public scoreboard and summary JSON that this
package reads; ESPN sends more.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TypedDict


class EspnTeamRef(TypedDict, total=False):
    id: str
    abbreviation: str


class EspnCompetitor(TypedDict, total=False):
    homeAway: str
    score: str | int | None
    team: EspnTeamRef


class EspnStatusType(TypedDict, total=False):
    name: str
    state: str
    completed: bool


class EspnStatus(TypedDict, total=False):
    type: EspnStatusType


class EspnCompetitionType(TypedDict, total=False):
    abbreviation: str


class EspnNote(TypedDict, total=False):
    type: str
    headline: str


class EspnCompetition(TypedDict, total=False):
    id: str
    date: str
    type: EspnCompetitionType
    notes: list[EspnNote]
    status: EspnStatus
    competitors: list[EspnCompetitor]


class EspnSeason(TypedDict, total=False):
    type: int
    year: int


class EspnEvent(TypedDict, total=False):
    id: str
    date: str
    status: EspnStatus
    season: EspnSeason
    competitions: list[EspnCompetition]


class EspnScoreboard(TypedDict, total=False):
    events: list[EspnEvent]


class EspnPlayType(TypedDict, total=False):
    id: str
    text: str
    abbreviation: str
    penaltyMinutes: str | int
    penaltyType: str


class EspnPlayStrength(TypedDict, total=False):
    id: str
    text: str
    abbreviation: str


class EspnPlayPeriod(TypedDict, total=False):
    number: int


class EspnPlayClock(TypedDict, total=False):
    displayValue: str


class EspnAthlete(TypedDict, total=False):
    id: str


class EspnParticipant(TypedDict, total=False):
    athlete: EspnAthlete


class EspnPlayState(TypedDict, total=False):
    down: int
    distance: int
    yardLine: int
    yardsToEndzone: int
    team: EspnTeamRef
    possessionText: str
    downDistanceText: str


class EspnPlay(TypedDict, total=False):
    id: str
    sequenceNumber: str
    type: EspnPlayType
    period: EspnPlayPeriod
    clock: EspnPlayClock
    text: str
    scoringPlay: bool
    shootingPlay: bool
    scoreValue: int
    pointsAttempted: int
    homeScore: int
    awayScore: int
    wallclock: str
    team: EspnTeamRef
    participants: list[EspnParticipant]
    start: EspnPlayState
    end: EspnPlayState
    isTurnover: bool
    isPenalty: bool
    strength: EspnPlayStrength


class EspnBoxscoreAthleteEntry(TypedDict, total=False):
    athlete: EspnAthlete
    starter: bool
    didNotPlay: bool
    stats: list[str]


class EspnBoxscoreStatGroup(TypedDict, total=False):
    keys: list[str]
    athletes: list[EspnBoxscoreAthleteEntry]


class EspnBoxscoreTeamPlayers(TypedDict, total=False):
    team: EspnTeamRef
    statistics: list[EspnBoxscoreStatGroup]


class EspnBoxscore(TypedDict, total=False):
    players: list[EspnBoxscoreTeamPlayers]


class EspnDrive(TypedDict, total=False):
    team: EspnTeamRef
    plays: list[EspnPlay]


class EspnHeader(TypedDict, total=False):
    id: str
    season: EspnSeason
    competitions: list[EspnCompetition]


class EspnSummary(TypedDict, total=False):
    """NBA/NHL summaries carry ``plays``; NFL summaries carry ``drives``."""

    header: EspnHeader
    boxscore: EspnBoxscore
    plays: list[EspnPlay]
    drives: dict[str, EspnDrive | list[EspnDrive]]


class NbaFeedTeam(TypedDict):
    teamTricode: str


class NbaFeedGame(TypedDict):
    """One NBA game in the live feed's shape (the key names of the NBA scoreboard feed)."""

    gameId: str
    espnEventId: str
    gameType: str
    gameDateEst: str
    homeTeam: NbaFeedTeam
    awayTeam: NbaFeedTeam
    gameStatus: int
    homeScore: int | None
    awayScore: int | None
    tipoffUtc: str


@dataclass(frozen=True)
class ParsedScoreboardEvent:
    """Exactly one of ``games`` (one game) or ``drop_reason`` (non-empty) is set."""

    games: tuple[NbaFeedGame, ...]
    drop_reason: str

    @classmethod
    def game(cls, game: NbaFeedGame) -> ParsedScoreboardEvent:
        return cls((game,), "")

    @classmethod
    def dropped(cls, reason: str) -> ParsedScoreboardEvent:
        return cls((), reason)


@dataclass(frozen=True)
class EspnPlayRow:
    """State after one play. ``ended`` is set only on the final row of a completed game."""

    sequence: int
    wallclock: datetime
    home_score: int
    away_score: int
    period: int
    period_seconds_remaining: int
    ended: bool
    down: int | None = None
    distance: int | None = None
    yard_line: int | None = None
    yards_to_endzone: int | None = None
    home_possession: bool | None = None
    is_turnover: bool | None = None
    home_skaters: int | None = None
    away_skaters: int | None = None
    is_empty_net: bool | None = None
    home_fgm: int | None = None
    away_fgm: int | None = None
    home_fga: int | None = None
    away_fga: int | None = None
    home_fg_pct: float | None = None
    away_fg_pct: float | None = None
    home_3pm: int | None = None
    away_3pm: int | None = None
    home_3pa: int | None = None
    away_3pa: int | None = None
    home_ftm: int | None = None
    away_ftm: int | None = None
    home_fta: int | None = None
    away_fta: int | None = None
    home_ft_pct: float | None = None
    away_ft_pct: float | None = None
    home_oreb: int | None = None
    away_oreb: int | None = None
    home_dreb: int | None = None
    away_dreb: int | None = None
    home_reb: int | None = None
    away_reb: int | None = None
    home_tov: int | None = None
    away_tov: int | None = None
    home_ast: int | None = None
    away_ast: int | None = None


class EspnCoreOddsProvider(TypedDict, total=False):
    id: str
    name: str
    priority: int


class EspnCoreOddsValue(TypedDict, total=False):
    value: float
    decimal: float
    american: str | int | float
    alternateDisplayValue: str
    displayValue: str


class EspnCoreOddsTeamPeriod(TypedDict, total=False):
    favorite: bool
    pointSpread: EspnCoreOddsValue
    spread: EspnCoreOddsValue
    moneyLine: EspnCoreOddsValue


class EspnCoreOddsTeam(TypedDict, total=False):
    favorite: bool
    underdog: bool
    moneyLine: int | float | str
    spreadOdds: float
    open: EspnCoreOddsTeamPeriod
    close: EspnCoreOddsTeamPeriod
    current: EspnCoreOddsTeamPeriod


class EspnCoreOddsTotalPeriod(TypedDict, total=False):
    over: EspnCoreOddsValue
    under: EspnCoreOddsValue
    total: EspnCoreOddsValue


class EspnCoreOddsItem(TypedDict, total=False):
    provider: EspnCoreOddsProvider
    details: str
    spread: float
    overUnder: float
    homeTeamOdds: EspnCoreOddsTeam
    awayTeamOdds: EspnCoreOddsTeam
    open: EspnCoreOddsTotalPeriod
    close: EspnCoreOddsTotalPeriod
    current: EspnCoreOddsTotalPeriod


class EspnCoreOddsPayload(TypedDict, total=False):
    count: int
    items: list[EspnCoreOddsItem]
