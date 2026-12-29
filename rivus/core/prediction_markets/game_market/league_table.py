"""The single league table: the only place a league is named.

Add a row only with facts verified against the venue's ``/sports`` listing and the scoreboard.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import (
    DailyBars,
    DailyBarsSource,
    GamestateParserKey,
    GammaDiscoveryMode,
    ScoreboardTeamNameKey,
)
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec


class UnknownLeagueError(ValueError):
    """Raised instead of guessing a league: a league exists only as a ``LEAGUE_SPECS`` row."""


# The same pre-game window for every row until the S3 measurement says otherwise; NBA's value only
# takes effect once S7 moves NBA onto this table (its own producer sets its window until then).
_PRE_GAME_WINDOW: Final[timedelta] = timedelta(hours=3)

# NBA bars are 15 s (config.py); the other leagues use 1 m. NFL
# keeps ``Frequency.M_5`` in ``read_only_bar_frequencies`` so stored 5m data stays readable; new
# ingestion and ensure produce 1m only.
LEAGUE_SPECS: Final[tuple[LeagueSpec, ...]] = (
    LeagueSpec(
        "cbb",
        "basketball",
        "mens-college-basketball",
        ScoreboardTeamNameKey.DISPLAY_NAME,
        GamestateParserKey.CBB_PLAYS,
        Frequency.M_1,
        _PRE_GAME_WINDOW,
        184,  # most games on one slug date
        scoreboard_query_params=(("groups", "50"), ("limit", "500")),
        gamma_discovery_mode=GammaDiscoveryMode.SERIES,
        daily_bars=DailyBars(DailyBarsSource.SPORTS_GAME_BARS, (11, 5), (3, 31)),
    ),
    LeagueSpec(
        "nba",
        "basketball",
        "nba",
        ScoreboardTeamNameKey.SHORT_DISPLAY_NAME,
        GamestateParserKey.NBA_PLAYS,
        Frequency.S_15,
        _PRE_GAME_WINDOW,
        15,  # 30 teams
        daily_bars=DailyBars(DailyBarsSource.NBA_GAME_BARS, (10, 23), (5, 31)),
    ),
    LeagueSpec(
        "nfl",
        "football",
        "nfl",
        ScoreboardTeamNameKey.DISPLAY_NAME,
        GamestateParserKey.NFL_SUMMARY,
        Frequency.M_1,
        _PRE_GAME_WINDOW,
        16,  # 32 teams
        read_only_bar_frequencies=(Frequency.M_5,),
        daily_bars=DailyBars(DailyBarsSource.SPORTS_GAME_BARS, (9, 12), (1, 31)),
    ),
    LeagueSpec(
        "nhl",
        "hockey",
        "nhl",
        ScoreboardTeamNameKey.SHORT_DISPLAY_NAME,
        GamestateParserKey.NHL_PLAYS,
        Frequency.M_1,
        _PRE_GAME_WINDOW,
        16,  # 32 teams
        daily_bars=DailyBars(DailyBarsSource.SPORTS_GAME_BARS, (10, 10), (5, 31)),
    ),
)

LEAGUE_BY_CODE: Final[dict[str, LeagueSpec]] = {spec.code: spec for spec in LEAGUE_SPECS}

if len(LEAGUE_BY_CODE) != len(LEAGUE_SPECS):
    raise ValueError("LEAGUE_SPECS has a duplicate league code")

# Leagues tracked from the prediction venue alone (no scoreboard join, no game state); singles only:
# Gamma lists
# doubles under their own series (``atp-doubles``), which have no row. ``max_games_per_day``: the
# most events Gamma lists for one slug date. cwbb (series 10471) lists the away team first (the
# home team is the second moneyline outcome).
VENUE_ONLY_LEAGUE_SPECS: Final[tuple[VenueOnlyLeagueSpec, ...]] = (
    VenueOnlyLeagueSpec(
        "atp",
        Frequency.M_1,
        _PRE_GAME_WINDOW,
        100,
        daily_bars=DailyBars(DailyBarsSource.SPORTS_GAME_BARS, (1, 8), (11, 15)),
    ),
    VenueOnlyLeagueSpec(
        "wta",
        Frequency.M_1,
        _PRE_GAME_WINDOW,
        50,
        daily_bars=DailyBars(DailyBarsSource.SPORTS_GAME_BARS, (1, 8), (10, 31)),
    ),
    VenueOnlyLeagueSpec("cwbb", Frequency.M_1, _PRE_GAME_WINDOW, 159),
)

VENUE_ONLY_LEAGUE_BY_CODE: Final[dict[str, VenueOnlyLeagueSpec]] = {
    spec.code: spec for spec in VENUE_ONLY_LEAGUE_SPECS
}

if len(VENUE_ONLY_LEAGUE_BY_CODE) != len(VENUE_ONLY_LEAGUE_SPECS) or (
    VENUE_ONLY_LEAGUE_BY_CODE.keys() & LEAGUE_BY_CODE.keys()
):
    raise ValueError("a league code is listed twice across the league tables")


def daily_bars_league_codes(source: DailyBarsSource) -> tuple[str, ...]:
    """The leagues ``source`` refreshes every day, sorted."""
    specs: tuple[LeagueSpec | VenueOnlyLeagueSpec, ...] = (*LEAGUE_SPECS, *VENUE_ONLY_LEAGUE_SPECS)
    return tuple(
        sorted(
            spec.code
            for spec in specs
            if spec.daily_bars is not None and spec.daily_bars.source is source
        )
    )


def venue_only_league_spec(code: str) -> VenueOnlyLeagueSpec:
    """The venue-only row for ``code``; an unlisted code raises (no default row)."""
    try:
        return VENUE_ONLY_LEAGUE_BY_CODE[code]
    except KeyError:
        raise UnknownLeagueError(
            f"no venue-only league row for {code!r}; known: {sorted(VENUE_ONLY_LEAGUE_BY_CODE)}"
        ) from None


def league_spec(code: str) -> LeagueSpec:
    """The row for ``code``; an unlisted league raises (no default row)."""
    try:
        return LEAGUE_BY_CODE[code]
    except KeyError:
        raise UnknownLeagueError(
            f"no league row for {code!r}; known: {sorted(LEAGUE_BY_CODE)}"
        ) from None


def any_league_spec(code: str) -> LeagueSpec | VenueOnlyLeagueSpec:
    """The row for ``code`` across both ESPN-joined and venue-only league tables."""
    if code in LEAGUE_BY_CODE:
        return LEAGUE_BY_CODE[code]
    if code in VENUE_ONLY_LEAGUE_BY_CODE:
        return VENUE_ONLY_LEAGUE_BY_CODE[code]
    known = sorted((*LEAGUE_BY_CODE, *VENUE_ONLY_LEAGUE_BY_CODE))
    raise UnknownLeagueError(f"no league row for {code!r}; known: {known}")
