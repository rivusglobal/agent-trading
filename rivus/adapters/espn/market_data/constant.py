"""ESPN play-by-play feed constants: endpoints, politeness limits, real-time sources and reasons."""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

from rivus.core.prediction_markets.data.pbp_event_class import PbpEventClass


class NbaRealTimeUnavailableReason(StrEnum):
    """Why a game has no real event times (written beside the cache; the producer refuses it)."""

    NO_ESPN_EVENT = "no_espn_event"
    ESPN_SUMMARY_MISSING = "espn_summary_missing"
    ESPN_PLAYS_WITHOUT_WALLCLOCK = "espn_plays_without_wallclock"
    JOIN_TOO_WEAK = "join_too_weak"
    ESPN_LIST_ENDS_EARLY = "espn_list_ends_early"
    INVALID_ESPN_EVENT_ID = "invalid_espn_event_id"


class RealTimeSource(StrEnum):
    """Where a cached event's real time came from."""

    ESPN_HISTORICAL = "espn_historical"
    ESPN_HISTORICAL_DAY_LATE_REPAIRED = "espn_historical_day_late_repaired"
    ESPN_LIVE = "espn_live"
    # The whole row (not only its time) was built from ESPN's own play list by the forward
    # exporter: no NBA stats row is behind it (see ``espn_only_pbp``).
    ESPN_ONLY = "espn_only"


# ESPN's public site API: the one source of second-resolution real event times for historical
# games (cdn.nba.com answers 403 Access Denied and stats.nba.com times out from this host).
ESPN_NBA_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


ESPN_NBA_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"


ESPN_USER_AGENT = "Mozilla/5.0"


# ESPN event ids are decimal numbers (about 9 digits). The id comes from a remote payload and names
# a cache file, so only bounded ASCII digits are ever accepted.
ESPN_EVENT_ID_MAX_DIGITS = 20


# Politeness toward ESPN: one worker, at least this long between requests, exponential backoff
# on a failed request, and stop (raise) after this many consecutive 403/429 answers.
ESPN_MIN_REQUEST_INTERVAL_SECONDS = 0.8


ESPN_REQUEST_TIMEOUT_SECONDS = 30


ESPN_MAX_ATTEMPTS = 5


ESPN_BACKOFF_BASE_SECONDS = 5


ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES = 3


# Largest wallclock gap (either direction) between two consecutive plays of one exported game.
# A real game's longest pause is halftime (~15-20 min); ESPN dates some nights' plays after
# 00:00 UTC a day late, a 24 h jump that a first-play date check cannot see.
ESPN_MAX_PLAY_WALLCLOCK_GAP_SECONDS = 3 * 60 * 60


# ESPN team abbreviations that differ from the NBA tricodes of the cached schedule.
ESPN_TO_NBA_TRICODE: dict[str, str] = {
    "GS": "GSW",
    "SA": "SAS",
    "NO": "NOP",
    "NY": "NYK",
    "UTAH": "UTA",
    "WSH": "WAS",
}


# ESPN play type that closes a game's play list.
ESPN_END_GAME_TYPE_TEXT = "End Game"


class CaptureReason(StrEnum):
    """Why a component is not CAPTURED (stable string values, written to the status record)."""

    NOT_YET_DUE = "not_yet_due"
    POLLING = "polling"
    NO_ESPN_EVENT = "no_espn_event"
    NEVER_POLLED = "never_polled"
    END_GAME_NOT_SEEN = "end_game_not_seen"
    LATE_FIRST_SEEN = "late_first_seen"
    PLAY_WITHOUT_WALLCLOCK = "play_without_wallclock"
    PLAY_WITHOUT_TEXT = "play_without_text"
    PLAYS_REMOVED = "plays_removed"
    TAPE_WINDOW_TRUNCATED = "tape_window_truncated"
    POLL_GAP = "poll_gap"
    MARKET_UNRESOLVED = "market_unresolved"
    FETCH_FAILED = "fetch_failed"
    EMPTY_HISTORY = "empty_history"


# NBA EVENTMSGTYPE written for each ESPN play class by the ESPN-only PBP export (the codes the
# cached schema, the parser and the quality validator read; 0 = every other play: timeouts, replays,
# stoppages, ejections and ESPN's End Game marker; the NBA feed codes some of those 9, 11 and 18,
# which nothing downstream reads).
ESPN_ONLY_EVENT_TYPES: Mapping[PbpEventClass, int] = MappingProxyType(
    {
        PbpEventClass.FG_MADE: 1,
        PbpEventClass.FG_MISSED: 2,
        PbpEventClass.FT_MADE: 3,
        PbpEventClass.FT_MISSED: 3,
        PbpEventClass.REBOUND: 4,
        PbpEventClass.TURNOVER: 5,
        PbpEventClass.FOUL: 6,
        PbpEventClass.VIOLATION: 7,
        PbpEventClass.SUBSTITUTION: 8,
        PbpEventClass.JUMP_BALL: 10,
        PbpEventClass.PERIOD_END: 13,
        PbpEventClass.GAME_END: 0,
        PbpEventClass.OTHER: 0,
    }
)


FORWARD_EXPORT_ESPN_DIR = "espn_cache"
