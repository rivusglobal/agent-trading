"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ExclusionReason(StrEnum):
    """Every dropped event carries one of these; nothing is dropped silently or guessed."""

    NOT_GAME_SLUG = "not_game_slug"
    NO_ESPN_EVENT = "no_espn_event"
    AMBIGUOUS = "ambiguous"
    # SO-13: dropped, not fatal. A matched game with no stored bars/gamestate after the ensure ran,
    # or one a missing ESPN scoreboard day could not be checked against.
    NO_BARS = "no_bars"
    ESPN_DAY_UNAVAILABLE = "espn_day_unavailable"
    # The ESPN day failed with a refused URL or a 4xx: a systematic request problem, not an outage.
    ESPN_CONFIG_ERROR = "espn_config_error"
    # The requirement matches TWO stored objects: the source is not trustworthy, which is not the
    # same as no object stored.
    AMBIGUOUS_SOURCE = "ambiguous_source"
    # SO-13: a Gamma ``/events`` entry with no string slug (it has no instrument id), or a slug
    # that two entries share (ambiguous, so both copies are dropped).
    GAMMA_EVENT_NO_SLUG = "gamma_event_no_slug"
    GAMMA_DUPLICATE_SLUG = "gamma_duplicate_slug"


@dataclass(frozen=True)
class ExcludedGame:
    slug: str
    reason: ExclusionReason


@dataclass(frozen=True)
class MatchedGame:
    slug: str
    espn_event_id: str
    home_name: str


@dataclass(frozen=True)
class GameMarketJoinResult:
    """``matched`` and ``excluded`` are each sorted by slug and together cover every Polymarket
    event
    that was joined; ESPN events left unmatched are not reported."""

    matched: tuple[MatchedGame, ...]
    excluded: tuple[ExcludedGame, ...]

    def excluded_count(self, reason: ExclusionReason) -> int:
        return sum(1 for game in self.excluded if game.reason is reason)
