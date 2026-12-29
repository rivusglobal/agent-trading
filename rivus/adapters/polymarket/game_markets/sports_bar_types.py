"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable


@dataclass(frozen=True)
class GamestateSeedSource:
    """Instruments starting with ``prefix`` serve ``fields`` through ``seed_game``.

    A feed's publication delay is already applied to the staged object (the parent shifted it);
    ``label`` names the family in the missing-field error.
    """

    prefix: str
    label: str
    fields: frozenset[str]
    seed_game: Callable[..., None]


class SportsBarDropReason(StrEnum):
    """Every named game that yields no bar object carries exactly one of these."""

    NOT_LISTED = "not_listed"
    NOT_GAME_SLUG = "not_game_slug"
    NO_ESPN_EVENT = "no_espn_event"
    AMBIGUOUS = "ambiguous"
    GAMMA_EVENT_NO_SLUG = "gamma_event_no_slug"
    GAMMA_DUPLICATE_SLUG = "gamma_duplicate_slug"
    SPEC_UNRESOLVED = "spec_unresolved"
    NOT_CLOSED = "not_closed"
    NO_WINNER_MARKET = "no_winner_market"
    OUTSIDE_FEED_HORIZON = "outside_feed_horizon"
    ESPN_DAY_UNAVAILABLE = "espn_day_unavailable"
    ESPN_CONFIG_ERROR = "espn_config_error"
    AMBIGUOUS_SOURCE = "ambiguous_source"
    NO_BARS = "no_bars"
    ZERO_BARS = "zero_bars"
    CONFLICTING_OBJECT = "conflicting_object"
    # Gamestate producer: the ESPN summary is not a finished game yet, lists no play
    # yet, or the summary is malformed (a field the parser refuses, e.g. a wallclock
    # that steps back more than the skew bound).
    NOT_FINAL = "not_final"
    NO_PLAYS = "no_plays"
    MALFORMED_SUMMARY = "malformed_summary"


@dataclass(frozen=True)
class SportsBarDrop:
    slug: str
    reason: SportsBarDropReason
    detail: str


@dataclass(frozen=True)
class SportsBarIngestResult:
    produced_slugs: tuple[str, ...]
    bars: int
    dropped: tuple[SportsBarDrop, ...]


@dataclass(frozen=True)
class SportsBarPlan:
    """``object_prefix`` is the durable-store key prefix; the object is
    ``<object_prefix><first UTC day>_<last UTC day>.parquet`` (the days are the bars' own)."""

    slug: str
    instrument_id: str
    frequency: str
    object_prefix: str
