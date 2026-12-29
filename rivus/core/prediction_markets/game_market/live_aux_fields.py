"""Core contract for inline-delivered live auxiliary fields on rolling game-market universes.

Pure domain module (zero adapter imports): declares the closed set of external fields that live
game-market auxiliary feeds deliver inline into the engine's private ``event_root``, the helper
that computes the eligible subset for a run config, and the immutable ``TrackedLiveGame``
snapshot shared from the game-market price feed to its auxiliary feeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Protocol

from rivus.core.contracts.exchange import declares_game_market
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    PredictionUniverseKind,
    declared_kind,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

# Closed set of Kalshi sports-odds field names (cross-checked against adapter constants in tests).
GAME_MARKET_INLINE_LIVE_KALSHI_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "kalshi_home_mid",
        "kalshi_home_bid",
        "kalshi_home_ask",
        "kalshi_home_volume",
        "kalshi_home_open_interest",
        "kalshi_pregame_t30m_home_prob",
        "kalshi_pregame_t10m_home_prob",
        "kalshi_pregame_t2m_home_prob",
    }
)

# Closed set of external pre-game/closing odds field names (cross-checked in tests).
GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "espn_odds_open_home_spread",
        "espn_odds_open_total",
        "espn_odds_open_home_moneyline",
        "espn_odds_open_away_moneyline",
        "espn_odds_open_home_implied_prob",
        "espn_odds_close_home_spread",
        "espn_odds_close_total",
        "espn_odds_close_home_moneyline",
        "espn_odds_close_away_moneyline",
        "espn_odds_close_home_implied_prob",
    }
)

GAME_MARKET_INLINE_LIVE_EXTERNAL_FIELDS: Final[frozenset[str]] = (
    GAME_MARKET_INLINE_LIVE_KALSHI_FIELDS | GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_FIELDS
)

# Leagues with an inline live external odds producer (scoreboard-joined leagues only).
GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_LEAGUES: Final[frozenset[str]] = frozenset(LEAGUE_BY_CODE)

# Leagues with an inline live Kalshi sports odds matcher (ESPN-joined leagues + ATP/WTA singles).
# Unsupported venue-only leagues (such as cwbb) stay absent and fail closed.
GAME_MARKET_INLINE_LIVE_KALSHI_LEAGUES: Final[frozenset[str]] = frozenset(
    LEAGUE_BY_CODE
) | frozenset({"atp", "wta"})


class GameMarketInlineLiveConfig(Protocol):
    """Minimal config shape needed to compute inline-live game-market external fields."""

    @property
    def mode(self) -> str: ...

    @property
    def prediction_universes(self) -> Sequence[object]: ...

    @property
    def required_fields(self) -> Sequence[str] | None: ...

    @property
    def instruments(self) -> Sequence[str]: ...


@dataclass(frozen=True)
class TrackedLiveGame:
    """Read-only snapshot of one admitted live game shared by the price client to aux clients."""

    instrument_id: str
    slug: str
    league: LeagueSpec | VenueOnlyLeagueSpec
    kickoff_utc: datetime
    provider_event_id: str | None = None
    home_name: str = ""
    away_name: str = ""
    home_school: str = ""
    away_school: str = ""
    provider_state: str | None = None

    def __post_init__(self) -> None:
        if self.kickoff_utc.tzinfo is None or self.kickoff_utc.utcoffset() != timedelta(0):
            raise ValueError(
                f"TrackedLiveGame.kickoff_utc must be tz-aware UTC, got {self.kickoff_utc!r}"
            )


def _declared_game_market_leagues(prediction_universes: Sequence[object]) -> frozenset[str] | None:
    """Return all declared game-market league codes, or ``None`` if any entry is invalid/mixed."""
    leagues: set[str] = set()
    for filt in prediction_universes:
        if declared_kind(filt) is not PredictionUniverseKind.GAME_MARKET:
            return None
        if not isinstance(filt, Mapping):
            return None
        raw_league = filt.get("league")
        if not isinstance(raw_league, str):
            return None
        code = raw_league.strip().lower()
        if not code:
            return None
        leagues.add(code)
    return frozenset(leagues) if leagues else None


def game_market_inline_live_external_fields(config: GameMarketInlineLiveConfig) -> frozenset[str]:
    """Return the declared external fields delivered inline by live game-market aux feeds.

    Fails closed (returns ``frozenset()``) unless:
    - ``declares_game_market(config.mode, config.prediction_universes)`` is True,
    - ``config.instruments`` is empty (pure rolling game-market universe),
    - every entry in ``config.prediction_universes`` is a ``game_market`` filter with a valid
      league code, and
    - every declared league supports the corresponding inline-live field family (unsupported or
      venue-only leagues like ``cwbb`` receive no exemption).
    """
    if not declares_game_market(config.mode, config.prediction_universes):
        return frozenset()
    if config.instruments:
        return frozenset()
    required = config.required_fields
    if not required:
        return frozenset()
    leagues = _declared_game_market_leagues(config.prediction_universes)
    if leagues is None:
        return frozenset()
    supported: set[str] = set()
    if leagues <= GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_LEAGUES:
        supported |= GAME_MARKET_INLINE_LIVE_EXTERNAL_ODDS_FIELDS
    if leagues <= GAME_MARKET_INLINE_LIVE_KALSHI_LEAGUES:
        supported |= GAME_MARKET_INLINE_LIVE_KALSHI_FIELDS
    if not supported:
        return frozenset()
    return frozenset(required) & supported
