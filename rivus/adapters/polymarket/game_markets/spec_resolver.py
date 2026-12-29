"""A matched game's Polymarket moneyline as a ``PredictionContractSpec``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta

from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.moneyline_fields import (
    moneyline_flag,
    moneyline_text,
    moneyline_tick,
    moneyline_utc,
)
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import (
    moneyline_market,
    read_moneyline_tokens,
)
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    read_polymarket_only_tokens,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    GAME_MARKET_MAX_RESOLUTION_LAG,
    GAME_MARKET_MAX_SLUG_KICKOFF_DAYS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import MoneylineTokens
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

_SLUG_DATE_CHARS = len("YYYY-MM-DD")


def parse_game_market_spec(
    league: LeagueSpec, slug: str, home_name: str, event: Mapping[str, JsonValue]
) -> PredictionContractSpec:
    """Parse one already-fetched Gamma event into a closed game-market spec."""
    tokens = read_moneyline_tokens(event, home_name, slug)
    return build_closed_game_spec(league, slug, event, tokens)


def resolve_game_market_spec(
    league: LeagueSpec, slug: str, home_name: str, get_json: JsonGet
) -> PredictionContractSpec:
    """The resolved game's moneyline: YES is the ESPN home team's token, NO the away team's.

    ``home_name`` is the ESPN home team's displayName. The Gamma team with that ``name`` gives
    its ``alias``, the label of its outcome in the moneyline market, so the home token is picked
    by label and never by outcome position; the other Gamma team's alias must be the other
    outcome. The market is found by exact ``sportsMarketType``. ``expiry`` is Gamma's
    ``closedTime`` (no payout vector is checked; settlement needs the venue-resolution record).
    Raises ``GameMarketFetchError`` for anything missing, repeated, malformed or
    unresolved (a game that has not closed has no resolution time and no backtest window).
    """
    return parse_game_market_spec(league, slug, home_name, fetch_gamma_event(slug, get_json))


def parse_venue_only_game_market_spec(
    league: VenueOnlyLeagueSpec, slug: str, event: Mapping[str, JsonValue]
) -> PredictionContractSpec:
    """Parse one already-fetched venue-only Gamma event into a closed game-market spec."""
    tokens = read_polymarket_only_tokens(event, slug)
    return build_closed_game_spec(league, slug, event, tokens)


def resolve_venue_only_game_market_spec(
    league: VenueOnlyLeagueSpec, slug: str, get_json: JsonGet
) -> PredictionContractSpec:
    """The resolved venue-only game's moneyline from Gamma alone (no ESPN scoreboard join).

    YES is the player Gamma marks ``ordering == 'home'`` (via :func:`read_polymarket_only_tokens`).
    Applies the same closed-market, kickoff and resolution-lag guards as
    :func:`resolve_game_market_spec`.
    """
    return parse_venue_only_game_market_spec(league, slug, fetch_gamma_event(slug, get_json))


def build_closed_game_spec(
    league: LeagueSpec | VenueOnlyLeagueSpec,
    slug: str,
    event: Mapping[str, JsonValue],
    tokens: MoneylineTokens,
) -> PredictionContractSpec:
    market = moneyline_market(event, slug)
    if not moneyline_flag(market, "closed", slug):
        raise GameMarketFetchError(
            f"{slug!r}: moneyline market is not closed (game unresolved)", check="not_closed"
        )
    kickoff = moneyline_utc(market, "gameStartTime", slug)
    # The slug date is the Eastern or UTC game day, so the UTC kickoff date is within a day of it.
    if abs((kickoff.date() - _slug_day(slug)).days) > GAME_MARKET_MAX_SLUG_KICKOFF_DAYS:
        raise GameMarketFetchError(
            f"{slug!r}: kickoff is not within {GAME_MARKET_MAX_SLUG_KICKOFF_DAYS} day "
            f"of the slug date",
            check="kickoff_vs_slug",
        )
    resolved_at = moneyline_utc(market, "closedTime", slug)
    # A difference of two aware datetimes cannot overflow, unlike ``kickoff + lag``.
    if not timedelta(0) < resolved_at - kickoff <= GAME_MARKET_MAX_RESOLUTION_LAG:
        raise GameMarketFetchError(
            f"{slug!r}: closedTime is not within {GAME_MARKET_MAX_RESOLUTION_LAG} after kickoff",
            check="closed_time_lag",
        )
    return PredictionContractSpec(
        instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
        venue=POLYMARKET_VENUE_ID,
        condition_id=tokens.condition_id,
        yes_token_id=tokens.yes_token_id,
        no_token_id=tokens.no_token_id,
        underlying=league.code.upper(),
        strike_usd=None,
        expiry=resolved_at,
        contract_subtype=PredictionContractSubtype.GAME_MARKET,
        market_start=_before(kickoff, league, slug),
        question=moneyline_text(market, "question", slug),
        slug=slug,
        outcome_labels=(tokens.home_label, tokens.away_label),
        tick_size=moneyline_tick(market, slug),
        neg_risk=moneyline_flag(market, "negRisk", slug),
    )


def _slug_day(slug: str) -> date:
    try:
        return date.fromisoformat(slug[-_SLUG_DATE_CHARS:])
    except ValueError:
        raise GameMarketFetchError(
            f"{slug!r}: does not end in -YYYY-MM-DD", check="slug_date"
        ) from None


def _before(kickoff: datetime, league: LeagueSpec | VenueOnlyLeagueSpec, slug: str) -> datetime:
    try:
        return kickoff - league.pre_game_window
    except OverflowError:
        raise GameMarketFetchError(
            f"{slug!r}: kickoff is too early to pad", check="kickoff_pad"
        ) from None
