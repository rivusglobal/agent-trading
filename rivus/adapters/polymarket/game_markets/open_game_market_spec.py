"""Identity of a still-open ``polymarket_sports:<slug>`` game a paper engine holds."""

from __future__ import annotations

from datetime import date

from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_live_game import read_live_game
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    fetch_polymarket_only_game,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_MAX_RESOLUTION_LAG
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import game_slug, league_of_slug
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

_SLUG_DATE_CHARS = len("YYYY-MM-DD")


def open_game_market_spec(
    instrument_id: str, get_json: JsonGet = bounded_json_get
) -> PredictionContractSpec:
    """The held game's moneyline identity: YES is the ESPN home team's token, NO the away team's.

    The realtime twin of ``resolve_game_market_spec``: same home-team join (``join_game_window``)
    and moneyline read (``read_live_game``), but the market may still be open; a Polymarket-only
    league (tennis) is read from its Gamma event alone. ``expiry`` is a
    nominal kickoff + ``GAME_MARKET_MAX_RESOLUTION_LAG`` used only as the stuck-settlement alert
    age; settlement time comes from the venue resolution's own ``resolved_at``. Raises
    ``GameMarketFetchError`` when the game cannot be joined or read; the caller retries.
    """
    slug = game_slug(instrument_id)
    league = league_of_slug(slug)
    if isinstance(league, VenueOnlyLeagueSpec):
        game = fetch_polymarket_only_game(slug, league, get_json)
    else:
        day = date.fromisoformat(slug[-_SLUG_DATE_CHARS:])
        matches, _ = join_game_window(league, day, day, get_json)
        match = next((m for m in matches if m.slug == slug), None)
        if match is None:
            raise GameMarketFetchError(f"{slug!r}: no Gamma/ESPN match", check="no_match")
        game = read_live_game(match, get_json)
    underlying = league.code.upper()
    return PredictionContractSpec(
        instrument_id=game.instrument_id,
        venue=POLYMARKET_VENUE_ID,
        condition_id=game.tokens.condition_id,
        yes_token_id=game.tokens.yes_token_id,
        no_token_id=game.tokens.no_token_id,
        underlying=underlying,
        strike_usd=None,
        expiry=game.kickoff + GAME_MARKET_MAX_RESOLUTION_LAG,
        contract_subtype=PredictionContractSubtype.GAME_MARKET,
        slug=slug,
        outcome_labels=(game.tokens.home_label, game.tokens.away_label),
        tick_size=game.tick_size,
        neg_risk=game.neg_risk,
    )
