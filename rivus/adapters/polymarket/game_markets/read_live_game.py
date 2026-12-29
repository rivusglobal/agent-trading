"""A matched game's moneyline read while it is still open."""

from __future__ import annotations

from collections.abc import Mapping

from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.moneyline_fields import (
    moneyline_flag,
    moneyline_tick,
    moneyline_utc,
)
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import (
    moneyline_market,
    read_moneyline_tokens,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.types import LiveGame


def parse_live_game(match: MatchedGame, event: Mapping[str, JsonValue]) -> LiveGame:
    """Parse Gamma's moneyline event for ``match``: tokens, kickoff, tick, ``closed``."""
    tokens = read_moneyline_tokens(event, match.home_name, match.slug)
    market = moneyline_market(event, match.slug)
    return LiveGame(
        slug=match.slug,
        instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}",
        tokens=tokens,
        kickoff=moneyline_utc(market, "gameStartTime", match.slug),
        tick_size=moneyline_tick(market, match.slug),
        neg_risk=moneyline_flag(market, "negRisk", match.slug),
        gamma_market_row=market,
        closed=moneyline_flag(market, "closed", match.slug),
    )


def read_live_game(match: MatchedGame, get_json: JsonGet) -> LiveGame:
    """Gamma's current moneyline for ``match``: tokens, kickoff, tick, ``closed``.

    The backtest resolver (``resolve_game_market_spec``) refuses a market that is not closed; this
    reads the same fields without that requirement, because a live game is not resolved yet.
    Raises ``GameMarketFetchError`` for anything missing, repeated or malformed.
    """
    return parse_live_game(match, fetch_gamma_event(match.slug, get_json))
