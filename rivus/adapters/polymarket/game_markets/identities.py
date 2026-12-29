"""The settlement identity of each ``polymarket_sports:<slug>`` game in a backtest universe.

The spec is the one the bar ingest produces (``resolve_game_market_spec`` on the ESPN home team
joined by ``join_league_window``), so the YES token the engine settles on is the token whose bars
were traded. A game that cannot be identified is a counted exclusion with its reason (standing
order 13: one unit never fails the run; the caller's cap is the explicit threshold). A source
outage (GameMarketFetchError carries no status) is likewise excluded per league; the shared cap
turns a league-wide outage into a failed run, a single game's into an exclusion.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date

from rivus.adapters.polymarket.game_markets.fetch_failure import describe_fetch_failure
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.spec_resolver import (
    resolve_game_market_spec,
    resolve_venue_only_game_market_spec,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.game_markets.sports_line_bars_job import line_market_spec
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_MAX_DAY,
    GAME_MARKET_MAX_RANGE_DAYS,
    GAME_MARKET_MIN_DAY,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    game_slug,
    is_line_market_slug,
    league_of_slug,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)


def _resolve_venue_only_identities(
    league: VenueOnlyLeagueSpec,
    ids: list[str],
    slugs: list[str],
    get_json: JsonGet,
) -> tuple[dict[str, PredictionContractSpec], dict[str, str]]:
    found: dict[str, PredictionContractSpec] = {}
    failed: dict[str, str] = {}
    for instrument_id, slug in zip(ids, slugs, strict=True):
        if is_line_market_slug(slug):
            failed[instrument_id] = (
                f"line markets are not supported for venue-only league {league.code!r}"
            )
            continue
        try:
            found[instrument_id] = resolve_venue_only_game_market_spec(league, slug, get_json)
        except GameMarketFetchError as exc:
            failed[instrument_id] = f"no resolvable moneyline spec: {describe_fetch_failure(exc)}"
    return found, failed


def _resolve_joined_identities(
    league: LeagueSpec,
    ids: list[str],
    slugs: list[str],
    days: list[date],
    get_json: JsonGet,
) -> tuple[dict[str, PredictionContractSpec], dict[str, str]]:
    found: dict[str, PredictionContractSpec] = {}
    failed: dict[str, str] = {}
    if (max(days) - min(days)).days > GAME_MARKET_MAX_RANGE_DAYS:
        for instrument_id in ids:
            failed[instrument_id] = (
                f"{league.code} games span more than {GAME_MARKET_MAX_RANGE_DAYS} days"
            )
        return found, failed
    try:
        joined, homes = join_league_window(league, min(days), max(days), get_json)
    except GameMarketFetchError as exc:
        for instrument_id in ids:
            failed[instrument_id] = (
                f"{league.code} game-market join unavailable: {describe_fetch_failure(exc)}"
            )
        return found, failed
    no_match = {g.slug: g.reason.value for g in joined.excluded}
    matches = (
        {m.slug: m for m in joined.matched} if any(is_line_market_slug(s) for s in slugs) else {}
    )
    for instrument_id, slug in zip(ids, slugs, strict=True):
        base = base_game_slug(slug)
        if base not in homes:
            failed[instrument_id] = (
                f"game-market join: {no_match.get(base, 'no Gamma event with that slug')}"
            )
            continue
        try:
            if is_line_market_slug(slug):
                event = fetch_gamma_event(base, get_json)
                raw_markets = event.get("markets")
                market = next(
                    (
                        m
                        for m in (raw_markets if isinstance(raw_markets, list) else [])
                        if isinstance(m, dict) and m.get("slug") == slug
                    ),
                    None,
                )
                if market is None:
                    raise GameMarketFetchError(
                        f"{slug!r}: line market not present in Gamma event {base!r}",
                        check="line_market_absent",
                    )
                found[instrument_id] = line_market_spec(league, matches[base], dict(event), market)
            else:
                found[instrument_id] = resolve_game_market_spec(league, slug, homes[base], get_json)
        except GameMarketFetchError as exc:
            failed[instrument_id] = f"no resolvable moneyline spec: {describe_fetch_failure(exc)}"
    return found, failed


def sports_game_identities(
    instrument_ids: list[str], get_json: JsonGet
) -> tuple[dict[str, PredictionContractSpec], dict[str, str]]:
    """``({instrument_id: spec}, {instrument_id: exclusion reason})`` covering every input id."""
    specs: dict[str, PredictionContractSpec] = {}
    excluded: dict[str, str] = {}
    by_league: dict[str, list[str]] = defaultdict(list)
    day_of: dict[str, date] = {}
    for instrument_id in instrument_ids:
        try:
            slug = game_slug(instrument_id)
            league_code = league_of_slug(slug).code
            day = slug_day(slug)
        except ValueError as exc:  # UnknownLeagueError is a ValueError
            excluded[instrument_id] = f"not a league-table game slug: {clean_vendor_text(str(exc))}"
            continue
        if not GAME_MARKET_MIN_DAY <= day <= GAME_MARKET_MAX_DAY:
            excluded[instrument_id] = f"slug date {day} is outside the supported game-market range"
            continue
        day_of[instrument_id] = day
        by_league[league_code].append(instrument_id)
    for ids in by_league.values():
        slugs = [game_slug(i) for i in ids]
        league = league_of_slug(slugs[0])
        if isinstance(league, VenueOnlyLeagueSpec):
            found, failed = _resolve_venue_only_identities(league, ids, slugs, get_json)
        else:
            found, failed = _resolve_joined_identities(
                league, ids, slugs, [day_of[i] for i in ids], get_json
            )
        specs.update(found)
        excluded.update(failed)
    return specs, excluded
