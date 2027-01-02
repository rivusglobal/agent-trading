"""Resolve one game-market filter to ``polymarket_sports:<slug>`` instruments."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rivus.adapters.espn.nba_scoreboard import resolve_espn_scoreboard_game_type
from rivus.adapters.polymarket.game_markets.game_join_types import (
    ExcludedGame,
    ExclusionReason,
    MatchedGame,
)
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    venue_only_game_window,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import base_game_slug, slug_date
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec
from rivus.core.prediction_markets.stored_coverage_gate import (
    StoredCoverageEnsure,
    sports_games_with_stored_objects,
    sports_line_slugs_with_stored_bars,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def _recording_game_type_get(
    base_get: JsonGet,
    game_types_by_event: dict[str, NbaGameType | None],
    *,
    league_code: str,
) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base_get(url, params)
        if url.rstrip("/").endswith("/scoreboard") and isinstance(payload, dict):
            events = payload.get("events")
            if isinstance(events, list):
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    event_id = event.get("id")
                    if not isinstance(event_id, str) or not event_id.strip():
                        continue
                    game_types_by_event[event_id.strip()] = resolve_espn_scoreboard_game_type(
                        event, league_code=league_code
                    )
        return payload

    return get_json


@dataclass(frozen=True)
class GameMarketResolution:
    """Sorted ``polymarket_sports:<slug>`` ids dated inside the filter range, plus every Polymarket
    event the join excluded (with its reason), so the loss is counted and never silent.
    """

    instrument_ids: tuple[str, ...]
    excluded: tuple[ExcludedGame, ...]
    # The same games with their ESPN home team (the spec resolver's input), in instrument order.
    matches: tuple[MatchedGame, ...]


logger = logging.getLogger(__name__)


def resolve_game_market_filter(
    filt: GameMarketFilter,
    get_json: JsonGet,
    ensure_step: StoredCoverageEnsure,
    bar_backend: "StorageBackend | None" = None,
) -> GameMarketResolution:
    """Resolve the filter's window (ESPN-joined or venue-only), then gate it on stored objects.

    The coverage gate always runs: a moneyline game missing required objects (bars + gamestate for
    ESPN-joined leagues, bars only for venue-only leagues) is ensured once, then excluded as
    ``NO_BARS`` (``AMBIGUOUS_SOURCE`` for two matching objects). When ``filt.market_types`` opts
    into ``spreads`` and/or ``totals``, already-stored line-market bar objects for the matched
    games are admitted alongside (or instead of) moneylines. Backtest only; a live feed uses
    ``join_game_window`` or ``open_polymarket_only_events``.
    """
    if filt.first_day is None or filt.last_day is None:
        raise ValueError(
            "resolve_game_market_filter requires explicit start_date and end_date "
            f"for league {filt.league.code!r}"
        )
    if filt.min_games_played is not None:
        raise ValueError(
            "resolve_game_market_filter cannot apply min_games_played "
            f"({filt.min_games_played}) without season game-count metadata "
            f"for league {filt.league.code!r}"
        )
    if isinstance(filt.league, VenueOnlyLeagueSpec):
        raw_slugs, excluded = venue_only_game_window(
            filt.league, filt.first_day, filt.last_day, get_json
        )
        slugs = tuple(slug for slug in raw_slugs if filt.matches_game(day=slug_date(slug)))
        in_range: tuple[MatchedGame, ...] = ()
    else:
        game_types_by_event: dict[str, NbaGameType | None] = {}
        window_get = (
            _recording_game_type_get(get_json, game_types_by_event, league_code=filt.league.code)
            if filt.game_types is not None
            else get_json
        )
        raw_matches, excluded = join_game_window(
            filt.league, filt.first_day, filt.last_day, window_get
        )
        in_range = tuple(
            match
            for match in raw_matches
            if filt.matches_game(
                day=slug_date(match.slug),
                game_type=(
                    gt.value
                    if (gt := game_types_by_event.get(match.espn_event_id)) is not None
                    else None
                ),
            )
        )
        slugs = tuple(match.slug for match in in_range)
    want_moneyline = GameMarketType.MONEYLINE in filt.market_types
    no_bars: list[ExcludedGame] = []
    covered_moneyline: tuple[str, ...] = ()
    covered_matches: tuple[MatchedGame, ...] = ()
    if want_moneyline:
        stored = sports_games_with_stored_objects(
            filt.league,
            slugs,
            bar_backend,
            ensure_step,
            frequency=filt.effective_frequency,
        )
        no_bars.extend(
            ExcludedGame(
                slug,
                (
                    ExclusionReason.AMBIGUOUS_SOURCE
                    if slug in stored.ambiguous
                    else ExclusionReason.NO_BARS
                ),
            )
            for slug in slugs
            if slug not in stored.covered
        )
        covered_moneyline = tuple(slug for slug in slugs if slug in stored.covered)
        covered_matches = tuple(match for match in in_range if match.slug in stored.covered)
    stored_lines = sports_line_slugs_with_stored_bars(filt, frozenset(slugs), bar_backend)
    covered_lines = tuple(sorted(stored_lines.covered))
    ambiguous_lines = stored_lines.ambiguous
    if ambiguous_lines:
        no_bars.extend(
            ExcludedGame(slug, ExclusionReason.AMBIGUOUS_SOURCE) for slug in sorted(ambiguous_lines)
        )
    if not want_moneyline:
        games_with_lines = {base_game_slug(slug) for slug in covered_lines}
        games_with_ambiguous = {base_game_slug(slug) for slug in ambiguous_lines}
        no_bars.extend(
            ExcludedGame(slug, ExclusionReason.NO_BARS)
            for slug in slugs
            if slug not in games_with_lines and slug not in games_with_ambiguous
        )
        covered_matches = tuple(match for match in in_range if match.slug in games_with_lines)
    ambiguous = sum(g.reason is ExclusionReason.AMBIGUOUS_SOURCE for g in no_bars)
    if ambiguous:
        logger.error(
            "game_market_ambiguous_source",
            extra={
                "league": filt.league.code,
                "ambiguous_count": ambiguous,
                "matched_count": len(slugs),
            },
        )
    covered_slugs = tuple(sorted((*covered_moneyline, *covered_lines)))
    excluded = tuple(sorted((*excluded, *no_bars), key=lambda e: e.slug))
    return GameMarketResolution(
        tuple(f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}" for slug in covered_slugs),
        excluded,
        covered_matches,
    )
