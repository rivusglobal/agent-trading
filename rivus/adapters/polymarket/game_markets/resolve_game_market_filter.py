"""Resolve one game-market filter to ``polymarket_sports:<slug>`` instruments."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rivus.adapters.polymarket.game_markets.game_join_types import (
    ExcludedGame,
    ExclusionReason,
    MatchedGame,
)
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    venue_only_game_window,
)
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import base_game_slug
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
    if isinstance(filt.league, VenueOnlyLeagueSpec):
        slugs, excluded = venue_only_game_window(
            filt.league, filt.first_day, filt.last_day, get_json
        )
        in_range: tuple[MatchedGame, ...] = ()
    else:
        in_range, excluded = join_game_window(filt.league, filt.first_day, filt.last_day, get_json)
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
