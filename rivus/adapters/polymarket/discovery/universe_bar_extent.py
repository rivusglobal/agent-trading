"""The one owner of a prediction universe's stored-bar day span.

Missing bars come back as a :class:`BarGap`; no span is ever invented.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from rivus.adapters.polymarket.discovery.nba_universe_filter import season_games_index
from rivus.adapters.polymarket.discovery.universe_resolver import asset_class_for_filter
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.discovery.constant import (
    BAR_EXTENT_ASSET_CLASSES,
    NBA_ASSET_CLASS,
)
from rivus.core.prediction_markets.discovery.types import BarExtent, BarGap
from rivus.core.prediction_markets.game_market.bar_manifest import (
    GameBarManifestKind,
    read_game_bar_keys,
)
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_ASSET_CLASS
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    is_line_market_slug,
    slug_date,
    slug_market_type,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    NbaBarSpan,
    nba_game_spans,
    sports_game_spans,
)
from rivus.core.prediction_markets.game_market.types import GameMarketType

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GameScheduleMeta:
    """Schedule metadata joined onto a stored game-market slug."""

    game_type: str | None
    home_games_played: int
    away_games_played: int


def active_metadata_constraints(game_filter: GameMarketFilter) -> tuple[str, ...]:
    """Names of active filter constraints that require schedule metadata."""
    constraints: list[str] = []
    if game_filter.game_types is not None:
        constraints.append("game_types")
    if game_filter.min_games_played is not None:
        constraints.append("min_games_played")
    return tuple(constraints)


def schedule_game_metadata(
    schedule_games: Sequence[NbaWindowGame],
) -> dict[str, GameScheduleMeta]:
    """Compute per-game ``game_type`` and strictly prior team games played per NBA season.

    Groups rows with ``season_games_index`` (resetting counts every October 1) and orders each
    season by ``(date, game_id)`` so only games played strictly before a game's ``date`` in the
    same season count toward its home and away teams' prior games played.
    """
    meta_by_slug: dict[str, GameScheduleMeta] = {}
    for season_rows in season_games_index(schedule_games).values():
        ordered = sorted(season_rows, key=lambda row: (row["date"], row["game_id"]))
        counts_before_day: dict[str, int] = {}
        pending_day_counts: dict[str, int] = {}
        current_day: str | None = None
        for row in ordered:
            row_day = row["date"]
            if row_day != current_day:
                for team, delta in pending_day_counts.items():
                    counts_before_day[team] = counts_before_day.get(team, 0) + delta
                pending_day_counts.clear()
                current_day = row_day
            game_id = row["game_id"]
            home = row["home_team"].upper()
            away = row["away_team"].upper()
            raw_type = row["game_type"].strip()
            if game_id:
                meta_by_slug[game_id] = GameScheduleMeta(
                    game_type=raw_type or None,
                    home_games_played=counts_before_day.get(home, 0),
                    away_games_played=counts_before_day.get(away, 0),
                )
            if home:
                pending_day_counts[home] = pending_day_counts.get(home, 0) + 1
            if away and away != home:
                pending_day_counts[away] = pending_day_counts.get(away, 0) + 1
    return meta_by_slug


def require_schedule_metadata_support(
    game_filter: GameMarketFilter,
    *,
    schedule_available: bool,
    caller: str,
) -> tuple[str, ...]:
    """Validate that active schedule-dependent constraints can be evaluated, returning their names.

    Raises ``ValueError`` naming the unsupported constraint(s) rather than silently returning empty
    bars or a misleading missing-bars ``BarGap``.
    """
    constraints = active_metadata_constraints(game_filter)
    if not constraints:
        return ()
    joined = ", ".join(constraints)
    if game_filter.league.code != "nba":
        raise ValueError(
            f"{caller} cannot evaluate game_market filter constraint(s) {joined} "
            f"for league {game_filter.league.code!r}: schedule metadata is only supported for nba"
        )
    if not schedule_available:
        raise ValueError(
            f"{caller} cannot evaluate game_market filter constraint(s) {joined} "
            f"for league {game_filter.league.code!r}: schedule metadata was not supplied"
        )
    return constraints


def matches_game_with_schedule(
    game_filter: GameMarketFilter,
    slug: str,
    day: date,
    meta_by_slug: Mapping[str, GameScheduleMeta] | None,
) -> bool:
    """Match ``slug`` and ``day`` against ``game_filter``, joining schedule metadata when loaded.

    When ``meta_by_slug`` is loaded and a game is absent from it, matching fails closed.
    """
    if meta_by_slug is None:
        return game_filter.matches_game(day=day)
    meta = meta_by_slug.get(base_game_slug(slug))
    if meta is None:
        return game_filter.matches_game(day=day)
    return game_filter.matches_game(
        day=day,
        game_type=meta.game_type,
        home_games_played=meta.home_games_played,
        away_games_played=meta.away_games_played,
    )


def stored_nba_game_spans(backend: StorageBackend, frequency_token: str) -> dict[str, NbaBarSpan]:
    """The UTC bar span per NBA game id of the stored ``polymarket_nba_*`` files at
    ``frequency_token`` (the bar-file spelling, e.g. ``"15s"``)."""
    return nba_game_spans(read_game_bar_keys(backend, GameBarManifestKind.NBA), frequency_token)


def _game_market_filter_spans(
    filt: Mapping[str, JsonValue],
    worldview_frequency: str,
    backend: StorageBackend,
    schedule_games: Sequence[NbaWindowGame] | None = None,
) -> tuple[list[NbaBarSpan], str]:
    game_filter = GameMarketFilter.from_dict(filt)
    constraints = require_schedule_metadata_support(
        game_filter,
        schedule_available=bool(schedule_games),
        caller="stored_bar_extent",
    )
    meta_by_slug = (
        schedule_game_metadata(schedule_games)
        if constraints and schedule_games is not None
        else None
    )
    league = game_filter.league
    frequency = (
        worldview_frequency
        if league.supports_frequency(worldview_frequency)
        else league.bar_frequency.value
    )
    sports_games = sports_game_spans(
        read_game_bar_keys(backend, GameBarManifestKind.SPORTS), frequency
    )
    found: list[NbaBarSpan] = []
    malformed: list[str] = []
    for slug, span in sports_games.items():
        if not slug.startswith(f"{league.code}-"):
            continue
        is_line = is_line_market_slug(slug)
        if is_line and slug_market_type(slug) not in game_filter.market_types:
            continue
        day = slug_date(slug)
        if day is None:
            malformed.append(slug)
        elif not is_line and GameMarketType.MONEYLINE not in game_filter.market_types:
            continue
        elif matches_game_with_schedule(game_filter, slug, day, meta_by_slug):
            found.append(span)
    if malformed:
        logger.warning(
            "bar_extent_malformed_slug_skipped",
            extra={
                "league": league.code,
                "count": len(malformed),
                "examples": malformed[:3],
            },
        )
    start_label = game_filter.first_day.isoformat() if game_filter.first_day is not None else "*"
    end_label = game_filter.last_day.isoformat() if game_filter.last_day is not None else "*"
    label = f"game_market {league.code} games at {frequency} dated {start_label}..{end_label}"
    if game_filter.calendar_years is not None:
        label += f" years {list(game_filter.calendar_years)}"
    if game_filter.game_types is not None:
        label += f" game_types {list(game_filter.game_types)}"
    if game_filter.min_games_played is not None:
        label += f" min_games_played {game_filter.min_games_played}"
    return found, label


def stored_bar_extent(
    prediction_universes: Sequence[Mapping[str, JsonValue]],
    *,
    worldview_frequency: str,
    backend: StorageBackend,
    schedule_games: Sequence[NbaWindowGame] | None = None,
) -> BarExtent | BarGap:
    """The union of the UTC days the stored game bars of every filter span.

    ``nba`` filters read ``polymarket_nba_*`` files at the worldview's frequency; the NBA filter has
    no date field, so every stored NBA game counts. ``game_market`` filters read
    ``polymarket_sports_*`` files at ``worldview_frequency`` when the league supports it (including
    declared read-only transition frequencies), otherwise at the league row's native frequency,
    only for that league's games dated inside the filter's ``start_date``..``end_date`` inclusive.
    Filters declaring ``game_types`` or ``min_games_played`` require NBA ``schedule_games``
    metadata and raise ``ValueError`` otherwise rather than returning a misleading missing-bars
    ``BarGap``.
    The extent is those games' bar-file UTC
    envelope, so it may start before ``start_date`` (pre-game bars) and end after ``end_date`` (UTC
    overshoot). A stored slug that does not conform to the league's slug shape is skipped, with one
    counted ``bar_extent_malformed_slug_skipped`` warning per filter, and never widens the extent.
    Every filter must contribute bars: a filter with none makes the result a :class:`BarGap` naming
    it, never masked by another filter. Missing bars and a class without per-game stored bars return
    a ``BarGap``; empty input, a malformed filter, an unknown league, an unknown ``asset_class``, or
    an unsupported schedule-dependent constraint raise (``ValueError`` / ``UnknownLeagueError``).
    """
    if not prediction_universes:
        raise ValueError("stored_bar_extent needs at least one prediction_universes filter")
    spans: list[NbaBarSpan] = []
    empty: list[str] = []
    for filt in prediction_universes:
        asset_class = asset_class_for_filter(dict(filt))
        if asset_class == NBA_ASSET_CLASS:
            found = list(stored_nba_game_spans(backend, worldview_frequency).values())
            label = f"nba games at {worldview_frequency}"
        elif asset_class == GAME_MARKET_ASSET_CLASS:
            found, label = _game_market_filter_spans(
                filt, worldview_frequency, backend, schedule_games
            )
        else:
            return BarGap(
                f"the stored bar extent cannot be resolved for prediction universe asset_class "
                f"{asset_class!r}: only {list(BAR_EXTENT_ASSET_CLASSES)} have per-game stored bars"
            )
        if not found:
            empty.append(label)
        spans.extend(found)
    if empty:
        return BarGap(
            f"DATA GAP: no stored bars for {'; '.join(empty)}. Missing bars are a data gap, "
            "not a failed hypothesis: ingest game bars for every declared filter"
        )
    first: date = min(first for first, _ in spans).date()
    last: date = max(last for _, last in spans).date()
    return BarExtent(first, last)
