"""The one owner of a prediction universe's stored-bar day span.

Missing bars come back as a :class:`BarGap`; no span is ever invented.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date

from rivus.adapters.polymarket.discovery.universe_resolver import asset_class_for_filter
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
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


def stored_nba_game_spans(backend: StorageBackend, frequency_token: str) -> dict[str, NbaBarSpan]:
    """The UTC bar span per NBA game id of the stored ``polymarket_nba_*`` files at
    ``frequency_token`` (the bar-file spelling, e.g. ``"15s"``)."""
    return nba_game_spans(read_game_bar_keys(backend, GameBarManifestKind.NBA), frequency_token)


def _game_market_filter_spans(
    filt: Mapping[str, JsonValue],
    worldview_frequency: str,
    backend: StorageBackend,
) -> tuple[list[NbaBarSpan], str]:
    game_filter = GameMarketFilter.from_dict(filt)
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
        elif game_filter.matches_game(day=day):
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
) -> BarExtent | BarGap:
    """The union of the UTC days the stored game bars of every filter span.

    ``nba`` filters read ``polymarket_nba_*`` files at the worldview's frequency; the NBA filter has
    no date field, so every stored NBA game counts. ``game_market`` filters read
    ``polymarket_sports_*`` files at ``worldview_frequency`` when the league supports it (including
    declared read-only transition frequencies), otherwise at the league row's native frequency,
    only for that league's games dated inside the filter's ``start_date``..``end_date`` inclusive.
    The extent is those games' bar-file UTC
    envelope, so it may start before ``start_date`` (pre-game bars) and end after ``end_date`` (UTC
    overshoot). A stored slug that does not conform to the league's slug shape is skipped, with one
    counted ``bar_extent_malformed_slug_skipped`` warning per filter, and never widens the extent.
    Every filter must contribute bars: a filter with none makes the result a :class:`BarGap` naming
    it, never masked by another filter. Missing bars and a class without per-game stored bars return
    a ``BarGap``; empty input, a malformed filter, an unknown league or an unknown ``asset_class``
    raise (``ValueError`` / ``UnknownLeagueError``).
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
            found, label = _game_market_filter_spans(filt, worldview_frequency, backend)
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
