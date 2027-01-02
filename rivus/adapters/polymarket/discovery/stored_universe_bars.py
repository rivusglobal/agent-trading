"""The production :class:`UniverseBarReader`: the storage backend's game bar files, the ESPN NBA
schedule and the stored ``game_market`` games. Built by the entry point; agents receive it on the
``SessionManager``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rivus.adapters.espn.market_data.nba_data_client import games_for_window
from rivus.adapters.polymarket.discovery.nba_universe_filter import (
    NBA_ASSET_CLASS,
    NbaUniverseFilter,
    nba_scheduled_instruments,
    parse_game_id,
)
from rivus.adapters.polymarket.discovery.universe_bar_extent import (
    GameScheduleMeta,
    matches_game_with_schedule,
    require_schedule_metadata_support,
    schedule_game_metadata,
    stored_bar_extent,
    stored_nba_game_spans,
)
from rivus.adapters.polymarket.discovery.universe_resolver import asset_class_for_filter
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.discovery.constant import SPORTS_GAME_BAR_KEY_PREFIX
from rivus.core.prediction_markets.discovery.types import BarExtent, BarGap
from rivus.core.prediction_markets.discovery.universe_bar_reader import (
    NbaScheduledGame,
    NbaStoredBars,
    UniverseBarReader,
)
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_ASSET_CLASS,
    GAME_MARKET_INSTRUMENT_PREFIX,
)
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import (
    slug_date,
    slug_market_type,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    NbaBarSpan,
    sports_game_spans,
)


def _stored_extent(
    prediction_universes: Sequence[Mapping[str, JsonValue]], worldview_frequency: str
) -> BarExtent | BarGap:
    return stored_bar_extent(
        prediction_universes,
        worldview_frequency=worldview_frequency,
        backend=get_storage_backend(),
    )


def _game_market_stored_bars(
    prediction_universes: Sequence[Mapping[str, JsonValue]],
    frequency_token: str,
    start: str,
    exclusive_end: str,
) -> NbaStoredBars:
    """The stored games of ``game_market`` filters dated in ``start``..``exclusive_end``.

    Files are read at ``frequency_token`` when supported by the league (including read-only
    transition frequencies) or at the league's native frequency. Filters declaring ``game_types``
    or ``min_games_played`` join NBA schedule metadata from ``games_for_window(start,
    exclusive_end, refresh=False)`` (failing closed per unmatched slug once loaded) and raise
    ``ValueError`` for leagues without schedule metadata.
    """
    keys = get_storage_backend().list_keys(SPORTS_GAME_BAR_KEY_PREFIX)
    scheduled: set[NbaScheduledGame] = set()
    spans: dict[str, NbaBarSpan] = {}
    nba_schedule_games: Sequence[NbaWindowGame] | None = None
    nba_schedule_meta: dict[str, GameScheduleMeta] | None = None
    for raw in prediction_universes:
        game_filter = GameMarketFilter.from_dict(raw)
        constraints = require_schedule_metadata_support(
            game_filter,
            schedule_available=True,
            caller="nba_stored_bars",
        )
        meta_by_slug: dict[str, GameScheduleMeta] | None = None
        if constraints:
            if nba_schedule_games is None:
                nba_schedule_games = games_for_window(start, exclusive_end, refresh=False)
            require_schedule_metadata_support(
                game_filter,
                schedule_available=bool(nba_schedule_games),
                caller="nba_stored_bars",
            )
            if nba_schedule_meta is None:
                nba_schedule_meta = schedule_game_metadata(nba_schedule_games)
            meta_by_slug = nba_schedule_meta
        frequency = (
            frequency_token
            if game_filter.league.supports_frequency(frequency_token)
            else game_filter.league.bar_frequency.value
        )
        league_spans = sports_game_spans(keys, frequency)
        for slug, span in league_spans.items():
            day = slug_date(slug)
            if (
                day is None
                or slug_market_type(slug) not in game_filter.market_types
                or not slug.startswith(f"{game_filter.league.code}-")
                or not matches_game_with_schedule(game_filter, slug, day, meta_by_slug)
                or not start <= day.isoformat() < exclusive_end
            ):
                continue
            scheduled.add(
                NbaScheduledGame(day.isoformat(), f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", slug)
            )
            spans[slug] = span
    return NbaStoredBars(tuple(sorted(scheduled, key=lambda g: (g.day, g.instrument_id))), spans)


def nba_stored_bars(
    prediction_universes: Sequence[Mapping[str, JsonValue]],
    frequency_token: str,
    start: str,
    exclusive_end: str,
) -> NbaStoredBars | None:
    """The stored games of an all-``game_market`` universe, else the NBA schedule and spans;
    ``None`` unless every filter is an NBA filter or every filter is a ``game_market`` filter.
    ``game_market`` files are read at ``frequency_token`` when the league supports it, else at
    each league's native frequency. The NBA
    schedule is read with no price or bar gate, ensure or fetch (ESPN scoreboard JSON may be
    fetched), so games lacking bars stay visible.
    """
    if prediction_universes and all(
        asset_class_for_filter(dict(f)) == GAME_MARKET_ASSET_CLASS for f in prediction_universes
    ):
        return _game_market_stored_bars(prediction_universes, frequency_token, start, exclusive_end)
    filters = [NbaUniverseFilter.from_dict(dict(f)) for f in prediction_universes]
    if not filters or not all(f.asset_class == NBA_ASSET_CLASS for f in filters):
        return None
    dates = {
        str(g["game_id"]): str(g["date"])
        for g in games_for_window(start, exclusive_end, refresh=False)
    }
    scheduled: set[NbaScheduledGame] = set()
    for raw in prediction_universes:
        for instrument in nba_scheduled_instruments(
            dict(raw), backtest_start=start, backtest_end=exclusive_end
        ):
            game_id = parse_game_id(instrument)
            scheduled.add(NbaScheduledGame(dates[game_id], instrument, game_id))
    spans = stored_nba_game_spans(get_storage_backend(), frequency_token)
    ordered = tuple(sorted(scheduled, key=lambda g: (g.day, g.instrument_id)))
    return NbaStoredBars(ordered, spans)


def build_universe_bar_reader() -> UniverseBarReader:
    """The reader every production entry point injects."""
    return UniverseBarReader(stored_bar_extent=_stored_extent, nba_stored_bars=nba_stored_bars)
