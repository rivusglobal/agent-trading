"""A league's Polymarket events in a window as ``GammaGame`` rows.

A game's Gamma ``endDate`` can fall up to 8 days after its slug date, so the window is padded past
that.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from rivus.adapters.polymarket.game_markets.game_join_types import ExcludedGame, ExclusionReason
from rivus.adapters.polymarket.game_markets.series_id import gamma_series_id, gamma_tag_id
from rivus.adapters.polymarket.game_markets.types import GammaGame
from rivus.core.market_data.closure.errors import UniverseTooPartialError
from rivus.core.market_data.closure.universe_skip import check_skip_threshold
from rivus.core.prediction_markets.game_market.constant import (
    GAMMA_BASE_URL,
    GAMMA_EVENTS_MAX_PAGES,
    GAMMA_EVENTS_PAGE_SIZE,
    GAMMA_NO_SLUG_ID_PREFIX,
    VENUE_WINDOW_PAD_DAYS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind, GammaDiscoveryMode


@dataclass(frozen=True)
class GammaEvents:
    """``games`` have a unique string slug; ``excluded`` are the events dropped for a missing or a
    repeated slug (one row per dropped slug, one per slug-less event)."""

    games: tuple[GammaGame, ...]
    excluded: tuple[ExcludedGame, ...]


logger = logging.getLogger(__name__)

_END_DATE_PAD_DAYS = 9
_SERIES_WINDOW_CHUNK_DAYS = 30
_SLUG_DATE = re.compile(r"-([0-9]{4}-[0-9]{2}-[0-9]{2})$")


def _end_date_slices(first_day: date, last_day: date, chunk_days: int) -> list[tuple[date, date]]:
    """Disjoint-on-day ``[start, end)`` date slices covering ``[first_day, last_day + pad)``."""
    span_end = last_day + timedelta(days=_END_DATE_PAD_DAYS)
    slices: list[tuple[date, date]] = []
    cursor = first_day
    while cursor < span_end:
        nxt = min(cursor + timedelta(days=chunk_days), span_end)
        slices.append((cursor, nxt))
        cursor = nxt
    return slices


def _gamma_window_events(
    query_param: tuple[str, str],
    window: tuple[date, date],
    get_json: JsonGet,
    *,
    chunk_days: int | None = None,
) -> GammaEvents:
    """Page ``/events`` filtered by ``query_param`` across ``window``.

    When ``chunk_days`` is set, the ``endDate`` span is sliced into windows of at most
    ``chunk_days`` days so high-density series (e.g. multi-month tennis) stay well below
    ``GAMMA_EVENTS_MAX_PAGES`` per slice. An event sitting on an exact slice boundary is
    deduplicated across adjacent slices; any repeated slug inside one slice (or carrying a
    different event id / endDate) is still dropped as ``GAMMA_DUPLICATE_SLUG``.
    """
    filter_key, filter_value = query_param
    first_day, last_day = window
    slices = (
        _end_date_slices(first_day, last_day, chunk_days)
        if chunk_days is not None
        else [(first_day, last_day + timedelta(days=_END_DATE_PAD_DAYS))]
    )
    games: dict[str, GammaGame] = {}
    prior_identity: dict[str, tuple[object, object]] = {}
    repeated: set[str] = set()
    no_slug: list[str] = []
    seen = 0
    for slice_index, (slice_start, slice_end) in enumerate(slices):
        slice_slugs: set[str] = set()
        boundary_start = f"{slice_start.isoformat()}T00:00:00Z"
        for page in range(GAMMA_EVENTS_MAX_PAGES):
            events = get_json(
                f"{GAMMA_BASE_URL}/events",
                {
                    filter_key: filter_value,
                    "end_date_min": boundary_start,
                    "end_date_max": f"{slice_end.isoformat()}T00:00:00Z",
                    "include_markets": "false",
                    "order": "endDate",
                    "ascending": "true",
                    "limit": str(GAMMA_EVENTS_PAGE_SIZE),
                    "offset": str(page * GAMMA_EVENTS_PAGE_SIZE),
                },
            )
            if not isinstance(events, list):
                raise GameMarketFetchError("gamma /events page is not an array")
            if len(events) > GAMMA_EVENTS_PAGE_SIZE:
                raise GameMarketFetchError(
                    f"gamma /events page has more than the requested {GAMMA_EVENTS_PAGE_SIZE} rows",
                    kind=FetchFailureKind.INVALID_PAYLOAD,
                    check="page_over_limit",
                )
            for event in events:
                slug = event.get("slug") if isinstance(event, dict) else None
                if not isinstance(event, dict) or not isinstance(slug, str):
                    no_slug.append(f"{GAMMA_NO_SLUG_ID_PREFIX}{seen}")
                    seen += 1
                    continue
                if _dated_outside(slug, first_day, last_day):
                    continue
                identity = (event.get("id"), event.get("endDate"))
                if (
                    slice_index > 0
                    and slug not in slice_slugs
                    and slug in games
                    and event.get("endDate") == boundary_start
                    and prior_identity.get(slug) == identity
                ):
                    slice_slugs.add(slug)
                    continue
                slice_slugs.add(slug)
                if slug in games:
                    del games[slug]
                    repeated.add(slug)
                elif slug not in repeated:
                    games[slug] = _game(event)
                    prior_identity[slug] = identity
                seen += 1
            if len(events) < GAMMA_EVENTS_PAGE_SIZE:
                break
        else:
            raise GameMarketFetchError(
                f"gamma /events window {first_day}..{last_day} needs more than "
                f"{GAMMA_EVENTS_MAX_PAGES} pages"
            )
    return _usable_events(games, repeated, no_slug, seen, filter_value)


def gamma_events_games(
    tag_id: str, first_day: date, last_day: date, get_json: JsonGet
) -> GammaEvents:
    """Every event tagged ``tag_id`` ending in ``[first_day, last_day + 9 days)``, paged, less the
    events whose slug is dated after ``last_day`` or before the join's tier-2 day ahead of
    ``first_day`` (another window's games).

    Sub-events (props) come back too; the join excludes them by slug shape. ``order=endDate`` has
    ties (many games share a day) and offset paging has no tiebreak: a row skipped by an unstable
    tie order is NOT detected here (a repeated one is), so a short count shows up as exclusions.

    SO-13: an event without a string slug, or a slug that two events share (every copy is dropped:
    which one is the game is unknowable), is excluded, counted in ``excluded`` (by its raw slug;
    sinks escape and cap it) and logged, not fatal. Copies are dropped even when byte-identical:
    keeping one would be a separate, riskier decision. Raises ``GameMarketFetchError`` when the
    dropped events cross the universe skip limit
    (``check_skip_threshold`` with events as the units, so also when none is usable), for a
    non-array page, or for a window needing more than ``GAMMA_EVENTS_MAX_PAGES`` pages (never a
    partial result).
    """
    return _gamma_window_events(("tag_id", tag_id), (first_day, last_day), get_json)


def gamma_series_events_games(
    series_id: str, first_day: date, last_day: date, get_json: JsonGet
) -> GammaEvents:
    """Every event in ``series_id`` ending in ``[first_day, last_day + 9 days)``, chunked across
    30-day ``endDate`` slices so multi-month high-volume series stay under the page cap.

    Venue-only leagues (e.g. ATP/WTA singles) and leagues whose ``primaryTagId`` holds futures
    only (e.g. CBB) list individual games on their Gamma series. Applies the same SO-13 no-slug
    and duplicate-slug rules as :func:`gamma_events_games`.
    """
    return _gamma_window_events(
        ("series_id", series_id),
        (first_day, last_day),
        get_json,
        chunk_days=_SERIES_WINDOW_CHUNK_DAYS,
    )


def fetch_league_gamma_events(
    league: LeagueSpec, first_day: date, last_day: date, get_json: JsonGet
) -> GammaEvents:
    """Fetch ``league``'s Gamma events over ``[first_day, last_day]`` via its discovery mode."""
    if league.gamma_discovery_mode is GammaDiscoveryMode.SERIES:
        return gamma_series_events_games(
            gamma_series_id(league, get_json), first_day, last_day, get_json
        )
    return gamma_events_games(gamma_tag_id(league, get_json), first_day, last_day, get_json)


def _dated_outside(slug: str, first_day: date, last_day: date) -> bool:
    # The day(s) before the window stay: the join's tier-1 claim on them keeps a cancelled game
    # dated first_day from binding the previous day's ESPN event of the same teams.
    lowest = first_day - timedelta(days=VENUE_WINDOW_PAD_DAYS)
    dated = _SLUG_DATE.search(slug)
    return dated is not None and not lowest.isoformat() <= dated.group(1) <= last_day.isoformat()


def _usable_events(
    games: dict[str, GammaGame], repeated: set[str], no_slug: list[str], seen: int, tag_id: str
) -> GammaEvents:
    excluded = tuple(
        sorted(
            [
                # The raw slug is the identity (counting, dedupe); sinks escape and cap it.
                *(ExcludedGame(slug, ExclusionReason.GAMMA_DUPLICATE_SLUG) for slug in repeated),
                *(ExcludedGame(slug, ExclusionReason.GAMMA_EVENT_NO_SLUG) for slug in no_slug),
            ],
            key=lambda game: game.slug,
        )
    )
    if excluded:
        logger.warning(
            "gamma_events_skipped",
            extra={
                "tag_id": tag_id,
                "requested_count": seen,
                "skipped_count": seen - len(games),
                "skip_reasons": dict(Counter(game.reason.value for game in excluded)),
            },
        )
        try:
            # A repeated slug is one listed row but every copy is a dropped event.
            # Keyed by position, never by slug: the error text must not carry vendor slugs.
            check_skip_threshold(
                seen,
                {f"gamma_event_{i}": game.reason.value for i, game in enumerate(excluded)},
                seen - len(games),
            )
        except UniverseTooPartialError as exc:
            raise GameMarketFetchError(
                f"gamma /events: {exc}",
                check="repeated_slug" if repeated else "event_no_slug",
            ) from exc
    return GammaEvents(tuple(games.values()), excluded)


def _game(event: dict[str, Any]) -> GammaGame:
    teams = event.get("teams")
    names = (
        frozenset(
            t["name"] for t in teams if isinstance(t, dict) and isinstance(t.get("name"), str)
        )
        if isinstance(teams, list)
        else frozenset()
    )
    return GammaGame(event["slug"], names)
