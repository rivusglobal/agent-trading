"""Polymarket Gamma ``/events`` lookups by slug (single and bounded batch)."""

from __future__ import annotations

from collections.abc import Sequence

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.constant import (
    GAMMA_BASE_URL,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs
from rivus.core.prediction_markets.game_market.types import FetchFailureKind


def fetch_gamma_event(slug: str, get_json: JsonGet) -> dict[str, JsonValue]:
    """Gamma ``/events?slug=``; anything but a one-element array holding that slug raises."""
    events = get_json(f"{GAMMA_BASE_URL}/events", {"slug": slug})
    if (
        not isinstance(events, list)
        or len(events) != 1
        or not isinstance(events[0], dict)
        or events[0].get("slug") != slug
    ):
        raise GameMarketFetchError(
            f"gamma /events?slug={slug!r} is not exactly that one event", check="event_not_one"
        )
    return events[0]


def fetch_gamma_events_batch(
    slugs: Sequence[str], get_pairs: JsonGetPairs
) -> dict[str, dict[str, JsonValue]]:
    """Fetch up to ``GAMMA_EVENTS_SLUG_BATCH_SIZE`` Gamma events in ONE ``/events`` request.

    A requested slug is returned only when the response carries exactly ONE object for it (absent
    or repeated slugs are omitted so the caller excludes them as ``event_not_one`` rather than
    guessing). A non-array 200 body raises ``GameMarketFetchError(UNAVAILABLE)``.
    """
    unique = list(dict.fromkeys(slugs))
    if not unique:
        return {}
    if len(unique) > GAMMA_EVENTS_SLUG_BATCH_SIZE:
        raise ValueError(
            f"{len(unique)} slugs exceed Gamma event batch size {GAMMA_EVENTS_SLUG_BATCH_SIZE}"
        )
    params = [*((("slug", slug)) for slug in unique), ("limit", str(len(unique)))]
    events = get_pairs(f"{GAMMA_BASE_URL}/events", params)
    if not isinstance(events, list):
        raise GameMarketFetchError(
            "gamma /events batch response is not an array",
            kind=FetchFailureKind.UNAVAILABLE,
            check="batch_shape",
        )
    wanted = set(unique)
    found: dict[str, dict[str, JsonValue]] = {}
    duplicated: set[str] = set()
    for row in events:
        if not isinstance(row, dict):
            continue
        slug = row.get("slug")
        if not isinstance(slug, str) or slug not in wanted:
            continue
        if slug in duplicated:
            continue
        if slug in found:
            del found[slug]
            duplicated.add(slug)
            continue
        found[slug] = row
    return found
