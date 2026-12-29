"""A ``JsonGet`` that asks each (url, params) once for its own lifetime."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rivus.core.prediction_markets.game_market.json_get import JsonGet


def memoized_json_get(inner: JsonGet) -> JsonGet:
    """Wrap ``inner`` so a repeated request is answered from the first response.

    One resolve joins the same Gamma window and ESPN scoreboard days once per game and per
    object kind; the cache lives as long as the returned function, so it is one resolve's. A
    failure is not cached: it raises on every call.
    """
    answers: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any] | list[Any]] = {}

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, Any] | list[Any]:
        key = (url, tuple(sorted(params.items())))
        if key not in answers:
            answers[key] = inner(url, params)
        return answers[key]

    return get_json
