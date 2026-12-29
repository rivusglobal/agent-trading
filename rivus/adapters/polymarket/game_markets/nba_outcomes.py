"""Parse the ``outcomes`` field of a Gamma market (a list, or a JSON-encoded list of str)."""

from __future__ import annotations

import json

from rivus.adapters.polymarket.game_markets.nba_errors import NbaMarketUnmappableError
from rivus.core.market_data.constant import MAX_GAMMA_OUTCOMES_JSON_CHARS


def parse_gamma_outcomes(raw: object, slug: str) -> list[str]:
    """Gamma returns ``outcomes`` as a list or as a JSON-encoded string of a list of str."""
    parsed = raw
    if isinstance(raw, str):
        if len(raw) > MAX_GAMMA_OUTCOMES_JSON_CHARS:
            raise NbaMarketUnmappableError(
                f"Polymarket event {slug!r} has oversized outcomes string ({len(raw)} chars)"
            )
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError, RecursionError):
            raise NbaMarketUnmappableError(
                f"Polymarket event {slug!r} has non-JSON outcomes: {repr(raw)[:200]}"
            ) from None
    if not isinstance(parsed, list) or not all(isinstance(o, str) for o in parsed):
        raise NbaMarketUnmappableError(
            f"Polymarket event {slug!r} has malformed outcomes: {repr(raw)[:200]}"
        )
    return parsed
