"""Typed reads of one Gamma moneyline market's fields; each raises
``GameMarketFetchError``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError


def moneyline_string_pair(market: Mapping[str, JsonValue], key: str, slug: str) -> list[str]:
    raw = market.get(key)
    try:
        value = json.loads(raw) if isinstance(raw, str) else None
    except (ValueError, RecursionError):
        value = None
    if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value)):
        raise GameMarketFetchError(
            f"{slug!r}: moneyline {key} is not a JSON array of two strings", check="not_string_pair"
        )
    return value


def moneyline_text(market: Mapping[str, JsonValue], key: str, slug: str) -> str:
    value = market.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GameMarketFetchError(
            f"{slug!r}: moneyline {key} is not a non-empty string", check="not_text"
        )
    return value


def moneyline_tick(market: Mapping[str, JsonValue], slug: str) -> Decimal:
    value = market.get("orderPriceMinTickSize")
    # A price tick lies strictly between 0 and 1: an int (10**400 overflows ``isfinite``), NaN and
    # infinity all fail this one comparison.
    if not isinstance(value, float) or not 0 < value < 1:
        raise GameMarketFetchError(
            f"{slug!r}: moneyline orderPriceMinTickSize is not a positive finite number below 1",
            check="tick_size",
        )
    return Decimal(str(value))


def moneyline_flag(market: Mapping[str, JsonValue], key: str, slug: str) -> bool:
    value = market.get(key)
    if not isinstance(value, bool):
        raise GameMarketFetchError(
            f"{slug!r}: moneyline {key} is not a boolean", check="not_boolean"
        )
    return value


def moneyline_utc(market: Mapping[str, JsonValue], key: str, slug: str) -> datetime:
    raw = moneyline_text(market, key, slug)
    try:
        moment = datetime.fromisoformat(raw)
        if moment.tzinfo is None:
            raise GameMarketFetchError(
                f"{slug!r}: moneyline {key} has no UTC offset", check="time_no_offset"
            )
        return moment.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise GameMarketFetchError(
            f"{slug!r}: moneyline {key} is not a representable ISO time", check="time_format"
        ) from None
