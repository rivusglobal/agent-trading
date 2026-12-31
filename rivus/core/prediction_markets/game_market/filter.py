"""One ``asset_class: "game_market"`` ``prediction_universes`` filter."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from pydantic import StrictStr, TypeAdapter, ValidationError

from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_MAX_DAY,
    GAME_MARKET_MAX_RANGE_DAYS,
    GAME_MARKET_MIN_DAY,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import any_league_spec
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

DEFAULT_GAME_MARKET_TYPES: tuple[GameMarketType, ...] = (GameMarketType.MONEYLINE,)
_VALID_GAME_MARKET_TYPES: tuple[str, ...] = tuple(mt.value for mt in GameMarketType)
_MARKET_TYPES_ADAPTER: TypeAdapter[tuple[StrictStr, ...]] = TypeAdapter(tuple[StrictStr, ...])


def parse_game_market_league(raw: object) -> LeagueSpec | VenueOnlyLeagueSpec:
    """Parse and resolve a required ``league`` code against the league tables."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"game_market filter needs a string 'league', got {raw!r}")
    return any_league_spec(raw)


def parse_game_market_types(raw: object) -> tuple[GameMarketType, ...]:
    """Parse an optional ``market_types`` declaration; defaults to ``(MONEYLINE,)`` when omitted."""
    if raw is None:
        return DEFAULT_GAME_MARKET_TYPES
    try:
        items = _MARKET_TYPES_ADAPTER.validate_python(raw)
    except ValidationError as exc:
        raise ValueError(
            "game_market filter market_types must be a non-empty list of "
            f"{list(_VALID_GAME_MARKET_TYPES)}, got {raw!r}"
        ) from exc
    if not items:
        raise ValueError(
            f"game_market filter market_types must be non-empty ({list(_VALID_GAME_MARKET_TYPES)})"
        )
    parsed: list[GameMarketType] = []
    for item in items:
        try:
            market_type = GameMarketType(item)
        except ValueError:
            raise ValueError(
                f"game_market filter market_types entry {item!r} is not supported "
                f"(valid: {list(_VALID_GAME_MARKET_TYPES)})"
            ) from None
        if market_type not in parsed:
            parsed.append(market_type)
    return tuple(parsed)


@dataclass(frozen=True)
class GameMarketFilter:
    """A league, inclusive game (slug) date range, and opt-in market types to resolve."""

    league: LeagueSpec | VenueOnlyLeagueSpec
    first_day: date
    last_day: date
    bar_frequency: str | None = None
    market_types: tuple[GameMarketType, ...] = DEFAULT_GAME_MARKET_TYPES

    @property
    def effective_frequency(self) -> str:
        """The run frequency this filter resolves against (explicit override or league native)."""
        return self.league.bar_frequency.value if self.bar_frequency is None else self.bar_frequency

    @property
    def includes_line_markets(self) -> bool:
        """True when spreads and/or totals are explicitly opted in."""
        return any(mt is not GameMarketType.MONEYLINE for mt in self.market_types)

    def __post_init__(self) -> None:
        if not self.market_types:
            raise ValueError("GameMarketFilter.market_types must be non-empty")
        if self.includes_line_markets and not self.league.has_gamestate:
            line_types = [
                mt.value for mt in self.market_types if mt is not GameMarketType.MONEYLINE
            ]
            raise ValueError(
                f"game_market line markets ({line_types}) are only supported for ESPN-joined "
                f"leagues, not venue-only league {self.league.code!r}"
            )
        if self.bar_frequency is not None and not self.league.supports_frequency(
            self.bar_frequency
        ):
            supported = ", ".join(freq.value for freq in self.league.supported_bar_frequencies)
            raise ValueError(
                f"GameMarketFilter.bar_frequency {self.bar_frequency!r} is not supported by "
                f"{self.league.code!r} (supported: {supported})"
            )

    @classmethod
    def from_dict(cls, filt_dict: Mapping[str, object]) -> GameMarketFilter:
        """Parse ``{"league", "start_date", "end_date"}`` plus optional ``"market_types"``;
        ISO dates, no date defaults.

        Raises ``ValueError`` for a missing or non-string key, a bad date, an inverted range,
        or invalid ``market_types``, and ``UnknownLeagueError`` for a league code not in the table.
        """
        league = parse_game_market_league(filt_dict.get("league"))
        values: dict[str, str] = {}
        for key in ("start_date", "end_date"):
            value = filt_dict.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"game_market filter needs a string {key!r}, got {value!r}")
            values[key] = value
        first_day = date.fromisoformat(values["start_date"])
        last_day = date.fromisoformat(values["end_date"])
        if first_day > last_day:
            raise ValueError(
                f"game_market filter start_date {first_day} is after end_date {last_day}"
            )
        if first_day < GAME_MARKET_MIN_DAY or last_day > GAME_MARKET_MAX_DAY:
            raise ValueError(
                f"game_market filter dates must lie in {GAME_MARKET_MIN_DAY}..{GAME_MARKET_MAX_DAY}"
            )
        span_days = (last_day - first_day).days + 1
        if span_days > GAME_MARKET_MAX_RANGE_DAYS:
            raise ValueError(
                f"game_market filter spans {span_days} days; the maximum is "
                f"{GAME_MARKET_MAX_RANGE_DAYS} (one scoreboard request per day)"
            )
        market_types = parse_game_market_types(filt_dict.get("market_types"))
        if "require_bars" in filt_dict:
            logger.warning("require_bars_ignored", extra={"asset_class": "game_market"})
        return cls(league, first_day, last_day, market_types=market_types)
