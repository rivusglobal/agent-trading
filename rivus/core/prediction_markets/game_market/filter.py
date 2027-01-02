"""One ``asset_class: "game_market"`` ``prediction_universes`` filter."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, ValidationError

from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_MAX_DAY,
    GAME_MARKET_MAX_RANGE_DAYS,
    GAME_MARKET_MIN_DAY,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import any_league_spec
from rivus.core.prediction_markets.game_market.nba_feed_game_types import parse_nba_feed_game_types
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

DEFAULT_GAME_MARKET_TYPES: tuple[GameMarketType, ...] = (GameMarketType.MONEYLINE,)
_VALID_GAME_MARKET_TYPES: tuple[str, ...] = tuple(mt.value for mt in GameMarketType)
_MARKET_TYPES_ADAPTER: TypeAdapter[tuple[StrictStr, ...]] = TypeAdapter(tuple[StrictStr, ...])
_REQUIRED_STR_ADAPTER: TypeAdapter[StrictStr] = TypeAdapter(StrictStr)


class _GameMarketFilterWire(BaseModel):
    model_config = ConfigDict(extra="allow")

    league: object = None
    start_date: object = None
    end_date: object = None
    market_types: object = None
    game_types: object = None
    calendar_years: object = None
    min_games_played: object = None


def _require_filter_str(raw: object, key: str, *, strip: bool) -> str:
    try:
        value = _REQUIRED_STR_ADAPTER.validate_python(raw)
    except ValidationError:
        raise ValueError(f"game_market filter needs a string {key!r}, got {raw!r}") from None
    if not (value.strip() if strip else value):
        raise ValueError(f"game_market filter needs a string {key!r}, got {raw!r}")
    return value


def _parse_optional_iso_date(raw: object, key: str) -> date | None:
    if raw is None:
        return None
    return date.fromisoformat(_require_filter_str(raw, key, strip=False))


def parse_game_market_league(raw: object) -> LeagueSpec | VenueOnlyLeagueSpec:
    """Parse and resolve a required ``league`` code against the league tables."""
    return any_league_spec(_require_filter_str(raw, "league", strip=True))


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


def parse_game_market_game_types(raw: object) -> tuple[str, ...] | None:
    """Parse optional ``game_types``; ``None`` leaves game types unrestricted.

    Normalizes string entries (strip and lowercase), deduplicates preserving order, and validates
    via :func:`parse_nba_feed_game_types` so empty sequences, non-sequences, and unknown values
    raise ``ValueError``.
    """
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise TypeError(
            "game_market filter game_types must be a list or tuple of strings, "
            f"got {type(raw).__name__}"
        )
    normalized: list[object] = [
        entry.strip().lower() if isinstance(entry, str) else entry for entry in raw
    ]
    parsed = parse_nba_feed_game_types(normalized)
    return tuple(dict.fromkeys(game_type.value for game_type in parsed))


def parse_game_market_calendar_years(raw: object) -> tuple[int, ...] | None:
    """Parse optional ``calendar_years``; ``None`` leaves years unrestricted.

    Requires a non-empty list or tuple of 4-digit integers within
    ``GAME_MARKET_MIN_DAY.year..GAME_MARKET_MAX_DAY.year`` (rejecting booleans, non-integers,
    strings, empty sequences, and out-of-range values). Deduplicates preserving order.
    """
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise TypeError(
            "game_market filter calendar_years must be a list or tuple of integers, "
            f"got {type(raw).__name__}"
        )
    if not raw:
        raise ValueError("game_market filter calendar_years must be non-empty when provided")
    min_year = GAME_MARKET_MIN_DAY.year
    max_year = GAME_MARKET_MAX_DAY.year
    years: list[int] = []
    for entry in raw:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise TypeError(
                f"game_market filter calendar_years entries must be integers, got {entry!r}"
            )
        if not min_year <= entry <= max_year:
            raise ValueError(
                f"game_market filter calendar_years entry {entry} must lie in "
                f"{min_year}..{max_year}"
            )
        years.append(entry)
    return tuple(dict.fromkeys(years))


def parse_game_market_min_games_played(raw: object) -> int | None:
    """Parse optional ``min_games_played``; ``None`` leaves games played unrestricted.

    Requires a non-negative integer (rejecting booleans, floats, strings, and negatives).
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"game_market filter min_games_played must be an integer, got {raw!r}")
    if raw < 0:
        raise ValueError(f"game_market filter min_games_played must be non-negative, got {raw}")
    return raw


@dataclass(frozen=True)
class GameMarketFilter:
    """A league, optional inclusive game (slug) date range, market types, and optional game filters.

    ``first_day`` and ``last_day`` may be omitted (open-ended); when both are provided they must
    be ordered and stay within ``GAME_MARKET_MAX_RANGE_DAYS``. ``game_types``, ``calendar_years``,
    and ``min_games_played`` are ``None`` when unrestricted; matching fails closed whenever an
    active constraint lacks the required game metadata.
    """

    league: LeagueSpec | VenueOnlyLeagueSpec
    first_day: date | None = None
    last_day: date | None = None
    bar_frequency: str | None = None
    market_types: tuple[GameMarketType, ...] = DEFAULT_GAME_MARKET_TYPES
    game_types: tuple[str, ...] | None = None
    calendar_years: tuple[int, ...] | None = None
    min_games_played: int | None = None

    @property
    def effective_frequency(self) -> str:
        """The run frequency this filter resolves against (explicit override or league native)."""
        return self.league.bar_frequency.value if self.bar_frequency is None else self.bar_frequency

    @property
    def includes_line_markets(self) -> bool:
        """True when spreads and/or totals are explicitly opted in."""
        return any(mt is not GameMarketType.MONEYLINE for mt in self.market_types)

    def matches_day(self, day: date | None) -> bool:
        """True iff ``day`` satisfies ``first_day``, ``last_day``, and ``calendar_years``.

        Fails closed (returns ``False``) when ``day`` is ``None`` and any date or year bound is
        set.
        """
        has_bound = (
            self.first_day is not None
            or self.last_day is not None
            or self.calendar_years is not None
        )
        if day is None:
            return not has_bound
        if self.first_day is not None and day < self.first_day:
            return False
        if self.last_day is not None and day > self.last_day:
            return False
        if self.calendar_years is not None and day.year not in self.calendar_years:
            return False
        return True

    def matches_game(
        self,
        *,
        day: date | None = None,
        game_type: str | None = None,
        home_games_played: int | None = None,
        away_games_played: int | None = None,
    ) -> bool:
        """True iff game metadata satisfies every active filter constraint.

        Fails closed (returns ``False``) whenever a constraint is active and its corresponding
        metadata value is missing or unparseable.
        """
        if not self.matches_day(day):
            return False
        if self.game_types is not None:
            if not isinstance(game_type, str):
                return False
            normalized = game_type.strip().lower()
            if not normalized or normalized not in self.game_types:
                return False
        if self.min_games_played is not None:
            if (
                isinstance(home_games_played, bool)
                or not isinstance(home_games_played, int)
                or isinstance(away_games_played, bool)
                or not isinstance(away_games_played, int)
            ):
                return False
            if (
                home_games_played < self.min_games_played
                or away_games_played < self.min_games_played
            ):
                return False
        return True

    def __post_init__(self) -> None:
        if self.first_day is not None and not (
            GAME_MARKET_MIN_DAY <= self.first_day <= GAME_MARKET_MAX_DAY
        ):
            raise ValueError(
                f"game_market filter dates must lie in {GAME_MARKET_MIN_DAY}..{GAME_MARKET_MAX_DAY}"
            )
        if self.last_day is not None and not (
            GAME_MARKET_MIN_DAY <= self.last_day <= GAME_MARKET_MAX_DAY
        ):
            raise ValueError(
                f"game_market filter dates must lie in {GAME_MARKET_MIN_DAY}..{GAME_MARKET_MAX_DAY}"
            )
        if self.first_day is not None and self.last_day is not None:
            if self.first_day > self.last_day:
                raise ValueError(
                    f"game_market filter start_date {self.first_day} is after "
                    f"end_date {self.last_day}"
                )
            span_days = (self.last_day - self.first_day).days + 1
            if span_days > GAME_MARKET_MAX_RANGE_DAYS:
                raise ValueError(
                    f"game_market filter spans {span_days} days; the maximum is "
                    f"{GAME_MARKET_MAX_RANGE_DAYS} (one scoreboard request per day)"
                )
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
        if self.game_types is not None:
            object.__setattr__(self, "game_types", parse_game_market_game_types(self.game_types))
        if self.calendar_years is not None:
            object.__setattr__(
                self, "calendar_years", parse_game_market_calendar_years(self.calendar_years)
            )
        if self.min_games_played is not None:
            object.__setattr__(
                self,
                "min_games_played",
                parse_game_market_min_games_played(self.min_games_played),
            )

    @classmethod
    def from_dict(cls, filt_dict: object) -> GameMarketFilter:
        """Parse ``{"league"}`` plus optional ``start_date``, ``end_date``, ``market_types``,
        ``game_types``, ``calendar_years``, and ``min_games_played``.

        Raises ``ValueError`` for a missing or invalid field, an inverted or over-wide range,
        or invalid filter values, and ``UnknownLeagueError`` for a league code not in the table.
        """
        try:
            wire = _GameMarketFilterWire.model_validate(filt_dict)
        except ValidationError as exc:
            raise ValueError(f"game_market filter must be a mapping, got {filt_dict!r}") from exc
        league = parse_game_market_league(wire.league)
        first_day = _parse_optional_iso_date(wire.start_date, "start_date")
        last_day = _parse_optional_iso_date(wire.end_date, "end_date")
        market_types = parse_game_market_types(wire.market_types)
        game_types = parse_game_market_game_types(wire.game_types)
        calendar_years = parse_game_market_calendar_years(wire.calendar_years)
        min_games_played = parse_game_market_min_games_played(wire.min_games_played)
        if wire.model_extra and "require_bars" in wire.model_extra:
            logger.warning("require_bars_ignored", extra={"asset_class": "game_market"})
        return cls(
            league,
            first_day,
            last_day,
            market_types=market_types,
            game_types=game_types,
            calendar_years=calendar_years,
            min_games_played=min_games_played,
        )
