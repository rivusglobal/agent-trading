"""The league row of a game slug or a sports game instrument id."""

from __future__ import annotations

import calendar
import re
from datetime import date

from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    GAME_MARKET_MAX_DAY,
    GAME_MARKET_MIN_DAY,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import (
    LEAGUE_BY_CODE,
    VENUE_ONLY_LEAGUE_BY_CODE,
    any_league_spec,
)
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec


def game_slug(instrument_id: str) -> str:
    """The venue event slug of a sports game instrument id."""
    if not instrument_id.startswith(GAME_MARKET_INSTRUMENT_PREFIX):
        raise ValueError(f"{instrument_id!r} is not a {GAME_MARKET_INSTRUMENT_PREFIX}<slug> id")
    return instrument_id.removeprefix(GAME_MARKET_INSTRUMENT_PREFIX)


def _compile_slug_shape(code: str) -> re.Pattern[str]:
    return re.compile(
        rf"{re.escape(code)}-[a-z0-9]+-[a-z0-9]+-(?P<day>[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})"
    )


_SLUG_SHAPE_BY_CODE: dict[str, re.Pattern[str]] = {
    code: _compile_slug_shape(code) for code in (*LEAGUE_BY_CODE, *VENUE_ONLY_LEAGUE_BY_CODE)
}


def _slug_shape(code: str) -> re.Pattern[str]:
    compiled = _SLUG_SHAPE_BY_CODE.get(code)
    return compiled if compiled is not None else _compile_slug_shape(code)


_SPREAD_MARKET_SUFFIX = r"-spread-(?:home|away)-[0-9]+pt[0-9]+"
_TOTAL_MARKET_SUFFIX = r"-total-[0-9]+pt[0-9]+"
_LINE_MARKET_SUFFIX = rf"(?:{_SPREAD_MARKET_SUFFIX}|{_TOTAL_MARKET_SUFFIX})"
_LINE_MARKET_SUFFIX_END_RE = re.compile(rf"{_LINE_MARKET_SUFFIX}$")
_LINE_MARKET_SLUG_RE = re.compile(rf"(.+-[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}){_LINE_MARKET_SUFFIX}")
_SPREAD_MARKET_SLUG_RE = re.compile(rf".+-[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}{_SPREAD_MARKET_SUFFIX}")
_TOTAL_MARKET_SLUG_RE = re.compile(rf".+-[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}{_TOTAL_MARKET_SUFFIX}")


def base_game_slug(slug: str) -> str:
    """The underlying ``<league>-<away>-<home>-YYYY-MM-DD`` slug (strips any line-market suffix)."""
    return _LINE_MARKET_SUFFIX_END_RE.sub("", slug)


def is_line_market_slug(slug: str, game: str | None = None) -> bool:
    """True for a spread or total market slug ``<game slug>-<line>`` (of ``game`` when given)."""
    match = _LINE_MARKET_SLUG_RE.fullmatch(slug)
    return match is not None and (game is None or match[1] == game)


def slug_market_type(slug: str) -> GameMarketType:
    """The market family of ``slug`` (spread, total, or moneyline)."""
    if _SPREAD_MARKET_SLUG_RE.fullmatch(slug):
        return GameMarketType.SPREADS
    if _TOTAL_MARKET_SLUG_RE.fullmatch(slug):
        return GameMarketType.TOTALS
    return GameMarketType.MONEYLINE


def league_of_slug(slug: str) -> LeagueSpec | VenueOnlyLeagueSpec:
    """The row of the league code heading ``slug`` (``<code>-<away>-<home>-YYYY-MM-DD``, plus the
    line suffix of a spread or total market).

    Raises ``UnknownLeagueError`` for a code with no row (a league is never guessed) and
    ``ValueError`` for a slug of any other shape: the slug becomes part of a storage key, so only
    the join's own slug shape (lowercase alphanumeric tokens and a date) may pass.
    """
    league = any_league_spec(slug.partition("-")[0])
    game = base_game_slug(slug)
    if not _slug_shape(league.code).fullmatch(game):
        raise ValueError(f"{slug!r} is not a {league.code}-<away>-<home>-YYYY-MM-DD game slug")
    return league


def slug_date(slug: str) -> date | None:
    """The game date of a conforming slug (moneyline or line market), ``None`` for any other.

    The non-raising twin of :func:`league_of_slug` for slugs read back from shared storage, where
    a malformed one must be skipped by the caller (loudly), not abort every reader.
    """
    code = slug.partition("-")[0]
    if code not in LEAGUE_BY_CODE and code not in VENUE_ONLY_LEAGUE_BY_CODE:
        return None
    match = _slug_shape(code).fullmatch(base_game_slug(slug))
    if match is None:
        return None
    year, month, day = (int(part) for part in match["day"].split("-"))
    if not (1 <= year <= 9999 and 1 <= month <= 12):
        return None
    if not (1 <= day <= calendar.monthrange(year, month)[1]):
        return None
    return date(year, month, day)


def validated_sports_league_code(slug: str) -> str | None:
    """Canonical allowlisted league code for a conforming moneyline or ESPN-joined line slug,
    or ``None`` when ``slug`` has an unknown league, malformed shape, impossible/out-of-range
    date, or a line suffix on a venue-only league (``has_gamestate=False``).

    Safe to interpolate into a storage key prefix ``bar/polymarket_sports_<code>-`` because the
    returned value is always a checked-in ``LeagueSpec.code`` / ``VenueOnlyLeagueSpec.code``
    (``[a-z0-9]+``).
    """
    day = slug_date(slug)
    if day is None or not GAME_MARKET_MIN_DAY <= day <= GAME_MARKET_MAX_DAY:
        return None
    code = slug.partition("-")[0]
    if is_line_market_slug(slug):
        league = LEAGUE_BY_CODE.get(code)
        return league.code if league is not None and league.has_gamestate else None
    spec = LEAGUE_BY_CODE.get(code) or VENUE_ONLY_LEAGUE_BY_CODE.get(code)
    return spec.code if spec is not None else None
