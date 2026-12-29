"""Deterministic matcher from ``polymarket_sports:<league>-*`` slugs to Kalshi binary contracts."""

from __future__ import annotations

import calendar
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from difflib import SequenceMatcher

from rivus.adapters.kalshi.market_data.constant import (
    ESPN_NBA_TEAM_NAME_TO_CODE,
    ESPN_NFL_TEAM_NAME_TO_CODE,
    ESPN_NHL_TEAM_NAME_TO_CODE,
    KALSHI_CBB_GAME_SERIES,
    KALSHI_CHAMPIONSHIP_CLOSE_AFTER_DAYS,
    KALSHI_CHAMPIONSHIP_CLOSE_BEFORE_DAYS,
    KALSHI_CHAMPIONSHIP_PAIR_CLOSE_MAX_DELTA,
    KALSHI_EXPECTED_GAME_DURATION,
    KALSHI_GAME_END_MAX_DELTA,
    KALSHI_NBA_CUP_SERIES,
    KALSHI_NBA_GAME_SERIES,
    KALSHI_NFL_CHAMPIONSHIP_SERIES,
    KALSHI_NFL_GAME_SERIES,
    KALSHI_NHL_GAME_SERIES,
    KALSHI_SLUG_DATE_TOLERANCE_DAYS,
    KALSHI_TENNIS_EXPECTED_MATCH_DURATION,
    KALSHI_TENNIS_MATCH_END_MAX_EARLY,
    KALSHI_TENNIS_MATCH_END_MAX_LATE,
    KALSHI_TENNIS_SERIES_BY_TOUR,
    KALSHI_TENNIS_SLUG_DATE_TOLERANCE_DAYS,
    KALSHI_TO_POLYMARKET_NBA_TEAM,
    KALSHI_TO_POLYMARKET_NFL_TEAM,
    KALSHI_TO_POLYMARKET_NHL_TEAM,
    POLYMARKET_NBA_TEAM_CODES,
    POLYMARKET_NFL_TEAM_CODES,
    POLYMARKET_NHL_TEAM_CODES,
)
from rivus.adapters.kalshi.market_data.errors import KalshiOrientationError
from rivus.adapters.kalshi.market_data.types import (
    KalshiCbbMatchQuery,
    KalshiCutoff,
    KalshiLeagueMatchSpec,
    KalshiMarketStatus,
    KalshiMarketSummary,
    KalshiMatchQuery,
    KalshiSportsMatch,
    KalshiTennisMatchQuery,
    ParsedCbbSlug,
    ParsedSportsSlug,
    ParsedTennisSlug,
)
from rivus.adapters.polymarket.game_markets.cbb_teams import canonical_cbb_school_name
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX

_SLUG_RE = re.compile(r"^([a-z0-9]+)-([a-z]{2,4})-([a-z]{2,4})-(\d{4}-\d{2}-\d{2})$")
_CBB_SLUG_RE = re.compile(r"^cbb-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2})$")
_TENNIS_SLUG_RE = re.compile(r"^(atp|wta)-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2})$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TRANSLITERATE_CHARS = str.maketrans(
    {
        "ł": "l",
        "ø": "o",
        "đ": "d",
        "ð": "d",
        "þ": "th",
        "ß": "ss",
    }
)
_SURNAME_PARTICLES = frozenset(
    {
        "al",
        "da",
        "das",
        "de",
        "del",
        "dela",
        "den",
        "der",
        "di",
        "do",
        "dos",
        "du",
        "el",
        "la",
        "le",
        "san",
        "st",
        "van",
        "von",
    }
)
_MIN_FIRST_NAME_SIMILARITY = 0.65
_MONTH_BY_ABBR: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_TERMINAL_MARKET_STATUSES = frozenset(
    {
        KalshiMarketStatus.CLOSED,
        KalshiMarketStatus.FINALIZED,
        KalshiMarketStatus.SETTLED,
    }
)

NFL_MATCH_SPEC = KalshiLeagueMatchSpec(
    league_code="nfl",
    game_series=KALSHI_NFL_GAME_SERIES,
    championship_series=KALSHI_NFL_CHAMPIONSHIP_SERIES,
    team_codes=POLYMARKET_NFL_TEAM_CODES,
    kalshi_team_aliases=KALSHI_TO_POLYMARKET_NFL_TEAM,
    espn_team_name_to_code=ESPN_NFL_TEAM_NAME_TO_CODE,
)

NBA_MATCH_SPEC = KalshiLeagueMatchSpec(
    league_code="nba",
    game_series=KALSHI_NBA_GAME_SERIES,
    championship_series=KALSHI_NBA_CUP_SERIES,
    team_codes=POLYMARKET_NBA_TEAM_CODES,
    kalshi_team_aliases=KALSHI_TO_POLYMARKET_NBA_TEAM,
    espn_team_name_to_code=ESPN_NBA_TEAM_NAME_TO_CODE,
)

NHL_MATCH_SPEC = KalshiLeagueMatchSpec(
    league_code="nhl",
    game_series=KALSHI_NHL_GAME_SERIES,
    championship_series=(),
    team_codes=POLYMARKET_NHL_TEAM_CODES,
    kalshi_team_aliases=KALSHI_TO_POLYMARKET_NHL_TEAM,
    espn_team_name_to_code=ESPN_NHL_TEAM_NAME_TO_CODE,
)


def normalize_kalshi_team(code: str, aliases: Mapping[str, str]) -> str:
    """Map a Kalshi team ticker code to the canonical lowercase Polymarket league code."""
    lowered = code.strip().lower()
    return aliases.get(lowered, lowered)


def normalize_kalshi_nfl_team(code: str) -> str:
    """Map a Kalshi NFL team ticker code to the canonical lowercase Polymarket NFL code."""
    return normalize_kalshi_team(code, KALSHI_TO_POLYMARKET_NFL_TEAM)


def normalize_kalshi_nba_team(code: str) -> str:
    """Map a Kalshi NBA team ticker code to the canonical lowercase Polymarket NBA code."""
    return normalize_kalshi_team(code, KALSHI_TO_POLYMARKET_NBA_TEAM)


def normalize_kalshi_nhl_team(code: str) -> str:
    """Map a Kalshi NHL team ticker code to the canonical lowercase Polymarket NHL code."""
    return normalize_kalshi_team(code, KALSHI_TO_POLYMARKET_NHL_TEAM)


def parse_polymarket_sports_slug(slug: str, spec: KalshiLeagueMatchSpec) -> ParsedSportsSlug:
    """Parse and validate a bare ``<league>-<away>-<home>-<YYYY-MM-DD>`` slug."""
    bare = slug.removeprefix(SPORTS_PREFIX)
    match = _SLUG_RE.match(bare)
    if match is None:
        raise ValueError(f"invalid Polymarket {spec.league_code.upper()} slug {slug!r}")
    league_prefix, away_team, home_team, raw_date = match.groups()
    if league_prefix != spec.league_code:
        raise ValueError(
            f"expected {spec.league_code!r} slug prefix, got {league_prefix!r} in {slug!r}"
        )
    if away_team not in spec.team_codes:
        raise ValueError(
            f"unknown {spec.league_code.upper()} away team code {away_team!r} in slug {slug!r}"
        )
    if home_team not in spec.team_codes:
        raise ValueError(
            f"unknown {spec.league_code.upper()} home team code {home_team!r} in slug {slug!r}"
        )
    if away_team == home_team:
        raise ValueError(f"duplicate team code {home_team!r} in slug {slug!r}")
    game_date = date.fromisoformat(raw_date)
    return ParsedSportsSlug(
        slug=bare,
        league_code=spec.league_code,
        away_team=away_team,
        home_team=home_team,
        game_date=game_date,
    )


def parse_polymarket_nfl_slug(slug: str) -> ParsedSportsSlug:
    """Parse and validate a bare ``nfl-<away>-<home>-<YYYY-MM-DD>`` slug."""
    return parse_polymarket_sports_slug(slug, NFL_MATCH_SPEC)


def parse_polymarket_nba_slug(slug: str) -> ParsedSportsSlug:
    """Parse and validate a bare ``nba-<away>-<home>-<YYYY-MM-DD>`` slug."""
    return parse_polymarket_sports_slug(slug, NBA_MATCH_SPEC)


def parse_polymarket_nhl_slug(slug: str) -> ParsedSportsSlug:
    """Parse and validate a bare ``nhl-<away>-<home>-<YYYY-MM-DD>`` slug."""
    return parse_polymarket_sports_slug(slug, NHL_MATCH_SPEC)


def verify_espn_home_team(
    slug_home_team: str,
    espn_home_name: str,
    slug: str,
    *,
    team_name_to_code: Mapping[str, str] = ESPN_NFL_TEAM_NAME_TO_CODE,
    league_label: str = "NFL",
) -> None:
    """Assert that ESPN's home team name agrees with the slug's home team code."""
    normalized = " ".join(espn_home_name.strip().lower().split())
    espn_code = team_name_to_code.get(normalized)
    if espn_code is None:
        raise KalshiOrientationError(
            f"unmapped ESPN {league_label} home team {espn_home_name!r} for slug {slug!r}"
        )
    if espn_code != slug_home_team:
        raise KalshiOrientationError(
            f"home-team orientation mismatch for {slug!r}: slug home is {slug_home_team!r} "
            f"but ESPN home team {espn_home_name!r} maps to {espn_code!r}"
        )


def is_market_historical(market: KalshiMarketSummary, cutoff: KalshiCutoff) -> bool:
    """Determine whether ``market``'s candlesticks live under ``/historical/markets``."""
    if market.is_historical:
        return True
    if market.settlement_ts is not None and market.settlement_ts < cutoff.market_settled_ts:
        return True
    return False


def _parse_game_event_ticker(event_ticker: str, series_ticker: str) -> tuple[date, str] | None:
    prefix = f"{series_ticker}-"
    if not event_ticker.startswith(prefix):
        return None
    tail = event_ticker.removeprefix(prefix)
    match = re.match(r"^(\d{2})([A-Z]{3})(\d{2})([A-Z0-9]+(?:-[A-Z0-9]+)*)$", tail)
    if match is None:
        return None
    yy_str, mon_str, dd_str, teams_token = match.groups()
    month = _MONTH_BY_ABBR.get(mon_str)
    if month is None:
        return None
    year = 2000 + int(yy_str)
    day = int(dd_str)
    _, max_day = calendar.monthrange(year, month)
    if not (1 <= day <= max_day):
        return None
    return date(year, month, day), teams_token


def _market_team_code(
    market: KalshiMarketSummary,
    spec: KalshiLeagueMatchSpec,
) -> str | None:
    prefix = f"{market.event_ticker}-"
    if not market.ticker.startswith(prefix):
        return None
    suffix = market.ticker.removeprefix(prefix)
    if not suffix or "-" in suffix:
        return None
    normalized = normalize_kalshi_team(suffix, spec.kalshi_team_aliases)
    if normalized not in spec.team_codes:
        return None
    return normalized


def _index_event_teams(
    event_markets: Sequence[KalshiMarketSummary],
    spec: KalshiLeagueMatchSpec,
) -> dict[str, KalshiMarketSummary]:
    team_map: dict[str, KalshiMarketSummary] = {}
    for market in event_markets:
        code = _market_team_code(market, spec)
        if code is None:
            continue
        existing = team_map.get(code)
        if existing is None or market.volume > existing.volume:
            team_map[code] = market
    return team_map


def _market_reference_end_time(
    market: KalshiMarketSummary,
    *,
    min_end: datetime | None = None,
    max_end: datetime | None = None,
) -> datetime | None:
    """Reference end time for ``market``, falling back on terminal markets if out of bounds."""
    if market.status not in _TERMINAL_MARKET_STATUSES:
        return market.expected_expiration_time or market.close_time
    candidates = [
        ts
        for ts in (market.close_time, market.settlement_ts, market.expected_expiration_time)
        if ts is not None
    ]
    if not candidates:
        return None
    if min_end is not None or max_end is not None:
        for ts in candidates:
            if (min_end is None or ts >= min_end) and (max_end is None or ts <= max_end):
                return ts
    return candidates[0]


def _match_game_series(
    parsed: ParsedSportsSlug,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    spec: KalshiLeagueMatchSpec,
    *,
    kickoff_utc: datetime | None,
) -> KalshiSportsMatch | None:
    events: dict[str, list[KalshiMarketSummary]] = defaultdict(list)
    for market in markets:
        if market.series_ticker == spec.game_series:
            events[market.event_ticker].append(market)

    best_key: tuple[int, int, float, float, str] | None = None
    best_match: KalshiSportsMatch | None = None
    max_delta_s = KALSHI_GAME_END_MAX_DELTA.total_seconds()
    expected_end = kickoff_utc + KALSHI_EXPECTED_GAME_DURATION if kickoff_utc is not None else None

    for event_ticker, event_markets in sorted(events.items()):
        parsed_event = _parse_game_event_ticker(event_ticker, spec.game_series)
        if parsed_event is None:
            continue
        event_date, teams_token = parsed_event
        date_delta = abs((event_date - parsed.game_date).days)
        if date_delta > KALSHI_SLUG_DATE_TOLERANCE_DAYS:
            continue
        team_map = _index_event_teams(event_markets, spec)
        home_market = team_map.get(parsed.home_team)
        away_market = team_map.get(parsed.away_team)
        if home_market is None or away_market is None:
            continue
        if home_market.ticker == away_market.ticker:
            continue
        event_volume = sum(m.volume for m in event_markets)
        if event_volume <= 0.0:
            continue

        time_tie = 0.0
        if expected_end is not None:
            ref_end = _market_reference_end_time(
                home_market,
                min_end=expected_end - KALSHI_GAME_END_MAX_DELTA,
                max_end=expected_end + KALSHI_GAME_END_MAX_DELTA,
            )
            if ref_end is not None:
                time_err_s = abs((ref_end - expected_end).total_seconds())
                if time_err_s > max_delta_s:
                    continue
                time_tie = -time_err_s

        prefix = f"{event_ticker}-"
        away_suffix = away_market.ticker.removeprefix(prefix)
        home_suffix = home_market.ticker.removeprefix(prefix)
        same_order = 1 if teams_token == f"{away_suffix}{home_suffix}" else 0
        candidate_key = (same_order, -date_delta, time_tie, event_volume, event_ticker)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_match = KalshiSportsMatch(
                slug=parsed.slug,
                instrument_id=f"{SPORTS_PREFIX}{parsed.slug}",
                series_ticker=spec.game_series,
                event_ticker=event_ticker,
                home_ticker=home_market.ticker,
                away_ticker=away_market.ticker,
                home_team=parsed.home_team,
                away_team=parsed.away_team,
                is_historical=is_market_historical(home_market, cutoff),
                event_volume=event_volume,
                close_time=home_market.close_time,
            )
    return best_match


def _date_within_championship_window(candidate: date, game_date: date) -> bool:
    delta_days = (candidate - game_date).days
    return (
        -KALSHI_CHAMPIONSHIP_CLOSE_BEFORE_DAYS <= delta_days <= KALSHI_CHAMPIONSHIP_CLOSE_AFTER_DAYS
    )


def _championship_pair_matches_game(
    home_market: KalshiMarketSummary,
    away_market: KalshiMarketSummary,
    event_markets: Sequence[KalshiMarketSummary],
    game_date: date,
    spec: KalshiLeagueMatchSpec,
) -> bool:
    """Confirm a championship futures pair represents the actual 2-team championship game."""
    if home_market.volume <= 0.0 or away_market.volume <= 0.0:
        return False
    if home_market.close_time is not None and away_market.close_time is not None:
        if (
            abs(home_market.close_time - away_market.close_time)
            > KALSHI_CHAMPIONSHIP_PAIR_CLOSE_MAX_DELTA
        ):
            return False
        if _date_within_championship_window(home_market.close_time.date(), game_date):
            return True
    if (
        home_market.status is KalshiMarketStatus.ACTIVE
        and away_market.status is KalshiMarketStatus.ACTIVE
    ):
        exp = home_market.expected_expiration_time or away_market.expected_expiration_time
        if exp is not None and _date_within_championship_window(exp.date(), game_date):
            active_teams = {
                code
                for m in event_markets
                if m.status is KalshiMarketStatus.ACTIVE and (code := _market_team_code(m, spec))
            }
            if active_teams == {
                _market_team_code(home_market, spec),
                _market_team_code(away_market, spec),
            }:
                return True
    return False


def _match_championship_series(
    parsed: ParsedSportsSlug,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    spec: KalshiLeagueMatchSpec,
) -> KalshiSportsMatch | None:
    if not spec.championship_series:
        return None
    championship_set = frozenset(spec.championship_series)
    events: dict[tuple[str, str], list[KalshiMarketSummary]] = defaultdict(list)
    for market in markets:
        if market.series_ticker in championship_set:
            events[(market.series_ticker, market.event_ticker)].append(market)

    best_key: tuple[float, str] | None = None
    best_match: KalshiSportsMatch | None = None
    for (series_ticker, event_ticker), event_markets in sorted(events.items()):
        team_map = _index_event_teams(event_markets, spec)
        home_market = team_map.get(parsed.home_team)
        away_market = team_map.get(parsed.away_team)
        if home_market is None or away_market is None:
            continue
        if home_market.ticker == away_market.ticker:
            continue
        if not _championship_pair_matches_game(
            home_market, away_market, event_markets, parsed.game_date, spec
        ):
            continue
        pair_volume = home_market.volume + away_market.volume
        candidate_key = (pair_volume, event_ticker)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_match = KalshiSportsMatch(
                slug=parsed.slug,
                instrument_id=f"{SPORTS_PREFIX}{parsed.slug}",
                series_ticker=series_ticker,
                event_ticker=event_ticker,
                home_ticker=home_market.ticker,
                away_ticker=away_market.ticker,
                home_team=parsed.home_team,
                away_team=parsed.away_team,
                is_historical=is_market_historical(home_market, cutoff),
                event_volume=pair_volume,
                close_time=home_market.close_time,
            )
    return best_match


def match_sports_game(
    query: KalshiMatchQuery,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    spec: KalshiLeagueMatchSpec,
) -> KalshiSportsMatch | None:
    """Match a Polymarket sports slug to its Kalshi home/away YES contracts."""
    parsed = parse_polymarket_sports_slug(query.slug, spec)
    if query.espn_home_name is not None:
        verify_espn_home_team(
            parsed.home_team,
            query.espn_home_name,
            parsed.slug,
            team_name_to_code=spec.espn_team_name_to_code,
            league_label=spec.league_code.upper(),
        )
    direct = _match_game_series(parsed, markets, cutoff, spec, kickoff_utc=query.kickoff_utc)
    if direct is not None:
        return direct
    return _match_championship_series(parsed, markets, cutoff, spec)


def match_nfl_game(
    slug: str,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    *,
    espn_home_name: str | None = None,
    kickoff_utc: datetime | None = None,
) -> KalshiSportsMatch | None:
    """Match a Polymarket NFL game slug to ``KXNFLGAME`` or NFL championship contracts."""
    return match_sports_game(
        KalshiMatchQuery(slug=slug, espn_home_name=espn_home_name, kickoff_utc=kickoff_utc),
        markets,
        cutoff,
        NFL_MATCH_SPEC,
    )


def match_nba_game(
    slug: str,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    *,
    espn_home_name: str | None = None,
    kickoff_utc: datetime | None = None,
) -> KalshiSportsMatch | None:
    """Match a Polymarket NBA game slug to ``KXNBAGAME`` or ``KXNBACUP`` contracts."""
    return match_sports_game(
        KalshiMatchQuery(slug=slug, espn_home_name=espn_home_name, kickoff_utc=kickoff_utc),
        markets,
        cutoff,
        NBA_MATCH_SPEC,
    )


def match_nhl_game(
    slug: str,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
    *,
    espn_home_name: str | None = None,
    kickoff_utc: datetime | None = None,
) -> KalshiSportsMatch | None:
    """Match a Polymarket NHL game slug to ``KXNHLGAME`` contracts."""
    return match_sports_game(
        KalshiMatchQuery(slug=slug, espn_home_name=espn_home_name, kickoff_utc=kickoff_utc),
        markets,
        cutoff,
        NHL_MATCH_SPEC,
    )


def parse_polymarket_cbb_slug(slug: str) -> ParsedCbbSlug:
    """Parse and validate a bare ``cbb-<away>-<home>-<YYYY-MM-DD>`` slug (2-7+ char tokens)."""
    bare = slug.removeprefix(SPORTS_PREFIX)
    match = _CBB_SLUG_RE.match(bare)
    if match is None:
        raise ValueError(f"invalid Polymarket CBB slug {slug!r}")
    away_token, home_token, raw_date = match.groups()
    if away_token == home_token:
        raise ValueError(f"duplicate team token {home_token!r} in slug {slug!r}")
    game_date = date.fromisoformat(raw_date)
    return ParsedCbbSlug(
        slug=bare,
        away_slug_token=away_token,
        home_slug_token=home_token,
        game_date=game_date,
    )


def _dedupe_cbb_event_markets(
    event_markets: Sequence[KalshiMarketSummary],
) -> tuple[KalshiMarketSummary, KalshiMarketSummary] | None:
    by_ticker: dict[str, KalshiMarketSummary] = {}
    for market in event_markets:
        if market.series_ticker != KALSHI_CBB_GAME_SERIES:
            continue
        existing = by_ticker.get(market.ticker)
        if existing is None or market.volume > existing.volume:
            by_ticker[market.ticker] = market
    if len(by_ticker) != 2:
        return None
    keys = sorted(by_ticker)
    return by_ticker[keys[0]], by_ticker[keys[1]]


def index_cbb_events(
    markets: Sequence[KalshiMarketSummary],
) -> dict[str, tuple[KalshiMarketSummary, KalshiMarketSummary]]:
    """Group ``KXNCAAMBGAME`` 2-market events by ``event_ticker``; excludes all other series."""
    grouped: dict[str, list[KalshiMarketSummary]] = defaultdict(list)
    for market in markets:
        if market.series_ticker == KALSHI_CBB_GAME_SERIES:
            grouped[market.event_ticker].append(market)
    indexed: dict[str, tuple[KalshiMarketSummary, KalshiMarketSummary]] = {}
    for event_ticker, event_markets in grouped.items():
        pair = _dedupe_cbb_event_markets(event_markets)
        if pair is not None:
            indexed[event_ticker] = pair
    return indexed


def _resolve_cbb_event_pair(
    event_markets: Sequence[KalshiMarketSummary],
    home_school: str,
    away_school: str,
) -> tuple[KalshiMarketSummary, KalshiMarketSummary] | None:
    pair = _dedupe_cbb_event_markets(event_markets)
    if pair is None:
        return None
    m0, m1 = pair
    s0 = canonical_cbb_school_name(m0.yes_sub_title)
    s1 = canonical_cbb_school_name(m1.yes_sub_title)
    if not s0 or not s1 or s0 == s1:
        return None
    if s0 == home_school and s1 == away_school:
        return (m0, m1)
    if s1 == home_school and s0 == away_school:
        return (m1, m0)
    return None


def match_cbb_game(
    query: KalshiCbbMatchQuery,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
) -> KalshiSportsMatch | None:
    """Match a Polymarket CBB game to its ``KXNCAAMBGAME`` home/away YES contracts."""
    return match_cbb_game_in_events(query, index_cbb_events(markets), cutoff)


def match_cbb_game_in_events(
    query: KalshiCbbMatchQuery,
    events: Mapping[str, Sequence[KalshiMarketSummary]],
    cutoff: KalshiCutoff,
) -> KalshiSportsMatch | None:
    """Match a CBB game against pre-indexed ``KXNCAAMBGAME`` events by canonical school name.

    Matches ESPN ``(home_school, away_school)`` against Kalshi ``market.yes_sub_title`` (never
    ticker codes, which suffer 13 D-I collisions), within ``±1`` day and the standard game-end
    kickoff window. Strictly returns ``None`` on any tie or ambiguity.
    """
    parsed = parse_polymarket_cbb_slug(query.slug)
    home_school = canonical_cbb_school_name(query.home_school)
    away_school = canonical_cbb_school_name(query.away_school)
    if not home_school or not away_school or home_school == away_school:
        return None

    max_delta_s = KALSHI_GAME_END_MAX_DELTA.total_seconds()
    expected_end = (
        query.kickoff_utc + KALSHI_EXPECTED_GAME_DURATION if query.kickoff_utc is not None else None
    )
    candidates: list[tuple[tuple[int, float], KalshiSportsMatch]] = []

    for event_ticker, event_markets in sorted(events.items()):
        parsed_event = _parse_game_event_ticker(event_ticker, KALSHI_CBB_GAME_SERIES)
        if parsed_event is None:
            continue
        event_date, _teams_token = parsed_event
        date_delta = abs((event_date - parsed.game_date).days)
        if date_delta > KALSHI_SLUG_DATE_TOLERANCE_DAYS:
            continue
        resolved = _resolve_cbb_event_pair(event_markets, home_school, away_school)
        if resolved is None:
            continue
        home_market, away_market = resolved
        event_volume = home_market.volume + away_market.volume
        if event_volume <= 0.0:
            continue
        time_tie = 0.0
        if expected_end is not None:
            ref_end = _market_reference_end_time(
                home_market,
                min_end=expected_end - KALSHI_GAME_END_MAX_DELTA,
                max_end=expected_end + KALSHI_GAME_END_MAX_DELTA,
            )
            if ref_end is not None:
                time_err_s = abs((ref_end - expected_end).total_seconds())
                if time_err_s > max_delta_s:
                    continue
                time_tie = -time_err_s
        candidates.append(
            (
                (-date_delta, time_tie),
                KalshiSportsMatch(
                    slug=parsed.slug,
                    instrument_id=f"{SPORTS_PREFIX}{parsed.slug}",
                    series_ticker=KALSHI_CBB_GAME_SERIES,
                    event_ticker=event_ticker,
                    home_ticker=home_market.ticker,
                    away_ticker=away_market.ticker,
                    home_team=query.home_school,
                    away_team=query.away_school,
                    is_historical=is_market_historical(home_market, cutoff),
                    event_volume=event_volume,
                    close_time=home_market.close_time,
                ),
            )
        )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        return None
    return candidates[0][1]


def parse_polymarket_tennis_slug(slug: str) -> ParsedTennisSlug:
    """Parse and validate a bare ``(atp|wta)-<p1>-<p2>-<YYYY-MM-DD>`` singles slug."""
    bare = slug.removeprefix(SPORTS_PREFIX)
    match = _TENNIS_SLUG_RE.match(bare)
    if match is None:
        raise ValueError(f"invalid Polymarket tennis slug {slug!r}")
    tour_code, first_token, second_token, raw_date = match.groups()
    match_date = date.fromisoformat(raw_date)
    return ParsedTennisSlug(
        slug=bare,
        tour_code=tour_code,
        first_slug_token=first_token,
        second_slug_token=second_token,
        match_date=match_date,
    )


def is_doubles_player_name(name: str) -> bool:
    """True when ``name`` carries doubles pair delimiters (``/`` or ``&``)."""
    return "/" in name or "&" in name


def normalize_tennis_player_tokens(name: str) -> tuple[str, ...]:
    """Normalize a singles player name into lowercase ASCII tokens; empty on doubles/blank."""
    stripped = name.strip()
    if not stripped or is_doubles_player_name(stripped):
        return ()
    lowered = stripped.lower().translate(_TRANSLITERATE_CHARS)
    decomposed = unicodedata.normalize("NFKD", lowered)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    no_apostrophes = ascii_only.replace("'", "").replace("\u2019", "").replace("`", "")
    cleaned = _NON_ALNUM_RE.sub(" ", no_apostrophes).strip()
    if not cleaned:
        return ()
    return tuple(cleaned.split())


def normalize_tennis_player_name(name: str) -> str:
    """Return canonical space-separated lowercase ASCII player name, or empty string."""
    return " ".join(normalize_tennis_player_tokens(name))


def _fold_digraphs(token: str) -> str:
    return token.replace("ae", "a").replace("oe", "o").replace("ue", "u")


def _is_ordered_subsequence(shorter: tuple[str, ...], longer: tuple[str, ...]) -> bool:
    idx = 0
    for item in longer:
        if idx < len(shorter) and item == shorter[idx]:
            idx += 1
    return idx == len(shorter)


def _has_substantive_surname_token(tokens: tuple[str, ...]) -> bool:
    return any(tok not in _SURNAME_PARTICLES and len(tok) >= 2 for tok in tokens)


def _initials_prefix_match(given_a: tuple[str, ...], given_b: tuple[str, ...]) -> bool:
    """Match abbreviated initials (e.g. ``J.J.`` / ``JJ`` / ``J.``) against full given names."""
    if not given_a or not given_b:
        return False
    initials_a = "".join(tok[0] for tok in given_a)
    initials_b = "".join(tok[0] for tok in given_b)
    compact_a = "".join(given_a)
    compact_b = "".join(given_b)
    a_is_initials = all(len(tok) == 1 for tok in given_a) or (
        len(given_a) == 1 and len(given_a[0]) <= 2 and given_a[0] == initials_b
    )
    b_is_initials = all(len(tok) == 1 for tok in given_b) or (
        len(given_b) == 1 and len(given_b[0]) <= 2 and given_b[0] == initials_a
    )
    if a_is_initials and (
        compact_a == initials_b or (len(compact_a) == 1 and compact_a == initials_b[0])
    ):
        return True
    if b_is_initials and (
        compact_b == initials_a or (len(compact_b) == 1 and compact_b == initials_a[0])
    ):
        return True
    return False


def tennis_player_match_score(name_a: str, name_b: str) -> int:
    """Return a strict tiered player-name match score (0 = no match, 2..4 = match quality)."""
    ta = normalize_tennis_player_tokens(name_a)
    tb = normalize_tennis_player_tokens(name_b)
    if len(ta) < 2 or len(tb) < 2:
        return 0
    if ta == tb or (len(ta) == 2 and len(tb) == 2 and ta == (tb[1], tb[0])):
        return 4

    shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if (
        shorter[0] == longer[0]
        and _is_ordered_subsequence(shorter, longer)
        and _has_substantive_surname_token(shorter[1:])
    ):
        return 3

    if ta[-1] == tb[-1] and len(ta[-1]) >= 2 and ta[-1] not in _SURNAME_PARTICLES:
        if _initials_prefix_match(ta[:-1], tb[:-1]):
            return 3

    fa = tuple(_fold_digraphs(tok) for tok in ta)
    fb = tuple(_fold_digraphs(tok) for tok in tb)
    f_short, f_long = (fa, fb) if len(fa) <= len(fb) else (fb, fa)
    if (
        f_short[0] == f_long[0]
        and _is_ordered_subsequence(f_short, f_long)
        and _has_substantive_surname_token(f_short[1:])
    ):
        return 2

    if (
        ta[-1] == tb[-1]
        and len(ta[-1]) >= 3
        and ta[-1] not in _SURNAME_PARTICLES
        and ta[0][0] == tb[0][0]
        and len(ta[0]) >= 3
        and len(tb[0]) >= 3
        and SequenceMatcher(None, ta[0], tb[0]).ratio() >= _MIN_FIRST_NAME_SIMILARITY
    ):
        return 2

    return 0


def _kalshi_market_player_name(market: KalshiMarketSummary) -> str:
    sub = market.yes_sub_title.strip()
    if sub:
        return sub
    title = market.title.strip()
    if title.endswith(" wins"):
        return title.removesuffix(" wins").strip()
    return ""


def _resolve_tennis_event_pair(
    event_markets: Sequence[KalshiMarketSummary],
    home_player: str,
    away_player: str,
) -> tuple[KalshiMarketSummary, KalshiMarketSummary, int, int] | None:
    """Resolve strictly unambiguous ``(home_market, away_market, min_score, sum_score)``."""
    by_ticker: dict[str, KalshiMarketSummary] = {}
    for market in event_markets:
        existing = by_ticker.get(market.ticker)
        if existing is None or market.volume > existing.volume:
            by_ticker[market.ticker] = market
    if len(by_ticker) != 2:
        return None
    m0, m1 = (by_ticker[k] for k in sorted(by_ticker))
    n0 = _kalshi_market_player_name(m0)
    n1 = _kalshi_market_player_name(m1)
    if not n0 or not n1:
        return None

    direct = (
        tennis_player_match_score(home_player, n0),
        tennis_player_match_score(away_player, n1),
    )
    swapped = (
        tennis_player_match_score(home_player, n1),
        tennis_player_match_score(away_player, n0),
    )
    direct_ok = direct[0] > 0 and direct[1] > 0
    swapped_ok = swapped[0] > 0 and swapped[1] > 0
    if not direct_ok and not swapped_ok:
        return None
    if direct_ok and swapped_ok:
        direct_rank = (min(direct), sum(direct))
        swapped_rank = (min(swapped), sum(swapped))
        if direct_rank == swapped_rank:
            return None
        if direct_rank > swapped_rank:
            return (m0, m1, direct_rank[0], direct_rank[1])
        return (m1, m0, swapped_rank[0], swapped_rank[1])
    if direct_ok:
        return (m0, m1, min(direct), sum(direct))
    return (m1, m0, min(swapped), sum(swapped))


def _tennis_date_delta(
    event_date: date,
    parsed: ParsedTennisSlug,
    kickoff_utc: datetime | None,
) -> int | None:
    slug_delta = abs((event_date - parsed.match_date).days)
    if kickoff_utc is not None:
        date_delta = min(slug_delta, abs((event_date - kickoff_utc.date()).days))
        return date_delta if date_delta <= KALSHI_SLUG_DATE_TOLERANCE_DAYS else None
    return slug_delta if slug_delta <= KALSHI_TENNIS_SLUG_DATE_TOLERANCE_DAYS else None


def _tennis_time_tie(
    home_market: KalshiMarketSummary,
    kickoff_utc: datetime | None,
) -> float | None:
    if kickoff_utc is None:
        return 0.0
    min_end = kickoff_utc - KALSHI_TENNIS_MATCH_END_MAX_EARLY
    max_end = kickoff_utc + KALSHI_TENNIS_MATCH_END_MAX_LATE
    ref_end = _market_reference_end_time(home_market, min_end=min_end, max_end=max_end)
    if ref_end is None:
        return 0.0
    if ref_end < min_end or ref_end > max_end:
        return None
    expected_end = kickoff_utc + KALSHI_TENNIS_EXPECTED_MATCH_DURATION
    return -abs((ref_end - expected_end).total_seconds())


def index_tennis_events(
    markets: Sequence[KalshiMarketSummary], tour_code: str
) -> dict[tuple[str, str], list[KalshiMarketSummary]]:
    """Group a tour's markets by ``(series_ticker, event_ticker)``; build once per tour."""
    allowed_series = frozenset(KALSHI_TENNIS_SERIES_BY_TOUR[tour_code])
    events: dict[tuple[str, str], list[KalshiMarketSummary]] = defaultdict(list)
    for market in markets:
        if market.series_ticker in allowed_series:
            events[(market.series_ticker, market.event_ticker)].append(market)
    return events


def match_tennis_game(
    query: KalshiTennisMatchQuery,
    markets: Sequence[KalshiMarketSummary],
    cutoff: KalshiCutoff,
) -> KalshiSportsMatch | None:
    """Match a Polymarket ATP/WTA singles match to its Kalshi home/away YES contracts."""
    parsed = parse_polymarket_tennis_slug(query.slug)
    return match_tennis_game_in_events(
        query, index_tennis_events(markets, parsed.tour_code), cutoff
    )


def match_tennis_game_in_events(
    query: KalshiTennisMatchQuery,
    events: Mapping[tuple[str, str], Sequence[KalshiMarketSummary]],
    cutoff: KalshiCutoff,
) -> KalshiSportsMatch | None:
    """:func:`match_tennis_game` over events pre-indexed by :func:`index_tennis_events`."""
    parsed = parse_polymarket_tennis_slug(query.slug)
    home_tokens = normalize_tennis_player_tokens(query.home_player)
    away_tokens = normalize_tennis_player_tokens(query.away_player)
    if len(home_tokens) < 2 or len(away_tokens) < 2 or home_tokens == away_tokens:
        return None

    best_key: tuple[int, int, int, float, float, str] | None = None
    best_match: KalshiSportsMatch | None = None

    for (series_ticker, event_ticker), event_markets in sorted(events.items()):
        parsed_event = _parse_game_event_ticker(event_ticker, series_ticker)
        if parsed_event is None:
            continue
        date_delta = _tennis_date_delta(parsed_event[0], parsed, query.kickoff_utc)
        if date_delta is None:
            continue
        resolved = _resolve_tennis_event_pair(
            event_markets,
            query.home_player,
            query.away_player,
        )
        if resolved is None:
            continue
        home_market, away_market, pair_min, pair_sum = resolved
        event_volume = home_market.volume + away_market.volume
        if event_volume <= 0.0:
            continue
        time_tie = _tennis_time_tie(home_market, query.kickoff_utc)
        if time_tie is None:
            continue

        candidate_key = (pair_min, pair_sum, -date_delta, time_tie, event_volume, event_ticker)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_match = KalshiSportsMatch(
                slug=parsed.slug,
                instrument_id=f"{SPORTS_PREFIX}{parsed.slug}",
                series_ticker=series_ticker,
                event_ticker=event_ticker,
                home_ticker=home_market.ticker,
                away_ticker=away_market.ticker,
                home_team=query.home_player,
                away_team=query.away_player,
                is_historical=is_market_historical(home_market, cutoff),
                event_volume=event_volume,
                close_time=home_market.close_time,
            )
    return best_match
