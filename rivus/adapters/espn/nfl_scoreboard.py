"""Strict ESPN NFL scoreboard parser for pre-kickoff schedule fatigue and injury matching.

Reads ONLY the ESPN scoreboard endpoint (``events[].season``, ``events[].week``,
``competitions[].date``, ``competitions[].status``, ``competitions[].neutralSite``,
``competitions[].venue.id``, and ``competitions[].competitors``). Never calls ``summary``
and never inspects ``summary.injuries[]``, observed weather, retractable roof state, or referees.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from rivus.adapters.espn.constant import (
    ESPN_NBA_GAME_STATUS_BY_STATE,
    ESPN_NFL_ALLSTAR_COMPETITION_TYPE,
    ESPN_NFL_PRO_BOWL_ABBR_TO_CONFERENCE,
    ESPN_NFL_PRO_BOWL_NAME_TO_CONFERENCE,
    ESPN_NFL_PRO_BOWL_TEAM_ID_TO_CONFERENCE,
    ESPN_NFL_SCOREBOARD_EXHIBITION_REASON,
    ESPN_NFL_SCOREBOARD_URL,
)
from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.errors import EspnNflScheduleFatigueError
from rivus.adapters.kalshi.market_data.constant import (
    ESPN_NFL_TEAM_NAME_TO_CODE,
    POLYMARKET_NFL_TEAM_CODES,
)
from rivus.core.market_data.constant import (
    SCOREBOARD_EVENT_NOT_PLAYED_REASON,
    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet

_EASTERN_TZ = ZoneInfo("America/New_York")

_ESPN_NFL_ABBR_TO_CANONICAL: dict[str, str] = {
    "LAR": "la",
    "WSH": "was",
}


@dataclass(frozen=True)
class NflScheduleGame:
    """One parsed ESPN NFL scoreboard event with canonical team codes and static venue id."""

    espn_event_id: str
    kickoff_utc: datetime
    et_date: date
    season_year: int | None
    season_type: int | None
    week: int | None
    completed: bool
    home_team_id: str
    away_team_id: str
    home_team_code: str
    away_team_code: str
    neutral_site: bool
    venue_id: str | None


@dataclass(frozen=True)
class NflScoreboardSkip:
    """Non-completed, exhibition, or malformed ESPN NFL scoreboard event excluded from history."""

    event_id: str | None
    reason: str
    detail: str


def _canonical_nfl_team_code(team: Mapping[str, object]) -> str | None:
    display_name = team.get("displayName")
    if isinstance(display_name, str) and display_name.strip():
        mapped = ESPN_NFL_TEAM_NAME_TO_CODE.get(display_name.strip().lower())
        if mapped is not None:
            return mapped
    abbr = team.get("abbreviation")
    if isinstance(abbr, str) and abbr.strip():
        upper = abbr.strip().upper()
        if upper in _ESPN_NFL_ABBR_TO_CANONICAL:
            return _ESPN_NFL_ABBR_TO_CANONICAL[upper]
        lower = upper.lower()
        if lower in POLYMARKET_NFL_TEAM_CODES:
            return lower
    return None


def _optional_int(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _parse_competitors(
    competitors: object,
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if not isinstance(competitors, list) or len(competitors) != 2:
        return None
    home: tuple[str, str] | None = None
    away: tuple[str, str] | None = None
    for comp in competitors:
        if not isinstance(comp, Mapping):
            return None
        side = comp.get("homeAway")
        team = comp.get("team")
        if not isinstance(team, Mapping):
            return None
        team_id = team.get("id")
        code = _canonical_nfl_team_code(team)
        if not isinstance(team_id, str) or not team_id.strip() or code is None:
            return None
        pair = (team_id.strip(), code)
        if side == "home":
            home = pair
        elif side == "away":
            away = pair
        else:
            return None
    if home is None or away is None or home[1] == away[1]:
        return None
    return home, away


def _pro_bowl_conference(team: Mapping[str, object]) -> str | None:
    if _canonical_nfl_team_code(team) is not None:
        return None
    matched: set[str] = set()
    raw_id = team.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        conf = ESPN_NFL_PRO_BOWL_TEAM_ID_TO_CONFERENCE.get(raw_id.strip())
        if conf is None:
            return None
        matched.add(conf)
    elif isinstance(raw_id, int) and not isinstance(raw_id, bool):
        conf = ESPN_NFL_PRO_BOWL_TEAM_ID_TO_CONFERENCE.get(str(raw_id))
        if conf is None:
            return None
        matched.add(conf)

    raw_abbr = team.get("abbreviation")
    if isinstance(raw_abbr, str) and raw_abbr.strip():
        conf = ESPN_NFL_PRO_BOWL_ABBR_TO_CONFERENCE.get(raw_abbr.strip().upper())
        if conf is None:
            return None
        matched.add(conf)

    raw_name = team.get("displayName")
    if isinstance(raw_name, str) and raw_name.strip():
        conf = ESPN_NFL_PRO_BOWL_NAME_TO_CONFERENCE.get(raw_name.strip().lower())
        if conf is None:
            return None
        matched.add(conf)

    if len(matched) != 1:
        return None
    return next(iter(matched))


def _has_team_identity(team: Mapping[str, object]) -> bool:
    raw_id = team.get("id")
    if (isinstance(raw_id, str) and raw_id.strip()) or (
        isinstance(raw_id, int) and not isinstance(raw_id, bool)
    ):
        return True
    for key in ("abbreviation", "displayName"):
        val = team.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


def _is_allstar_competition_type(competition: Mapping[str, object]) -> bool:
    comp_type = competition.get("type")
    if not isinstance(comp_type, Mapping):
        return False
    abbr = comp_type.get("abbreviation")
    return isinstance(abbr, str) and abbr.strip().upper() == ESPN_NFL_ALLSTAR_COMPETITION_TYPE


def _is_pro_bowl_exhibition(competition: Mapping[str, object]) -> bool:
    competitors = competition.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        return False
    sides: set[str] = set()
    teams: list[Mapping[str, object]] = []
    for comp in competitors:
        if not isinstance(comp, Mapping):
            return False
        side = comp.get("homeAway")
        team = comp.get("team")
        if side not in ("home", "away") or not isinstance(team, Mapping):
            return False
        if _canonical_nfl_team_code(team) is not None:
            return False
        sides.add(side)
        teams.append(team)
    if len(sides) != 2:
        return False
    conferences = {_pro_bowl_conference(team) for team in teams}
    if conferences == {"AFC", "NFC"}:
        return True
    return _is_allstar_competition_type(competition) and all(_has_team_identity(t) for t in teams)


def _status_code_and_completed(competition: Mapping[str, object]) -> tuple[int, bool] | None:
    status = competition.get("status")
    if not isinstance(status, Mapping):
        return None
    status_type = status.get("type")
    if not isinstance(status_type, Mapping):
        return None
    state = status_type.get("state")
    if not isinstance(state, str):
        return None
    code = ESPN_NBA_GAME_STATUS_BY_STATE.get(state)
    if code is None:
        return None
    completed = bool(status_type.get("completed")) or state == "post"
    return code, completed


def _venue_id(competition: Mapping[str, object]) -> str | None:
    venue = competition.get("venue")
    if not isinstance(venue, Mapping):
        return None
    raw_id = venue.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return str(raw_id)
    return None


def _season_and_week(event: Mapping[str, object]) -> tuple[int | None, int | None, int | None]:
    season = event.get("season")
    season_year = _optional_int(season.get("year")) if isinstance(season, Mapping) else None
    season_type = _optional_int(season.get("type")) if isinstance(season, Mapping) else None
    week_obj = event.get("week")
    week = _optional_int(week_obj.get("number")) if isinstance(week_obj, Mapping) else None
    return season_year, season_type, week


def nfl_games_and_skips_from_espn_scoreboard(
    payload: Mapping[str, object],
    et_date: str,
) -> tuple[list[NflScheduleGame], list[NflScoreboardSkip]]:
    """Parse one ESPN NFL scoreboard response into normalized games and skip records."""
    events = payload.get("events")
    if not isinstance(events, list):
        raise EspnNflScheduleFatigueError(
            f"ESPN NFL scoreboard payload for {et_date} is missing 'events'"
        )
    games: list[NflScheduleGame] = []
    skips: list[NflScoreboardSkip] = []
    for event in events:
        if not isinstance(event, Mapping):
            skips.append(
                NflScoreboardSkip(None, SCOREBOARD_EVENT_UNPARSEABLE_REASON, "event not mapping")
            )
            continue
        event_id = event.get("id")
        if not isinstance(event_id, str) or not event_id.strip():
            skips.append(
                NflScoreboardSkip(None, SCOREBOARD_EVENT_UNPARSEABLE_REASON, "missing event.id")
            )
            continue
        event_id = event_id.strip()
        comps = event.get("competitions")
        if not isinstance(comps, list) or not comps or not isinstance(comps[0], Mapping):
            skips.append(
                NflScoreboardSkip(
                    event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON, "missing competition"
                )
            )
            continue
        comp = comps[0]
        raw_date = comp.get("date") if comp.get("date") is not None else event.get("date")
        if not isinstance(raw_date, str):
            skips.append(
                NflScoreboardSkip(event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON, "missing date")
            )
            continue
        try:
            kickoff_utc = parse_espn_utc_timestamp(raw_date, f"nfl event {event_id}")
        except ValueError as exc:
            skips.append(NflScoreboardSkip(event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON, str(exc)))
            continue

        status = _status_code_and_completed(comp)
        teams = _parse_competitors(comp.get("competitors"))
        if status is not None and teams is None and _is_pro_bowl_exhibition(comp):
            skips.append(
                NflScoreboardSkip(
                    event_id,
                    ESPN_NFL_SCOREBOARD_EXHIBITION_REASON,
                    "pro bowl / all-star exhibition",
                )
            )
            continue
        if status is None or teams is None:
            skips.append(
                NflScoreboardSkip(
                    event_id,
                    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
                    "malformed status or competitors",
                )
            )
            continue
        _, completed = status
        status_obj = comp.get("status")
        status_type = status_obj.get("type") if isinstance(status_obj, Mapping) else None
        status_name = status_type.get("name") if isinstance(status_type, Mapping) else None
        if isinstance(status_name, str) and (
            "POSTPONED" in status_name.upper() or "CANCELED" in status_name.upper()
        ):
            skips.append(
                NflScoreboardSkip(
                    event_id, SCOREBOARD_EVENT_NOT_PLAYED_REASON, f"status={status_name}"
                )
            )
            continue

        (home_id, home_code), (away_id, away_code) = teams
        season_year, season_type, week = _season_and_week(event)
        neutral_site = bool(comp.get("neutralSite"))
        games.append(
            NflScheduleGame(
                espn_event_id=event_id,
                kickoff_utc=kickoff_utc,
                et_date=kickoff_utc.astimezone(_EASTERN_TZ).date(),
                season_year=season_year,
                season_type=season_type,
                week=week,
                completed=completed,
                home_team_id=home_id,
                away_team_id=away_id,
                home_team_code=home_code,
                away_team_code=away_code,
                neutral_site=neutral_site,
                venue_id=_venue_id(comp),
            )
        )
    return games, skips


def fetch_nfl_scoreboard_day(
    day: date, get_json: JsonGet
) -> tuple[list[NflScheduleGame], set[str]]:
    """Fetch and parse one ESPN NFL scoreboard date, raising on unparseable events."""
    et_date = day.isoformat()
    payload = get_json(ESPN_NFL_SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d")})
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise EspnNflScheduleFatigueError(
            f"ESPN NFL scoreboard payload for {et_date} is missing an 'events' array"
        )
    games, skips = nfl_games_and_skips_from_espn_scoreboard(payload, et_date)
    unparseable = [s for s in skips if s.reason == SCOREBOARD_EVENT_UNPARSEABLE_REASON]
    if unparseable:
        raise EspnNflScheduleFatigueError(
            f"ESPN NFL scoreboard for {et_date} had {len(unparseable)} unparseable event(s); "
            "refusing to compute incomplete NFL schedule state"
        )
    not_played = {
        s.event_id
        for s in skips
        if s.reason == SCOREBOARD_EVENT_NOT_PLAYED_REASON and s.event_id is not None
    }
    return games, not_played
