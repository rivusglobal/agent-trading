"""ESPN dated NBA scoreboard as the live game-discovery source.

``cdn.nba.com`` answers 403 from our hosts. ESPN carries no NBA 10-digit game id, so a game
discovered here lives in the ESPN id namespace; callers consult the stored (NBA id) schedule first.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from rivus.adapters.espn.constant import (
    ESPN_NBA_EXHIBITION_ABBREVIATIONS,
    ESPN_NBA_GAME_STATUS_BY_STATE,
    ESPN_NBA_GAME_TYPE_BY_COMPETITION_TYPE,
    ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE,
)
from rivus.adapters.espn.market_data.constant import (
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_REQUEST_TIMEOUT_SECONDS,
    ESPN_TO_NBA_TRICODE,
    ESPN_USER_AGENT,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.types import (
    EspnCompetitor,
    EspnEvent,
    EspnScoreboard,
    NbaFeedGame,
    ParsedScoreboardEvent,
)
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.market_data.constant import (
    NBA_TRICODES,
    SCOREBOARD_EVENT_NON_NBA_CLUB_REASON,
    SCOREBOARD_EVENT_NOT_PLAYED_REASON,
    SCOREBOARD_EVENT_OTHER_ET_DAY_REASON,
    SCOREBOARD_EVENT_UNMAPPED_TYPE_REASON,
    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_SCHEDULE_ET_ZONE,
    NbaGameType,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit


class EspnNbaScoreboardError(ValueError):
    """An ESPN event carries a season type or status the feed has no mapping for."""

    def __init__(self, espn_event_id: str, reason: str) -> None:
        super().__init__(f"ESPN NBA event {espn_event_id}: {reason}")
        self.espn_event_id = espn_event_id


logger = logging.getLogger(__name__)

_HTTP_OK = 200


def fetch_espn_scoreboard(et_date: str) -> EspnScoreboard:
    """The raw ESPN scoreboard payload of one ET day."""
    response = requests.get(
        ESPN_NBA_SCOREBOARD_URL,
        params={"dates": et_date.replace("-", "")},
        headers={"User-Agent": ESPN_USER_AGENT},
        timeout=ESPN_REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code != _HTTP_OK:
        raise EspnRequestError(
            ESPN_NBA_SCOREBOARD_URL,
            f"HTTP {response.status_code} for dates={et_date}",
            False,
            response.status_code,
        )
    return response.json()


def _competitor_score(event_id: str, competitor: EspnCompetitor, *, required: bool) -> int | None:
    """The competitor's score. A finished game with no score is ``None``.

    ``universe_games`` leaves that game off the window and keeps the other dates.
    A score that is present but not an integer still raises.
    """
    raw = competitor.get("score")
    if raw is None or raw == "":
        if required:
            logger.warning(
                "espn_nba_scoreboard_finished_game_has_no_score espn_event_id=%s",
                event_id,
            )
        return None
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise EspnNbaScoreboardError(event_id, f"score {raw!r} is not an integer") from exc


def _tricode(event_id: str, espn_abbreviation: str, *, allow_non_nba: bool) -> str | None:
    """The NBA or exhibition tricode of an ESPN abbreviation; ``None`` for a non-NBA club/roster.

    An abbreviation outside both sets is tolerated only in preseason events (season type 1:
    foreign clubs, some with an empty abbreviation) and All-Star / Rising Stars exhibition events
    (historical and future non-NBA exhibition rosters such as ``EAST``/``WEST``, ``LEB``/``GIA``,
    ``DUR``, ``STE``, or ``USA``). Outside those exhibition segments an unknown or empty
    abbreviation is a mapping gap and raises, failing the whole window so a competitive NBA game
    is never dropped silently.
    """
    tricode = ESPN_TO_NBA_TRICODE.get(espn_abbreviation, espn_abbreviation)
    if tricode in NBA_TRICODES or tricode in ESPN_NBA_EXHIBITION_ABBREVIATIONS:
        return tricode
    if allow_non_nba:
        return None
    raise EspnNbaScoreboardError(event_id, f"unknown team abbreviation {espn_abbreviation!r}")


_SKIP_REASON_MAX_CHARS = 200
_SEASON_TYPE_MAX_CHARS = 20
_ESPN_SEASON_TYPE_REGULAR = 2
_ESPN_COMPETITION_TYPE_STANDARD = "STD"
_RISING_STARS_HEADLINE_MARKER = "rising stars"


def _is_rising_stars_competition(competition: Mapping[str, object]) -> bool:
    """True when ESPN tags a season-type-2 ``STD`` Rising Stars game via competition event notes."""
    notes = competition.get("notes")
    if not isinstance(notes, list):
        return False
    for note in notes:
        if not isinstance(note, dict):
            continue
        if note.get("type") != "event":
            continue
        headline = note.get("headline")
        if isinstance(headline, str) and _RISING_STARS_HEADLINE_MARKER in headline.casefold():
            return True
    return False


def _has_both_nba_teams(competition: Mapping[str, object]) -> bool:
    competitors = competition.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        return False
    for competitor in competitors:
        if not isinstance(competitor, dict):
            return False
        team = competitor.get("team")
        if not isinstance(team, dict):
            return False
        abbr = team.get("abbreviation", "")
        if not isinstance(abbr, str):
            return False
        if ESPN_TO_NBA_TRICODE.get(abbr, abbr) not in NBA_TRICODES:
            return False
    return True


def _resolve_game_type(
    season_type: int,
    competition_type: str,
    competition: Mapping[str, object],
) -> NbaGameType | None:
    if competition_type in ESPN_NBA_GAME_TYPE_BY_COMPETITION_TYPE:
        return ESPN_NBA_GAME_TYPE_BY_COMPETITION_TYPE[competition_type]
    if (
        season_type == _ESPN_SEASON_TYPE_REGULAR
        and competition_type == _ESPN_COMPETITION_TYPE_STANDARD
        and _is_rising_stars_competition(competition)
        and not _has_both_nba_teams(competition)
    ):
        return NbaGameType.ALL_STAR
    if season_type in ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE:
        return ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE[season_type]
    return None


def resolve_espn_scoreboard_game_type(
    event: Mapping[str, object],
    *,
    league_code: str = "nba",
) -> NbaGameType | None:
    """Classify an ESPN scoreboard event's ``NbaGameType`` without raising on missing metadata.

    For ``league_code == "nba"`` this applies competition-type overrides (``ALLSTAR``, ``CC``,
    and Rising Stars notes) before ``season.type``. For other ESPN leagues it maps
    ``season.type`` via ``ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE`` only so NBA-only competition codes
    never misclassify another sport. Returns ``None`` when ``season.type`` is missing, malformed,
    or unmapped.
    """
    season = event.get("season")
    if not isinstance(season, Mapping):
        return None
    raw_season_type = season.get("type")
    if isinstance(raw_season_type, bool) or not isinstance(raw_season_type, int):
        return None
    if league_code != "nba":
        return ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE.get(raw_season_type)
    competitions = event.get("competitions")
    competition = (
        competitions[0]
        if isinstance(competitions, list) and competitions and isinstance(competitions[0], Mapping)
        else None
    )
    if competition is None:
        return ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE.get(raw_season_type)
    comp_type_obj = competition.get("type")
    raw_comp_type = (
        comp_type_obj.get("abbreviation") if isinstance(comp_type_obj, Mapping) else None
    )
    competition_type = raw_comp_type if isinstance(raw_comp_type, str) else ""
    return _resolve_game_type(raw_season_type, competition_type, competition)


def games_from_espn_scoreboard(payload: EspnScoreboard, et_date: str) -> list[NbaFeedGame]:
    """Parse one ET day's ESPN scoreboard into feed game dicts.

    A game whose ET tip-off date is not ``et_date`` is a different day's game and is dropped
    (ESPN groups a scoreboard by ET day, so this is a cross-check, not a filter in practice).
    A postponed or cancelled game (``state`` "post" without ``completed``) will not be played
    and is skipped with a WARNING naming it. An event whose season type is not in the type table
    is skipped with an ERROR naming it (its type is never guessed, and one odd card must not
    hide the day's other games). So is a PRESEASON event (``NbaGameType.PRESEASON``) of an NBA
    team against a non-NBA club (an international side, whatever its abbreviation, even an empty
    one: not in the NBA universe), and an All-Star or Rising Stars exhibition event
    (``NbaGameType.ALL_STAR``) with non-NBA roster abbreviations outside
    ``ESPN_NBA_EXHIBITION_ABBREVIATIONS``. An unmapped status state, any unknown or empty
    abbreviation on a regular-season, playoff, play-in, or Cup final game, or a preseason unknown
    team facing an exhibition or unknown team raises :class:`EspnNbaScoreboardError`.
    """
    games: list[NbaFeedGame] = []
    for event in payload["events"]:
        games.extend(_parse_event(event, et_date).games)
    return games


def _parse_event(event: EspnEvent, et_date: str) -> ParsedScoreboardEvent:
    """One event as its game, or the specific reason the parser drops it by design.

    Each by-design drop is logged here and returns its own specific reason (not played, other ET
    day, unmapped type, non-NBA club). An event that cannot be mapped raises.
    """
    event_id = str(event["id"])
    competition = event["competitions"][0]
    status = event["status"]["type"]
    if status["state"] == "post" and not status["completed"]:
        logger.warning(
            "espn_nba_scoreboard_game_not_played",
            extra={
                "espn_event_id": display_id(event_id),
                "status": display_id(str(status["name"])),
                "et_date": et_date,
            },
        )
        return ParsedScoreboardEvent.dropped(SCOREBOARD_EVENT_NOT_PLAYED_REASON)
    tipoff_et = (
        datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
        .astimezone(ZoneInfo(NBA_SCHEDULE_ET_ZONE))
        .date()
        .isoformat()
    )
    if tipoff_et != et_date:
        logger.warning(
            "espn_nba_scoreboard_game_other_et_day",
            extra={
                "espn_event_id": display_id(event_id),
                "tipoff_et": tipoff_et,
                "et_date": et_date,
            },
        )
        return ParsedScoreboardEvent.dropped(
            f"{SCOREBOARD_EVENT_OTHER_ET_DAY_REASON}: tip-off ET date {tipoff_et}"
        )
    season_type = int(event["season"]["type"])
    competition_type = competition["type"]["abbreviation"]
    game_type = _resolve_game_type(season_type, competition_type, competition)
    if game_type is None:
        logger.error(
            "espn_nba_scoreboard_event_type_unmapped",
            extra={
                "espn_event_id": display_id(event_id),
                "season_type": str(season_type)[:_SEASON_TYPE_MAX_CHARS],
                "competition_type": display_id(str(competition_type)),
                "et_date": et_date,
            },
        )
        return ParsedScoreboardEvent.dropped(
            f"{SCOREBOARD_EVENT_UNMAPPED_TYPE_REASON}: "
            f"season type {str(season_type)[:_SEASON_TYPE_MAX_CHARS]}"
        )
    if status["state"] not in ESPN_NBA_GAME_STATUS_BY_STATE:
        raise EspnNbaScoreboardError(event_id, f"unmapped ESPN status state {status['state']!r}")
    by_side = {c["homeAway"]: c for c in competition["competitors"]}
    # ESPN omits the ``abbreviation`` key entirely for a club it has no code for (e.g. event
    # 401717012, preseason "Ulm" at Portland). Absent is the same as the empty abbreviation:
    # preseason non-NBA clubs and All-Star/Rising Stars non-NBA rosters are skipped with an ERROR,
    # while competitive NBA games raise loudly.
    home_abbreviation = by_side["home"]["team"].get("abbreviation", "")
    away_abbreviation = by_side["away"]["team"].get("abbreviation", "")
    allow_non_nba = game_type in (NbaGameType.PRESEASON, NbaGameType.ALL_STAR)
    home = _tricode(event_id, home_abbreviation, allow_non_nba=allow_non_nba)
    away = _tricode(event_id, away_abbreviation, allow_non_nba=allow_non_nba)
    if home is None or away is None:
        nba_side = away if home is None else home
        if game_type is not NbaGameType.ALL_STAR and nba_side not in NBA_TRICODES:
            unknown = home_abbreviation if home is None else away_abbreviation
            raise EspnNbaScoreboardError(event_id, f"unknown team abbreviation {unknown!r}")
        logger.error(
            "espn_nba_scoreboard_non_nba_team_event_skipped",
            extra={
                "espn_event_id": display_id(event_id),
                "home_abbreviation": display_id(str(home_abbreviation)),
                "away_abbreviation": display_id(str(away_abbreviation)),
                "et_date": et_date,
            },
        )
        return ParsedScoreboardEvent.dropped(SCOREBOARD_EVENT_NON_NBA_CLUB_REASON)
    finished = bool(status["completed"])
    game: NbaFeedGame = {
        "gameId": event_id,
        "espnEventId": event_id,
        "gameType": game_type.value,
        "gameDateEst": tipoff_et,
        "homeTeam": {"teamTricode": home},
        "awayTeam": {"teamTricode": away},
        "gameStatus": ESPN_NBA_GAME_STATUS_BY_STATE[status["state"]],
        "homeScore": _competitor_score(event_id, by_side["home"], required=finished),
        "awayScore": _competitor_score(event_id, by_side["away"], required=finished),
        "tipoffUtc": event["date"],
    }
    return ParsedScoreboardEvent.game(game)


def games_and_skips_from_espn_scoreboard(
    payload: EspnScoreboard, et_date: str
) -> tuple[list[NbaFeedGame], list[SkippedScoreboardUnit]]:
    """Like :func:`games_from_espn_scoreboard`, but one bad event never fails the day.

    An unmappable event is logged ERROR ``espn_nba_scoreboard_event_skipped`` and
    returned in the skip list with its reason; events the strict parser drops by design
    carry their specific cause. Reasons are fixed text plus trusted values only;
    ESPN-supplied strings stay in the log.
    """
    games: list[NbaFeedGame] = []
    skipped: list[SkippedScoreboardUnit] = []
    for event in payload["events"]:
        if not isinstance(event, dict):
            raise TypeError(f"ESPN scoreboard event is a {type(event).__name__}, not an object")
        event_id = str(event.get("id"))
        try:
            parsed = _parse_event(event, et_date)
        except (
            EspnNbaScoreboardError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            AttributeError,
            OverflowError,
        ) as exc:
            logger.exception(
                "espn_nba_scoreboard_event_skipped",
                extra={
                    "espn_event_id": display_id(event_id),
                    "et_date": et_date,
                    "reason": f"{stored_class_name(exc)}: {exc}"[:_SKIP_REASON_MAX_CHARS],
                },
            )
            skipped.append(
                SkippedScoreboardUnit.game(et_date, event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON)
            )
            continue
        games.extend(parsed.games)
        if not parsed.games:
            # Dropped by design; the reason names the specific cause (it is still a unit that
            # did not trade).
            skipped.append(SkippedScoreboardUnit.game(et_date, event_id, parsed.drop_reason))
    return games, skipped


def espn_games(et_date: str) -> list[NbaFeedGame]:
    """Today's (``et_date``) NBA games from ESPN; raises when ESPN refuses or is unreachable."""
    return games_from_espn_scoreboard(fetch_espn_scoreboard(et_date), et_date)
