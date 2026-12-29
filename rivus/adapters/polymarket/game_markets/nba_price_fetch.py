"""Resolve NBA games to their Polymarket moneyline markets (library owner).

Public read-only endpoints only (Gamma events and CLOB token metadata). A game without a
Polymarket market is a typed skip, never invented.
"""

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import requests

from rivus.adapters.espn.market_data import nba_data_client
from rivus.adapters.espn.market_data.nba_data_client import window_score
from rivus.adapters.espn.nba_game_event_resolver import fetch_day_events, select_game_event
from rivus.adapters.polymarket.game_markets.nba_errors import NbaEventResolutionError
from rivus.adapters.polymarket.game_markets.nba_teams import match_tricode
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.constant import NBA_DROP_LOG_MAX_CHARS
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.constant import GameMarketSkipReason, TeamMatchStatus
from rivus.core.prediction_markets.data.nba_schedule_constant import NBA_GAME_TYPE_BY_ID_PREFIX

logger = logging.getLogger(__name__)

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "Mozilla/5.0"

_PRE_GAME_HOURS = 2  # hours before tip-off to start capturing (pre-game market movement)
_POST_GAME_HOURS = 4  # hours after tip-off to capture (covers full game + OT)


def _get(base: str, path: str, params: Optional[dict] = None, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            resp = _SESSION.get(f"{base}{path}", params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in (429, 500, 502, 503, 504):
                if attempt == retries - 1:
                    raise
                time.sleep(2**attempt * (5 if status == 429 else 3))
            elif attempt == retries - 1:
                raise
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt * 2)
    raise RuntimeError("unreachable")


def _get_clob_tokens(condition_id: str) -> List[dict]:
    return _get(CLOB_API, f"/markets/{condition_id}").get("tokens", [])


def _find_yes_token(tokens: List[dict], slug: str, home: str, away: str) -> str:
    """The home team's token of a two-outcome moneyline market; raises ``GameMarketSkipError``.

    BOTH outcomes are resolved (whole-name matching) and must be two distinct teams that are
    exactly {home, away}: a first-match shortcut would accept ["Hornets", "Draw"] or
    ["Hornets", "Charlotte"]. A malformed token, an outcome that names no (or several) NBA
    teams, or a pair that is not this game's teams is a typed skip carrying the strings.
    """
    outcomes = tuple(str(tok.get("outcome")) for tok in tokens)

    def skip(reason: GameMarketSkipReason, detail: str) -> GameMarketSkipError:
        return GameMarketSkipError(slug, reason, home_team=home, outcomes=outcomes, detail=detail)

    if any(not tok.get("outcome") or not tok.get("token_id") for tok in tokens):
        raise skip(GameMarketSkipReason.MALFORMED_TOKEN, "token without outcome or token_id")
    if len(tokens) != 2:
        raise skip(
            GameMarketSkipReason.OUTCOMES_NOT_GAME_TEAMS, f"{len(tokens)} tokens, expected 2"
        )
    matches = [match_tricode(o) for o in outcomes]
    for found in matches:
        if found.status is TeamMatchStatus.AMBIGUOUS:
            raise skip(GameMarketSkipReason.AMBIGUOUS_OUTCOME, found.describe())
        if found.status is TeamMatchStatus.UNRESOLVED:
            raise skip(GameMarketSkipReason.UNRECOGNIZED_OUTCOME, found.describe())
    tricodes = [m.team_id for m in matches]
    if set(tricodes) != {home, away} or len(set(tricodes)) != 2:
        raise skip(
            GameMarketSkipReason.OUTCOMES_NOT_GAME_TEAMS,
            f"outcomes {list(outcomes)} map to {tricodes}, game is home={home} away={away}",
        )
    return tokens[tricodes.index(home)]["token_id"]


def _game_window(event: dict) -> Tuple[int, int]:
    # Anchor to the actual tip-off time from the Gamma event's startTime field.
    # Using midnight UTC as the anchor was wrong: the CLOB API caps at 600 results,
    # and pre-game daytime trading (13:00–22:59 UTC) consumes the cap before tip-off
    # (23:30–02:30 UTC). Games that cross midnight UTC (10:30 PM ET = 02:30 UTC next day)
    # were especially affected.
    # startTime is the scheduled game start in UTC, e.g. "YYYY-MM-DDTHH:MM:SSZ".
    start_time_str = event.get("startTime") or event.get("endDate", "")
    if not start_time_str:
        raise ValueError(f"Event has no startTime or endDate: {event.get('slug')}")
    tipoff = datetime.fromisoformat(start_time_str.replace("Z", "+00:00"))
    start_ts = int((tipoff - timedelta(hours=_PRE_GAME_HOURS)).timestamp())
    end_ts = int((tipoff + timedelta(hours=_POST_GAME_HOURS)).timestamp())
    return start_ts, end_ts


@dataclass(frozen=True)
class ResolvedGameMarket:
    """The Polymarket identifiers one NBA game resolves to (what the trade fetch reads)."""

    slug: str
    condition_id: str
    yes_token_id: str
    no_token_id: str
    start_ts: int
    end_ts: int


class GameMarketSkipError(Exception):
    """A game has no usable Polymarket moneyline market: typed ``reason`` plus evidence."""

    def __init__(
        self,
        slug: str,
        reason: GameMarketSkipReason,
        *,
        home_team: str = "",
        outcomes: Tuple[str, ...] = (),
        detail: str = "",
    ) -> None:
        super().__init__(
            f"{_log_text(slug)}: {reason.value} home={_log_text(home_team)} "
            f"outcomes={_log_list(outcomes)} {_log_text(detail)}"
        )
        self.slug = slug
        self.reason = reason
        self.home_team = home_team
        self.outcomes = outcomes
        self.detail = detail


def _log_text(value: object) -> str:
    return safe_log_text(value, NBA_DROP_LOG_MAX_CHARS)


def _log_list(values: Iterable[object]) -> str:
    """``['a', 'b']``: each element escaped and capped (a plain string renders as its repr)."""
    return "[" + ", ".join(_log_text(v) for v in values) + "]"


def report_dropped_games(dropped: List[Tuple[str, GameMarketSkipError]]) -> Dict[str, List[str]]:
    """Make every dropped game visible."""
    by_reason: Dict[str, List[Tuple[str, GameMarketSkipError]]] = {}
    for game_id, skip in dropped:
        # Every field but the reason enum is API- or file-derived text: escaped and capped.
        logger.warning(
            "game dropped: %s %s reason=%s home=%s outcomes=%s %s",
            _log_text(game_id),
            _log_text(skip.slug),
            skip.reason.value,
            _log_text(skip.home_team),
            _log_list(skip.outcomes),
            _log_text(skip.detail),
        )
        by_reason.setdefault(skip.reason.value, []).append((game_id, skip))
    if dropped:
        parts = [
            f"{reason} -> {_log_list(g for g, _ in items)} "
            f"({_log_list(sorted({o for _, sk in items for o in sk.outcomes}))})"
            for reason, items in by_reason.items()
        ]
        logger.warning("%d games DROPPED: %s", len(dropped), "; ".join(parts))
    return {reason: [g for g, _ in items] for reason, items in by_reason.items()}


def resolve_game_gamma_market(game: Dict, slug_map: Dict[str, dict]) -> Tuple[str, dict, dict]:
    """``(slug, raw Gamma event, raw moneyline market)`` of a
    game; raises ``GameMarketSkipError``.
    Matched by the game's ET date and team tricodes, never by a slug date.
    """
    home, away, date = game["home_team"], game["away_team"], game["date"]
    game_id = game["game_id"]
    if not home or not away:
        raise GameMarketSkipError(
            game_id,
            GameMarketSkipReason.UNRESOLVED_GAME_TEAMS,
            home_team=home,
            detail=f"schedule row home={home!r} away={away!r}",
        )
    try:
        found = select_game_event(slug_map.values(), away, home, date)
    except NbaEventResolutionError as exc:
        raise GameMarketSkipError(
            game_id, exc.reason, home_team=home, detail=f"events {list(exc.slugs)}"
        ) from exc
    if not found.moneyline_market.get("conditionId", ""):
        raise GameMarketSkipError(found.slug, GameMarketSkipReason.NO_CONDITION_ID)
    return found.slug, found.event, found.moneyline_market


def resolve_game_market(game: Dict, slug_map: Dict[str, dict]) -> ResolvedGameMarket:
    """THE owner of game -> (condition_id, home YES token, fetch window) resolution.

    ``game`` is a ``discover_games_and_events`` game dict. Raises ``GameMarketSkipError``
    carrying a ``GameMarketSkipReason`` (plus home team and outcome strings where relevant)
    when any step cannot resolve, including a market whose outcomes are not exactly this
    game's two teams. API errors are the only caught exceptions.
    """
    home, away = game["home_team"], game["away_team"]
    slug, event, market = resolve_game_gamma_market(game, slug_map)
    condition_id = market["conditionId"]

    try:
        tokens = _get_clob_tokens(condition_id)
    except Exception as exc:
        raise GameMarketSkipError(
            slug, GameMarketSkipReason.CLOB_MARKET_ERROR, detail=stored_class_name(exc)
        ) from exc
    yes_token = _find_yes_token(tokens, slug, home, away)
    # _find_yes_token proved exactly two tokens with outcomes {home, away}: the other is NO.
    no_token = next(t["token_id"] for t in tokens if t["token_id"] != yes_token)

    try:
        start_ts, end_ts = _game_window(event)
    except ValueError as exc:
        raise GameMarketSkipError(
            slug, GameMarketSkipReason.NO_GAME_WINDOW, detail=stored_class_name(exc)
        ) from exc
    return ResolvedGameMarket(slug, condition_id, yes_token, no_token, start_ts, end_ts)


def discover_games_and_events(
    season: str,
    game_id_prefix: str,
    game_date_min: Optional[str],
    game_date_max: Optional[str],
) -> Tuple[List[Dict], Dict[str, dict]]:
    """ESPN scoreboard games of one segment, plus the Gamma slug map for their dates.

    Both date bounds are inclusive Eastern dates.
    ``season`` is unused.
    """
    from datetime import datetime as _dt
    from datetime import timedelta as _td

    del season
    if game_date_min is None or game_date_max is None:
        raise ValueError("NBA game discovery requires an inclusive Eastern date window")
    game_type = NBA_GAME_TYPE_BY_ID_PREFIX[game_id_prefix]
    end_exclusive = (_dt.strptime(game_date_max, "%Y-%m-%d").date() + _td(days=1)).isoformat()
    selected_games = [
        {
            "game_id": str(row["game_id"]),
            "date": str(row["date"]),
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "home_score": window_score(row, "home_score"),
            "away_score": window_score(row, "away_score"),
        }
        for row in nba_data_client.games_for_window(game_date_min, end_exclusive, refresh=False)
        if row["game_type"] == game_type.value
    ]
    logger.info("%d %s games", len(selected_games), game_type.value)
    if not selected_games:
        raise RuntimeError(
            f"No {game_type.value} games between {game_date_min} and {game_date_max}"
        )

    events: Dict[str, dict] = {}
    et_dates = sorted({str(g["date"]) for g in selected_games})
    for et_date in et_dates:
        for event in fetch_day_events(et_date, lambda path, params: _get(GAMMA_API, path, params)):
            events[event["slug"]] = event
    logger.info("Gamma: %d events listed for %d ET days", len(events), len(et_dates))
    return selected_games, events
