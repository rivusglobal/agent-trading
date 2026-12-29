"""ESPN NBA scoreboard and summary, cached on the artifact store."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import requests

from rivus.adapters.espn.market_data.constant import ESPN_NBA_SUMMARY_URL, ESPN_USER_AGENT
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.nba_scoreboard import (
    fetch_espn_scoreboard,
    games_and_skips_from_espn_scoreboard,
    games_from_espn_scoreboard,
)
from rivus.adapters.espn.types import EspnScoreboard, EspnSummary, NbaFeedGame
from rivus.adapters.polymarket.resolution_stage import (
    DURABLE_CACHE_WRITE_ERRORS,
    is_readonly_storage_denial,
)
from rivus.core.market_data.constant import (
    DUPLICATE_GAME_SLUG_REASON,
    SCOREBOARD_DAY_UNAVAILABLE_REASON,
    UNSLUGGABLE_GAME_TEAMS_REASON,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_CDN_STATUS_BY_CODE,
    NBA_SCHEDULE_ET_ZONE,
    NbaGameStatus,
)
from rivus.core.prediction_markets.data.types import NbaWindowGame as _NbaWindowGameBase
from rivus.core.prediction_markets.game_market.nba_slug import (
    forms_game_slug,
    game_slug,
    parse_game_slug,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit

logger = logging.getLogger(__name__)


class EspnNbaWindowGame(_NbaWindowGameBase):
    """A slate row as this feed returns it: the neutral row plus the feed's own event id."""

    espn_event_id: str


_HTTP_OK = 200


def scoreboard_key(et_date: str) -> str:
    return f"espn/nba/scoreboard/{et_date}.json"


def summary_key(slug: str) -> str:
    return f"espn/nba/summary/{slug}.json"


def _read_stored(key: str) -> bytes | None:
    backend = get_storage_backend()
    if not backend.exists(key):
        return None
    return backend.read_bytes(key)


def _write_json(key: str, payload: EspnScoreboard | EspnSummary) -> None:
    """Persist a fetched ESPN payload to the shared cache, tolerating read-only storage.

    Least-privilege Batch jobs hold read-only grants on ``espn/nba/scoreboard/*`` and
    ``espn/nba/summary/*``. A read-only storage denial logs a warning and leaves the
    freshly fetched payload available in memory; any other write failure propagates loudly.
    """
    try:
        get_storage_backend().write_bytes(key, json.dumps(payload).encode("utf-8"))
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "espn_nba_durable_cache_write_skipped",
            extra={"key": key, "error": stored_class_name(exc)},
        )


def _date_is_complete(et_date: str) -> bool:
    """True once that Eastern date is before today, so its board will not grow."""
    return et_date < today_et()


def load_scoreboard(et_date: str, *, refresh: bool) -> EspnScoreboard:
    """The raw ESPN scoreboard for one Eastern date.

    ``refresh=True`` fetches and overwrites the cache (a live poll). Otherwise
    the stored JSON is returned, and a miss fetches ESPN. A completed date is
    written; today is returned without being stored. A non-200 answer raises
    ``EspnRequestError``.
    """
    key = scoreboard_key(et_date)
    if refresh:
        payload = fetch_espn_scoreboard(et_date)
        _write_json(key, payload)
        return payload
    cached = _read_stored(key)
    if cached is not None:
        return json.loads(cached)
    payload = fetch_espn_scoreboard(et_date)
    if _date_is_complete(et_date):
        _write_json(key, payload)
    return payload


def _stamped(games: list[NbaFeedGame], et_date: str) -> list[NbaFeedGame]:
    """Feed games with the Polymarket slug as ``gameId`` and the ESPN event id kept."""
    stamped_games: list[NbaFeedGame] = []
    for game in games:
        home = game["homeTeam"]["teamTricode"]
        away = game["awayTeam"]["teamTricode"]
        event_id = str(game.get("espnEventId") or game["gameId"])
        stamped_games.append(
            {**game, "espnEventId": event_id, "gameId": game_slug(away, home, et_date)}
        )
    return stamped_games


def scoreboard_games(et_date: str, *, refresh: bool) -> list[NbaFeedGame]:
    """Feed-shaped games for ``et_date``. ``gameId`` is the Polymarket slug.

    Strict: a game whose team codes cannot form a slug (the 2026 All-Star STRIPES games) raises
    here. ``window_games_and_skips`` counts such games as skips instead; only a caller that asks
    for ``all_star`` games explicitly reaches this path on such a day.
    """
    payload = load_scoreboard(et_date, refresh=refresh)
    return _stamped(games_from_espn_scoreboard(payload, et_date), et_date)


def _universe_rows(games: list[NbaFeedGame], et_date: str) -> list[EspnNbaWindowGame]:
    rows: list[EspnNbaWindowGame] = []
    for game in games:
        status = NBA_CDN_STATUS_BY_CODE[int(game["gameStatus"])]
        home_score = game["homeScore"]
        away_score = game["awayScore"]
        if status is NbaGameStatus.FINAL and (home_score is None or away_score is None):
            logger.warning(
                "%s is final and has no score; it is left off the window", game["gameId"]
            )
            continue
        rows.append(
            {
                "game_id": str(game["gameId"]),
                "date": et_date,
                "home_team": game["homeTeam"]["teamTricode"],
                "away_team": game["awayTeam"]["teamTricode"],
                "home_score": home_score,
                "away_score": away_score,
                "tipoff_utc": game["tipoffUtc"],
                "status": status.value,
                "game_type": str(game["gameType"]),
                "espn_event_id": str(game["espnEventId"]),
            }
        )
    return rows


def _dates(start_date: str, end_date: str) -> list[str]:
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    days: list[str] = []
    cursor = start
    while cursor < end:
        days.append(cursor.isoformat())
        cursor += timedelta(days=1)
    return days


def window_games_and_skips(
    start_date: str, end_date: str, *, refresh: bool
) -> tuple[list[EspnNbaWindowGame], list[SkippedScoreboardUnit]]:
    """Games in ``[start_date, end_date)`` keyed by slug, plus every unit left out (order 13).

    One bad event, or a day whose scoreboard cannot be fetched or read, never fails the window:
    it is logged at ERROR with its reason and returned in the skip list for the caller to count
    and surface. The caller decides whether anything usable remains.
    """
    by_slug: dict[str, EspnNbaWindowGame] = {}
    skipped: list[SkippedScoreboardUnit] = []
    for et_date in _dates(start_date, end_date):
        try:
            payload = load_scoreboard(et_date, refresh=refresh)
            games, day_skips = games_and_skips_from_espn_scoreboard(payload, et_date)
        except (
            EspnRequestError,
            requests.RequestException,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            logger.exception(
                "espn_nba_scoreboard_day_skipped",
                extra={"et_date": et_date, "reason": f"{stored_class_name(exc)}: {exc}"[:200]},
            )
            skipped.append(SkippedScoreboardUnit.day(et_date, SCOREBOARD_DAY_UNAVAILABLE_REASON))
            continue
        skipped.extend(day_skips)
        sluggable = []
        for game in games:
            if forms_game_slug(
                game["awayTeam"]["teamTricode"], game["homeTeam"]["teamTricode"], et_date
            ):
                sluggable.append(game)
            else:
                skipped.append(
                    SkippedScoreboardUnit.game(
                        et_date,
                        str(game.get("espnEventId") or game["gameId"]),
                        UNSLUGGABLE_GAME_TEAMS_REASON,
                    )
                )
        stamped = _stamped(sluggable, et_date)
        day_rows = _universe_rows(stamped, et_date)
        kept = {row["espn_event_id"] for row in day_rows}
        for game in stamped:
            if game["espnEventId"] not in kept:
                skipped.append(
                    SkippedScoreboardUnit.game(
                        et_date, game["espnEventId"], "final game with no score"
                    )
                )
        for row in day_rows:
            if row["game_id"] in by_slug:
                skipped.append(
                    SkippedScoreboardUnit.game(
                        et_date, row["espn_event_id"], DUPLICATE_GAME_SLUG_REASON
                    )
                )
            by_slug[row["game_id"]] = row
    if skipped:
        logger.error(
            "espn_nba_window_units_skipped",
            extra={"start_date": start_date, "end_date": end_date, "skipped_count": len(skipped)},
        )
    return sorted(by_slug.values(), key=lambda row: (row["date"], row["game_id"])), skipped


def window_score(row: EspnNbaWindowGame, key: Literal["home_score", "away_score"]) -> int | None:
    """An integer score. A final game with no score raises. A game still in progress may have
    none."""
    raw = row[key]
    if raw is None:
        if row["status"] == NbaGameStatus.FINAL.value:
            raise ValueError(f"{row['game_id']} is final and has no {key}")
        return None
    return int(raw)


def games_for_window(start_date: str, end_date: str, *, refresh: bool) -> list[EspnNbaWindowGame]:
    """Games whose Eastern date is in ``[start_date, end_date)``, keyed by slug."""
    return window_games_and_skips(start_date, end_date, refresh=refresh)[0]


def _fetch_summary(event_id: str) -> EspnSummary:
    response = requests.get(
        ESPN_NBA_SUMMARY_URL,
        params={"event": event_id},
        headers={"User-Agent": ESPN_USER_AGENT},
        timeout=30,
    )
    if response.status_code != _HTTP_OK:
        raise EspnRequestError(
            ESPN_NBA_SUMMARY_URL,
            f"HTTP {response.status_code} for event={event_id}",
            False,
            response.status_code,
        )
    return response.json()


def load_summary(slug: str, event_id: str, *, refresh: bool) -> EspnSummary:
    """The raw ESPN summary for one game."""
    key = summary_key(slug)
    if refresh:
        payload = _fetch_summary(event_id)
        _write_json(key, payload)
        return payload
    cached = _read_stored(key)
    if cached is not None:
        return json.loads(cached)
    payload = _fetch_summary(event_id)
    if _date_is_complete(parse_game_slug(slug)[2]):
        _write_json(key, payload)
    return payload


def today_et(on: date | None = None) -> str:
    """Eastern calendar date. ``on`` is a test seam; production passes None."""
    if on is not None:
        return on.isoformat()
    return datetime.now(ZoneInfo(NBA_SCHEDULE_ET_ZONE)).date().isoformat()
