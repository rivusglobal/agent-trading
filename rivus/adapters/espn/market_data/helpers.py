"""Shared ESPN fetch helpers for NBA live data.

All network calls use broad exception handlers — transient ESPN failures
must never crash the perpetual live feed.
"""

from __future__ import annotations

import atexit
import logging

import pandas as pd
import requests

from rivus.adapters.espn.market_data.constant import (
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_NBA_SUMMARY_URL,
    RealTimeSource,
)
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.infra.failures.caught_exception_log import log_caught_exception
from rivus.core.infra.process.state import register_process_cache
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.prediction_markets.data.constant import (
    NBA_LIVE_COMPLETION_MAX_WORKERS,
    RealTimeQuality,
)

logger = logging.getLogger(__name__)

_ESPN_FETCH_ERRORS = (
    requests.RequestException,
    OSError,
    ValueError,
    KeyError,
    IndexError,
)

_USER_AGENT = "Mozilla/5.0"
# Retained for tests that monkeypatch ``helpers._SESSION`` or ``helpers._SESSION.get``.
_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = _USER_AGENT
_DEFAULT_SESSION = _SESSION
_DEFAULT_SESSION_GET = _SESSION.get


def _make_espn_session() -> requests.Session:
    return create_stateless_http_session(user_agent=_USER_AGENT)


_HTTP_SESSION_POOL: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
    factory=_make_espn_session,
    close=lambda session: session.close(),
    max_size=max(8, NBA_LIVE_COMPLETION_MAX_WORKERS * 2),
    name="espn_nba_helpers",
)
atexit.register(_HTTP_SESSION_POOL.close)
register_process_cache(
    "rivus.adapters.espn.market_data.helpers._HTTP_SESSION_POOL",
    _HTTP_SESSION_POOL.drain,
)


def _espn_get(
    url: str, *, params: dict[str, str] | None = None, timeout: int = 10
) -> requests.Response:
    if _SESSION is not _DEFAULT_SESSION or _SESSION.get != _DEFAULT_SESSION_GET:
        if params is None:
            return _SESSION.get(url, timeout=timeout)
        return _SESSION.get(url, params=params, timeout=timeout)
    with _HTTP_SESSION_POOL.borrow() as session:
        if params is None:
            return session.get(url, timeout=timeout)
        return session.get(url, params=params, timeout=timeout)


# Registry mapping NBA game_id → ESPN event ID.
# Shared between the live bar producer and EspnNbaGamestateClient.
_ESPN_GAME_ID_REGISTRY: dict[str, str] = {}

register_process_cache(
    "rivus.adapters.espn.market_data.helpers._ESPN_GAME_ID_REGISTRY",
    _ESPN_GAME_ID_REGISTRY.clear,
)


def _event_competitor_abbrevs(event: dict[str, object]) -> list[str]:
    competitions = event.get("competitions")
    if not isinstance(competitions, list) or not competitions:
        return []
    comps = competitions[0]
    if not isinstance(comps, dict):
        return []
    competitors = comps.get("competitors", [])
    if not isinstance(competitors, list):
        return []
    abbrevs: list[str] = []
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        team = comp.get("team")
        abbrev = team.get("abbreviation") if isinstance(team, dict) else None
        if isinstance(abbrev, str):
            abbrevs.append(abbrev.upper())
    return abbrevs


def _fetch_espn_game_id(home_tricode: str, away_tricode: str) -> str | None:
    """Look up the ESPN game ID for today's matchup by team tricode."""

    def _matches(nba: str, espn_list: list[str]) -> bool:
        return any(nba.startswith(e) or e.startswith(nba) for e in espn_list if e)

    try:
        resp = _espn_get(
            ESPN_NBA_SCOREBOARD_URL,
            timeout=10,
        )
        resp.raise_for_status()
        home_up = home_tricode.upper()
        away_up = away_tricode.upper()
        payload = resp.json()
        if not isinstance(payload, dict):
            return None
        events = payload.get("events", [])
        if not isinstance(events, list):
            return None
        for event in events:
            if not isinstance(event, dict):
                continue
            abbrevs = _event_competitor_abbrevs(event)
            if _matches(home_up, abbrevs) and _matches(away_up, abbrevs):
                event_id = event.get("id")
                return event_id if isinstance(event_id, str) else None
        return None
    except _ESPN_FETCH_ERRORS as exc:
        log_caught_exception(
            logger,
            "ESPN game ID lookup failed",
            exc,
            level=logging.DEBUG,
            home=home_tricode,
            away=away_tricode,
        )
        return None


def _fetch_pbp_from_espn(espn_game_id: str) -> pd.DataFrame:
    """Fetch live PBP from the ESPN summary endpoint and map it to the NBA V2 schema.

    ``wallclock`` is the real event time and is kept at full one-second resolution as
    REALTIME (``parse_pbp_to_gamestate`` keys the state to it).
    """
    resp = _espn_get(
        ESPN_NBA_SUMMARY_URL,
        params={"event": espn_game_id},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    plays = data.get("plays", [])

    # Identify home team ID from the header competitors.
    home_team_id: str | None = None
    for comp in data.get("header", {}).get("competitions", [{}])[0].get("competitors", []):
        if comp.get("homeAway") == "home":
            home_team_id = str(comp.get("team", {}).get("id", ""))
            break

    rows = []
    assists_by_player: dict[str, int] = {}
    for p in plays:
        period = int(p.get("period", {}).get("number", 0))
        clock_raw = p.get("clock", {}).get("displayValue", "0:00")
        if ":" not in clock_raw:
            try:
                secs = int(float(clock_raw))
                clock_raw = f"0:{secs:02d}"
            except ValueError:
                clock_raw = "0:00"
        home_score = str(p.get("homeScore", 0))
        away_score = str(p.get("awayScore", 0))
        text = p.get("text", "")
        play_team_id = str(p.get("team", {}).get("id", ""))

        # A play without a wallclock keeps "" and is refused downstream (normalize_pbp_rows /
        # the parser raise): a stamp is never made up.
        real_time = str(p.get("wallclock", ""))

        shooting = p.get("shootingPlay", False)
        scoring = p.get("scoringPlay", False)
        score_val = int(p.get("scoreValue", 0) or 0)
        type_text = p.get("type", {}).get("text", "").lower()
        is_ft = "free throw" in type_text
        if shooting and is_ft:
            event_msg_type = 3
            if not scoring:
                text = text + " MISS"
        elif shooting and scoring and score_val >= 2:
            event_msg_type = 1
            if score_val == 3:
                text = text + " 3PT"
        elif shooting and not scoring and not is_ft:
            event_msg_type = 2
        else:
            event_msg_type = 0

        is_home = home_team_id and play_team_id == home_team_id
        participants = p.get("participants", [])
        player1 = str(participants[0].get("athlete", {}).get("id", "")) if participants else ""
        player2 = (
            str(participants[1].get("athlete", {}).get("id", "")) if len(participants) > 1 else ""
        )
        # ESPN's second participant on a made FG is the assister. Write the NBA's
        # "(<id> <running N> AST)" token so pbp_gamestate_parser, the one owner of assist
        # attribution, credits it exactly as it does for cached NBA rows.
        if event_msg_type == 1 and player2:
            assists_by_player[player2] = assists_by_player.get(player2, 0) + 1
            text = f"{text} ({player2} {assists_by_player[player2]} AST)"

        rows.append(
            {
                "EVENTNUM": str(p.get("sequenceNumber", "")),
                "PERIOD": period,
                "REALTIME": real_time,
                "REALTIMESOURCE": RealTimeSource.ESPN_LIVE.value,
                "REALTIMEQUALITY": RealTimeQuality.EXACT.value,
                "PCTIMESTRING": clock_raw,
                "SCOREHOME": home_score,
                "SCOREAWAY": away_score,
                "EVENTMSGTYPE": event_msg_type,
                "HOMEDESCRIPTION": text if is_home else "",
                "VISITORDESCRIPTION": "" if is_home else text,
                "NEUTRALDESCRIPTION": "" if play_team_id else text,
                "PLAYER1_ID": player1,
                "PLAYER2_ID": player2,
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _fetch_espn_game_completed_by_espn_id(espn_id: str) -> bool:
    """Return True only when ESPN reports the game as fully completed (incl. OT).

    ``status.type.completed`` is the authoritative signal; ``period == 5`` is OT1, not
    the end. Returns False on error: never declare a live game complete.
    """

    try:
        resp = _espn_get(
            ESPN_NBA_SUMMARY_URL,
            params={"event": espn_id},
            timeout=10,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            return False
        header = payload.get("header")
        if not isinstance(header, dict):
            return False
        comps = header.get("competitions")
        if not isinstance(comps, list) or not comps or not isinstance(comps[0], dict):
            return False
        status = comps[0].get("status")
        if not isinstance(status, dict):
            return False
        status_type = status.get("type")
        if not isinstance(status_type, dict):
            return False
        return bool(status_type.get("completed", False))
    except _ESPN_FETCH_ERRORS as exc:
        log_caught_exception(
            logger,
            "ESPN completion check failed — treating game as not complete",
            exc,
            level=logging.WARNING,
            espn_id=espn_id,
        )
        return False
