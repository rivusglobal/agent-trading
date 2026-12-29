"""Polite, resumable fetch of ESPN plays (with real wallclocks) for historical NBA games.

Offline ingestion only (never on a backtest or live path). One worker, a minimum interval between
requests, exponential backoff on failure, and a hard stop after repeated 403/429 answers. Every
answer is written to ``cache_dir`` in reduced form, so a re-run (or a second season) only fetches
what is missing: ``scoreboard/<YYYY-MM-DD>.json`` (ESPN event id + team abbreviations per ET
date) and ``summary/<event_id>.json`` (the plays' fields the real-time join reads).
"""

from __future__ import annotations

import json
import logging
import os
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import requests

from rivus.adapters.espn.market_data.constant import (
    ESPN_BACKOFF_BASE_SECONDS,
    ESPN_MAX_ATTEMPTS,
    ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES,
    ESPN_MIN_REQUEST_INTERVAL_SECONDS,
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_NBA_SUMMARY_URL,
    ESPN_REQUEST_TIMEOUT_SECONDS,
    ESPN_TO_NBA_TRICODE,
    ESPN_USER_AGENT,
    NbaRealTimeUnavailableReason,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.event_id import (
    is_valid_espn_event_id,
    require_game_date,
    summary_cache_path,
)
from rivus.adapters.espn.market_data.summary_parser import parse_espn_plays
from rivus.adapters.espn.market_data.types import EspnPbpPlay
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import NbaRealTimeUnavailableError
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.constant import (
    INVALID_EVENT_ID_REASON,
    PBP_EVENT_WITHOUT_ABBREVIATION_REASON,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit

logger = logging.getLogger(__name__)

_THROTTLE_STATUSES = frozenset({403, 429})


def _reduced_play(play: EspnPlay) -> EspnPlay:
    """The fields of an ESPN play the real-time join reads (same key names as ESPN's)."""
    return {
        "period": {"number": play["period"]["number"]},
        "clock": {"displayValue": play["clock"]["displayValue"]},
        "type": {"text": play["type"]["text"]},
        "scoringPlay": play["scoringPlay"],
        "shootingPlay": play.get("shootingPlay", False),
        "homeScore": play["homeScore"],
        "awayScore": play["awayScore"],
        "wallclock": play.get("wallclock", ""),
    }


class EspnHistoricalPbpClient:
    """Fetch (and cache to disk) the ESPN plays of historical NBA games."""

    def __init__(
        self,
        cache_dir: Path,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cache_dir = cache_dir
        self._session = session if session is not None else requests.Session()
        self._session.headers["User-Agent"] = ESPN_USER_AGENT
        self._sleep = sleep
        self._last_request_at = 0.0
        self._consecutive_throttled = 0
        self._skipped: List[SkippedScoreboardUnit] = []

    @property
    def skipped_units(self) -> Tuple[SkippedScoreboardUnit, ...]:
        """Scoreboard events fetched-and-left-out so far (standing order 13), each also logged."""
        return tuple(self._skipped)

    def plays(
        self, game_id: str, game_date: str, home_tricode: str, away_tricode: str
    ) -> Tuple[EspnPbpPlay, ...]:
        """The game's ESPN plays.

        Raises:
            NbaRealTimeUnavailableError: NO_ESPN_EVENT when ESPN lists no game for the date and
                teams; ESPN_SUMMARY_MISSING when it lists the event but holds no summary (404);
                ESPN_PLAYS_WITHOUT_WALLCLOCK from the parser.
            EspnRequestError: ESPN is throttling or failing.
        """
        event_id = self._event_id(require_game_date(game_date), home_tricode, away_tricode)
        if event_id is not None and not is_valid_espn_event_id(event_id):
            # A cached scoreboard written before ids were validated: never build a path from it.
            logger.error(
                "espn_pbp_cached_event_id_invalid_game_skipped",
                extra={"game_id": game_id, "espn_event_id": display_id(str(event_id))},
            )
            raise NbaRealTimeUnavailableError(
                game_id,
                NbaRealTimeUnavailableReason.INVALID_ESPN_EVENT_ID,
                f"cached ESPN event id {display_id(str(event_id))} is not a bounded run of digits",
            )
        if event_id is None:
            raise NbaRealTimeUnavailableError(
                game_id,
                NbaRealTimeUnavailableReason.NO_ESPN_EVENT,
                f"ESPN lists no {away_tricode} @ {home_tricode} game on {game_date}",
            )
        try:
            summary = self._summary(event_id)
        except EspnRequestError as error:
            if error.status_code != HTTPStatus.NOT_FOUND:
                raise
            raise NbaRealTimeUnavailableError(
                game_id,
                NbaRealTimeUnavailableReason.ESPN_SUMMARY_MISSING,
                f"ESPN lists event {event_id} but holds no summary for it (HTTP 404)",
            ) from error
        return parse_espn_plays(game_id, summary)

    def _event_id(self, game_date: str, home_tricode: str, away_tricode: str) -> Optional[str]:
        events = self._scoreboard(game_date)
        matches = [
            event["id"]
            for event in events
            if event["home"] == home_tricode and event["away"] == away_tricode
        ]
        if len(matches) > 1:
            raise ValueError(
                f"ESPN lists {len(matches)} {away_tricode} @ {home_tricode} games on {game_date}"
            )
        return matches[0] if matches else None

    def _scoreboard(self, game_date: str) -> List[Dict[str, str]]:
        path = self._cache_dir / "scoreboard" / f"{game_date}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        payload = self._get(
            ESPN_NBA_SCOREBOARD_URL, {"dates": game_date.replace("-", ""), "limit": 50}
        )
        events: List[Dict[str, str]] = []
        for event in payload["events"]:
            if not is_valid_espn_event_id(str(event["id"])):
                logger.error(
                    "espn_pbp_scoreboard_event_invalid_id_skipped",
                    extra={"espn_event_id": display_id(str(event["id"])), "et_date": game_date},
                )
                self._skipped.append(
                    SkippedScoreboardUnit.pbp_event(
                        game_date, str(event["id"]), INVALID_EVENT_ID_REASON
                    )
                )
                continue
            competitors = event["competitions"][0]["competitors"]
            sides = {c["homeAway"]: c["team"].get("abbreviation", "") for c in competitors}
            if not (sides["home"] and sides["away"]):
                # ESPN omits the abbreviation of a club it has no code for (non-NBA preseason side).
                logger.error(
                    "espn_pbp_scoreboard_event_without_abbreviation_skipped",
                    extra={
                        "espn_event_id": display_id(str(event["id"])),
                        "et_date": game_date,
                        "home_abbreviation": sides["home"],
                        "away_abbreviation": sides["away"],
                    },
                )
                self._skipped.append(
                    SkippedScoreboardUnit.pbp_event(
                        game_date, str(event["id"]), PBP_EVENT_WITHOUT_ABBREVIATION_REASON
                    )
                )
                continue
            events.append(
                {
                    "id": str(event["id"]),
                    "home": ESPN_TO_NBA_TRICODE.get(sides["home"], sides["home"]),
                    "away": ESPN_TO_NBA_TRICODE.get(sides["away"], sides["away"]),
                }
            )
        self._write(path, events)
        return events

    def _summary(self, event_id: str) -> EspnSummary:
        path = summary_cache_path(self._cache_dir, event_id)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        payload = self._get(ESPN_NBA_SUMMARY_URL, {"event": event_id})
        reduced: EspnSummary = {"plays": [_reduced_play(play) for play in payload["plays"]]}
        self._write(path, reduced)
        return reduced

    @staticmethod
    def _write(path: Path, content: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")  # two runs may fetch the same game
        tmp.write_text(json.dumps(content), encoding="utf-8")
        tmp.replace(path)

    def _get(self, url: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        detail = "no attempt made"
        for attempt in range(ESPN_MAX_ATTEMPTS):
            wait = ESPN_MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
            self._last_request_at = time.monotonic()
            try:
                response = self._session.get(
                    url, params=params, timeout=ESPN_REQUEST_TIMEOUT_SECONDS
                )
            except requests.RequestException as exc:
                detail = f"{stored_class_name(exc)}: {exc}"
            else:
                if response.status_code == 200:
                    self._consecutive_throttled = 0
                    return response.json()
                detail = f"HTTP {response.status_code}"
                if response.status_code == HTTPStatus.NOT_FOUND:
                    raise EspnRequestError(url, detail, False, response.status_code)
                if response.status_code in _THROTTLE_STATUSES:
                    self._consecutive_throttled += 1
                    if self._consecutive_throttled >= ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES:
                        raise EspnRequestError(
                            url, f"{detail} x{self._consecutive_throttled}", True
                        )
            logger.warning(
                "espn_request_failed",
                extra={"url": url, "attempt": attempt + 1, "detail": detail},
            )
            self._sleep(ESPN_BACKOFF_BASE_SECONDS * 2**attempt)
        raise EspnRequestError(url, detail, False)
