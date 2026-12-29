"""Public, unauthenticated ESPN reads for the forward collector (scoreboard + summary plays).

Plain GETs on the same two endpoints ``espn_historical_pbp_client`` uses; no caching here
because the collector needs the CURRENT play list on every poll. Errors propagate as
``requests.RequestException`` for the caller (the only place that catches them).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Tuple

import requests

from rivus.adapters.espn.market_data.constant import (
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_NBA_SUMMARY_URL,
    ESPN_TO_NBA_TRICODE,
    ESPN_USER_AGENT,
)
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.market_data.types import EspnScheduledGame
from rivus.adapters.espn.types import EspnPlay, EspnScoreboard, EspnSummary
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.prediction_markets.data.constant import (
    INVALID_EVENT_ID_REASON,
    PBP_EVENT_WITHOUT_ABBREVIATION_REASON,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit

logger = logging.getLogger(__name__)


class EspnLivePbpClient:
    def __init__(self, session: requests.Session, timeout_seconds: float) -> None:
        self._session = session
        self._timeout_seconds = timeout_seconds
        self._session.headers["User-Agent"] = ESPN_USER_AGENT
        self._skipped: List[SkippedScoreboardUnit] = []

    @property
    def skipped_units(self) -> Tuple[SkippedScoreboardUnit, ...]:
        """Scoreboard events this client left out so far (standing order 13), each also logged."""
        return tuple(self._skipped)

    def _get(self, url: str, params: Dict[str, str | int]) -> requests.Response:
        response = self._session.get(url, params=params, timeout=self._timeout_seconds)
        response.raise_for_status()
        return response

    def scoreboard(self, et_date: str) -> List[EspnScheduledGame]:
        """ESPN's games for an ET calendar date ("YYYY-MM-DD")."""
        payload: EspnScoreboard = self._get(
            ESPN_NBA_SCOREBOARD_URL, {"dates": et_date.replace("-", ""), "limit": 50}
        ).json()
        games: List[EspnScheduledGame] = []
        for event in payload["events"]:
            if not is_valid_espn_event_id(str(event["id"])):
                logger.error(
                    "espn_pbp_scoreboard_event_invalid_id_skipped",
                    extra={"espn_event_id": display_id(str(event["id"])), "et_date": et_date},
                )
                self._skipped.append(
                    SkippedScoreboardUnit.pbp_event(
                        et_date, str(event["id"]), INVALID_EVENT_ID_REASON
                    )
                )
                continue
            sides = {
                c["homeAway"]: c["team"].get("abbreviation", "")
                for c in event["competitions"][0]["competitors"]
            }
            if not (sides["home"] and sides["away"]):
                # ESPN omits the abbreviation of a club it has no code for (non-NBA preseason side).
                logger.error(
                    "espn_pbp_scoreboard_event_without_abbreviation_skipped",
                    extra={
                        "espn_event_id": display_id(str(event["id"])),
                        "et_date": et_date,
                        "home_abbreviation": sides["home"],
                        "away_abbreviation": sides["away"],
                    },
                )
                self._skipped.append(
                    SkippedScoreboardUnit.pbp_event(
                        et_date, str(event["id"]), PBP_EVENT_WITHOUT_ABBREVIATION_REASON
                    )
                )
                continue
            games.append(
                EspnScheduledGame(
                    event_id=str(event["id"]),
                    home=ESPN_TO_NBA_TRICODE.get(sides["home"], sides["home"]),
                    away=ESPN_TO_NBA_TRICODE.get(sides["away"], sides["away"]),
                    tip_utc=datetime.fromisoformat(event["date"].replace("Z", "+00:00")),
                )
            )
        return games

    def plays(self, event_id: str) -> List[EspnPlay]:
        """The game's current raw ESPN plays, in ESPN order."""
        payload: EspnSummary = self._get(ESPN_NBA_SUMMARY_URL, {"event": event_id}).json()
        if "plays" not in payload:
            # Before tip-off ESPN's summary has no play list at all (state "pre"); in any other
            # state a missing list is a payload change and must stay loud.
            state = payload["header"]["competitions"][0]["status"]["type"]["state"]
            if state == "pre":
                return []
            raise KeyError(f"summary of event {event_id} has no plays in state {state!r}")
        return payload["plays"]
