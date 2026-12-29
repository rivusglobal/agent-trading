"""Parse an ESPN NBA ``summary`` payload into ``EspnPbpPlay`` rows (pure, offline).

The ESPN summary carries a second-resolution ``wallclock`` (ISO 8601 UTC) on every play,
the only real event-time source reachable for historical games. A play's class comes from
ESPN's own flags (``shootingPlay``/``scoringPlay``) and its ``type.text``.
"""

from __future__ import annotations

import functools
import logging
from datetime import datetime
from typing import Tuple

from rivus.adapters.espn.market_data.constant import NbaRealTimeUnavailableReason
from rivus.adapters.espn.market_data.types import EspnPbpPlay
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import NbaRealTimeUnavailableError
from rivus.core.infra.process.state import register_process_cache
from rivus.core.prediction_markets.data.pbp_event_class import PbpEventClass

logger = logging.getLogger(__name__)


def espn_clock_seconds(display_value: str) -> int:
    """Whole seconds remaining from ESPN's clock text: "7:23" -> 443, "45.3" -> 45."""
    if ":" in display_value:
        minutes, seconds = display_value.split(":")
        return int(minutes) * 60 + int(float(seconds))
    return int(float(display_value))


@functools.cache
def _log_other_type_once(type_text: str) -> None:
    """Name each ESPN play type that falls into OTHER once, so a new kind of play is visible."""
    logger.info("espn_play_type_classified_other", extra={"type_text": type_text})


register_process_cache(
    "rivus.adapters.espn.market_data.summary_parser._log_other_type_once",
    _log_other_type_once.cache_clear,
)


def espn_event_class(play: EspnPlay) -> PbpEventClass:
    """Classify one ESPN play (shot flags first, then the type text)."""
    scoring = bool(play["scoringPlay"])
    type_text = str(play["type"]["text"]).lower()
    if play.get("shootingPlay", False):
        if "free throw" in type_text:
            return PbpEventClass.FT_MADE if scoring else PbpEventClass.FT_MISSED
        return PbpEventClass.FG_MADE if scoring else PbpEventClass.FG_MISSED
    if "rebound" in type_text:
        return PbpEventClass.REBOUND
    if "turnover" in type_text:
        return PbpEventClass.TURNOVER
    if "foul" in type_text:
        return PbpEventClass.FOUL
    if "substitution" in type_text:
        return PbpEventClass.SUBSTITUTION
    if "jump" in type_text:
        return PbpEventClass.JUMP_BALL
    if type_text == "end period":
        return PbpEventClass.PERIOD_END
    if type_text == "end game":
        return PbpEventClass.GAME_END
    if any(word in type_text for word in ("violation", "delay", "goaltending", "kicked")):
        return PbpEventClass.VIOLATION
    _log_other_type_once(type_text)
    return PbpEventClass.OTHER


def parse_espn_plays(game_id: str, summary: EspnSummary) -> Tuple[EspnPbpPlay, ...]:
    """The summary's plays in ESPN order.

    Raises:
        NbaRealTimeUnavailableError: ESPN_PLAYS_WITHOUT_WALLCLOCK when the summary has no plays
            or any play lacks a wallclock (a partial clock is never filled in).
    """
    raw_plays = summary["plays"]
    if not raw_plays or any(not play.get("wallclock") for play in raw_plays):
        raise NbaRealTimeUnavailableError(
            game_id,
            NbaRealTimeUnavailableReason.ESPN_PLAYS_WITHOUT_WALLCLOCK,
            f"{len(raw_plays)} ESPN plays, "
            f"{sum(1 for play in raw_plays if not play.get('wallclock'))} without a wallclock",
        )
    return tuple(
        EspnPbpPlay(
            period=int(play["period"]["number"]),
            clock_seconds=espn_clock_seconds(str(play["clock"]["displayValue"])),
            event_class=espn_event_class(play),
            home_score=int(play["homeScore"]),
            away_score=int(play["awayScore"]),
            real_time=datetime.fromisoformat(str(play["wallclock"]).replace("Z", "+00:00")),
        )
        for play in raw_plays
    )
