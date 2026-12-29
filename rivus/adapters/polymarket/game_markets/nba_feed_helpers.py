"""Shared NBA feed discovery helpers.

**Discovery.** Today's games come from the ESPN dated scoreboard, cached on the
artifact store by :mod:`espn_nba_data_client`. The instrument id is the Polymarket
slug (away, home, Eastern date). The ESPN event id stays on ``espnEventId`` and is
only the summary-request handle. ``cdn.nba.com`` and the stored season file are
not sources.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

from rivus.adapters.espn.constant import NBA_DISCOVERY_SOURCE_ESPN
from rivus.adapters.espn.market_data.nba_data_client import scoreboard_games
from rivus.adapters.espn.types import NbaFeedGame
from rivus.adapters.polymarket.game_markets.nba_errors import NbaDiscoveryError
from rivus.adapters.polymarket.game_markets.nba_game_tick_bar_producer import (
    _SIDECAR_COLUMNS,
    _pct,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_SCHEDULE_ET_ZONE,
    NbaGameType,
)
from rivus.core.prediction_markets.data.pbp_gamestate_parser import GameStateSnapshot

logger = logging.getLogger(__name__)

_GAME_STATUS_FINAL: int = 3  # NBA gameStatus code for a completed game
_DISCOVERY_TTL_SECONDS: int = 300  # re-discover at most every 5 minutes

# The single canonical FLAT aux schema for NBA live + backtest. These
# are exactly the gamestate sidecar columns written by the backtest producer
# (``_SIDECAR_COLUMNS``) and read by strategies.
# Both live clients (EspnNbaGamestateClient + NbaPollingDataClient) declare this
# set via ``aux_field_names`` and emit metadata aligned to it, so the live aux
# schema is identical to the backtest sidecar schema (no KeyError in the
# strategy, no spurious ``aux_field_undeclared`` warnings).
NBA_AUX_FIELD_NAMES: frozenset[str] = frozenset(_SIDECAR_COLUMNS)


def sidecar_row_from_snapshot(snapshot: GameStateSnapshot) -> dict[str, float]:
    """Build a FLAT sidecar-aligned aux row from a raw-count ``GameStateSnapshot``.

    Computes the pct fields with the backtest producer's ``_pct`` so the row matches
    ``_SIDECAR_COLUMNS``.
    ``timestamp`` is omitted: the ``MarketEvent`` carries it.
    """
    return {
        "home_score": int(snapshot.home_score),
        "away_score": int(snapshot.away_score),
        "period": int(snapshot.period),
        "game_clock_seconds": int(snapshot.game_clock_seconds),
        "home_fg_pct": _pct(snapshot.home_fgm, snapshot.home_fga),
        "away_fg_pct": _pct(snapshot.away_fgm, snapshot.away_fga),
        "home_ft_pct": _pct(snapshot.home_ftm, snapshot.home_fta),
        "away_ft_pct": _pct(snapshot.away_ftm, snapshot.away_fta),
        "home_ftm": int(snapshot.home_ftm),
        "away_ftm": int(snapshot.away_ftm),
        "home_fta": int(snapshot.home_fta),
        "away_fta": int(snapshot.away_fta),
        "home_ast": int(snapshot.home_ast),
        "away_ast": int(snapshot.away_ast),
    }


def flat_aux_from_row(row: Mapping[str, float | None]) -> dict[str, float]:
    """Strip ``None`` values from a flat aux ``row``."""
    return {k: v for k, v in row.items() if v is not None}


def _today_et_date() -> str:
    """Today's Eastern calendar date (``YYYY-MM-DD``); module-level so tests can pin it."""
    return datetime.now(ZoneInfo(NBA_SCHEDULE_ET_ZONE)).date().isoformat()


# The two feed clients discover from separate threads.
_DISCOVERY_LOCK = threading.Lock()
# Last answer logged per requested game types: a feed rediscovers on every poll, and an
# unchanged answer is not logged again (held under ``_DISCOVERY_LOCK``).
_LAST_LOGGED_DISCOVERY: dict[tuple[str, ...], tuple[str, ...]] = {}


def _espn_scoreboard_games(et_date: str) -> list[NbaFeedGame]:
    """Today's ESPN scoreboard, refetched and written to the artifact store."""
    return scoreboard_games(et_date, refresh=True)


def _discover_locked(game_types: Sequence[NbaGameType]) -> list[NbaFeedGame]:
    """Today's NBA games (ET date) whose ``gameType`` is one of ``game_types``.

    A refused scoreboard raises :class:`NbaDiscoveryError`; an answer with no matching game is a
    healthy ``[]``.
    """
    wanted = frozenset(t.value for t in game_types)
    et_date = _today_et_date()
    try:
        games = _espn_scoreboard_games(et_date)
    except Exception as exc:  # an I/O source; recorded, never swallowed
        raise NbaDiscoveryError(
            tuple(t.value for t in game_types),
            ((NBA_DISCOVERY_SOURCE_ESPN, f"{stored_class_name(exc)}: {exc}"),),
        ) from exc
    matching = [g for g in games if g["gameType"] in wanted]
    requested = tuple(t.value for t in game_types)
    answer = (et_date, *(g["gameId"] for g in matching))
    if _LAST_LOGGED_DISCOVERY.get(requested) == answer:
        return matching
    _LAST_LOGGED_DISCOVERY[requested] = answer
    if matching:
        logger.info(
            "nba_feed_games_discovered",
            extra={
                "source": NBA_DISCOVERY_SOURCE_ESPN,
                "game_types": [t.value for t in game_types],
                "game_ids": [g["gameId"] for g in matching],
            },
        )
        return matching
    logger.info(
        "nba_feed_no_games_today",
        extra={
            "game_types": [t.value for t in game_types],
            "et_date": et_date,
            "answered_by": [NBA_DISCOVERY_SOURCE_ESPN],
        },
    )
    return []


def _discover_today_games(game_types: Sequence[NbaGameType]) -> list[NbaFeedGame]:
    """Today's NBA games of ``game_types``; see :func:`_discover_locked` (serialized by a lock)."""
    with _DISCOVERY_LOCK:
        return _discover_locked(game_types)


def note_discovery(feed: str, failure_streak: int, error: NbaDiscoveryError | None) -> int:
    """Log one discovery outcome and return the new consecutive-failure streak.

    The FIRST failed discovery of a streak is an ERROR — an engine that cannot discover a
    game is not trading — and every later one is a WARNING carrying the streak length, so a
    persistent outage is not one more line among many. Recovery is INFO and re-arms.
    """
    if error is None:
        if failure_streak:
            logger.info(
                "nba_feed_discovery_recovered",
                extra={"feed": feed, "failed_discoveries": failure_streak},
            )
        return 0
    failure_streak += 1
    (logger.error if failure_streak == 1 else logger.warning)(
        "nba_feed_discovery_failed",
        extra={
            "feed": feed,
            "game_types": list(error.game_types),
            "causes": [{"source": source, "error": text} for source, text in error.causes],
            "consecutive_failed_discoveries": failure_streak,
        },
    )
    return failure_streak
