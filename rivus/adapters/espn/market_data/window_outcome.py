"""The report and the zero-usable check of one joined ESPN window (standing order 13)."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from datetime import date

from rivus.adapters.espn.market_data.types import EspnDayFailure
from rivus.adapters.polymarket.game_markets.game_join_types import (
    ExclusionReason,
    GameMarketJoinResult,
)
from rivus.core.prediction_markets.game_market.constant import VENUE_WINDOW_PAD_DAYS
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind

logger = logging.getLogger(__name__)


def report_espn_window(
    league: LeagueSpec,
    first_day: date,
    last_day: date,
    failures: Sequence[EspnDayFailure],
    joined: GameMarketJoinResult,
) -> None:
    """Log the skipped scoreboard days.

    ERROR for a config error or when EVERY day failed (systematic, e.g. an SSL or URL error on each
    request), a warning for an isolated outage. Never raises: whether a window with nothing matched
    fails the run is ``require_usable_espn_window`` (a standalone caller) or the whole-run coverage
    check (``resolve_prediction_universe_filters``), which counts the other usable instruments.
    """
    total_days = (last_day - first_day).days + 1 + 2 * VENUE_WINDOW_PAD_DAYS
    for kind, event in (
        (FetchFailureKind.CONFIG_ERROR, "espn_scoreboard_config_error"),
        (FetchFailureKind.UNAVAILABLE, "espn_scoreboard_days_unavailable"),
        (FetchFailureKind.INVALID_PAYLOAD, "espn_scoreboard_days_invalid"),
    ):
        of_kind = [f for f in failures if f.kind is kind]
        if of_kind:
            systematic = kind is FetchFailureKind.CONFIG_ERROR or len(failures) == total_days
            logger.log(
                logging.ERROR if systematic else logging.WARNING,
                event,
                extra={
                    "league": league.code,
                    "failed_days": len(of_kind),
                    "failure_kind": kind.value,
                    "failure_description": of_kind[0].description,
                    "first_failed_day": of_kind[0].day.isoformat(),
                },
            )


def require_usable_espn_window(
    league: LeagueSpec,
    first_day: date,
    last_day: date,
    failures: Sequence[EspnDayFailure],
    joined: GameMarketJoinResult,
) -> None:
    """Raise ``GameMarketFetchError`` when no game matched and the cause is the scoreboard.

    That is: real Gamma games left unmatched or unchecked, or every day a config error: an empty or
    wrong scoreboard, not a quiet window (a 0-trade slice would be a silent loss).
    """
    total_days = (last_day - first_day).days + 1 + 2 * VENUE_WINDOW_PAD_DAYS
    unmatched = joined.excluded_count(ExclusionReason.NO_ESPN_EVENT)
    unchecked = joined.excluded_count(ExclusionReason.ESPN_DAY_UNAVAILABLE) + joined.excluded_count(
        ExclusionReason.ESPN_CONFIG_ERROR
    )
    every_day_config_error = len(failures) == total_days and all(
        f.kind is FetchFailureKind.CONFIG_ERROR for f in failures
    )
    if not joined.matched and (unmatched or unchecked or every_day_config_error):
        raise GameMarketFetchError(
            f"{league.code} {first_day}..{last_day}: {unmatched + unchecked} Gamma "
            f"games, none matched an ESPN event ({_failed_days_summary(failures)})",
            check="no_usable_scoreboard_day",
        )


def _failed_days_summary(failures: Sequence[EspnDayFailure]) -> str:
    """``N scoreboard days failed: <kind>=<n>, ...; first: <typed description>``."""
    if not failures:
        return "0 scoreboard days failed"
    counts = Counter(f.kind.value for f in failures)
    kinds = ", ".join(f"{kind}={n}" for kind, n in sorted(counts.items()))
    return f"{len(failures)} scoreboard days failed: {kinds}; first: {failures[0].description}"
