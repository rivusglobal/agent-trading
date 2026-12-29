"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Optional

from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NbaGameStatus,
    NbaGameType,
    game_type_name_for_id,
)


@dataclass(frozen=True)
class NbaScheduledGame:
    """``date`` is the ET calendar date. A game that has not finished may have no score."""

    game_id: str
    date: str
    home_team: str
    away_team: str
    home_score: Optional[int]
    away_score: Optional[int]
    tipoff_utc: Optional[str]
    status: Optional[NbaGameStatus]
    # Set on a scoreboard row. A 10-digit id still carries its segment in the prefix.
    game_type_name: Optional[str] = None

    @property
    def game_type(self) -> NbaGameType:
        return NbaGameType(game_type_name_for_id(self.game_id, self.game_type_name))


@dataclass(frozen=True)
class NbaTapeMarket:
    """The market and half-open epoch-second window one trade tape is proven complete for."""

    condition_id: str
    yes_token_id: str
    no_token_id: str
    start_ts: int
    end_ts: int


class NbaTradeTapeStatus(StrEnum):
    """Why a game has no complete trade tape after a fetch run."""

    OUTSIDE_FEED_HORIZON = "outside_feed_horizon"
    FETCH_FAILED = "fetch_failed"
    MARKET_UNRESOLVED = "market_unresolved"


@dataclass(frozen=True)
class NbaTradeTapeOutcome:
    status: NbaTradeTapeStatus
    reason: str
