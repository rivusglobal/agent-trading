"""``SettlementContext`` -- what a post-game NBA settlement bar is appended to and derived from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, TypedDict

import pandas as pd

from rivus.core.prediction_markets.data.pbp_gamestate_parser import GameStateSnapshot


class BarRecord(TypedDict):
    """One emitted main-bar row (string-serialized numerics for byte-compat)."""

    instrument_id: str
    timestamp: pd.Timestamp
    open: str
    high: str
    low: str
    close: str
    volume: str
    # YES-equivalent shares by the taker side of YES; ``buy_volume + sell_volume == volume``.
    buy_volume: str
    sell_volume: str


class GameStateRecord(TypedDict):
    """One emitted game-state sidecar row, joined to ``BarRecord`` on timestamp."""

    timestamp: pd.Timestamp
    home_score: int
    away_score: int
    period: int
    game_clock_seconds: int
    home_fg_pct: float
    away_fg_pct: float
    home_ft_pct: float
    away_ft_pct: float
    home_ftm: int
    away_ftm: int
    home_fta: int
    away_fta: int
    home_ast: int
    away_ast: int


@dataclass(frozen=True)
class SettlementContext:
    """``instrument_id``'s final ``last_state``, and the in-place ``main_records`` /
    ``side_records`` the settlement rows are appended to."""

    instrument_id: str
    last_state: GameStateSnapshot
    main_records: List[BarRecord]
    side_records: List[GameStateRecord]
