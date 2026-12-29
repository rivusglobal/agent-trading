"""Prediction Market Context"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from rivus.core.prediction_markets.contracts.game_event import GameEvent, GameState, LineupSnapshot
from rivus.core.prediction_markets.contracts.player_prop_contract import PlayerPropContract
from rivus.core.prediction_markets.contracts.player_stats import PlayerGameStats
from rivus.core.prediction_markets.contracts.prediction_contract import PredictionContract
from rivus.core.prediction_markets.contracts.spread_checkpoint_contract import (
    SpreadCheckpointContract,
)


@dataclass(frozen=True)
class PredictionMarketContext:
    """Combined game state + market data for strategy consumption."""

    timestamp: datetime
    game_state: GameState
    game_events: Tuple[GameEvent, ...]  # Recent events (last N)
    contracts: Dict[str, PredictionContract]  # contract_id -> contract
    lineup: Optional[LineupSnapshot] = None

    # Portfolio state (cash + positions)
    cash: Decimal = Decimal("0")
    positions: Dict[str, int] = field(default_factory=dict)  # contract_id -> quantity

    # Derived game metrics (computed by GameContextBuilder)
    home_scoring_run: int = 0
    away_scoring_run: int = 0
    recent_scoring_rate_home: Decimal = Decimal("0")
    recent_scoring_rate_away: Decimal = Decimal("0")

    # Player props and spread contracts (AC3, AC4)
    player_prop_contracts: Dict[str, PlayerPropContract] = field(default_factory=dict)
    spread_contracts: Dict[str, SpreadCheckpointContract] = field(default_factory=dict)
    player_stats: Dict[str, PlayerGameStats] = field(default_factory=dict)

    # Team-level box-stat aggregates (Milestone 1 — AC-2)
    home_fgm: int = 0
    home_fga: int = 0
    home_ftm: int = 0
    home_fta: int = 0
    home_assists: int = 0
    away_fgm: int = 0
    away_fga: int = 0
    away_ftm: int = 0
    away_fta: int = 0
    away_assists: int = 0

    def get_contract(self, contract_id: str) -> Optional[PredictionContract]:
        return self.contracts.get(contract_id)

    def get_contracts_by_category(self, category: str) -> List[PredictionContract]:
        return [c for c in self.contracts.values() if c.category == category]

    @property
    def home_fg_pct(self) -> Decimal:
        """Home team field-goal percentage."""
        if self.home_fga <= 0:
            return Decimal("0")
        return Decimal(self.home_fgm) / Decimal(self.home_fga)

    @property
    def away_fg_pct(self) -> Decimal:
        """Away team field-goal percentage."""
        if self.away_fga <= 0:
            return Decimal("0")
        return Decimal(self.away_fgm) / Decimal(self.away_fga)

    @property
    def home_ft_pct(self) -> Decimal:
        """Home team free-throw percentage."""
        if self.home_fta <= 0:
            return Decimal("0")
        return Decimal(self.home_ftm) / Decimal(self.home_fta)

    @property
    def away_ft_pct(self) -> Decimal:
        """Away team free-throw percentage."""
        if self.away_fta <= 0:
            return Decimal("0")
        return Decimal(self.away_ftm) / Decimal(self.away_fta)
