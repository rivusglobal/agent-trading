"""Player Statistics Contracts"""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class PlayerGameStats:
    """Single-game stats for a player (in-game accumulator)."""

    player_id: str
    player_name: str
    game_id: str
    team: str
    minutes: Decimal
    points: int
    assists: int
    rebounds: int
    fg3m: int
    plus_minus: int = 0
    # Shooting attempts/makes (Milestone 1 — AC-1)
    fgm: int = 0
    fga: int = 0
    ftm: int = 0
    fta: int = 0

    @property
    def fg_pct(self) -> Decimal:
        """Field-goal percentage. Returns Decimal('0') when fga is 0."""
        if self.fga <= 0:
            return Decimal("0")
        return Decimal(self.fgm) / Decimal(self.fga)

    @property
    def ft_pct(self) -> Decimal:
        """Free-throw percentage. Returns Decimal('0') when fta is 0."""
        if self.fta <= 0:
            return Decimal("0")
        return Decimal(self.ftm) / Decimal(self.fta)


@dataclass(frozen=True)
class PlayerSeasonStats:
    """Player's season averages, computed from game logs."""

    player_id: str
    player_name: str
    season: str
    games_played: int
    ppg: Decimal
    apg: Decimal
    rpg: Decimal
    fg3m_pg: Decimal
    mpg: Decimal
    pts_std: Decimal
    ast_std: Decimal
    reb_std: Decimal
    fg3m_std: Decimal
