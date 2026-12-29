"""Small value types and enums of ``rivus.core.prediction_markets.data``."""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple, TypedDict

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.constant import TeamMatchStatus


class NbaWindowGame(TypedDict):
    """One NBA slate row of an ET date window. A game that has not finished may have no score."""

    game_id: str
    date: str
    home_team: str
    away_team: str
    home_score: int | None
    away_score: int | None
    tipoff_utc: str
    status: str
    game_type: str


@dataclass(frozen=True)
class DensifyDaySlice:
    """One instrument's single-UTC-day slice to densify: ``[day_start, day_start + 1d)`` at
    ``frequency``. ``instrument_id`` builds forward-filled bars even with no trades;
    ``spec`` bounds to contract life.
    """

    instrument_id: str
    day_start: datetime
    day_end: datetime
    frequency: str
    spec: Optional[PredictionContractSpec] = None


@dataclass(frozen=True)
class TeamMatch:
    """MATCHED (``team_id`` set), UNRESOLVED (no candidates) or AMBIGUOUS (2+ candidates)."""

    status: TeamMatchStatus
    raw: str
    team_id: Optional[str]
    candidates: Tuple[str, ...]

    def describe(self) -> str:
        return f"{self.raw!r} -> {self.status.value} {list(self.candidates)}"
