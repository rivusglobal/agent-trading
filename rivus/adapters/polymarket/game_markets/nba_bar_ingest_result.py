"""Typed outcome of one NBA bar ingestion run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaBarDrop,
    NbaBarIngestRequest,
    NbaBarProductionReport,
    NbaGameFeeSchedule,
)


@dataclass(frozen=True)
class NbaBarIngestResult:
    """The production report of a run, the drops that fail it, and the types with no games.

    ``failing`` is the subset of ``report.dropped`` that counts as a drop (every drop except a
    denylisted game nobody named); the ensurer reads it per game (SO-13).
    ``game_types_without_games`` are requested types the
    stored schedule lists no game for in the window (nothing to produce, not a failure by itself).
    ``fee_schedules`` are the moneyline fee schedules captured for every priced game.
    """

    request: NbaBarIngestRequest
    report: NbaBarProductionReport
    failing: Tuple[NbaBarDrop, ...]
    game_types_without_games: Tuple[str, ...]
    fee_schedules: Tuple[NbaGameFeeSchedule, ...]
