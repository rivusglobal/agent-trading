"""Errors of the NBA game-market files."""

from __future__ import annotations

from typing import Tuple

from rivus.core.prediction_markets.game_market.nba_denylist_match import NbaDenylistUnresolvedError
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistedGame


class NbaGameDenylistedError(ValueError):
    """A backtest named denylisted games; carries every one with its denylist row."""

    def __init__(
        self,
        games: Tuple[NbaDenylistedGame, ...],
        unresolved: Tuple[NbaDenylistUnresolvedError, ...] = (),
    ) -> None:
        self.games = games
        self.unresolved = unresolved
        listing = "; ".join([g.describe() for g in games] + [str(item) for item in unresolved])
        super().__init__(
            f"{len(games) + len(unresolved)} NBA game(s) are on the game denylist and are "
            f"never traded in a backtest (docs/data/nba_game_quality.md section 7): {listing}"
        )
