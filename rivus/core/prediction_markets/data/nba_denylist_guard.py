"""Refuse denylisted NBA games in an offline (backtest) run.

The ET date comes from the cached schedule (``et_game_date``), never from the UTC date of a
price or bar file: 186 of 915 games differ. Live and paper runs never call this (a live game
cannot be on an outage-night list in advance).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rivus.core.prediction_markets.data.nba_game_date import et_game_date
from rivus.core.prediction_markets.game_market.nba_denylist_match import (
    NbaDenylistUnresolvedError,
    match_denylist,
)
from rivus.core.prediction_markets.game_market.nba_errors import NbaGameDenylistedError
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistedGame, NbaDenylistEntry
from rivus.core.prediction_markets.instrument_convention import (
    instrument_slug,
    is_per_game_bar_instrument,
)


def denylisted_nba_games(
    instrument_ids: Iterable[str], denylist: Sequence[NbaDenylistEntry]
) -> tuple[NbaDenylistedGame, ...]:
    """The NBA game instruments a denylist row denies, in sorted game order.

    Raises ``ValueError`` when an id is neither a 10-digit id nor a game slug, so a
    DATE-row night cannot be traded through an id that was never dated.
    """
    denied: list[NbaDenylistedGame] = []
    unresolved: list[NbaDenylistUnresolvedError] = []
    for game_id in sorted(
        {instrument_slug(i) for i in instrument_ids if is_per_game_bar_instrument(i)}
    ):
        try:
            entry = match_denylist(denylist, game_id, et_game_date(game_id))
        except NbaDenylistUnresolvedError as exc:
            unresolved.append(exc)
            continue
        if entry is not None:
            denied.append(NbaDenylistedGame(game_id, entry))
    if unresolved:
        raise NbaGameDenylistedError(tuple(denied), tuple(unresolved))
    return tuple(denied)


def refuse_denylisted_nba_games(
    instrument_ids: Iterable[str], denylist: Sequence[NbaDenylistEntry]
) -> None:
    """Raise ``NbaGameDenylistedError`` listing every denied game among ``instrument_ids``."""
    denied = denylisted_nba_games(instrument_ids, denylist)
    if denied:
        raise NbaGameDenylistedError(denied)
