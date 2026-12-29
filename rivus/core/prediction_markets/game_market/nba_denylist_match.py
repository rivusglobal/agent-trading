"""Pure NBA denylist matching: id/date shapes and the row that denies a game."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rivus.core.market_data.constant import NbaDenyKind
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistEntry

GAME_ID = re.compile(r"\d{10}")
ET_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def require_game_id(game_id: str, where: str) -> None:
    """Raise ``ValueError`` unless ``game_id`` is a 10-digit NBA id or a game slug."""
    if GAME_ID.fullmatch(game_id) or is_game_slug(game_id):
        return
    raise ValueError(f"{where}: game_id {game_id!r} is neither a 10-digit NBA id nor a game slug")


class NbaDenylistUnresolvedError(ValueError):
    """A slug shares an Eastern date with a 10-digit GAME row and cannot be checked against it.

    A slug GAME row is not a cause: it names one slug exactly.
    """

    def __init__(self, game_id: str, et_date: str, denied_ids: tuple[str, ...]) -> None:
        listed = ", ".join(denied_ids)
        super().__init__(
            f"match_denylist: {game_id} on {et_date} cannot be checked against GAME row(s) {listed}"
        )
        self.game_id = game_id
        self.et_date = et_date
        self.denied_ids = denied_ids


def match_denylist(
    entries: Sequence[NbaDenylistEntry], game_id: str, et_date: str
) -> NbaDenylistEntry | None:
    """The denylist row that denies this game: its GAME row, else the DATE row of its ET
    date.

    A typo raises rather than missing. For a slug game, a 10-digit GAME row on that date
    raises ``NbaDenylistUnresolvedError`` (it may be this game); a slug GAME row names
    another game. A DATE row denies the whole night.
    """
    if not (GAME_ID.fullmatch(game_id) or is_game_slug(game_id)):
        raise ValueError(
            f"match_denylist: game_id {game_id!r} is neither a 10-digit NBA id nor a game slug"
        )
    if not ET_DATE.fullmatch(et_date):
        raise ValueError(f"match_denylist: et_date {et_date!r} is not YYYY-MM-DD")
    for entry in entries:
        if entry.kind is NbaDenyKind.GAME and entry.game_id == game_id:
            return entry
    for entry in entries:
        if entry.kind is NbaDenyKind.DATE and entry.et_date == et_date:
            return entry
    if is_game_slug(game_id):
        same_night = tuple(
            entry.game_id
            for entry in entries
            if entry.kind is NbaDenyKind.GAME
            and entry.et_date == et_date
            and GAME_ID.fullmatch(entry.game_id)
        )
        if same_night:
            raise NbaDenylistUnresolvedError(game_id, et_date, same_night)
    return None
