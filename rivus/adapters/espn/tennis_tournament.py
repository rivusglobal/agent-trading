"""Tournament identity of a Polymarket tennis match from its Gamma title.

Every Gamma tennis event is titled ``<tournament>: <player 1> vs <player 2>``; a qualifying draw
is the tournament plus ``, Qualification``. Tier, surface, indoor, qualifying and format come
from a checked-in table keyed by tour and tournament name, never from ESPN (whose
``format.regulation.periods`` and ``venue.indoor`` are wrong). An unlisted tournament raises.
"""

from __future__ import annotations

import re

from rivus.adapters.espn.tennis_tournament_table import TOURNAMENT_ROWS
from rivus.adapters.espn.tennis_tournament_types import (
    TennisTier,
    TournamentInfo,
    TournamentRow,
    UnmappedTennisTournamentError,
)

_QUALIFICATION = re.compile(r", Qualification( ATP| WTA)?$")
_STAGE = re.compile(r", (Group [AB]|Final Stage|.+ Group|Boys|Girls)$")
_BEST_OF_FIVE = 5
_BEST_OF_THREE = 3


_BY_KEY: dict[tuple[str, str], TournamentRow] = {
    (row.tour, row.name): row for row in TOURNAMENT_ROWS
}


def tournament_name(title: str) -> str:
    """The tournament part of a Gamma title (before the first ``": "``)."""
    name, separator, _ = title.partition(": ")
    if not separator or not name.strip():
        raise UnmappedTennisTournamentError(f"gamma title {title!r} has no '<tournament>: ' prefix")
    return name.strip()


def lookup_tournament(tour: str, title: str) -> TournamentInfo:
    name = tournament_name(title)
    qualifying = _QUALIFICATION.search(name) is not None
    base = _STAGE.sub("", _QUALIFICATION.sub(lambda m: m.group(1) or "", name))
    key = (tour, base)
    if key not in _BY_KEY:
        raise UnmappedTennisTournamentError(f"unmapped tennis tournament {tour}:{name!r}")
    row = _BY_KEY[key]
    best_of_five = row.best_of_five and not qualifying
    return TournamentInfo(
        tier=row.tier,
        surface=row.surface,
        indoor=row.indoor,
        qualifying=qualifying,
        best_of=_BEST_OF_FIVE if best_of_five else _BEST_OF_THREE,
        final_set_tiebreak_points=row.final_set_tiebreak_points,
        is_wta_125=tour == "wta" and row.tier is TennisTier.CHALLENGER,
    )


def espn_covers(tour: str, info: TournamentInfo) -> bool:
    """ESPN lists every event but the ATP Challengers (measured: 0 of 279 probed matches)."""
    return info.tier is not TennisTier.CHALLENGER or info.is_wta_125
