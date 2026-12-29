"""Sport-neutral game-state fields from the sports scoreboard.

The ``sg_`` prefix keeps non-NBA sports from colliding with NBA ``gs_*``. EVENT
cadence, ``LAST_IN_GRID`` (as of bar close; empty NaN, never carried).
``live``/``ended`` are 1.0/0.0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.field_definition import FieldDefinition

SG_HOME_SCORE = "sg_home_score"
SG_AWAY_SCORE = "sg_away_score"
SG_PERIOD = "sg_period"
SG_PERIOD_SECONDS_REMAINING = "sg_period_seconds_remaining"
SG_LIVE = "sg_live"
SG_ENDED = "sg_ended"
SG_DOWN = "sg_down"
SG_DISTANCE = "sg_distance"
SG_YARD_LINE = "sg_yard_line"
SG_YARDS_TO_ENDZONE = "sg_yards_to_endzone"
SG_HOME_POSSESSION = "sg_home_possession"
SG_IS_TURNOVER = "sg_is_turnover"
SG_HOME_SKATERS = "sg_home_skaters"
SG_AWAY_SKATERS = "sg_away_skaters"
SG_IS_EMPTY_NET = "sg_is_empty_net"

SPORTS_GAMESTATE_FIELD_NAMES: tuple[str, ...] = (
    SG_HOME_SCORE,
    SG_AWAY_SCORE,
    SG_PERIOD,
    SG_PERIOD_SECONDS_REMAINING,
    SG_LIVE,
    SG_ENDED,
    SG_DOWN,
    SG_DISTANCE,
    SG_YARD_LINE,
    SG_YARDS_TO_ENDZONE,
    SG_HOME_POSSESSION,
    SG_IS_TURNOVER,
    SG_HOME_SKATERS,
    SG_AWAY_SKATERS,
    SG_IS_EMPTY_NET,
)

# Paper/live events carry ``row_field_values(row)`` as flat metadata, so the metadata key IS
# the field name: the one mapping, shared with the backtest stager.
SPORTS_AUX_KEY_TO_GAMESTATE_FIELD: dict[str, str] = {
    name: name for name in SPORTS_GAMESTATE_FIELD_NAMES
}

_DESCRIPTIONS: dict[str, str] = {
    SG_HOME_SCORE: "Home-team score (EVENT cadence; LAST_IN_GRID per bar close).",
    SG_AWAY_SCORE: "Away-team score (EVENT cadence; LAST_IN_GRID per bar close).",
    SG_PERIOD: (
        "Period/half/quarter number, 3+ for overtime in 2-half leagues (CBB) and "
        "5+ for overtime in 4-quarter leagues (NBA/NFL) (EVENT/LAST_IN_GRID)."
    ),
    SG_PERIOD_SECONDS_REMAINING: (
        "Game-clock seconds remaining in the current period, counting down (EVENT/LAST_IN_GRID)."
    ),
    SG_LIVE: "1.0 while the game is in progress, 0.0 once ended (EVENT/LAST_IN_GRID).",
    SG_ENDED: "1.0 once the scoreboard reports the game completed, else 0.0 (EVENT/LAST_IN_GRID).",
    SG_DOWN: (
        "Post-play scrimmage down 1.0-4.0 (NaN when not a scrimmage down or absent; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_DISTANCE: (
        "Post-play yards to first down (NaN when not a scrimmage down or absent; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_YARD_LINE: (
        "Post-play absolute field yard line 0.0-100.0 (NaN when not a scrimmage down or absent; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_YARDS_TO_ENDZONE: (
        "Post-play yards to the opponent's endzone (NaN when not a scrimmage down or absent; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_POSSESSION: (
        "1.0 if home team holds possession at play end, 0.0 if away team, NaN if unknown "
        "(EVENT/LAST_IN_GRID)."
    ),
    SG_IS_TURNOVER: (
        "1.0 if the play was a turnover, 0.0 if not, NaN if missing (EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_SKATERS: (
        "Home-team on-ice skaters excluding goalie, 3.0-5.0 (3.0 baseline in regular-season "
        "3v3 OT; NaN in shootout or non-NHL; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_SKATERS: (
        "Away-team on-ice skaters excluding goalie, 3.0-5.0 (3.0 baseline in regular-season "
        "3v3 OT; NaN in shootout or non-NHL; EVENT/LAST_IN_GRID)."
    ),
    SG_IS_EMPTY_NET: (
        "1.0 when the NHL play carries ESPN strength.id == '903' (empty net), 0.0 otherwise on "
        "NHL plays, NaN on non-NHL (EVENT/LAST_IN_GRID)."
    ),
}


def sports_gamestate_field_definitions() -> list[FieldDefinition]:
    """Return the sport-neutral :class:`FieldDefinition`s (EVENT / LAST_IN_GRID)."""

    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.LAST_IN_GRID,
            carry=UNBOUNDED_CARRY,
            description=_DESCRIPTIONS[name],
        )
        for name in SPORTS_GAMESTATE_FIELD_NAMES
    ]
