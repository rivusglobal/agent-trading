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
SG_HOME_FGM = "sg_home_fgm"
SG_AWAY_FGM = "sg_away_fgm"
SG_HOME_FGA = "sg_home_fga"
SG_AWAY_FGA = "sg_away_fga"
SG_HOME_FG_PCT = "sg_home_fg_pct"
SG_AWAY_FG_PCT = "sg_away_fg_pct"
SG_HOME_3PM = "sg_home_3pm"
SG_AWAY_3PM = "sg_away_3pm"
SG_HOME_3PA = "sg_home_3pa"
SG_AWAY_3PA = "sg_away_3pa"
SG_HOME_FTM = "sg_home_ftm"
SG_AWAY_FTM = "sg_away_ftm"
SG_HOME_FTA = "sg_home_fta"
SG_AWAY_FTA = "sg_away_fta"
SG_HOME_FT_PCT = "sg_home_ft_pct"
SG_AWAY_FT_PCT = "sg_away_ft_pct"
SG_HOME_OREB = "sg_home_oreb"
SG_AWAY_OREB = "sg_away_oreb"
SG_HOME_DREB = "sg_home_dreb"
SG_AWAY_DREB = "sg_away_dreb"
SG_HOME_REB = "sg_home_reb"
SG_AWAY_REB = "sg_away_reb"
SG_HOME_TOV = "sg_home_tov"
SG_AWAY_TOV = "sg_away_tov"
SG_HOME_AST = "sg_home_ast"
SG_AWAY_AST = "sg_away_ast"

SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES: tuple[str, ...] = (
    SG_HOME_FGM,
    SG_AWAY_FGM,
    SG_HOME_FGA,
    SG_AWAY_FGA,
    SG_HOME_FG_PCT,
    SG_AWAY_FG_PCT,
    SG_HOME_3PM,
    SG_AWAY_3PM,
    SG_HOME_3PA,
    SG_AWAY_3PA,
    SG_HOME_FTM,
    SG_AWAY_FTM,
    SG_HOME_FTA,
    SG_AWAY_FTA,
    SG_HOME_FT_PCT,
    SG_AWAY_FT_PCT,
    SG_HOME_OREB,
    SG_AWAY_OREB,
    SG_HOME_DREB,
    SG_AWAY_DREB,
    SG_HOME_REB,
    SG_AWAY_REB,
    SG_HOME_TOV,
    SG_AWAY_TOV,
    SG_HOME_AST,
    SG_AWAY_AST,
)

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
    *SPORTS_GAMESTATE_BASKETBALL_BOXSCORE_FIELD_NAMES,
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
    SG_HOME_FGM: (
        "Home-team causal cumulative field goals made from play-by-play (NaN on non-basketball; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FGM: (
        "Away-team causal cumulative field goals made from play-by-play (NaN on non-basketball; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_FGA: (
        "Home-team causal cumulative field goals attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FGA: (
        "Away-team causal cumulative field goals attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_FG_PCT: (
        "Home-team causal cumulative field-goal percentage in [0.0, 1.0] from play-by-play "
        "(NaN when FGA == 0 or non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FG_PCT: (
        "Away-team causal cumulative field-goal percentage in [0.0, 1.0] from play-by-play "
        "(NaN when FGA == 0 or non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_3PM: (
        "Home-team causal cumulative three-point field goals made from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_3PM: (
        "Away-team causal cumulative three-point field goals made from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_3PA: (
        "Home-team causal cumulative three-point field goals attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_3PA: (
        "Away-team causal cumulative three-point field goals attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_FTM: (
        "Home-team causal cumulative free throws made from play-by-play (NaN on non-basketball; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FTM: (
        "Away-team causal cumulative free throws made from play-by-play (NaN on non-basketball; "
        "EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_FTA: (
        "Home-team causal cumulative free throws attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FTA: (
        "Away-team causal cumulative free throws attempted from play-by-play "
        "(NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_FT_PCT: (
        "Home-team causal cumulative free-throw percentage in [0.0, 1.0] from play-by-play "
        "(NaN when FTA == 0 or non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_FT_PCT: (
        "Away-team causal cumulative free-throw percentage in [0.0, 1.0] from play-by-play "
        "(NaN when FTA == 0 or non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_OREB: (
        "Home-team causal cumulative offensive rebounds from play-by-play, including live team "
        "rebounds and excluding dead-ball rebounds (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_OREB: (
        "Away-team causal cumulative offensive rebounds from play-by-play, including live team "
        "rebounds and excluding dead-ball rebounds (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_DREB: (
        "Home-team causal cumulative defensive rebounds from play-by-play, including live team "
        "rebounds and excluding dead-ball rebounds (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_DREB: (
        "Away-team causal cumulative defensive rebounds from play-by-play, including live team "
        "rebounds and excluding dead-ball rebounds (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_REB: (
        "Home-team causal cumulative total rebounds (OREB + DREB, including live team rebounds "
        "and excluding dead-ball rebounds; NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_REB: (
        "Away-team causal cumulative total rebounds (OREB + DREB, including live team rebounds "
        "and excluding dead-ball rebounds; NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_TOV: (
        "Home-team causal cumulative turnovers from play-by-play, including both player and team "
        "turnovers (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_TOV: (
        "Away-team causal cumulative turnovers from play-by-play, including both player and team "
        "turnovers (NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_HOME_AST: (
        "Home-team causal cumulative assists from play-by-play (made FGs with >= 2 participants; "
        "known 0-24% ESPN PBP recall shortfall vs post-game boxscore totals; boxscore is never "
        "read; NaN on non-basketball; EVENT/LAST_IN_GRID)."
    ),
    SG_AWAY_AST: (
        "Away-team causal cumulative assists from play-by-play (made FGs with >= 2 participants; "
        "known 0-24% ESPN PBP recall shortfall vs post-game boxscore totals; boxscore is never "
        "read; NaN on non-basketball; EVENT/LAST_IN_GRID)."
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
