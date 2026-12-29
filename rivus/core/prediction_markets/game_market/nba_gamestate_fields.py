"""NBA gamestate field vocabulary.

``period`` is stored as ``quarter`` and ``game_clock_seconds`` as
``game_seconds_remaining``. Integers live in the float plane and are rounded back for
exact comparisons.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy

if TYPE_CHECKING:
    # Deferred at runtime only where an import cycle would form; this module is
    # not eagerly imported by the fields package, so a direct import here is
    # safe. ``FieldDefinition`` lives under ``rivus.application.market_data.catalog``.
    from rivus.core.market_data.catalog.field_definition import FieldDefinition

GS_HOME_SCORE = "gs_home_score"
GS_AWAY_SCORE = "gs_away_score"
GS_QUARTER = "gs_quarter"
GS_GAME_SECONDS_REMAINING = "gs_game_seconds_remaining"
GS_HOME_FG_PCT = "gs_home_fg_pct"
GS_AWAY_FG_PCT = "gs_away_fg_pct"
GS_HOME_FT_PCT = "gs_home_ft_pct"
GS_AWAY_FT_PCT = "gs_away_ft_pct"
GS_HOME_FTM = "gs_home_ftm"
GS_AWAY_FTM = "gs_away_ftm"
GS_HOME_FTA = "gs_home_fta"
GS_AWAY_FTA = "gs_away_fta"
GS_HOME_AST = "gs_home_ast"
GS_AWAY_AST = "gs_away_ast"

# Ordered mapping from the flat aux/sidecar key to the registered field name.
# Ordered (dict preserves insertion order) so the live write path and every test
# iterate the fourteen fields deterministically. This is the single source of truth
# for "which aux key becomes which field" — the paper-engine write path and the
# migrated strategy both consult it, never a free-typed string.
AUX_KEY_TO_GAMESTATE_FIELD: dict[str, str] = {
    "home_score": GS_HOME_SCORE,
    "away_score": GS_AWAY_SCORE,
    "period": GS_QUARTER,
    "game_clock_seconds": GS_GAME_SECONDS_REMAINING,
    "home_fg_pct": GS_HOME_FG_PCT,
    "away_fg_pct": GS_AWAY_FG_PCT,
    "home_ft_pct": GS_HOME_FT_PCT,
    "away_ft_pct": GS_AWAY_FT_PCT,
    "home_ftm": GS_HOME_FTM,
    "away_ftm": GS_AWAY_FTM,
    "home_fta": GS_HOME_FTA,
    "away_fta": GS_AWAY_FTA,
    "home_ast": GS_HOME_AST,
    "away_ast": GS_AWAY_AST,
}

# Every registered gamestate field name, in the same order as the mapping above.
GAMESTATE_FIELD_NAMES: tuple[str, ...] = tuple(AUX_KEY_TO_GAMESTATE_FIELD.values())

# Human descriptions per field, keyed by field name. Kept beside the constants so
# the definition factory never invents prose at the call site.
_GAMESTATE_FIELD_DESCRIPTIONS: dict[str, str] = {
    GS_HOME_SCORE: "NBA home-team points (EVENT cadence; LAST_IN_GRID per bar close).",
    GS_AWAY_SCORE: "NBA away-team points (EVENT cadence; LAST_IN_GRID per bar close).",
    GS_QUARTER: "NBA game period/quarter number (1-4, 5+ for OT; EVENT/LAST_IN_GRID).",
    GS_GAME_SECONDS_REMAINING: (
        "NBA game-clock seconds remaining in the current period, counting down "
        "(EVENT cadence; LAST_IN_GRID per bar close)."
    ),
    GS_HOME_FG_PCT: "NBA home-team field-goal percentage (0-1; EVENT/LAST_IN_GRID).",
    GS_AWAY_FG_PCT: "NBA away-team field-goal percentage (0-1; EVENT/LAST_IN_GRID).",
    GS_HOME_FT_PCT: "NBA home-team free-throw percentage (0-1; EVENT/LAST_IN_GRID).",
    GS_AWAY_FT_PCT: "NBA away-team free-throw percentage (0-1; EVENT/LAST_IN_GRID).",
    GS_HOME_FTM: "NBA home-team free throws made, cumulative (EVENT/LAST_IN_GRID).",
    GS_AWAY_FTM: "NBA away-team free throws made, cumulative (EVENT/LAST_IN_GRID).",
    GS_HOME_FTA: "NBA home-team free throws attempted, cumulative (EVENT/LAST_IN_GRID).",
    GS_AWAY_FTA: "NBA away-team free throws attempted, cumulative (EVENT/LAST_IN_GRID).",
    GS_HOME_AST: "NBA home-team assists (EVENT cadence; LAST_IN_GRID per bar close).",
    GS_AWAY_AST: "NBA away-team assists (EVENT cadence; LAST_IN_GRID per bar close).",
}


def gamestate_field_definitions() -> list[FieldDefinition]:
    """The fourteen gamestate :class:`FieldDefinition`s: EVENT cadence, ``LAST_IN_GRID``
    (empty buckets NaN, never carried).
    """

    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.LAST_IN_GRID,
            carry=UNBOUNDED_CARRY,
            description=_GAMESTATE_FIELD_DESCRIPTIONS[name],
        )
        for name in GAMESTATE_FIELD_NAMES
    ]
