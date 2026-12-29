"""The session-level NBA feed game-type selection: ``strategy_params['nba_feed_game_types']``.

There is deliberately no default. The old single ``game_type`` read defaulted to
``"playoff"``, so a regular-season run looked healthy while discovering nothing at all.
"""

from __future__ import annotations

from typing import Final, Mapping

from rivus.core.infra.config.value_text import closed_set_text
from rivus.core.market_data.constant import NBA_FEED_GAME_TYPES_PARAM
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType

VALID_NBA_FEED_GAME_TYPES: Final[tuple[str, ...]] = tuple(t.value for t in NbaGameType)


class NbaFeedGameTypesError(ValueError):
    """``nba_feed_game_types`` is absent, empty, malformed, or names an unknown game type."""


def _refusal(reason: str) -> NbaFeedGameTypesError:
    return NbaFeedGameTypesError(
        f"strategy_params[{NBA_FEED_GAME_TYPES_PARAM!r}] {reason}; expected a non-empty list "
        f"drawn from {list(VALID_NBA_FEED_GAME_TYPES)}"
    )


def parse_nba_feed_game_types(raw: object) -> tuple[NbaGameType, ...]:
    """Validate one raw value into typed game types, preserving the caller's order."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise _refusal(f"must be a list of strings, got {type(raw).__name__}")
    if not raw:
        raise _refusal("must name at least one game type")
    game_types: list[NbaGameType] = []
    for entry in raw:
        if not isinstance(entry, str) or entry not in VALID_NBA_FEED_GAME_TYPES:
            raise _refusal(
                f"names unknown game type {closed_set_text(entry, VALID_NBA_FEED_GAME_TYPES)}"
            )
        game_types.append(NbaGameType(entry))
    return tuple(game_types)


def nba_feed_game_types_from_params(params: Mapping[str, object]) -> tuple[NbaGameType, ...]:
    """The game types a schedule-driven NBA config requires.

    An absent key is a refusal, never a silent ``playoff``: a config that does not name its
    game types cannot be run, because nothing else in the config says which games to discover.
    """
    if NBA_FEED_GAME_TYPES_PARAM not in params:
        raise _refusal("is required")
    return parse_nba_feed_game_types(params[NBA_FEED_GAME_TYPES_PARAM])
