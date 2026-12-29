"""Universe-selection screen for NBA ``gs_*`` gamestate seeds.

A game whose seed would fail (a bar close without a sidecar row, or no usable value
in a declared column) is dropped in the parent before the child starts: counted,
logged with a fixed typed reason (:attr:`SkipCause.GAMESTATE_SEED_FAILED`, never
exception text) and stamped on the result as excluded. The run fails only when
nothing usable remains.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from rivus.adapters.espn.nba_backtest_gamestate_seed import load_nba_game_sidecar
from rivus.adapters.polymarket.game_markets.nba_errors import (
    NbaGamestateRowMissingError,
    NbaGamestateValueMissingError,
)
from rivus.core.market_data.closure.constant import GAMESTATE_SEED_SKIP_REASON
from rivus.core.market_data.closure.errors import UniverseTooPartialError
from rivus.core.market_data.closure.object import unstage_game_objects
from rivus.core.market_data.closure.types import (
    BarRequirement,
    ClosureObjectKind,
    ClosureObjectRequirement,
    SkipCause,
)
from rivus.core.market_data.closure.universe_skip import display_id, skip_reason
from rivus.core.prediction_markets.game_market.nba_gamestate_fields import (
    AUX_KEY_TO_GAMESTATE_FIELD,
)
from rivus.core.prediction_markets.game_market.types import CoverageStep
from rivus.core.prediction_markets.game_market.unit_coverage import UnitCoverage
from rivus.core.prediction_markets.instrument_convention import is_per_game_bar_instrument

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

logger = logging.getLogger(__name__)

_NBA_GAMESTATE_FIELDS = frozenset(AUX_KEY_TO_GAMESTATE_FIELD.values())


def screen_nba_gamestate_seeds(
    config: "RivusConfig",
    bar_requirements: Iterable[BarRequirement],
    object_requirements: Iterable[ClosureObjectRequirement],
    root: Path,
) -> dict[str, str]:
    """Drop NBA games whose declared gamestate cannot be seeded; ``{instrument_id: reason}``."""
    declared = [
        f for f in dict.fromkeys(config.required_fields or ()) if f in _NBA_GAMESTATE_FIELDS
    ]
    if not declared:
        return {}
    frequency_by_game = {
        r.instrument_id: r.frequency
        for r in bar_requirements
        if is_per_game_bar_instrument(r.instrument_id)
    }
    skipped: dict[str, str] = {}
    for game, frequency in frequency_by_game.items():
        try:
            load_nba_game_sidecar(
                root,
                game,
                frequency,
                declared,
                config.feed_delay(ClosureObjectKind.NBA_GAME_GAMESTATE.require_delay_feed()),
            )
        except (NbaGamestateRowMissingError, NbaGamestateValueMissingError):
            skipped[game] = skip_reason(SkipCause.GAMESTATE_SEED_FAILED, game, frequency)
            logger.warning(
                "closure_gamestate_seed_skipped",
                extra={"instrument_id": display_id(game), "reason": skipped[game]},
            )
    if not skipped:
        return {}
    coverage = UnitCoverage(
        step=CoverageStep.GAMESTATE,
        requested_games=len(frequency_by_game),
        dropped=skipped,
        other_usable=len([i for i in config.instruments if i not in frequency_by_game]),
    )
    if not coverage.has_usable:
        listing = "; ".join(f"{display_id(g)}: {r}" for g, r in skipped.items())
        raise UniverseTooPartialError(
            f"no usable game remains (0 of {len(frequency_by_game)}): gamestate seed failed: "
            f"{listing}"
        )
    coverage.report(logger)
    unstage_game_objects(object_requirements, set(skipped), root)
    config.instruments = [i for i in config.instruments if i not in skipped]
    config.excluded_nba_games = [
        *config.excluded_nba_games,
        *(
            {"instrument_id": game, "reason": GAMESTATE_SEED_SKIP_REASON, "detail": reason}
            for game, reason in skipped.items()
        ),
    ]
    return skipped
