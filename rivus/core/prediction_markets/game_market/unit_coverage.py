"""One typed coverage check shared by resolve, stage, gamestate seed and venue
resolution.

A run fails only when no usable game AND no usable non-game instrument remains.
Dropped games are reported with counts and reasons; a low usable share is flagged,
never fatal. Each step raises its own error class.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.prediction_markets.game_market.constant import (
    COVERAGE_LISTING_MAX,
    COVERAGE_REASON_MAX_CHARS,
    LOW_GAME_COVERAGE_WARNING_FRACTION,
)
from rivus.core.prediction_markets.game_market.types import CoverageStep

COVERAGE_EVENT = "game_unit_coverage_reduced"


@dataclass(frozen=True)
class UnitCoverage:
    """What one step left of the run: games requested, games dropped (id -> reason), other
    usable."""

    step: CoverageStep
    requested_games: int
    dropped: Mapping[str, str]
    other_usable: int
    venue_unreachable_count: int = 0
    normal_skip_count: int = 0

    @property
    def usable_games(self) -> int:
        return self.requested_games - len(self.dropped)

    @property
    def usable_total(self) -> int:
        return self.usable_games + self.other_usable

    @property
    def has_usable(self) -> bool:
        return self.usable_total > 0

    @property
    def below_reference(self) -> bool:
        return (
            self.requested_games > 0
            and self.usable_games / self.requested_games < LOW_GAME_COVERAGE_WARNING_FRACTION
        )

    @property
    def listing(self) -> str:
        return describe_dropped(self.dropped, COVERAGE_REASON_MAX_CHARS)

    def report(self, logger: logging.Logger) -> None:
        """Log the counts and reasons when any game was dropped; silent otherwise."""
        if not self.dropped:
            return
        logger.warning(
            COVERAGE_EVENT,
            extra={
                "coverage_step": self.step.value,
                "requested_games": self.requested_games,
                "usable_games": self.usable_games,
                "dropped_games": len(self.dropped),
                "other_usable": self.other_usable,
                "usable_game_fraction": self.usable_games / self.requested_games,
                "below_reference": self.below_reference,
                "dropped_listing": self.listing,
                "venue_unreachable_count": self.venue_unreachable_count,
                "normal_skip_count": self.normal_skip_count,
            },
        )


def describe_dropped(dropped: Mapping[str, str], reason_max_chars: int) -> str:
    """``id: reason`` for the first :data:`COVERAGE_LISTING_MAX` drops, the rest counted."""
    shown = list(dropped.items())[:COVERAGE_LISTING_MAX]
    text = "; ".join(f"{display_id(unit)}: {reason[:reason_max_chars]}" for unit, reason in shown)
    hidden = len(dropped) - len(shown)
    return text if hidden <= 0 else f"{text}; ... and {hidden} more"
