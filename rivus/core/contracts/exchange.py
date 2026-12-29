"""Closed set of ``RivusConfig.exchange`` values.

``exchange`` names a venue. A sport or event is selected by the prediction universe's
``asset_class`` (``PredictionUniverseKind``), never by an exchange value; the retired ``nba`` label
is refused by ``RivusConfig.validate``. The set and its order come from the venue registry.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    PredictionUniverseKind,
    declared_kind,
)


def valid_exchanges() -> tuple[str, ...]:
    """The closed set of ``RivusConfig.exchange`` values, in the venue registry's stored order."""
    return require_venue_descriptors().config_exchanges


def _declares(kind: PredictionUniverseKind, prediction_universes: Sequence[object]) -> bool:
    return any(declared_kind(filt) is kind for filt in prediction_universes)


def is_schedule_driven(mode: str, prediction_universes: Sequence[object]) -> bool:
    """Whether a run discovers its instruments from a schedule at runtime: a declared NBA
    prediction universe in paper/live (keyed on the declaration, never the ``exchange``
    label). Backtest always needs explicit instruments.
    """
    return ExecutionMode.is_realtime_value(mode) and _declares(
        PredictionUniverseKind.NBA, prediction_universes
    )


def declares_game_market(mode: str, prediction_universes: Sequence[object]) -> bool:
    """Whether a paper/live run discovers its game-market games from a feed at runtime.

    The sport-neutral counterpart of :func:`is_schedule_driven`, which stays NBA-only because its
    consumers carry NBA-specific feed and execution conditions. True for any ``game_market``
    declaration in paper/live; backtest resolves its games up front and is never feed-driven.
    """
    return ExecutionMode.is_realtime_value(mode) and _declares(
        PredictionUniverseKind.GAME_MARKET, prediction_universes
    )


_F = TypeVar("_F")


def non_schedule_driven_universes(mode: str, prediction_universes: Sequence[_F]) -> list[_F]:
    """The filters the runner must expand itself: all but the paper/live feed-discovered ones.

    A paper/live filter whose kind is ``discovered_by_feed`` (nba, game_market) is found per cycle
    by its feed; every other filter in the same list is expanded as usual, so a mixed list keeps
    both.
    """
    if not ExecutionMode.is_realtime_value(mode):
        return list(prediction_universes)
    return [
        filt
        for filt in prediction_universes
        if (kind := declared_kind(filt)) is None or not kind.discovered_by_feed
    ]
