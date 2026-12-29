"""The stored-bar reads of a prediction universe an agent receives from its entry point.

Agents never resolve a prediction universe themselves.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rivus.core.prediction_markets.discovery.types import BarExtent, BarGap
from rivus.core.prediction_markets.game_market.nba_bar_file_span import NbaBarSpan


@dataclass(frozen=True)
class NbaScheduledGame:
    """One game an NBA filter schedules: its ISO ``day``, ``instrument_id`` and ``game_id``."""

    day: str
    instrument_id: str
    game_id: str


@dataclass(frozen=True)
class NbaStoredBars:
    """``scheduled`` games of a span, sorted, and the stored UTC bar ``spans`` by game id at one
    frequency (empty when the store lists no NBA bar file)."""

    scheduled: tuple[NbaScheduledGame, ...]
    spans: Mapping[str, NbaBarSpan]


@dataclass(frozen=True)
class UniverseBarReader:
    """``stored_bar_extent(prediction_universes, worldview_frequency)`` is the union of the days
    the universe's stored game bars span; ``nba_stored_bars(prediction_universes, frequency_token,
    start, exclusive_end)`` is ``None`` unless every filter is an NBA filter."""

    stored_bar_extent: Callable[[Sequence[Mapping[str, Any]], str], BarExtent | BarGap]
    nba_stored_bars: Callable[[Sequence[Mapping[str, Any]], str, str, str], NbaStoredBars | None]
