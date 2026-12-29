"""Errors of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations


class EmptyGameUniverseError(ValueError):
    """Every game-market filter resolved no usable game and nothing else in the run is usable."""


class GameMarketFrequencyError(ValueError):
    """A run asks for game-market bars at a frequency the league table does not produce."""


class TrackedGameCapExceededError(RuntimeError):
    """The live feed tracks more games of one league than ``max_games_per_day`` times the tracked
    days allow; the slate or the retirement of finished games is broken, so the feed stops."""
