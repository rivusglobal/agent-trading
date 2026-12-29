"""Errors of ``rivus.adapters.espn``."""

from __future__ import annotations


class EspnNflFetchError(OSError):
    """Transport, status, redirect, size or JSON-decode failure of one summary fetch."""


class EspnCoreOddsFetchError(OSError):
    """Transport, status, redirect, encoding, size, deadline, or JSON failure of an odds fetch."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EspnCoreOddsParseError(ValueError):
    """Malformed, out-of-range, wrong-type, or inconsistent ESPN Core Odds payload."""


class EspnNbaScheduleFatigueError(ValueError):
    """Malformed, inconsistent, or orientation-mismatched NBA schedule fatigue input."""


class EspnNbaPbpFeaturesError(ValueError):
    """Malformed, incomplete, or orientation-mismatched NBA PBP summary input."""


class EspnNbaPlusMinusError(ValueError):
    """An ESPN NBA scoreboard or box score cannot be read for the plus-minus fields."""


class EspnNflScheduleFatigueError(ValueError):
    """Malformed, inconsistent, or orientation-mismatched NFL schedule fatigue input."""


class EspnNflVenueError(ValueError):
    """Malformed or unmapped ESPN NFL venue identifier in static venue lookup."""


class EspnNflPbpFeaturesError(ValueError):
    """Malformed, incomplete, or orientation-mismatched NFL PBP summary / Core plays input."""
