"""A league whose games come from the prediction venue alone, with no scoreboard join."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.prediction_markets.game_market.types import DailyBars

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class VenueOnlyLeagueSpec:
    """A league the live game-market feed tracks from Gamma only (tennis).

    ``code`` is the venue's league code and the head of every game slug
    ``<code>-<a>-<b>-YYYY-MM-DD``. Kickoff, player names and YES token come from the Gamma event: no
    scoreboard, no game state. ``max_games_per_day`` is the observed maximum listed on one slug
    date.
    """

    code: str
    bar_frequency: Frequency
    pre_game_window: timedelta
    max_games_per_day: int
    read_only_bar_frequencies: tuple[Frequency, ...] = ()
    # None: no scheduled source refreshes this league.
    daily_bars: DailyBars | None = None

    @property
    def has_gamestate(self) -> bool:
        """False: venue-only leagues have no external scoreboard or gamestate sidecar."""
        return False

    @property
    def supported_bar_frequencies(self) -> tuple[Frequency, ...]:
        """The native produced frequency followed by any read-only transition frequencies."""
        return (self.bar_frequency, *self.read_only_bar_frequencies)

    def supports_frequency(self, frequency: str) -> bool:
        """True iff ``frequency`` matches an exact token in :attr:`supported_bar_frequencies`."""
        return any(freq.value == frequency for freq in self.supported_bar_frequencies)

    def __post_init__(self) -> None:
        if self.max_games_per_day <= 0:
            raise ValueError(
                f"VenueOnlyLeagueSpec.max_games_per_day must be positive, "
                f"got {self.max_games_per_day}"
            )
        if self.pre_game_window <= timedelta(0):
            raise ValueError(
                f"VenueOnlyLeagueSpec.pre_game_window must be positive, got {self.pre_game_window}"
            )
        if self.bar_frequency in self.read_only_bar_frequencies:
            raise ValueError(
                "VenueOnlyLeagueSpec.read_only_bar_frequencies must not repeat bar_frequency "
                f"{self.bar_frequency.value!r}"
            )
        if len(set(self.read_only_bar_frequencies)) != len(self.read_only_bar_frequencies):
            raise ValueError("VenueOnlyLeagueSpec.read_only_bar_frequencies has duplicate entries")
        if not _TOKEN.fullmatch(self.code):
            raise ValueError(f"VenueOnlyLeagueSpec.code must match [a-z0-9]+, got {self.code!r}")
