"""One league's identity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.prediction_markets.game_market.types import (
    DailyBars,
    GamestateParserKey,
    GammaDiscoveryMode,
    ScoreboardTeamNameKey,
)

_TOKEN = re.compile(r"[a-z0-9]+")
_LEAGUE_SLUG_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class LeagueSpec:
    """A league the game-market universe can resolve."""

    code: str
    scoreboard_sport: str
    scoreboard_league: str
    team_name_key: ScoreboardTeamNameKey
    parser_key: GamestateParserKey
    bar_frequency: Frequency
    # Bars start this long before kickoff: a game market opens weeks early, so its window is
    # ``[kickoff - pre_game_window, resolution]``, never the market's whole life.
    pre_game_window: timedelta
    # Most games one scoreboard day can hold: the league's team count // 2, because a game is
    # two of its teams and a team plays at most once per scoreboard day. A slug date can hold
    # more (it joins the event's scoreboard day or the day before), so a window of N slug days is
    # bounded by this x (N + 1). Bounds a game_market universe's size before it is resolved
    # (admission cost sizing); a fact of the league, never a resolver cap. A league with
    # doubleheaders, tournaments or non-team play needs a different value.
    max_games_per_day: int
    # Additional frequencies accepted read-only for already-stored historical game objects during a
    # native-frequency transition. Never newly produced by ingest/ensure and never substituted into
    # a run that asks for a different frequency.
    read_only_bar_frequencies: tuple[Frequency, ...] = ()
    # Extra query parameters passed to the league's ESPN scoreboard endpoint (e.g. D-I CBB needs
    # ``(("groups", "50"), ("limit", "500"))`` so ESPN does not drop ~90% of daily games).
    scoreboard_query_params: tuple[tuple[str, str], ...] = ()
    # How Gamma ``/events`` lists games for this league (``PRIMARY_TAG`` vs ``SERIES``).
    gamma_discovery_mode: GammaDiscoveryMode = GammaDiscoveryMode.PRIMARY_TAG
    # None: no scheduled source refreshes this league.
    daily_bars: DailyBars | None = None

    @property
    def has_gamestate(self) -> bool:
        """True: ESPN-joined leagues produce a scoreboard gamestate sidecar."""
        return True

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
                f"LeagueSpec.max_games_per_day must be positive, got {self.max_games_per_day}"
            )
        if self.pre_game_window <= timedelta(0):
            raise ValueError(
                f"LeagueSpec.pre_game_window must be positive, got {self.pre_game_window}"
            )
        if self.bar_frequency in self.read_only_bar_frequencies:
            raise ValueError(
                "LeagueSpec.read_only_bar_frequencies must not repeat bar_frequency "
                f"{self.bar_frequency.value!r}"
            )
        if len(set(self.read_only_bar_frequencies)) != len(self.read_only_bar_frequencies):
            raise ValueError("LeagueSpec.read_only_bar_frequencies has duplicate entries")
        for name in ("code", "scoreboard_sport"):
            value = getattr(self, name)
            if not _TOKEN.fullmatch(value):
                raise ValueError(f"LeagueSpec.{name} must match [a-z0-9]+, got {value!r}")
        if not _LEAGUE_SLUG_TOKEN.fullmatch(self.scoreboard_league):
            raise ValueError(
                "LeagueSpec.scoreboard_league must match [a-z0-9]+(?:-[a-z0-9]+)*, "
                f"got {self.scoreboard_league!r}"
            )
        seen_keys: set[str] = set()
        for key, value in self.scoreboard_query_params:
            if (
                not key
                or not value
                or not key.isascii()
                or not value.isascii()
                or any(ch.isspace() or not ch.isprintable() for ch in key)
                or any(ch.isspace() or not ch.isprintable() for ch in value)
            ):
                raise ValueError(
                    "LeagueSpec.scoreboard_query_params entries must be non-empty printable "
                    f"ASCII strings, got {(key, value)!r}"
                )
            if key == "dates":
                raise ValueError("LeagueSpec.scoreboard_query_params must not set reserved 'dates'")
            if key in seen_keys:
                raise ValueError(f"LeagueSpec.scoreboard_query_params has duplicate key {key!r}")
            seen_keys.add(key)
