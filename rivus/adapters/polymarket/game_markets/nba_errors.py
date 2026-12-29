"""Errors of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence, Tuple

from rivus.adapters.polymarket.game_markets.nba_types import NbaQualityViolation
from rivus.core.prediction_markets.data.constant import GameMarketSkipReason


class NbaDiscoveryError(RuntimeError):
    """No discovery source answered.

    ``causes`` is ``((source, error text), ...)`` in chain order and ``game_types`` is the
    selection that was asked for, so the message names both what failed and what it was
    looking for. "No games today" is NOT this error: that is a healthy ``[]``.
    """

    def __init__(
        self,
        game_types: tuple[str, ...],
        causes: tuple[tuple[str, str], ...],
    ) -> None:
        detail = "; ".join(f"{source}: {error}" for source, error in causes)
        super().__init__(
            f"every NBA game-discovery source failed for game types {list(game_types)} ({detail})"
        )
        self.game_types = game_types
        self.causes = causes


class NbaEventResolutionError(RuntimeError):
    """``reason`` is ``NO_MONEYLINE_EVENT`` or
    ``AMBIGUOUS_EVENT``; ``slugs`` are the events seen.
    """

    def __init__(
        self,
        reason: GameMarketSkipReason,
        away: str,
        home: str,
        et_date: str,
        slugs: tuple[str, ...],
    ) -> None:
        super().__init__(f"{reason.value}: {away}@{home} on ET {et_date}, events {list(slugs)}")
        self.reason = reason
        self.slugs = slugs


class NbaGameDataQualityError(ValueError):
    """A game's bars/sidecar are corrupt; carries ``game_id`` and every ``violations`` entry.

    Raised before anything is written.
    """

    def __init__(self, game_id: str, violations: Tuple[NbaQualityViolation, ...]) -> None:
        self.game_id = game_id
        self.violations = violations
        listing = "; ".join(f"{v.invariant.value}: {v.detail}" for v in violations)
        super().__init__(f"NBA game {game_id!r} failed data-quality validation: {listing}")


class NbaGamestateRowMissingError(LookupError):
    """Bars of a game have no gamestate row at their close in the staged sidecar.

    The producer stamps each bar at its bucket start and its gamestate row at the bar's close
    and drops a bar that has no row, so every bar close must hit a row. A miss means
    the bar and sidecar files disagree (files produced under different conventions) and must be
    regenerated. Same semantics as ``Q3GamestateMissingError``, raised for the backtest's
    ``gs_*`` field source before the replay starts.
    """

    def __init__(self, instrument_id: str, missing_closes: Sequence[datetime]) -> None:
        self.instrument_id = instrument_id
        self.missing_closes = tuple(missing_closes)
        super().__init__(
            f"{instrument_id}: {len(self.missing_closes)} bar close(s) have no gamestate sidecar "
            f"row, first at {self.missing_closes[0].isoformat()}; regenerate the bar/gamestate "
            "files with the current producer (bars stamped at bucket start, gamestate at close)"
        )


class NbaGamestateValueMissingError(ValueError):
    """The sidecar of a game is empty or has NaN in a declared ``gs_*`` column.

    The producer writes every gamestate column as a number (a zero-attempt percentage is 0.0), so a
    NaN is a producer defect. Seeding it would hand the strategy NaN gamestate; the game is
    rejected instead (standing order 13: skipped at universe selection, not NaN-seeded).
    """

    def __init__(self, instrument_id: str, columns: Sequence[str]) -> None:
        self.instrument_id = instrument_id
        self.columns = tuple(columns)
        super().__init__(
            f"{instrument_id}: gamestate sidecar has no usable value in {sorted(self.columns)}"
        )


class NbaListingMalformedError(RuntimeError):
    """The listing for one ET day is not a list of dict events, or an event has no string slug."""

    def __init__(self, et_date: str, problem: str) -> None:
        super().__init__(f"Gamma events listing for ET {et_date}: {problem}")
        self.et_date = et_date


class NbaMarketUnmappableError(RuntimeError):
    """The venue's market payload for a game is missing, malformed or ambiguous.

    A data failure of one game's market (no condition id, malformed tokens, an outcome that maps
    to no or the wrong team, a bad tick size), not a caller bug. The backtest materialiser drops
    that one game with this reason; any other error still fails the job.
    """
