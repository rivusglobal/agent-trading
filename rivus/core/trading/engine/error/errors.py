"""Errors of ``rivus.core.trading.engine.error``."""

from __future__ import annotations

from rivus.core.trading.engine.constant import SKIPPED_ITEM_ID_MAX_CHARS
from rivus.core.trading.engine.skipped.item import SkippedItem, escape_text


class NbaGameSpecMissingError(RuntimeError):
    """Raised by the terminal backtest sweep instead of settling an NBA game at the mark.

    ``materialize_closure`` registers every NBA game, so a held game without that identity means the
    parent step was bypassed.
    """

    def __init__(self, instrument_id: str) -> None:
        super().__init__(
            f"Held NBA game {instrument_id!r} has no registered venue-resolution identity "
            "(config.resolved_nba_game_specs). Refusing to settle it at the current mark"
            ": run it through materialize_closure."
        )


class NoUsableItemsError(RuntimeError):
    """All items of one path failed; the engine refuses to run on none of them."""

    def __init__(
        self,
        path: str,
        skipped: tuple[SkippedItem, ...],
        completed: tuple[str, ...] = (),
    ) -> None:
        """``completed`` names units that DID finish before the stop (e.g. positions
        settled earlier in the same call), so a raise never hides finished work."""
        self.skipped = skipped
        self.completed = completed
        reasons = "; ".join(item.label() for item in skipped)
        message = f"{path}: no usable item remains ({len(skipped)} skipped): {reasons}"
        if completed:
            done = ", ".join(escape_text(item, SKIPPED_ITEM_ID_MAX_CHARS) for item in completed)
            message += f"; completed before the stop: {done}"
        super().__init__(message)


class ProposalStoreUnavailableError(RuntimeError):
    """The engine's proposal port could not reach the proposal store (network or database I/O).
    The only failure the confirm gate turns into a typed decline; anything else propagates."""


class SlippedToPayoutBoundError(ValueError):
    """A binary share's slipped fill price is >= 1 (buy) or <= 0 (sell): no upside, not
    executable."""


class LiveVenueDeclarationMissingError(ValueError):
    """A live engine reached the build without a venue declaration: no declared venue and account
    stands behind its orders, so it is refused instead of started."""


class StaticMinimumOnLiveVenueError(ValueError):
    """A live prediction venue reads the minimum per token from the venue; a config that also
    carries ``venue_order_rules.min_order_size`` names two sources, so the launch is refused."""
