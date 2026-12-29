"""A venue's terminal answer for one binary prediction contract, as named legs.

**``winner``/``loser`` under ``VOID`` are positional labels only.** This is
stated so nobody re-derives it: when the venue voids a market
neither leg is paid, both carry ``VOID_PAYOUT``, and the two field names are just
leg 0 and leg 1 of the venue's own vector. A reader who does not find this
written down will assume ``winner`` means "the side that won" and be wrong. It is
the one wart in the type, and it is kept because the alternative — optional legs —
would leave the required 0.5 payout with nowhere to live.

Absence of a resolution is never represented here. A contract the venue has not
resolved, or has resolved into a shape we refuse, is reported by the adapter
returning ``None``.
The venue's positional payout vector is parsed away in the boundary adapter; both legs are always
present and nothing downstream sees an index.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Final

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.prediction_markets.contracts.errors import ResolutionTokenMismatchError
from rivus.core.prediction_markets.contracts.types import ResolutionLeg, ResolutionOutcome

# What each leg pays when the venue itself voids the market. Exact: a 0.5/0.5
# vector is VOID and every other non-decidable vector is absence, with no
# tolerance band.
VOID_PAYOUT: Final[Decimal] = Decimal("0.5")


@dataclass(frozen=True)
class VenueResolution:
    """A venue-reported settlement for one binary contract.

    ``venue``, ``condition_id`` and ``resolved_at`` are the provenance triple. They are not
    decoration: absence of venue provenance marks a legacy-oracle result, so a record without them
    is indistinguishable from one declared invalid.
    """

    venue: VenueId
    condition_id: str
    resolved_at: datetime
    outcome: ResolutionOutcome
    winner: ResolutionLeg
    loser: ResolutionLeg

    def __post_init__(self) -> None:
        if not self.condition_id:
            raise ValueError("VenueResolution.condition_id must be non-empty")
        if self.resolved_at.tzinfo is None or self.resolved_at.utcoffset() is None:
            raise ValueError(
                f"VenueResolution.resolved_at must be timezone-aware, got: {self.resolved_at!r}"
            )
        if self.winner.token_id == self.loser.token_id:
            raise ValueError(
                "VenueResolution.winner and VenueResolution.loser must be different "
                f"tokens, got: {self.winner.token_id!r} for both"
            )
        if self.outcome is ResolutionOutcome.DECIDED:
            if not self.winner.paid:
                raise ValueError(
                    "VenueResolution.winner must be the paying leg when outcome is "
                    f"DECIDED, got payout: {self.winner.payout!r}"
                )
            if self.loser.paid:
                raise ValueError(
                    "VenueResolution.loser must not be a paying leg when outcome is "
                    f"DECIDED, got payout: {self.loser.payout!r}"
                )
            return
        if self.winner.payout != VOID_PAYOUT:
            raise ValueError(
                "VenueResolution.winner must pay exactly the void price when outcome "
                f"is VOID, got payout: {self.winner.payout!r}"
            )
        if self.loser.payout != VOID_PAYOUT:
            raise ValueError(
                "VenueResolution.loser must pay exactly the void price when outcome "
                f"is VOID, got payout: {self.loser.payout!r}"
            )

    def paid_out(self, held_token_id: str) -> Decimal:
        """Return what ``held_token_id`` paid under this resolution.

        The sole implementation of the ``(held token, resolution) ->
        payout`` mapping. Token identity, never a string compare against an
        outcome label — a tennis market's outcome strings are player names, not
        ``"Yes"``/``"No"``. A second implementation of this mapping anywhere is a
        violation of the settlement contract.
        An unknown token raises rather than paying 0, which would settle a mismatched position as a
        total loss.
        """
        if held_token_id == self.winner.token_id:
            return self.winner.payout
        if held_token_id == self.loser.token_id:
            return self.loser.payout
        raise ResolutionTokenMismatchError(
            f"held_token_id {held_token_id!r} matches neither leg of this resolution "
            f"(winner: {self.winner.token_id!r}, loser: {self.loser.token_id!r}) "
            f"for condition_id {self.condition_id!r}. "
            "This position is paired with the wrong market; refusing to settle it as "
            "a loss."
        )
