"""Why a held contract has no stored venue resolution (drives the stuck-alert remedy)."""

from __future__ import annotations

from enum import Enum


class StuckSettlementCause(Enum):
    """VENUE_NOT_POSTED: the venue read was ABSENT. WRITE_REFUSED: the venue
    answered but VenueResolutionStore.write refused the record."""

    VENUE_NOT_POSTED = "venue_not_posted"
    WRITE_REFUSED = "write_refused"
