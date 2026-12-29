"""Small value types and enums of ``rivus.core.contracts.confirm``."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue


@dataclass(frozen=True)
class ConfirmVenueSpec:
    """``credential_integration`` is the owner integration (``INTEGRATION_KEYS``) whose
    credential only the parent-side submitter may hold: it never enters a confirm engine's env.
    ``limit_time_in_force`` is the venue's own default for a limit order, which the parent-side
    send proves against the venue's preview. ``whole_share_only``: the venue's order tool takes
    a whole-share count, so a fractional proposal is refused, never rounded."""

    execution_venue: LiveExecutionVenue
    venue_id: VenueId
    credential_integration: str
    limit_time_in_force: ProposalTimeInForce
    whole_share_only: bool
