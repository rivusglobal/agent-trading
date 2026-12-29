"""The tri-state result of reading a venue's resolution for one contract.

A bare ``None`` would carry three facts at once: the venue has not resolved this market, the
venue sent a payload the boundary adapter refuses, and we could not reach the venue at all.
The first two are coverage — an operator backfills or waits.

Only the reachability split is made here. "Not resolved yet" and "payload
refused" stay one class because they are not separable at this boundary:
``PAYOUT_VECTOR_NOT_DECIDABLE`` is emitted both for a shape we refuse and for a
market Gamma has closed but UMA has not paid out. The named refusal reason stays
in one place: the ``venue_resolution_absent`` log line.
An unreachable venue is an outage and must never be reported as missing coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution


class VenueResolutionLookupStatus(StrEnum):
    """Why a venue-resolution read did or did not produce a resolution."""

    RESOLVED = "resolved"
    ABSENT = "absent"
    UNREACHABLE = "unreachable"


@dataclass(frozen=True)
class VenueResolutionLookup:
    """One venue-resolution read: its status and, when RESOLVED, the resolution.

    ``detail`` carries the transport failure text on ``UNREACHABLE`` and is
    ``None`` otherwise; it is operator diagnostics, never branched on.
    """

    status: VenueResolutionLookupStatus
    resolution: VenueResolution | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        resolved = self.status is VenueResolutionLookupStatus.RESOLVED
        if resolved and self.resolution is None:
            raise ValueError("VenueResolutionLookup RESOLVED requires a resolution")
        if not resolved and self.resolution is not None:
            raise ValueError(
                f"VenueResolutionLookup {self.status.value} must not carry a resolution"
            )

    @classmethod
    def resolved(cls, resolution: VenueResolution) -> "VenueResolutionLookup":
        return cls(status=VenueResolutionLookupStatus.RESOLVED, resolution=resolution)

    @classmethod
    def absent(cls) -> "VenueResolutionLookup":
        return cls(status=VenueResolutionLookupStatus.ABSENT)

    @classmethod
    def unreachable(cls, detail: str) -> "VenueResolutionLookup":
        return cls(status=VenueResolutionLookupStatus.UNREACHABLE, detail=detail)
