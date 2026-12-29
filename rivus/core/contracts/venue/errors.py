"""Errors of ``rivus.core.contracts.venue``."""

from __future__ import annotations

from rivus.core.contracts.types import EligibleVenue
from rivus.core.contracts.venue.types import VenueDeclarationReason


class VenueDeclarationError(ValueError):
    def __init__(
        self,
        reason: VenueDeclarationReason,
        message: str,
        eligible: tuple[EligibleVenue, ...],
    ) -> None:
        super().__init__(f"{reason.value}: {message}")
        self.reason = reason
        self.detail = message
        self.eligible = eligible
