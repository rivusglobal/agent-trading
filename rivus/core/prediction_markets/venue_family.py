"""Venue family of an instrument id: the key order lifetime is resolved by."""

from __future__ import annotations

from rivus.core.contracts.instrument_convention import OTHER_VENUE_FAMILY, VenueFamily
from rivus.core.prediction_markets.instrument_convention import lifetime_convention_for_instrument


def venue_family_for_instrument(instrument_id: str) -> VenueFamily:
    """Classify an instrument id by its declared convention; ids outside every one are other."""
    convention = lifetime_convention_for_instrument(instrument_id)
    return OTHER_VENUE_FAMILY if convention is None else convention.family
