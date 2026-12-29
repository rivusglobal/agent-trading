"""Small value types and enums of ``rivus.core.contracts.venue``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue


class VenueAssetClass(StrEnum):
    EQUITY = "equity"
    CRYPTO = "crypto"
    PREDICTION = "prediction"


class CredentialOwner(StrEnum):
    """Who holds the credentials an order on a venue is signed with."""

    PLATFORM = "platform"
    USER = "user"


# A crypto venue's ``exchange`` spelling is its venue id itself.
CRYPTO_ASSET_CLASSES: Final[frozenset[VenueAssetClass]] = frozenset({VenueAssetClass.CRYPTO})


@dataclass(frozen=True)
class VenueDeclaration:
    venue_id: VenueId
    account_id: str

    def __post_init__(self) -> None:
        if not self.account_id.strip():
            raise ValueError("VenueDeclaration requires a non-empty account_id")


class VenueDeclarationReason(StrEnum):
    NO_DECLARATION = "no_declaration"
    ACCOUNT_REQUIRED = "account_required"
    UNKNOWN_VENUE = "unknown_venue"
    CONFLICTING_DECLARATION = "conflicting_declaration"
    INSTRUMENT_VENUE_MISMATCH = "instrument_venue_mismatch"
    NOT_ELIGIBLE = "not_eligible"
    UNKNOWN_INSTRUMENT_CLASS = "unknown_instrument_class"
    USER_MISMATCH = "user_mismatch"
    DECLARATION_NOT_ALLOWED_IN_MODE = "declaration_not_allowed_in_mode"
    INVALID_MODE = "invalid_mode"
    VENUE_UNAVAILABLE = "venue_unavailable"
    INVALID_FIELD_TYPE = "invalid_field_type"
    BACKTEST_ONLY_EXCHANGE = "backtest_only_exchange"


@dataclass(frozen=True)
class VenueRoute:
    exchange: str
    execution_venue: LiveExecutionVenue
    asset_classes: frozenset[VenueAssetClass]
    ceiling_enforcement: CeilingEnforcement
