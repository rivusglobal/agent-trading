"""Small value types and enums of ``rivus.core.trading.engine.venue``."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Protocol


@dataclass(frozen=True)
class VenueOrderRef:
    """Identity and size of one venue order, bundled for the reconcile helpers."""

    venue_order_id: str
    instrument_id: str
    side: str
    quantity: Decimal


class RestingOrder(Protocol):
    """An open order as a venue lists it; ``size`` and ``price`` are the venue's own text."""

    @property
    def instrument_id(self) -> str: ...

    @property
    def exchange_order_id(self) -> str: ...

    @property
    def client_order_id(self) -> str: ...

    @property
    def side(self) -> str: ...

    @property
    def size(self) -> str: ...

    @property
    def price(self) -> str: ...


@dataclass(frozen=True)
class VenuePositionSeed:
    """``venue_quantity`` of ``instrument_id`` at cost ``entry_price``, marked at ``mark_price``."""

    instrument_id: str
    venue_quantity: Decimal
    entry_price: Decimal
    mark_price: Decimal


class StartupReconcileReason(StrEnum):
    """Why startup reconciliation moved the restored book to the venue's holding."""

    VENUE_FLAT = "venue_flat"
    VENUE_POSITION_FOUND = "venue_position_found"
    VENUE_DIFFERS = "venue_differs"


@dataclass(frozen=True)
class StartupAdjustment:
    """The restored book's ``book_quantity`` of ``instrument_id`` moved to what the venue holds,
    priced at ``price``."""

    instrument_id: str
    book_quantity: Decimal
    venue_quantity: Decimal
    price: Decimal

    @property
    def quantity(self) -> Decimal:
        return self.venue_quantity - self.book_quantity

    @property
    def reason(self) -> StartupReconcileReason:
        if self.venue_quantity == 0:
            return StartupReconcileReason.VENUE_FLAT
        if self.book_quantity == 0:
            return StartupReconcileReason.VENUE_POSITION_FOUND
        return StartupReconcileReason.VENUE_DIFFERS
