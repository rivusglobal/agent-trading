"""Venue order ledger: the venue's own resting orders, keyed by venue order id.

A live engine restarted over an order still resting in one of its markets would trade blind to it.
The ledger is built from the venue's open-order read (the one durable truth, no second store to
drift). Nothing here sends or cancels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError


class VenueOrderLedgerUnreadableError(RuntimeError):
    """The open-order read failed or was malformed: unknown is never "none resting"."""


class _OpenOrderRow(BaseModel):
    """The venue fields the ledger needs; extras ignored, none defaulted."""

    model_config = ConfigDict(extra="ignore")
    id: StrictStr
    asset_id: StrictStr
    side: StrictStr
    price: Decimal
    original_size: Decimal


@dataclass(frozen=True)
class VenueOrderEntry:
    venue_order_id: str
    token_id: str
    venue_side: str
    price: Decimal
    size: Decimal


@dataclass(frozen=True)
class MarketOrder:
    """An open order in one of the engine's markets, as a ``RestingOrder``."""

    instrument_id: str
    exchange_order_id: str
    side: str
    size: str
    price: str
    client_order_id: str = ""  # the venue takes none


@dataclass(frozen=True)
class VenueOrderLedger:
    entries: tuple[VenueOrderEntry, ...]

    @classmethod
    def from_open_orders(cls, rows: Iterable[object]) -> VenueOrderLedger:
        by_id: dict[str, VenueOrderEntry] = {}
        for row in rows:
            try:
                parsed = _OpenOrderRow.model_validate(row)
            except ValidationError as exc:
                raise VenueOrderLedgerUnreadableError(
                    "open-order row lacks a text id, asset_id or side, a price or a size"
                ) from exc
            by_id[parsed.id] = VenueOrderEntry(
                parsed.id, parsed.asset_id, parsed.side, parsed.price, parsed.original_size
            )
        return cls(tuple(by_id.values()))

    def in_markets(self, instrument_of_token: Mapping[str, str]) -> list[MarketOrder]:
        """The orders on these tokens."""
        return [
            MarketOrder(
                instrument_id=instrument_of_token[entry.token_id],
                exchange_order_id=entry.venue_order_id,
                side=entry.venue_side,
                size=str(entry.size),
                price=str(entry.price),
            )
            for entry in self.entries
            if entry.token_id in instrument_of_token
        ]
