"""Listing-metadata port: what a vendor says about one instrument it can serve bars for.

One probe per asset class, installed at process start. A probe reads the vendor's own listing
record (name, listing date) and a small recent bar window, and raises
:class:`ListingProbeError` with the exact reason when the vendor cannot serve the symbol.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


class ListingProbeError(RuntimeError):
    """The vendor cannot serve the symbol; the message is the exact reason."""


@dataclass(frozen=True)
class ListingMetadata:
    name: str
    listing_date: date
    delisting_date: date | None
    last_bar_date: date
    exchange: str


class ListingMetadataPort(Protocol):
    def fetch_instrument_id(self, symbol: str) -> str:
        """The vendor-prefixed fetch id the catalog stores for the bare vendor ``symbol``."""
        ...

    def probe(self, symbol: str) -> ListingMetadata:
        """Vendor listing record plus a recent bar; raises :class:`ListingProbeError`."""
        ...
