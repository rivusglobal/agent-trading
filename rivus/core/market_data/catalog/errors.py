"""Errors of ``rivus.core.market_data.catalog``."""

from __future__ import annotations

from rivus.core.market_data.catalog.types import IngestMarkRefusal


class IngestMarkRefusedError(ValueError):
    def __init__(self, refusal: IngestMarkRefusal, instrument_id: str, detail: str) -> None:
        super().__init__(f"ingest mark for {instrument_id!r} refused ({refusal.value}): {detail}")
        self.refusal = refusal
        self.instrument_id = instrument_id


class CatalogRowInvalidError(ValueError):
    """A stored catalog or field-catalog row's ``content`` does not decode to an object."""


class NoAvailableDataClientError(RuntimeError):
    """Raised when no data client can serve (instrument, frequency)."""


class IndexMemberNotInCatalogError(KeyError):
    """A ``universe_index`` member has no instrument-catalog row, so the union cannot be stored."""
