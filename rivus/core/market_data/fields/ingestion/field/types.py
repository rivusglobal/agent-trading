"""Small value types and enums of ``rivus.core.market_data.fields.ingestion.field``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode


@dataclass(frozen=True)
class FieldJobScope:
    store: FieldStore
    catalog: FieldCatalogStore
    instruments: list[str]
    start: date
    end: date
    write_mode: FieldSeriesWriteMode = FieldSeriesWriteMode.APPEND_NEWER
