"""Constants for the ingest-mark layer of the catalog."""

from __future__ import annotations

from typing import Final

from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency

# Frequencies a mark may request per asset class. An asset class absent here cannot be marked.
ALLOWED_INGEST_FREQUENCIES: Final[dict[AssetClass, frozenset[IngestFrequency]]] = {
    AssetClass.US_EQUITY: frozenset({IngestFrequency.HOUR_1, IngestFrequency.DAY_1}),
    AssetClass.CRYPTO_PERP: frozenset(
        {IngestFrequency.HOUR_1, IngestFrequency.HOUR_4, IngestFrequency.DAY_1}
    ),
    AssetClass.CRYPTO_SPOT: frozenset(
        {IngestFrequency.HOUR_1, IngestFrequency.HOUR_4, IngestFrequency.DAY_1}
    ),
    AssetClass.TOKENIZED_EQUITY: frozenset(
        {IngestFrequency.HOUR_1, IngestFrequency.HOUR_4, IngestFrequency.DAY_1}
    ),
}
