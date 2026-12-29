"""Small value types and enums of ``rivus.core.market_data.ingestion_ledger``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class FetchContext:
    """``instrument_id`` is the REQUESTED id (the store's shard key); the vendor may be
    called with a different candidate id. ``existing_closes`` is the dedup baseline."""

    instrument_id: str
    existing_closes: Callable[[], Mapping[datetime, float]]
