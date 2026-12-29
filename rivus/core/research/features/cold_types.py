"""Small value types and enums of ``rivus.core.research.features.cold``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus


@dataclass(frozen=True)
class ColdStoreEnsure:
    """What one ``ensure_cold_store`` call established: ``FETCHED`` when any remedy got
    vendor bars, else ``PRESENT``; ``FAILED`` when a tail top-up was refused for leaving a hole
    (nothing written). ``oldest`` ``None`` means unknown (``window=None`` path or ``FAILED``).
    """

    instrument_id: str
    frequency: str
    status: OutcomeStatus
    newest: datetime
    oldest: datetime | None


@dataclass(frozen=True)
class ColdStoreShardCopy:
    backend: StorageBackend
    key: str
    dest: Path
    keys: list[str]
    shard_prefix: str
    instrument_id: str
    frequency: str
    local_is_valid: bool
    epoch: int
