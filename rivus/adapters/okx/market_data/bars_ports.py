"""The collaborators ``run_okx_bars`` reads and writes through."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from rivus.adapters.okx.bar_range_backfill.candle import CandleSource
from rivus.adapters.okx.bar_range_backfill.types import Claim, CoverageRecorder
from rivus.core.infra.storage.base import StorageBackend

if TYPE_CHECKING:
    from rivus.core.market_data.fields.ingestion.coverage import CatalogInstrumentSnapshot


@dataclass(frozen=True)
class OkxBarsPorts:
    source_factory: Callable[[], CandleSource]
    backend: StorageBackend
    claim: Claim
    snapshot: CatalogInstrumentSnapshot
    record_coverage: CoverageRecorder | None = None
    # Whether the coverage ledger already proves ``(instrument, frequency, start, end, now)``.
    head_covered: Callable[[str, str, datetime, datetime, datetime], bool] | None = None
