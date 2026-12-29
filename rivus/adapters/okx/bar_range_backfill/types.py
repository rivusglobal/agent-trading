"""Small value types and enums of ``rivus.adapters.okx.bar_range_backfill``."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime

from rivus.adapters.okx.bar_range_backfill.candle import CandleSource
from rivus.core.infra.storage.base import StorageBackend

# (instrument_id, frequency) -> context manager yielding whether the per-instrument claim was won
Claim = Callable[[str, str], AbstractContextManager[bool]]


@dataclass(frozen=True)
class BarCoverageRecord:
    """One proven PRESENT bar interval ready to record in the coverage ledger."""

    instrument_id: str
    frequency: str
    start: datetime
    end: datetime
    vendor: str
    now: datetime
    # Proven-empty head ``(request_start, first_bar)`` when the venue ran out of history before
    # ``request_start`` (e.g. a newly listed perp whose first bar follows midnight on listing day).
    head_empty: tuple[datetime, datetime] | None = None


CoverageRecorder = Callable[[BarCoverageRecord], None]


@dataclass(frozen=True)
class RunPorts:
    source: CandleSource
    backend: StorageBackend
    claim: Claim
    clock: Callable[[], datetime]
    record_coverage: CoverageRecorder | None = None


@dataclass(frozen=True)
class ShardSpan:
    month_key: str
    instrument_id: str
    start: datetime
    end: datetime
    frequency: str
