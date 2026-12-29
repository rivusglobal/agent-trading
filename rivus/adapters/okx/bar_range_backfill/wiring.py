"""Production wiring shared by the CLI and the ingestion source: HTTP, claim, cold store."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import requests

from rivus.adapters.okx.bar_range_backfill import constant as c
from rivus.adapters.okx.bar_range_backfill.types import BarCoverageRecord
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.ensure.constant import HEAD_PROVEN_EMPTY_TTL
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.bars.provider import _get_cold_store_backend, bar_backfill_claim_key
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
    uncovered,
)
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.fetch.coalescer import ClaimOutcome, fetch_claim
from rivus.core.market_data.series.identity import SeriesId


def http_get(url: str, params: dict[str, str]) -> tuple[int, Any]:
    response = requests.get(url, params=params, timeout=c.HTTP_TIMEOUT_SECONDS)
    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body


@contextmanager
def claim(instrument_id: str, frequency: str) -> Iterator[bool]:
    """The per-(instrument, frequency) claim the prewarm cold-store write-back also holds."""

    pk, sk = bar_backfill_claim_key(instrument_id, frequency)
    with fetch_claim(pk=pk, sk=sk) as outcome:
        yield outcome is ClaimOutcome.ACQUIRED


def cold_store_backend() -> StorageBackend:

    backend = _get_cold_store_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend configured; refusing to run")
    return backend


def record_bar_coverage(record: BarCoverageRecord) -> None:
    """Record a proven PRESENT bar coverage interval (and optional PROVEN_EMPTY head)."""
    ledger = require_coverage_ledger()
    series_key = SeriesId(record.instrument_id, record.frequency).coverage_key
    ledger.record(
        series_key,
        SeriesConvention.VERIFIED,
        CoverageInterval(
            record.start, record.end, CoverageKind.PRESENT, record.vendor, record.now, None
        ),
        record.now,
    )
    if record.head_empty is not None:
        head_start, raw_head_end = record.head_empty
        head_end = min(
            raw_head_end,
            recordable_coverage_end(record.instrument_id, record.now, record.frequency),
        )
        if head_start < head_end:
            ledger.record(
                series_key,
                SeriesConvention.VERIFIED,
                CoverageInterval(
                    head_start,
                    head_end,
                    CoverageKind.PROVEN_EMPTY,
                    record.vendor,
                    record.now,
                    record.now + HEAD_PROVEN_EMPTY_TTL,
                ),
                record.now,
            )


def head_interval_covered(
    instrument_id: str, frequency: str, start: datetime, end: datetime, now: datetime
) -> bool:
    """True when the coverage ledger already proves ``[start, end)`` present or empty."""
    series_key = SeriesId(instrument_id, frequency).coverage_key
    intervals = require_coverage_ledger().current_coverage(series_key)
    return not uncovered(start, end, intervals, now)
