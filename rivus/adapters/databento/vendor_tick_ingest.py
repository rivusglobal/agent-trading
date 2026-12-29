"""Execution of the ``vendor_tick_ingest`` job: the single production writer of vendor
raw tick/depth to the tick archive (one symbol x one UTC-day window per job).

Shares the ``backfill`` job-store namespace. A missing or malformed meta key fails
loud by name. The vendor API key comes from ``os.environ`` only (loaded by
``load_market_data_secrets``): never from dotenv, never logged or stored on the job.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from rivus.adapters.databento.depth_download import (
    DatabentoDepthDownloader,
    DatabentoHistoricalDepthClient,
)
from rivus.adapters.databento.tick_download import (
    DatabentoHistoricalTradeClient,
    DatabentoTickDownloader,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.market_data.ticks.archive_store import TickArchiveStore
from rivus.core.market_data.ticks.day_range import SkippedDay

logger = logging.getLogger(__name__)

#: Env var carrying the Databento historical API key inside the Batch container.
DATABENTO_KEY_ENV_VAR = "DATABENTO_KEY"


class TickVendor(StrEnum):
    """Vendors this job type can pull raw tick/depth data from."""

    DATABENTO = "databento"


class TickDataKind(StrEnum):
    """Which tick-archive record kind a job writes."""

    TRADES = "trades"
    DEPTH = "depth"


@dataclass(frozen=True)
class VendorTickIngestRequest:
    """The typed boundary shape a ``vendor_tick_ingest`` job-store meta parses into."""

    vendor: TickVendor
    data_kind: TickDataKind
    symbol: str
    dataset: str
    start: date
    end: date
    user_id: str


class VendorTickIngestMetaError(ValueError):
    """A required key is missing or malformed in a ``vendor_tick_ingest`` job's meta."""


def _require_str(meta: Mapping[str, object], key: str) -> str:
    value = meta.get(key)
    if not isinstance(value, str) or not value.strip():
        raise VendorTickIngestMetaError(
            f"vendor_tick_ingest job meta is missing required non-empty string key {key!r}: "
            f"got {value!r}"
        )
    return value.strip()


def _require_date(meta: Mapping[str, object], key: str) -> date:
    raw = _require_str(meta, key)
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise VendorTickIngestMetaError(
            f"vendor_tick_ingest job meta key {key!r} must be an ISO date string "
            f"(YYYY-MM-DD), got {raw!r}"
        ) from exc


def parse_job_request(meta: Mapping[str, object]) -> VendorTickIngestRequest:
    """Parse a job-store meta ``dict`` into a :class:`VendorTickIngestRequest`.

    Raises :class:`VendorTickIngestMetaError` naming a missing or malformed key, an
    unknown enum value (listing the valid set) or an ``end`` before ``start``.
    """
    vendor_raw = _require_str(meta, "vendor")
    try:
        vendor = TickVendor(vendor_raw)
    except ValueError as exc:
        raise VendorTickIngestMetaError(
            f"vendor_tick_ingest job meta 'vendor' must be one of "
            f"{[v.value for v in TickVendor]!r}, got {vendor_raw!r}"
        ) from exc

    data_kind_raw = _require_str(meta, "data_kind")
    try:
        data_kind = TickDataKind(data_kind_raw)
    except ValueError as exc:
        raise VendorTickIngestMetaError(
            f"vendor_tick_ingest job meta 'data_kind' must be one of "
            f"{[k.value for k in TickDataKind]!r}, got {data_kind_raw!r}"
        ) from exc

    start = _require_date(meta, "start")
    end = _require_date(meta, "end")
    if end < start:
        raise VendorTickIngestMetaError(
            f"vendor_tick_ingest job meta 'end' ({end.isoformat()}) is before "
            f"'start' ({start.isoformat()})"
        )

    return VendorTickIngestRequest(
        vendor=vendor,
        data_kind=data_kind,
        symbol=_require_str(meta, "symbol"),
        dataset=_require_str(meta, "dataset"),
        start=start,
        end=end,
        user_id=_require_str(meta, "user_id"),
    )


def _require_databento_key() -> str:
    """Return ``DATABENTO_KEY`` from the process environment, or fail loud by name.

    Environment only — ``load_market_data_secrets()`` in this job's entrypoint is
    what puts it there. The value is never logged.
    """
    api_key = (os.environ.get(DATABENTO_KEY_ENV_VAR) or "").strip()
    if not api_key:
        raise RuntimeError(
            f"{DATABENTO_KEY_ENV_VAR} is not set in this job's environment; "
            "set it to your Databento API key before starting the job."
        )
    return api_key


def run(request: VendorTickIngestRequest) -> int:
    """Records written only; see :func:`run_with_skips` for the skipped empty days."""
    return run_with_skips(request)[0]


def run_with_skips(request: VendorTickIngestRequest) -> tuple[int, list[SkippedDay]]:
    """Download ``request``'s window into the tick archive. Returns records written.

    The store comes from :func:`get_storage_backend`, which raises rather than falling
    back to local storage. A requested day with zero vendor rows raises.
    """
    if request.vendor is not TickVendor.DATABENTO:
        raise ValueError(
            f"vendor_tick_ingest has no download path for vendor {request.vendor.value!r}"
        )
    api_key = _require_databento_key()
    store = TickArchiveStore(get_storage_backend())

    if request.data_kind is TickDataKind.TRADES:
        downloader: DatabentoTickDownloader | DatabentoDepthDownloader = DatabentoTickDownloader(
            store, DatabentoHistoricalTradeClient(api_key, dataset=request.dataset)
        )
    else:
        downloader = DatabentoDepthDownloader(
            store, DatabentoHistoricalDepthClient(api_key, dataset=request.dataset)
        )

    records_written = downloader.download_range(request.symbol, request.start, request.end)
    skipped_days = list(downloader.skipped_days)
    logger.info(
        "vendor_tick_ingest_completed",
        extra={
            "vendor": request.vendor.value,
            "data_kind": request.data_kind.value,
            "symbol": request.symbol,
            "dataset": request.dataset,
            "start": request.start.isoformat(),
            "end": request.end.isoformat(),
            "records_written": records_written,
            "skipped_empty_days": len(skipped_days),
        },
    )
    return records_written, skipped_days


#: Size guard for the job-status row (the job store is not a place for an unbounded list).
MAX_STATUS_SKIPPED_DAYS = 50


def skipped_days_status(skipped_days: list[SkippedDay]) -> dict[str, JsonValue]:
    """The skipped-day fields of a terminal job status (SO-13: surfaced, not only logged).

    ``skipped_unit_count`` is always the true count; the rows are capped at
    ``MAX_STATUS_SKIPPED_DAYS``.
    """
    status: dict[str, JsonValue] = {"skipped_unit_count": len(skipped_days)}
    if skipped_days:
        status["skipped_units"] = [
            {"day": s.day.isoformat(), "reason": s.reason}
            for s in skipped_days[:MAX_STATUS_SKIPPED_DAYS]
        ]
    return status
