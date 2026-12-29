"""Open-period finality for the SEC period-cached clients.

A quarter bucketed by ``filingDate`` is final only once EDGAR's submissions feed has caught up after
quarter end.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pyarrow as pa

from rivus.adapters.sec.constant import (
    OPEN_PERIOD_CACHE_TTL_SECONDS,
    PLATFORM_EPOCH,
    SEC_FETCHED_AT_METADATA_KEY,
    SEC_PERIOD_FINALITY_LAG_DAYS,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp_fetched_at(table: pa.Table, now: datetime) -> pa.Table:
    return table.replace_schema_metadata(
        {**(table.schema.metadata or {}), SEC_FETCHED_AT_METADATA_KEY: now.isoformat().encode()}
    )


def is_period_final_or_fresh(table: pa.Table, period_end: date, now: datetime) -> bool:
    """True when ``table`` may be served for a period ending ``period_end``."""
    final_from = period_end + timedelta(days=SEC_PERIOD_FINALITY_LAG_DAYS)
    stamp = (table.schema.metadata or {}).get(SEC_FETCHED_AT_METADATA_KEY)
    if stamp is None:
        # Legacy artifact: a constant cutoff, not wall-clock gating.
        return final_from < PLATFORM_EPOCH
    fetched_at = datetime.fromisoformat(stamp.decode())
    if fetched_at.tzinfo is None:
        raise ValueError(f"{SEC_FETCHED_AT_METADATA_KEY!r} stamp must be timezone-aware")
    fetched_at = fetched_at.astimezone(timezone.utc)
    if fetched_at.date() >= final_from:
        return True
    return (now - fetched_at).total_seconds() < OPEN_PERIOD_CACHE_TTL_SECONDS
