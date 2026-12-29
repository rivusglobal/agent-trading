"""What an availability row's series holds, recorded in and read from the coverage ledger.

Observation days belong to the series file, which every client of a field writes; a completed
check belongs to the client that made it. Days are UTC calendar days, stored as ``PRESENT``
intervals ``[first day 00:00, last day + 1 00:00)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.core.market_data.catalog.field_client_availability import FieldClientAvailability
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
    field_check_key,
    field_series_key,
)
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.fields.ingestion.constant import read_storage_field_name


@dataclass(frozen=True)
class FieldRowCoverage:
    """One availability row with the days the ledger holds for it.

    An ``UNAVAILABLE`` row has no observation days: its client served nothing.
    """

    row: FieldClientAvailability
    earliest_obs: date | None
    latest_obs: date | None
    checked_at: date | None

    def to_wire(self) -> dict[str, object]:
        """The API shape of a row: the catalog columns plus the ledger's days."""
        days = {
            "earliest_obs": self.earliest_obs,
            "latest_obs": self.latest_obs,
            "checked_at": self.checked_at,
        }
        return {
            **self.row.model_dump(mode="json"),
            **{name: None if day is None else day.isoformat() for name, day in days.items()},
        }


def _ledger_field_name(field_name: str, *, use_read_storage_names: bool) -> str:
    return read_storage_field_name(field_name) if use_read_storage_names else field_name


def read_row_coverage(
    rows: Sequence[FieldClientAvailability],
    *,
    use_read_storage_names: bool = True,
) -> list[FieldRowCoverage]:
    """``rows`` in order, each with its ledger days, in one ledger read."""
    keys = {
        key
        for row in rows
        for storage_name in (
            _ledger_field_name(row.field_name, use_read_storage_names=use_read_storage_names),
        )
        for key in (
            field_series_key(storage_name, row.instrument_id),
            field_check_key(row.client, storage_name, row.instrument_id),
        )
    }
    held = require_coverage_ledger().coverage_of(sorted(keys)) if keys else {}
    result = []
    for row in rows:
        storage_name = _ledger_field_name(
            row.field_name, use_read_storage_names=use_read_storage_names
        )
        observed = (
            ()
            if row.status is AvailabilityStatus.UNAVAILABLE
            else held.get(field_series_key(storage_name, row.instrument_id), ())
        )
        checked = held.get(field_check_key(row.client, storage_name, row.instrument_id), ())
        result.append(
            FieldRowCoverage(row, _first_day(observed), _last_day(observed), _last_day(checked))
        )
    return result


def record_field_days(series_key: str, vendor: str, first: date, last: date) -> None:
    """Record the days ``first`` through ``last`` of a field series key, after the bytes landed.

    The first record pins the key to ``vendor``; another vendor then raises.
    """
    now = datetime.now(timezone.utc)
    interval = CoverageInterval(
        _midnight(first),
        _midnight(last + timedelta(days=1)),
        CoverageKind.PRESENT,
        vendor,
        now,
        None,
    )
    require_coverage_ledger().record(series_key, SeriesConvention.VERIFIED, interval, now)


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def _first_day(intervals: Sequence[CoverageInterval]) -> date | None:
    if not intervals:
        return None
    return min(i.start for i in intervals).astimezone(timezone.utc).date()


def _last_day(intervals: Sequence[CoverageInterval]) -> date | None:
    if not intervals:
        return None
    end = max(i.end for i in intervals).astimezone(timezone.utc)
    return (end - timedelta(microseconds=1)).date()
