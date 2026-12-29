"""Filing-stamped observations: the steps every vendor fundamentals job shares.

Point-in-time contract: an observation is stamped with its record's availability instant
(exact UTC ``acceptanceDateTime`` when available, or 23:59 America/New_York converted to UTC
for date-only filings), never with the fiscal period it describes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
from typing import Protocol, TypeVar
from zoneinfo import ZoneInfo

from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.constant import FILING_TIME_ET


class FilingRecord(Protocol):
    @property
    def filing_date(self) -> date: ...


_EASTERN = ZoneInfo("America/New_York")
_R = TypeVar("_R")
_F = TypeVar("_F", bound=FilingRecord)


def end_of_filing_day_timestamp(filing_date: date) -> datetime:
    """Zero-lookahead UTC stamp for a date-only filing (23:59 America/New_York -> UTC).

    EDGAR rolls post-17:30 ET filings to the next business day's ``filingDate``, so 23:59 ET on
    ``filing_date`` (04:59Z next day in EST, 03:59Z next day in EDT) is always at or after
    dissemination and never introduces lookahead.
    """
    return datetime.combine(filing_date, FILING_TIME_ET, tzinfo=_EASTERN).astimezone(timezone.utc)


def acceptance_timestamp(raw: str) -> datetime:
    """EDGAR's ``acceptanceDateTime`` (ISO-8601 with a ``Z`` suffix) as an aware UTC instant.

    The instant a filing is disseminated, so it is the true availability stamp: a filing accepted
    after the 16:00 ET close is visible to the NEXT session's bars only, and one accepted after
    17:30 ET (EDGAR's ``filingDate`` rolls to the next day) is stamped on the day it was accepted.
    """
    accepted = datetime.fromisoformat(raw)
    if accepted.tzinfo is None:
        raise ValueError(f"EDGAR acceptanceDateTime without a UTC offset: {raw!r}")
    return accepted.astimezone(timezone.utc)


def acceptance_ordinal(accepted_at: datetime) -> float:
    """The US-Eastern calendar day of ``accepted_at`` as ``date.toordinal()``.

    Never later than ``accepted_at``'s UTC date, so elapsed-days arithmetic on the stamped series
    is never negative.
    """
    return float(accepted_at.astimezone(_EASTERN).date().toordinal())


def dedup_by_filing_date(
    instrument_id: str, records: Sequence[_F], *, logger: logging.Logger, event: str
) -> list[_F]:
    """Collapse same-``filing_date`` records to the last (an amendment supersedes).

    Two records sharing a ``filing_date`` (10-Q/A amendment or catch-up dual-quarter filing)
    would violate the field store's strictly-increasing-timestamp append contract, so the later
    one in fetch order wins. Each superseded record is logged under ``event``. Returns records
    filing-date ascending.
    """
    by_filing_date: dict[date, _F] = {}
    for record in records:
        if record.filing_date in by_filing_date:
            logger.warning(
                event,
                extra={
                    "instrument_id": instrument_id,
                    "filing_date": record.filing_date.isoformat(),
                },
            )
        by_filing_date[record.filing_date] = record
    return [by_filing_date[key] for key in sorted(by_filing_date)]


def observations_for_field(
    records: Sequence[_R], *, attr: str, timestamp_of: Callable[[_R], datetime]
) -> list[FieldObservation]:
    """One observation per record: ``float(record.<attr>)`` stamped at ``timestamp_of(record)``."""
    return [
        FieldObservation(timestamp=timestamp_of(record), value=float(getattr(record, attr)))
        for record in records
    ]
