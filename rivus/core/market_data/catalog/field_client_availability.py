"""FieldClientAvailability: one row per field x client x instrument.

``fetch_field_id`` is the vendor's field code. Which days it holds and when it was
checked live in the coverage ledger (``fields.field.row_coverage``), not here.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from rivus.core.market_data.catalog.schema import AvailabilityStatus


class PitExclusionReason(StrEnum):
    """Structured deliberate PIT refusal reasons recorded after a clean filing parse."""

    RESTATED_YEAR_REFUSED = "restated_year_refused"


class FieldPitExclusion(BaseModel):
    """Verified deliberate PIT refusal of one ``(field, instrument)`` on its latest filing.

    Recorded only when the owning source parsed the current filing cleanly and deliberately
    withheld a field observation to preserve point-in-time integrity.
    """

    model_config = ConfigDict(frozen=True)

    latest_filing_date: date
    latest_filing_checked_at: datetime
    latest_filing_reason: PitExclusionReason


class FieldClientAvailability(BaseModel):
    """Availability of one field, from one client, for one instrument.

    ``preference_rank`` is 1-based; 1 is best (used to pick the best client when
    multiple serve the same field for an instrument).
    """

    model_config = ConfigDict(frozen=True)

    field_name: str
    instrument_id: str
    client: str
    status: AvailabilityStatus
    preference_rank: int
    fetch_field_id: str
    pit_exclusion: FieldPitExclusion | None = None
