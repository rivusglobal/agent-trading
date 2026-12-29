"""Small value types and enums of ``rivus.core.market_data.fields.field``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, StrEnum


class FieldCadence(StrEnum):
    """Native cadence of a field's observation series."""

    BAR = "bar"  # One observation per bar close (OHLCV built-ins).
    DAILY = "daily"  # One observation per trading day (e.g. options IV).
    QUARTERLY = "quarterly"  # One observation per fiscal filing (fundamentals).
    EVENT = "event"  # Irregular, event-driven observations (gamestate, news).


@dataclass(frozen=True)
class FieldObservation:
    """A single availability-stamped observation of a field for one instrument.

    Parameters
    ----------
    timestamp:
        Availability time (tz-aware UTC). A naive timestamp is rejected loudly —
        an unstamped observation cannot be positioned on the as-of timeline.
    value:
        The observed value as a float.
    """

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError(
                f"FieldObservation.timestamp must be tz-aware UTC, got naive {self.timestamp!r}"
            )
        if self.timestamp.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError(
                "FieldObservation.timestamp must be UTC "
                f"(offset {self.timestamp.utcoffset()!r}), got {self.timestamp!r}"
            )


class FieldSeriesFailure(str, Enum):
    """Distinct, named reasons ``verify_field_series`` / ``verify_field_series_reach`` fail."""

    SERIES_FILE_ABSENT = "series_file_absent"
    CATALOG_ROW_ABSENT = "catalog_row_absent"
    NO_SERIES_FOR_ANY_INSTRUMENT = "no_series_for_any_instrument"
    SERIES_ENDS_BEFORE_WINDOW_END = "series_ends_before_window_end"
    CATALOG_AHEAD_OF_SERIES_FILE = "catalog_ahead_of_series_file"
    SERIES_STARTS_AFTER_WINDOW_START = "series_starts_after_window_start"
    SERIES_FILE_DIVERGED_FROM_HEAD = "series_file_diverged_from_head"
    SERIES_MISSING_DAYS = "series_missing_days"
