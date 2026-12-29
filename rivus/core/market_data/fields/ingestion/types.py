"""Small value types and enums of ``rivus.core.market_data.fields.ingestion``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum

from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType


@dataclass(frozen=True)
class SharesOutstandingRecord:
    """One ETF's fund-wide shares outstanding as published for one date."""

    etf_id: str
    as_of_date: date
    shares: Decimal

    def __post_init__(self) -> None:
        if self.shares <= 0:
            raise ValueError(
                f"shares_outstanding for {self.etf_id!r} on {self.as_of_date} must be "
                f"positive, got {self.shares}"
            )


@dataclass(frozen=True)
class OratsIvRecord:
    """One instrument's ORATS IV surface values for one publish date.

    Values are the five phase-1 IV fields, already numeric. ``publish_date`` is
    the availability date; the ORATS surface for a trade date is published after
    that day's close.
    """

    instrument_id: str
    publish_date: date
    iv_25p_30d: float
    iv_25c_30d: float
    iv_atm_30d: float
    iv_atm_60d: float
    iv_butterfly_30d: float


class IngestionFamily(StrEnum):
    """Which concurrent job a source runs in.

    ``SEC`` — every source behind the one SEC EDGAR client and its 10 req/s fair-access
    throttle; these never run in concurrent jobs.
    ``FUNDAMENTALS_VENDORS`` — paid fundamentals/reference vendors. ``tiingo`` and
    ``polygon_financials`` share series files, so they live here together.
    ``MARKET_DERIVED`` — exchange feeds and fields derived from bars/baskets.
    """

    SEC = "sec"
    FUNDAMENTALS_VENDORS = "fundamentals_vendors"
    MARKET_DERIVED = "market_derived"

    @property
    def job_id_code(self) -> str:
        """Three-letter code used in the job id; a new job id is capped at 32 characters."""
        return _JOB_ID_CODES[self]


_JOB_ID_CODES = {
    IngestionFamily.SEC: "sec",
    IngestionFamily.FUNDAMENTALS_VENDORS: "fnd",
    IngestionFamily.MARKET_DERIVED: "mkt",
}


@dataclass(frozen=True)
class IndexScope:
    """Narrow a source to instruments that were members of ``etf_instrument_id``
    (e.g. ``us_equity:SPY``) at any point in ``[start, end]``.

    The window is the backfill window, so former members are included.
    """

    etf_instrument_id: str
    start: date
    end: date


class PointInTimeBasis(StrEnum):
    """The recorded point-in-time basis of one ingested field.

    ``FILING_DATE_STAMPED_BASIS_UNVERIFIED`` — the observation is stamped with the
    statement's real public-release (filing) date, so its timestamp is
    point-in-time-correct. Whether the VALUE is original-as-filed or a
    since-restated figure (and, for cash-flow codes, quarterly vs. year-to-date)
    has not been verified against a real response.
    """

    FILING_DATE_STAMPED_BASIS_UNVERIFIED = "filing_date_stamped_basis_unverified"


@dataclass(frozen=True)
class RefreshPolicy:
    """The declared refresh rule of one scheduled source, as data.

    ``cadence`` is the native cadence of the source's most freshness-sensitive field;
    the start-gate bound for it (``rivus.core.market_data.fields.constant``) caps
    ``safety_sweep_days`` (a test computes the cap, nothing is pinned here).
    ``safety_sweep_days`` is the longest an instrument goes unchecked: it is due once
    its last ``checked_at`` is at least this many days old. ``1`` means every run.
    ``publication_dates`` are dates on which the vendor published something new; an
    instrument last checked before one of them (and on or before today) is due at
    once, however recent its check. Both are required: no default period exists.
    """

    cadence: FieldCadence
    safety_sweep_days: int
    publication_dates: tuple[date, ...]
    filing_forms: frozenset[SecFormType]

    def __post_init__(self) -> None:
        if self.safety_sweep_days < 1:
            raise ValueError(f"safety_sweep_days must be >= 1, got {self.safety_sweep_days}")


@dataclass(frozen=True)
class CaptureWindowUtc:
    """Scheduled UTC capture slot for a ``BACKFILL_AND_DAILY`` live-capture source.

    ``weekdays_utc`` uses Python ``datetime.weekday()`` / ``time.struct_time.tm_wday``
    (Monday=0 .. Sunday=6); ``hour_utc`` and ``minute_utc`` locate the UTC slot start;
    ``grace_minutes`` defines the inclusive match interval ``[minute_utc, minute_utc +
    grace_minutes)``.
    """

    weekdays_utc: frozenset[int]
    hour_utc: int
    minute_utc: int
    grace_minutes: int = 5

    def __post_init__(self) -> None:
        if not self.weekdays_utc:
            raise ValueError("CaptureWindowUtc requires at least one UTC weekday")
        if any(not 0 <= day <= 6 for day in self.weekdays_utc):
            raise ValueError(f"CaptureWindowUtc weekdays_utc out of [0, 6]: {self.weekdays_utc!r}")
        if not 0 <= self.hour_utc <= 23:
            raise ValueError(f"CaptureWindowUtc hour_utc out of [0, 23]: {self.hour_utc}")
        if not 0 <= self.minute_utc <= 59:
            raise ValueError(f"CaptureWindowUtc minute_utc out of [0, 59]: {self.minute_utc}")
        if self.grace_minutes < 1 or self.minute_utc + self.grace_minutes > 60:
            raise ValueError(
                f"CaptureWindowUtc grace_minutes ({self.grace_minutes}) invalid for "
                f"minute_utc={self.minute_utc}"
            )

    def matches_utc(self, weekday: int, hour: int, minute: int) -> bool:
        """True when UTC ``(weekday, hour, minute)`` falls inside this capture window."""
        return (
            weekday in self.weekdays_utc
            and hour == self.hour_utc
            and self.minute_utc <= minute < self.minute_utc + self.grace_minutes
        )
