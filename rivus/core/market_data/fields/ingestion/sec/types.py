"""Small value types and enums of ``rivus.core.market_data.fields.ingestion.sec``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Mapping, Protocol


@dataclass(frozen=True)
class SecFilingRecord:
    """One instrument's single SEC EDGAR filing as the submissions endpoint reports it.

    ``form`` is EDGAR's exact form string (``"8-K"``, ``"10-Q"``, ``"8-K/A"``,
    ...) — amendments are a DISTINCT form value and are never normalised onto
    their base form. ``filing_date`` is SEC's ``filingDate`` (window filter only);
    ``accepted_at`` is the UTC ``acceptanceDateTime``, the availability instant.
    ``accession`` is EDGAR's ``accessionNumber`` (``NNNNNNNNNN-YY-NNNNNN``).
    ``items`` holds the 8-K item numbers as stripped tokens (empty for every non-8-K form, which
    EDGAR serves as an empty string).
    """

    instrument_id: str
    form: str
    filing_date: date
    accepted_at: datetime
    items: tuple[str, ...]
    accession: str


class SecFormType(StrEnum):
    """The exact ``Form Type`` column text of EDGAR's daily index. Amendments (``10-Q/A``)
    are a different string and deliberately not triggers: the original filing already was."""

    QUARTERLY_REPORT = "10-Q"
    ANNUAL_REPORT = "10-K"
    CURRENT_REPORT = "8-K"
    INSIDER_TRANSACTION = "4"


@dataclass(frozen=True)
class SecXbrlRecord:
    """One instrument's SEC XBRL fundamentals for one fiscal period.

    ``fiscal_period_end`` is the period end (effective/fiscal time — must NOT be
    used to stamp observations). ``filing_date`` is the latest SEC ``filed`` date
    among the inputs (window / holder filter only); ``accepted_at`` is the latest
    UTC ``acceptanceDateTime`` among the inputs (or ``end_of_filing_day_timestamp``
    when no acceptance timestamp is available), the availability instant used for
    stamping observations.
    """

    instrument_id: str
    fiscal_period_end: date
    filing_date: date
    roe: float | None
    book_value_ps: float | None
    cfo_ps: float | None
    sales_ps: float | None
    shares_outstanding: float | None = None
    accepted_at: datetime | None = None


SEC_FUNDAMENTALS_DIRNAME = "sec_fundamentals"

# Maximum age (in calendar days relative to the company's latest filing's fiscal period end)
# a field may be carried forward in ``SecFundamentalsStore.latest_snapshot`` before being
# treated as stopped/missing (covers annual-only disclosures plus 53-week fiscal drift, while
# rejecting tags that stopped in prior years such as AAPL's FY2023 interest expense).
FUNDAMENTAL_FIELD_MAX_AGE_DAYS = 400

FUNDAMENTAL_FIELD_NAMES: tuple[str, ...] = (
    "revenue",
    "operating_profit",
    "net_profit",
    "diluted_eps",
    "diluted_shares",
    "interest_cost",
    "operating_cash_flow",
    "capital_spending",
    "current_assets",
    "total_assets",
    "current_liabilities",
    "total_liabilities",
    "short_term_debt",
    "long_term_debt",
    "cash_and_short_term_investments",
    "equity",
    "dividends_per_share",
)


class FundamentalPeriodType(StrEnum):
    """Reporting span represented by one :class:`SecFundamentalPeriod` row."""

    ANNUAL = "annual"
    QUARTERLY = "quarterly"
    TTM = "ttm"


@dataclass(frozen=True)
class SecSplitEvent:
    """A verified stock split inferred from SEC comparative share-count restatements.

    ``split_accepted_at`` is the UTC acceptance instant of the first SEC filing reflecting the
    post-split share basis; readers must never apply this split for ``as_of < split_accepted_at``.
    ``ratio`` is ``post_split_shares / pre_split_shares`` (e.g. ``4.0`` for a 4-for-1 split).
    """

    split_accepted_at: datetime
    split_filing_date: date
    ratio: float

    def __post_init__(self) -> None:
        if self.split_accepted_at.tzinfo is None:
            raise ValueError(
                "SecSplitEvent.split_accepted_at must be tz-aware UTC, "
                f"got {self.split_accepted_at!r}"
            )
        if self.split_accepted_at.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError(
                f"SecSplitEvent.split_accepted_at must be UTC, got {self.split_accepted_at!r}"
            )
        if not math.isfinite(self.ratio) or self.ratio <= 0.0:
            raise ValueError(
                f"SecSplitEvent.ratio must be finite and strictly positive, got {self.ratio}"
            )


@dataclass(frozen=True)
class SecFundamentalPeriod:
    """One company's SEC XBRL fundamental figures for a single fiscal period.

    Carries both ``fiscal_period_end`` (so non-December fiscal years are always labelled accurately)
    and ``filing_date`` / UTC ``accepted_at`` (so no figure is ever visible before it was public).
    Any field that is absent or cannot be trusted stays ``None`` (never ``0.0``).
    """

    instrument_id: str
    period_type: FundamentalPeriodType
    form: str
    fiscal_period_end: date
    filing_date: date
    accepted_at: datetime
    split_basis_verified: bool = True
    split_factor: float = 1.0
    revenue: float | None = None
    operating_profit: float | None = None
    net_profit: float | None = None
    diluted_eps: float | None = None
    diluted_shares: float | None = None
    interest_cost: float | None = None
    operating_cash_flow: float | None = None
    capital_spending: float | None = None
    current_assets: float | None = None
    total_assets: float | None = None
    current_liabilities: float | None = None
    total_liabilities: float | None = None
    short_term_debt: float | None = None
    long_term_debt: float | None = None
    cash_and_short_term_investments: float | None = None
    equity: float | None = None
    dividends_per_share: float | None = None

    def __post_init__(self) -> None:
        if self.accepted_at.tzinfo is None:
            raise ValueError(
                f"SecFundamentalPeriod.accepted_at must be tz-aware UTC, got {self.accepted_at!r}"
            )
        if self.accepted_at.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError(
                f"SecFundamentalPeriod.accepted_at must be UTC, got {self.accepted_at!r}"
            )
        if not math.isfinite(self.split_factor) or self.split_factor <= 0.0:
            raise ValueError(
                "SecFundamentalPeriod.split_factor must be finite and strictly positive, "
                f"got {self.split_factor}"
            )


@dataclass(frozen=True)
class SecCompanyMetadata:
    """SEC EDGAR issuer classification metadata from ``submissions/CIK{cik}.json``."""

    sic: str | None = None
    sic_description: str | None = None


@dataclass(frozen=True)
class SecCoverShareObservation:
    """One SEC filing cover-page common share count (``dei:EntityCommonStockSharesOutstanding``).

    ``as_of_date`` is the cover-page share balance date reported in the filing.
    ``filing_date`` is the SEC ``filed`` date (window / holder filter).
    ``accepted_at`` is the UTC ``acceptanceDateTime`` (strict point-in-time availability).
    ``shares`` is the as-filed, unadjusted common share count (strictly positive).
    """

    as_of_date: date
    filing_date: date
    accepted_at: datetime
    shares: float

    def __post_init__(self) -> None:
        if self.accepted_at.tzinfo is None:
            raise ValueError(
                "SecCoverShareObservation.accepted_at must be tz-aware UTC, "
                f"got {self.accepted_at!r}"
            )
        if self.accepted_at.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError(
                f"SecCoverShareObservation.accepted_at must be UTC, got {self.accepted_at!r}"
            )
        if not math.isfinite(self.shares) or self.shares <= 0.0:
            raise ValueError(
                "SecCoverShareObservation.shares must be finite and strictly positive, "
                f"got {self.shares}"
            )


@dataclass(frozen=True)
class SecFundamentalsBundle:
    """All stored SEC XBRL periods, splits, issuer metadata, and cover-page shares."""

    periods: tuple[SecFundamentalPeriod, ...] = ()
    splits: tuple[SecSplitEvent, ...] = ()
    company_metadata: SecCompanyMetadata | None = None
    cover_shares: tuple[SecCoverShareObservation, ...] = ()


@dataclass(frozen=True)
class SecFundamentalSnapshot:
    """Latest trusted fundamental figures as of ``as_of``, with per-field period-end provenance."""

    instrument_id: str
    as_of: datetime
    fiscal_period_end: date
    filing_date: date
    accepted_at: datetime
    form: str
    period: SecFundamentalPeriod
    field_period_ends: Mapping[str, date]
    company_metadata: SecCompanyMetadata | None = None


class SecDailyIndexClient(Protocol):
    """The HTTP boundary the filing feed reads through. Satisfied by the SEC adapter's
    ``HttpSecXbrlClient`` (the one throttled EDGAR client, so the feed shares the 10 req/s
    budget) and by fixtures in tests."""

    def fetch_daily_index(self, day: date) -> str | None:
        """The text of EDGAR's ``form.<YYYYMMDD>.idx`` for ``day``; ``None`` when EDGAR
        has no index for it (HTTP 404, or S3's 403 ``AccessDenied`` XML for a missing key: a
        holiday, or not yet published). Any other
        failure raises."""
        ...

    def ticker_cik_map(self) -> Mapping[str, int]:
        """Upper-case bare ticker -> CIK for every registrant."""
        ...
