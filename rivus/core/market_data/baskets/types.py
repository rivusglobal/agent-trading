"""Frozen record types for ETF basket (constituent) definitions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline


@dataclass(frozen=True)
class BasketPublishRequest:
    """One ETF and the filing window ``[start, end]`` to publish. ``today`` stamps
    ``date_resolved`` on vendor-resolved crosswalk rows; ``deadline`` is checked before each
    filing document and each CUSIP chunk."""

    etf_instrument_id: str
    start: date
    end: date
    today: date
    deadline: EnsureDeadline


class BasketSource(StrEnum):
    """Vendor/source of a basket definition.

    A new vendor adds a member here — never a parallel loader. ``STATIC_CHANGELOG`` is a
    tickers-only membership series rebuilt from a checked-in current table plus
    dated change log; it publishes no weights.
    """

    SEC_NPORT = "sec_nport"
    STATIC_CHANGELOG = "static_changelog"
    CSI_MONTHLY = "csi_monthly"
    # CSI 300 / CSI 500 membership spans (tickers only), one snapshot per change date; the only
    # writer is the csi_membership job.
    CSI_SPANS = "csi_spans"


class NportAssetCategory(StrEnum):
    """The complete N-PORT ``assetCat`` vocabulary. Only ``EC`` is an index member; others
    are excluded and counted, and an unknown code raises.
    """

    SHORT_TERM_INVESTMENT_VEHICLE = "STIV"
    REPURCHASE_AGREEMENT = "RA"
    EQUITY_COMMON = "EC"
    EQUITY_PREFERRED = "EP"
    DEBT = "DBT"
    DERIVATIVE_COMMODITY = "DCO"
    DERIVATIVE_CREDIT = "DCR"
    DERIVATIVE_EQUITY = "DE"
    DERIVATIVE_FOREIGN_EXCHANGE = "DFE"
    DERIVATIVE_INTEREST_RATE = "DIR"
    DERIVATIVE_OTHER = "DO"
    STRUCTURED_NOTE = "SN"
    LOAN = "LON"
    ABS_MORTGAGE_BACKED = "ABS-MBS"
    ABS_ASSET_BACKED_COMMERCIAL_PAPER = "ABS-APCP"
    ABS_COLLATERALIZED_BOND_DEBT_OBLIGATION = "ABS-CBDO"
    ABS_OTHER = "ABS-O"
    COMMODITY = "COMM"
    REAL_ESTATE = "RE"


@dataclass(frozen=True)
class BasketConstituent:
    """One constituent holding inside a basket, as of one filing.

    ``None`` (never 0.0) when the filing omits ``shares``/``market_value_usd``.
    ``weight`` is ``None`` for membership-only sources, never an invented equal weight; a
    consumer needing one must raise.
    """

    instrument_id: str
    weight: float | None
    shares: float | None
    market_value_usd: float | None


@dataclass(frozen=True)
class BasketDefinition:
    """One dated snapshot of an ETF's constituent basket.

    ``period_end`` is the composition date (descriptive only). ``filed_at``, the public
    filing time (~60 days later), IS the no-lookahead anchor.
    """

    etf_instrument_id: str
    period_end: date
    filed_at: datetime
    source: BasketSource
    constituents: tuple[BasketConstituent, ...]
    accession_number: str


@dataclass(frozen=True)
class BasketSeries:
    """All known ``BasketDefinition`` snapshots for one ETF, sorted by filed_at ascending."""

    etf_instrument_id: str
    definitions: tuple[BasketDefinition, ...]
