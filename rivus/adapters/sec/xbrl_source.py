"""``SOURCE`` manifest of the ``sec_xbrl`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_FETCH_FIELD_ID,
    XBRL_FUNDAMENTAL_FIELD_NAMES,
    XBRL_NEW_FETCH_FIELD_ID,
    XBRL_ROE,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_XBRL,
    REFRESH_SWEEP_QUARTERLY_DAYS,
    SEC_XBRL_USER_AGENT_ENV,
    SPLIT_ADJUSTED_FIELD_NAMES,
    SPLIT_MULTIPLIED_FIELD_NAMES,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

# QUARTERLY-cadence source, same lookback/ceiling rationale as the Tiingo job.
_SEC_XBRL_SEED_LOOKBACK_DAYS = 400


_SEC_XBRL_DAILY_MAX_WINDOW_DAYS = 120


_XBRL_FIELD_DESCRIPTIONS: dict[str, str] = {
    XBRL_ROE: (
        "Return on equity: trailing-twelve-month net income divided by shareholders' equity, from"
        " SEC XBRL filings. Stamped when the SEC accepted the filing. It can differ from the "
        "vendor field roe."
    ),
    XBRL_BOOK_VALUE_PS: (
        "Book value per share: shareholders' equity divided by weighted-average basic shares, "
        "from SEC XBRL filings. Stamped when the SEC accepted the filing."
    ),
    XBRL_CFO_PS: (
        "Trailing-twelve-month operating cash flow per weighted-average basic share, from SEC "
        "XBRL filings. Stamped when the SEC accepted the filing."
    ),
    XBRL_SALES_PS: (
        "Trailing-twelve-month revenue per weighted-average basic share, from SEC XBRL filings. "
        "Stamped when the SEC accepted the filing."
    ),
    XBRL_SHARES_OUTSTANDING: (
        "Weighted-average basic shares outstanding over the reporting period (not the count on "
        "the filing cover), from SEC XBRL filings. Stamped when the SEC accepted the filing."
    ),
}


_SPLIT_BASIS_NOTE = (
    " Adjusted for splits to match the stored daily close, so value divided by close is "
    "point-in-time, but the per-share value alone reflects later splits. Daily bars with Tiingo "
    "split data only; otherwise empty."
)

_SHARES_SPLIT_BASIS_NOTE = (
    " Adjusted for stock splits (excluding vendor spin-off price factors) so that close times this "
    "value gives market capitalisation as of that date without false jumps across spin-offs. "
    "Daily bars with split data only; otherwise empty."
)


def _split_note(name: str) -> str:
    if name in SPLIT_MULTIPLIED_FIELD_NAMES:
        return _SHARES_SPLIT_BASIS_NOTE
    if name in SPLIT_ADJUSTED_FIELD_NAMES:
        return _SPLIT_BASIS_NOTE
    return ""


def xbrl_field_definitions() -> list[FieldDefinition]:
    """Return the five SEC XBRL fundamentals :class:`FieldDefinition`s (QUARTERLY / FFILL)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_XBRL_FIELD_DESCRIPTIONS[name] + _split_note(name),
        )
        for name in XBRL_FUNDAMENTAL_FIELD_NAMES
    ]


_CURRENT_FETCH_FIELD_IDS: dict[str, str] = {
    **XBRL_FETCH_FIELD_ID,
    **XBRL_NEW_FETCH_FIELD_ID,
}

SOURCE = IngestionSource(
    client=CLIENT_SEC_XBRL,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(xbrl_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=_SEC_XBRL_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_XBRL_DAILY_MAX_WINDOW_DAYS,
    cli_name="sec-xbrl",
    description=(
        "SEC EDGAR XBRL quarterly fundamentals fields (xbrl_* names; a distinct "
        "source from the Tiingo/Polygon fundamentals)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset({SecFormType.QUARTERLY_REPORT, SecFormType.ANNUAL_REPORT}),
    ),
    current_fetch_field_ids=tuple(_CURRENT_FETCH_FIELD_IDS.items()),
)
