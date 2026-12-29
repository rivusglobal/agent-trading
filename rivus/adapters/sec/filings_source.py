"""``SOURCE`` manifest of the ``sec_filings`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    SEC_EARNINGS_8K_FILING_ORDINAL,
    SEC_FILING_DATE_FIELD_NAMES,
    SEC_REPAIR_MAX_WINDOW_DAYS,
    SEC_STATEMENT_FILING_ORDINAL,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_SUBMISSIONS,
    REFRESH_SWEEP_QUARTERLY_DAYS,
    SEC_XBRL_USER_AGENT_ENV,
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

# The 8-K/EVENT selection can arrive any time, and the 10-Q/10-K selection is
# QUARTERLY like the xbrl_* fields — same lookback/ceiling rationale as
# sec_xbrl_job (same underlying submissions feed).
_SEC_FILINGS_SEED_LOOKBACK_DAYS = 400


_SEC_FILINGS_DAILY_MAX_WINDOW_DAYS = 120


_SEC_FILING_FIELD_DESCRIPTIONS: dict[str, str] = {
    SEC_EARNINGS_8K_FILING_ORDINAL: (
        "Date of the company's latest 8-K with Item 2.02 (results of operations), a close proxy "
        "for the earnings announcement date. Stored as a day number (2026-07-30 is 739827), so "
        "today's day number minus the value is the days since the announcement. Stamped when the "
        "SEC accepted the filing. Carried forward; empty before the first such filing. Amendments"
        " are excluded."
    ),
    SEC_STATEMENT_FILING_ORDINAL: (
        "Date of the company's latest 10-Q or 10-K, stored as a day number like "
        "sec_earnings_8k_filing_ordinal. It is usually weeks after the earnings announcement, so "
        "use the 8-K field for earnings timing. Stamped when the SEC accepted the filing. "
        "Amendments are excluded."
    ),
}


_SEC_FILING_FIELD_CADENCE: dict[str, FieldCadence] = {
    SEC_EARNINGS_8K_FILING_ORDINAL: FieldCadence.EVENT,
    SEC_STATEMENT_FILING_ORDINAL: FieldCadence.QUARTERLY,
}


def sec_filings_field_definitions() -> list[FieldDefinition]:
    """Return the two SEC filing-date :class:`FieldDefinition`s (see module docstring)."""
    return [
        FieldDefinition(
            name=name,
            cadence=_SEC_FILING_FIELD_CADENCE[name],
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_FILING_FIELD_DESCRIPTIONS[name],
        )
        for name in SEC_FILING_DATE_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_SEC_SUBMISSIONS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(sec_filings_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=_SEC_FILINGS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_FILINGS_DAILY_MAX_WINDOW_DAYS,
    repair_max_window_days=SEC_REPAIR_MAX_WINDOW_DAYS,
    cli_name="sec-filings",
    description=(
        "SEC EDGAR filing-DATE fields from the submissions endpoint "
        "(sec_earnings_8k_filing_ordinal, sec_statement_filing_ordinal)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset(
            {SecFormType.QUARTERLY_REPORT, SecFormType.ANNUAL_REPORT, SecFormType.CURRENT_REPORT}
        ),
    ),
)
