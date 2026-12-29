"""``SOURCE`` manifest of the ``sec_sic`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    SEC_REPAIR_MAX_WINDOW_DAYS,
    SEC_SIC_FETCH_FIELD_ID,
    SEC_SIC_FIELD_NAMES,
    SIC_INDUSTRY,
    SIC_SECTOR,
    SIC_SUBINDUSTRY,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_SIC,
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

# QUARTERLY-cadence source sharing SEC EDGAR's submissions feed with sec_filings.
_SEC_SIC_SEED_LOOKBACK_DAYS = 400
_SEC_SIC_DAILY_MAX_WINDOW_DAYS = 120


_SEC_SIC_FIELD_DESCRIPTIONS: dict[str, str] = {
    SIC_SECTOR: (
        "Two-digit SIC major group (35 for SIC 3571) from SEC EDGAR periodic filing "
        "(.hdr.sgml) headers (3571 is Electronic Computers), for grouping or neutralizing by "
        "industry. Updated with each 10-Q, 10-K or 20-F filing and carried forward."
    ),
    SIC_INDUSTRY: (
        "Three-digit SIC industry group (357 for SIC 3571) from SEC EDGAR periodic filing "
        "(.hdr.sgml) headers (3571 is Electronic Computers), for grouping or neutralizing by "
        "industry. Updated with each 10-Q, 10-K or 20-F filing and carried forward."
    ),
    SIC_SUBINDUSTRY: (
        "Four-digit SIC industry code from SEC EDGAR periodic filing (.hdr.sgml) headers "
        "(3571 is Electronic Computers), for grouping or neutralizing by industry. Updated with "
        "each 10-Q, 10-K or 20-F filing and carried forward."
    ),
}


def sec_sic_field_definitions() -> list[FieldDefinition]:
    """Return the three numeric SIC hierarchy :class:`FieldDefinition`s (QUARTERLY / FFILL)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_SIC_FIELD_DESCRIPTIONS[name],
        )
        for name in SEC_SIC_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_SEC_SIC,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(sec_sic_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=_SEC_SIC_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_SIC_DAILY_MAX_WINDOW_DAYS,
    repair_max_window_days=SEC_REPAIR_MAX_WINDOW_DAYS,
    cli_name="sec-sic",
    description=(
        "Point-in-time numeric SIC industry-classification hierarchy (sic_sector, sic_industry, "
        "sic_subindustry) from SEC EDGAR periodic filing .hdr.sgml headers (no paid license)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset({SecFormType.QUARTERLY_REPORT, SecFormType.ANNUAL_REPORT}),
    ),
    current_fetch_field_ids=tuple(SEC_SIC_FETCH_FIELD_ID.items()),
)
