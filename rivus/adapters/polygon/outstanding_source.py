"""``SOURCE`` manifest of the ``shares_outstanding`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.polygon.constant import REFRESH_SWEEP_SHARES_OUTSTANDING_DAYS
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.seed_data import load_us_equity_etf_symbols
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SHARES_OUTSTANDING,
    POLYGON_API_KEY_ENV,
    POLYGON_ONBOARDING_REMEASURE_AFTER,
    SHARES_OUTSTANDING,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

# First sentence is the fix a writer reads when a company stock is refused; keep it first and short.
_SHARES_OUTSTANDING_DESCRIPTION = (
    "ETFs only; for company stocks use xbrl_shares_outstanding. "
    "ETF shares outstanding across the whole fund, from Polygon, as of each date and not "
    "split-adjusted. Carried forward daily."
)


def shares_outstanding_field_definition() -> FieldDefinition:
    """Return the :class:`FieldDefinition` for ``shares_outstanding`` (DAILY / FFILL)."""
    return FieldDefinition(
        name=SHARES_OUTSTANDING,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=_SHARES_OUTSTANDING_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_SHARES_OUTSTANDING,
    shape=IngestionShape.AS_OF,
    schedule=SchedulePolicy.DAILY_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=(shares_outstanding_field_definition(),),
    credentials=(
        VendorCredential(
            env_var=POLYGON_API_KEY_ENV,
            secret_group="rivus/{env}/polygon",
            secret_json_field="api_key",
        ),
    ),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=1,
    cli_name="shares-outstanding",
    dry_run_backfill=True,
    description=(
        "ETF fund-wide shares-outstanding daily field from the Polygon reference API "
        "(daily AS_OF accrual plus explicit --insert-missing historical month-end backfill)."
    ),
    measured_after=POLYGON_ONBOARDING_REMEASURE_AFTER,
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_SHARES_OUTSTANDING_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    owned_scope=load_us_equity_etf_symbols(),
)
