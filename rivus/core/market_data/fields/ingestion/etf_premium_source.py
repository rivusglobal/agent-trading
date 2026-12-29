"""``SOURCE`` manifest of the ``etf_premium`` ingestion job and its field definitions.

The job's runner is injected by the entry point (``IngestionContext.ports``).
"""

from __future__ import annotations

from rivus.core.market_data.bars.sources.us_equity_bar_source import GENERIC_US_EQUITY_PREFIX
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_ETF_PREMIUM,
    ETF_PREMIUM,
    NPORT_BASKET_SCHEDULED_ETFS,
    POLYGON_ONBOARDING_REMEASURE_AFTER,
    REFRESH_SWEEP_EVERY_RUN_DAYS,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_US_EQUITY_PREFIX = f"{GENERIC_US_EQUITY_PREFIX}:"

_ETF_PREMIUM_DESCRIPTION = (
    "ETF premium or discount: the close divided by the value of its basket holdings per share, "
    "minus 1. Computed from the issuer's published basket and the holdings' daily closes."
)


def etf_premium_field_definition() -> FieldDefinition:
    """Return the :class:`FieldDefinition` for ``etf_premium`` (DAILY / FFILL)."""
    return FieldDefinition(
        name=ETF_PREMIUM,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=_ETF_PREMIUM_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_ETF_PREMIUM,
    shape=IngestionShape.AS_OF,
    schedule=SchedulePolicy.DAILY_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=(etf_premium_field_definition(),),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=1,
    cli_name="etf-premium",
    description="Derived ETF-premium daily field (no vendor call).",
    measured_after=POLYGON_ONBOARDING_REMEASURE_AFTER,
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    owned_scope=tuple(i.removeprefix(_US_EQUITY_PREFIX) for i in NPORT_BASKET_SCHEDULED_ETFS),
)
