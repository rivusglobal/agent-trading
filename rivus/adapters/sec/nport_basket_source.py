"""``SOURCE`` manifest of the ``nport_basket`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.core.market_data.bars.sources.us_equity_bar_source import GENERIC_US_EQUITY_PREFIX
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_NPORT_BASKET,
    NPORT_BASKET_SCHEDULED_ETFS,
    POLYGON_API_KEY_ENV,
    REFRESH_SWEEP_EVERY_RUN_DAYS,
    SEC_XBRL_USER_AGENT_ENV,
    TIINGO_SCOPE_START,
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

PREFIX = f"{GENERIC_US_EQUITY_PREFIX}:"


SOURCE = IngestionSource(
    client=CLIENT_NPORT_BASKET,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=False),
    field_definitions=(),
    credentials=(
        VendorCredential(
            env_var=POLYGON_API_KEY_ENV,
            secret_group="rivus/{env}/polygon",
            secret_json_field="api_key",
        ),
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=None,
    seed_lookback_days=None,
    seed_start=TIINGO_SCOPE_START,
    daily_max_window_days=1,
    cli_name="nport-basket",
    description=(
        "SEC N-PORT-P ETF constituent baskets (new filings only) into the basket cold store and "
        "hot copy; unresolved CUSIPs go through the Polygon reference API."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    owned_scope=tuple(i.removeprefix(PREFIX) for i in NPORT_BASKET_SCHEDULED_ETFS),
)
