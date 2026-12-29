"""``SOURCE`` manifest of the ``tiingo_bars`` ingestion job.

Stored Tiingo data may be kept only while a paid Tiingo plan is active (terms of use 1.6).
"""

from __future__ import annotations

from rivus.adapters.tiingo.constant import (
    CLIENT_TIINGO_BARS,
    TIINGO_BARS_PLAN_WINDOW_DAYS,
    TIINGO_TOKEN_ENV,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy

TIINGO_BARS_COVERAGE = CatalogCoverage(
    asset_classes=frozenset({AssetClass.US_EQUITY}),
    listed_only=True,
    requires_ingest_mark=IngestFrequency.HOUR_1,
    own_marks_only=True,
)

SOURCE = IngestionSource(
    client=CLIENT_TIINGO_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=TIINGO_BARS_COVERAGE,
    field_definitions=(),
    credentials=(
        VendorCredential(
            env_var=TIINGO_TOKEN_ENV,
            secret_group="rivus/{env}/tiingo",
            secret_json_field="api_key",
        ),
    ),
    shared_client=None,
    seed_lookback_days=TIINGO_BARS_PLAN_WINDOW_DAYS,
    daily_max_window_days=TIINGO_BARS_PLAN_WINDOW_DAYS,
    cli_name="tiingo-bars",
    description=(
        "Split-adjusted Tiingo 1h (IEX, regular session) and 1d bars into the bar cold store, "
        "complete from 2016-12-12, for US names marked at 1h (gated on TIINGO_PAID_PLAN_CONFIRMED)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
)
