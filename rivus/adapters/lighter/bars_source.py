"""``SOURCE`` manifest of the ``lighter_bars`` ingestion job."""

from __future__ import annotations

from rivus.adapters.lighter.constant import (
    CLIENT_LIGHTER_BARS,
    LIGHTER_BARS_TAIL_LOOKBACK_DAYS,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy

LIGHTER_BARS_COVERAGE = CatalogCoverage(
    asset_classes=frozenset({AssetClass.TOKENIZED_EQUITY}),
    listed_only=True,
)

SOURCE = IngestionSource(
    client=CLIENT_LIGHTER_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=LIGHTER_BARS_COVERAGE,
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=LIGHTER_BARS_TAIL_LOOKBACK_DAYS,
    daily_max_window_days=LIGHTER_BARS_TAIL_LOOKBACK_DAYS,
    cli_name="lighter-bars",
    description=(
        "Lighter 1h + 15m tokenized-equity perpetual bars into the bar cold store: "
        "insert-if-absent tail and explicit-range backfill."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
)
