"""``SOURCE`` manifest of the ``hyperliquid_bars`` ingestion job."""

from __future__ import annotations

from rivus.adapters.hyperliquid.constant import (
    CLIENT_HYPERLIQUID_BARS,
    HYPERLIQUID_BARS_TAIL_LOOKBACK_DAYS,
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

HYPERLIQUID_BARS_COVERAGE = CatalogCoverage(
    asset_classes=frozenset({AssetClass.CRYPTO_PERP, AssetClass.TOKENIZED_EQUITY}),
    listed_only=True,
)

SOURCE = IngestionSource(
    client=CLIENT_HYPERLIQUID_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=HYPERLIQUID_BARS_COVERAGE,
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=HYPERLIQUID_BARS_TAIL_LOOKBACK_DAYS,
    daily_max_window_days=HYPERLIQUID_BARS_TAIL_LOOKBACK_DAYS,
    cli_name="hyperliquid-bars",
    description=(
        "Hyperliquid crypto perpetual (1d, 4h, 1h) and tokenized-equity perpetual (1h, 15m) "
        "bars into the bar cold store: insert-if-absent tail and explicit-range backfill."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
)
