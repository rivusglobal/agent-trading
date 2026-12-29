"""``SOURCE`` manifest of the ``okx_bars`` ingestion job and its field definitions."""

from __future__ import annotations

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
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy

# OKX 1h perp BAR ingestion: writes the bar cold store (bar/consolidated/), not the
# FieldStore, so it declares no fields and has no availability rows. The second client
# fills the quote/base volume columns of existing rows (a one-time enrichment).
CLIENT_VENUE_BARS = "okx_bars"


# The ingest-mark frequency that scopes the OKX 1h bar sources.
VENUE_BARS_MARK_FREQUENCY = IngestFrequency.HOUR_1


# Admitted to the daily job from listing without an operator ingest mark; crypto needs a mark.
OKX_BARS_UNMARKED_ASSET_CLASSES = frozenset(
    {AssetClass.TOKENIZED_EQUITY, AssetClass.COMMODITY_PERP}
)


OKX_BARS_COVERAGE = CatalogCoverage(
    asset_classes=frozenset(
        {
            AssetClass.CRYPTO_PERP,
            AssetClass.CRYPTO_SPOT,
            AssetClass.TOKENIZED_EQUITY,
            AssetClass.COMMODITY_PERP,
        }
    ),
    listed_only=True,
    requires_ingest_mark=VENUE_BARS_MARK_FREQUENCY,
    unmarked_asset_classes=OKX_BARS_UNMARKED_ASSET_CLASSES,
    unmarked_exchange="OKX",
)


# The tail re-reads this many days every run and inserts every absent hour. The engine refuses to
# insert into a stored month unless a fetched bar overlaps a stored row (unit check), so the
# window must reach the last stored hour: a run after N missed runs heals for N <= 28, and N = 29
# aborts that month ``unit_unverifiable`` (loud, nothing written). OKX history-candles reaches
# 2021 (the range backfill reads it), far beyond this window. Stock and commodity perps without
# listing-month history automatically widen to ``listing_date`` in ``bars_job.run_okx_bars``.
OKX_BARS_TAIL_LOOKBACK_DAYS = 30


SOURCE = IngestionSource(
    client=CLIENT_VENUE_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=OKX_BARS_COVERAGE,
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=OKX_BARS_TAIL_LOOKBACK_DAYS,
    daily_max_window_days=OKX_BARS_TAIL_LOOKBACK_DAYS,
    cli_name="okx-bars",
    description=(
        "OKX 1h perp/spot (and 1d spot when marked) bars into the bar cold store: "
        "insert-if-absent tail for marked crypto instruments plus automatic listing-to-now "
        "history for OKX tokenized equities and commodity perps."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
)
