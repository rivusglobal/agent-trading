"""``SOURCE`` manifest of the ``okx_bar_columns`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.okx.market_data.bars_source import (
    OKX_BARS_COVERAGE,
    OKX_BARS_TAIL_LOOKBACK_DAYS,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy

CLIENT_VENUE_BAR_COLUMNS = "okx_bar_columns"


SOURCE = IngestionSource(
    client=CLIENT_VENUE_BAR_COLUMNS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=OKX_BARS_COVERAGE,
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=OKX_BARS_TAIL_LOOKBACK_DAYS,
    daily_max_window_days=OKX_BARS_TAIL_LOOKBACK_DAYS,
    cli_name="okx-bar-columns",
    description=(
        "Fill quote_volume/base_volume on existing OKX 1h bars (null-only, OHLCV asserted)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
)
