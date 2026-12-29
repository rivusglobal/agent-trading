"""``SOURCE`` manifest of the ``sports_game_bars`` ingestion job and its field definitions.

The job's runner is injected by the entry point (``IngestionContext.ports``).
"""

from __future__ import annotations

from rivus.adapters.polymarket.constant import (
    CLIENT_SPORTS_GAME_BARS,
    GAME_BARS_DAILY_MAX_WINDOW_DAYS,
)
from rivus.core.market_data.closure.constant import SPORTS_BARS_INGESTION_SOURCE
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
from rivus.core.prediction_markets.game_market.league_table import daily_bars_league_codes
from rivus.core.prediction_markets.game_market.types import DailyBarsSource

SOURCE = IngestionSource(
    client=CLIENT_SPORTS_GAME_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=daily_bars_league_codes(DailyBarsSource.SPORTS_GAME_BARS),
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=GAME_BARS_DAILY_MAX_WINDOW_DAYS,
    cli_name=SPORTS_BARS_INGESTION_SOURCE,
    description=(
        "Per-game sports bars (combined YES+NO trade tape, league-table frequency, empty buckets "
        "absent; plus ESPN gamestate sidecars for ESPN-joined leagues) for named Polymarket game "
        "slugs or an idempotent league window (e.g. nfl, atp, wta)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    bar_store=True,
    lists_own_instruments=True,
)
