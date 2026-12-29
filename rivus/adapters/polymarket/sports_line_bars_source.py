"""``SOURCE`` manifest of the ``sports_line_bars`` ingestion job (spread and total trade bars).

The job's runner is injected by the entry point (``IngestionContext.ports``).
Scheduled daily on ``MARKET_DERIVED`` with a bounded rolling window per ESPN-joined league.
"""

from __future__ import annotations

from rivus.adapters.polymarket.constant import (
    CLIENT_SPORTS_LINE_BARS,
    SPORTS_LINE_BARS_DAILY_MAX_WINDOW_DAYS,
)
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
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE

SOURCE = IngestionSource(
    client=CLIENT_SPORTS_LINE_BARS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=tuple(sorted(LEAGUE_BY_CODE)),
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=SPORTS_LINE_BARS_DAILY_MAX_WINDOW_DAYS,
    cli_name="sports-line-bars",
    description=(
        "Polymarket spread and total bars of settled games, from the combined trade tape at the "
        "league-table frequency (empty buckets absent), per ESPN-joined league (cbb, nba, nfl, "
        "nhl) and date window."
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
