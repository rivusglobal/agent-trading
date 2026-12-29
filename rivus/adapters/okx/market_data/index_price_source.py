"""``SOURCE`` manifest of the ``okx_index_price`` ingestion job and its field definition."""

from __future__ import annotations

from datetime import date
from typing import Final

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import INDEX_PRICE, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

CLIENT_OKX_INDEX_PRICE: Final[str] = "okx_index_price"
OKX_INDEX_PRICE_CLI_NAME: Final[str] = "okx-index-price"
VENUE_INDEX_PRICE_FETCH_FIELD_ID: Final[str] = "market.history-index-candles.close[bar=1H]"

OKX_INDEX_PRICE_SEED_START: Final[date] = date(2025, 4, 9)

_OKX_INDEX_PRICE_DAILY_MAX_WINDOW_DAYS: Final[int] = 14

_INDEX_PRICE_DESCRIPTION: Final[str] = (
    "OKX 24/7 1h index candlestick close price (USDT) for tokenized_equity and commodity_perp "
    "SWAPs from OKX public /api/v5/market/history-index-candles and /api/v5/market/index-candles "
    "(bar=1H, keyed by each SWAP's uly from /api/v5/public/instruments?instType=SWAP). Strict PIT: "
    "each 1h candle [ts, ts+1h) is stamped at bar close (ts + 1h) so it aligns 1-to-1 with OKX 1h "
    "OHLCV bars in FieldStore with zero intrabar lookahead; unclosed (confirm != '1') and invalid "
    "candles are omitted (read NaN before first valid observation). BAR / FFILL."
)


def index_price_field_definition() -> FieldDefinition:
    """Return the ``index_price`` :class:`FieldDefinition` (BAR / FFILL)."""
    return FieldDefinition(
        name=INDEX_PRICE,
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=_INDEX_PRICE_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_OKX_INDEX_PRICE,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(
        asset_classes=frozenset({AssetClass.TOKENIZED_EQUITY, AssetClass.COMMODITY_PERP}),
        listed_only=True,
    ),
    field_definitions=(index_price_field_definition(),),
    credentials=(),
    shared_client=ClientKey.SWAP_INDEX_PRICE,
    seed_lookback_days=None,
    seed_start=OKX_INDEX_PRICE_SEED_START,
    daily_max_window_days=_OKX_INDEX_PRICE_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=True,
    cli_name=OKX_INDEX_PRICE_CLI_NAME,
    intraday=True,
    dry_run_backfill=True,
    description=(
        "Zero-spend OKX 24/7 1h index_price candlestick close series for tokenized_equity and "
        "commodity_perp SWAPs (strict bar-close PIT alignment)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
