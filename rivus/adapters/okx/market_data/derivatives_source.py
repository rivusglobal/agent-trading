"""``SOURCE`` manifest of the ``okx_derivatives`` ingestion job and its field definitions."""

from __future__ import annotations

from datetime import date

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import (
    LIQUIDATION_NOTIONAL_USD,
    OPEN_INTEREST_USD,
    UNBOUNDED_CARRY,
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
from rivus.core.market_data.fields.types import AlignmentPolicy, Carry

# OKX's public rubik OI-history + liquidation-orders endpoints serve the
# open_interest_usd / liquidation_notional_usd fields for OKX perp instruments.
CLIENT_OKX_DERIVATIVES = "okx_derivatives"


# OKX derivatives field provenance (open_interest_usd / liquidation_notional_usd
# -- the field names themselves live in rivus/core/market_data/fields/constant.py, shared
# vocabulary per architect guidance). Documentation-string convention, not a
# programmatic lookup key.
VENUE_OI_FETCH_FIELD_ID = "rubik.stat.contracts.open-interest-history.oiUsd"


VENUE_LIQUIDATION_FETCH_FIELD_ID = "sum(public.liquidation-orders.sz*bkPx, grouped by 1H bucket)"


# A net-new instrument's zero-coverage seed window. Wider than the liquidation endpoint's ~24h
# depth is safe: the client omits an outside-coverage hour rather than fabricating it. Older daily
# open interest is fetched when a run reads it (``dense_fields``) or by ``--insert-missing``.
_OKX_SEED_LOOKBACK_DAYS = 4


# Inside the verified depth with margin for a missed daily run or two.
_OKX_DAILY_MAX_WINDOW_DAYS = 2


# A row marked unavailable before this date may only mean the coin map did not list the name yet.
_OKX_REMEASURE_AFTER = date(2026, 12, 8)


_OPEN_INTEREST_USD_DESCRIPTION = (
    "OKX perp open interest in USD, hourly bar (BAR cadence; FFILL: a level, so a day-stamped "
    "older row carries onto the hourly slots until the next row is due), "
    "from OKX's rubik OI-history endpoint."
)


_LIQUIDATION_NOTIONAL_USD_DESCRIPTION = (
    "OKX perp liquidation notional in USD summed per 1H bucket (BAR cadence; "
    "LAST_IN_GRID), from OKX's public liquidation-orders endpoint. A bucket "
    "inside verified coverage with zero liquidations is a real 0.0 "
    "observation; a bucket outside verified coverage is never written (reads "
    "NaN via the grid)."
)


def open_interest_usd_field_definition() -> FieldDefinition:
    """Return the ``open_interest_usd`` :class:`FieldDefinition` (BAR / FFILL).

    Open interest is a level: older history is one row per day (stamped 00:00), and under
    ``LAST_IN_GRID`` 23 of 24 hourly slots of it read NaN, so an hourly alpha evaluation skipped
    every name while a daily-grid backtest read all of them.
    """
    return FieldDefinition(
        name=OPEN_INTEREST_USD,
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=Carry(engine_max_gap_bars=None, eval_max_gap_bars=None, one_native_period=True),
        description=_OPEN_INTEREST_USD_DESCRIPTION,
    )


def liquidation_notional_usd_field_definition() -> FieldDefinition:
    """Return the ``liquidation_notional_usd`` :class:`FieldDefinition` (BAR / LAST_IN_GRID)."""
    return FieldDefinition(
        name=LIQUIDATION_NOTIONAL_USD,
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.LAST_IN_GRID,
        carry=UNBOUNDED_CARRY,
        description=_LIQUIDATION_NOTIONAL_USD_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_OKX_DERIVATIVES,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.CRYPTO_PERP}), listed_only=True),
    field_definitions=(
        open_interest_usd_field_definition(),
        liquidation_notional_usd_field_definition(),
    ),
    credentials=(),
    shared_client=None,
    seed_lookback_days=_OKX_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_OKX_DAILY_MAX_WINDOW_DAYS,
    # OKX keeps about 100h (liquidations about 24h): an empty older window would be recorded
    # as asked and let a run read a series with the gap.
    serves_older_rows=False,
    cli_name="okx-derivatives",
    intraday=True,
    dry_run_backfill=True,
    # Liquidations have no history endpoint, so only open interest.
    dense_fields=frozenset({OPEN_INTEREST_USD}),
    measured_after=_OKX_REMEASURE_AFTER,
    description=(
        "OKX perp open_interest_usd + liquidation_notional_usd hourly fields "
        "(replaces Bybit entirely for this data)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.BAR,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
