"""``SOURCE`` manifest of the ``deribit_dvol`` ingestion job and its field definition."""

from __future__ import annotations

from rivus.adapters.deribit.constant import (
    CLIENT_DERIBIT_DVOL,
    DERIBIT_DVOL_30D,
    DERIBIT_DVOL_CLI_NAME,
    DERIBIT_DVOL_HISTORY_FLOOR,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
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
from rivus.core.market_data.fields.types import AlignmentPolicy

_DERIBIT_DVOL_DAILY_MAX_WINDOW_DAYS = 14

_DERIBIT_DVOL_DESCRIPTION = (
    "Deribit 30-day DVOL implied volatility index, decimal annualized vol "
    "(e.g. 0.4015 for 40.15% DVOL), from Deribit's public get_volatility_index_data "
    "(resolution=3600, raw percent close / 100), stamped strictly at hourly bar close "
    "(open_ts + 1h) with unsealed bars excluded via Deribit usOut for zero intrabar "
    "lookahead. Strictly distinct from ORATS iv_atm_30d (never spliced). Covers BTC and "
    "ETH from 2021-03-24; DAILY/FFILL aligns cleanly onto both 1h and 1d grids."
)


def deribit_dvol_field_definition() -> FieldDefinition:
    """Return the ``deribit_dvol_30d`` :class:`FieldDefinition` (DAILY / FFILL).

    Hourly sealed bars are stored under ``DAILY`` cadence with ``FFILL`` alignment so the
    series is live-capable (``freshness_policy_for`` rejects ``BAR``/``LAST_IN_GRID``) and
    projects onto both ``1h`` (exact hourly bar close) and ``1d`` (``23:00..00:00`` hourly
    close equals Deribit's daily close at ``00:00Z``) grids with zero lookahead.
    """
    return FieldDefinition(
        name=DERIBIT_DVOL_30D,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=_DERIBIT_DVOL_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_DERIBIT_DVOL,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.CRYPTO_PERP}), listed_only=True),
    field_definitions=(deribit_dvol_field_definition(),),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    seed_start=DERIBIT_DVOL_HISTORY_FLOOR,
    history_floor=DERIBIT_DVOL_HISTORY_FLOOR,
    daily_max_window_days=_DERIBIT_DVOL_DAILY_MAX_WINDOW_DAYS,
    intraday=True,
    dry_run_backfill=True,
    cli_name=DERIBIT_DVOL_CLI_NAME,
    description=(
        "Free, zero-key Deribit 30-day DVOL implied volatility index (hourly bar-close "
        "observations for BTC and ETH from 2021-03-24, stored as decimal annualized vol)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
