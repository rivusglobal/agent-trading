"""``SOURCE`` manifest of the ``finra_short_interest`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.finra.constant import (
    FINRA_SHORT_INTEREST_HISTORY_FLOOR,
    REFRESH_SWEEP_FINRA_DAYS,
    SHORT_INTEREST_SHARES,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import CLIENT_FINRA_SHORT_INTEREST
from rivus.core.market_data.fields.ingestion.publication_calendar import PublicationCalendar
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

# EVENT-cadence source with a genuinely irregular (~15-day) publication
# schedule: a seed lookback wide enough to comfortably reach >=2 settlement
# cycles for a net-new instrument, and a daily window wide enough to never
# miss a settlement cycle inside a single rolling month.
_FINRA_SEED_LOOKBACK_DAYS = 45


_FINRA_DAILY_MAX_WINDOW_DAYS = 35


_SHORT_INTEREST_DESCRIPTION = (
    "Shares held short as reported by FINRA twice a month (mid-month and month-end). This is the "
    "open position, not daily short-sale volume. Stamped after US close (18:00 ET) on FINRA's "
    "publication date and carried forward. Adjusted for stock splits from the settlement date to "
    "match the stored daily share basis, excluding vendor spin-off price factors. Daily bars with "
    "split data only; otherwise empty."
)


def finra_short_interest_field_definition() -> FieldDefinition:
    """Return the :class:`FieldDefinition` for ``short_interest_shares`` (EVENT / FFILL)."""
    return FieldDefinition(
        name=SHORT_INTEREST_SHARES,
        cadence=FieldCadence.EVENT,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=_SHORT_INTEREST_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_FINRA_SHORT_INTEREST,
    shape=IngestionShape.WINDOW,
    whole_market_download=True,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=(finra_short_interest_field_definition(),),
    credentials=(),
    shared_client=ClientKey.FINRA_SHORT_INTEREST,
    seed_lookback_days=_FINRA_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_FINRA_DAILY_MAX_WINDOW_DAYS,
    cli_name="finra-short-interest",
    history_floor=FINRA_SHORT_INTEREST_HISTORY_FLOOR,
    description=(
        "FINRA bi-monthly settlement short interest (short_interest_shares), from the "
        "free, no-auth FINRA consolidatedShortInterest Query API. NOT the daily Reg SHO "
        "short-sale-volume metric."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_FINRA_DAYS,
        publication_dates=PublicationCalendar.finra_short_interest(),
        filing_forms=frozenset(),
    ),
)
