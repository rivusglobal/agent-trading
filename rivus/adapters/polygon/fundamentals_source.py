"""``SOURCE`` manifest of the ``polygon_fundamentals`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    CLIENT_POLYGON_FUNDAMENTALS,
    DIV_TTM_PS,
    POLYGON_API_KEY_ENV,
    POLYGON_ONBOARDING_REMEASURE_AFTER,
    REFRESH_SWEEP_QUARTERLY_DAYS,
    ROE,
    SALES_PS,
    TIINGO_FUNDAMENTAL_FIELD_NAMES,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

# QUARTERLY-cadence source, same lookback/ceiling rationale as the Tiingo job
# (the full-universe alternative to it).
_POLYGON_FUNDAMENTALS_SEED_LOOKBACK_DAYS = 400


_POLYGON_FUNDAMENTALS_DAILY_MAX_WINDOW_DAYS = 120


# The five fundamentals fields are QUARTERLY / FFILL (shared with the Tiingo
# job). Descriptions document the Polygon source and its per-share basis; the
# cadence/alignment MUST match the Tiingo definitions (register_definitions
# fails loudly otherwise).
_POLYGON_FIELD_DESCRIPTIONS: dict[str, str] = {
    ROE: (
        "Return on equity: net income divided by equity attributable to the parent, from the same"
        " filing (Polygon). Stamped at the filing date."
    ),
    BOOK_VALUE_PS: (
        "Book value per share: equity attributable to the parent divided by basic shares, from "
        "the same filing (Polygon). Stamped at the filing date."
    ),
    CFO_PS: (
        "Operating cash flow per basic share, from the same filing (Polygon). Stamped at the "
        "filing date."
    ),
    SALES_PS: (
        "Revenue per basic share, from the same filing (Polygon). Stamped at the filing date."
    ),
    DIV_TTM_PS: (
        "Cash dividends per share with ex-dividend dates in the past 365 days (Polygon). Only "
        "dividends already public at the stamping date are counted, with exit records when a "
        "payment leaves the 365-day window and each payment restated for splits before summing. "
        "Adjusted for later splits on read to match the stored daily close; daily bars with "
        "split data only, otherwise empty."
    ),
}


def polygon_field_definitions() -> list[FieldDefinition]:
    """Return the five Polygon fundamentals :class:`FieldDefinition`s (QUARTERLY / FFILL)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_POLYGON_FIELD_DESCRIPTIONS[name],
        )
        for name in TIINGO_FUNDAMENTAL_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_POLYGON_FUNDAMENTALS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(polygon_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=POLYGON_API_KEY_ENV,
            secret_group="rivus/{env}/polygon",
            secret_json_field="api_key",
        ),
    ),
    shared_client=None,
    seed_lookback_days=_POLYGON_FUNDAMENTALS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_POLYGON_FUNDAMENTALS_DAILY_MAX_WINDOW_DAYS,
    cli_name="polygon-fundamentals",
    description=(
        "Polygon quarterly fundamentals fields for the full universe "
        "(the Tiingo job is the alternative)."
    ),
    measured_after=POLYGON_ONBOARDING_REMEASURE_AFTER,
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
