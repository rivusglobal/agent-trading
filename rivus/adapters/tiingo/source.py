"""``SOURCE`` manifest of the ``tiingo`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.tiingo.constant import (
    TIINGO_CANARY_PROOF_BEFORE,
    TIINGO_CANARY_PROOF_MIN_NAMES,
    TIINGO_CANARY_REQUESTS,
    TIINGO_DAILY_MAX_WINDOW_DAYS,
    TIINGO_DAILY_REQUESTS,
    TIINGO_FIELD_DAILY_CEILING,
    TIINGO_FIELD_HOURLY_CEILING,
    TIINGO_FREE_TIER_DOW30,
    TIINGO_HISTORY_FLOOR,
    TIINGO_PLAN_UPGRADE_DATE,
    TIINGO_REFRESH_EVERY_DAYS,
    TIINGO_TOKEN_ENV,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    CLIENT_TIINGO,
    DIV_TTM_PS,
    ROE,
    SALES_PS,
    TIINGO_FUNDAMENTAL_FIELD_NAMES,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestBudget, RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

# CAVEAT (all five fields below): filing_date is a confirmed real
# public-release date (never derived from fiscal_period_end), so point-in-time
# stamping is sound. Whether the VALUES themselves are original-as-filed or
# Tiingo's since-restated figures for prior periods is unconfirmed — Tiingo's
# public /statements docs do not document asReported as an accepted query
# parameter of this endpoint (see tiingo_client.py module docstring).
_TIINGO_FIELD_DESCRIPTIONS: dict[str, str] = {
    ROE: (
        "Return on equity, quarterly, as reported by Tiingo. Stamped at the filing date. Whether "
        "values are as first filed or later restated is not confirmed."
    ),
    BOOK_VALUE_PS: (
        "Book value per share, quarterly, as reported by Tiingo. Stamped at the filing date. "
        "Whether values are as first filed or later restated is not confirmed."
    ),
    CFO_PS: (
        "Operating cash flow per share, quarterly, as reported by Tiingo. Stamped at the filing "
        "date. Whether values are as first filed or later restated is not confirmed."
    ),
    SALES_PS: (
        "Revenue per share, quarterly, as reported by Tiingo. Stamped at the filing date. Whether"
        " values are as first filed or later restated is not confirmed."
    ),
    DIV_TTM_PS: (
        "Trailing-twelve-month dividends per share, as reported by Tiingo. Stamped at the filing "
        "date and adjusted for later splits on read to match the stored daily close; daily bars "
        "with split data only, otherwise empty. Whether values are as first filed or later "
        "restated is not confirmed."
    ),
}


def tiingo_field_definitions() -> list[FieldDefinition]:
    """Return the five Tiingo fundamentals :class:`FieldDefinition`s (QUARTERLY / FFILL)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_TIINGO_FIELD_DESCRIPTIONS[name],
        )
        for name in TIINGO_FUNDAMENTAL_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_TIINGO,
    shape=IngestionShape.WINDOW,
    # HELD again (supersedes the earlier release): MANUAL_ONLY, the
    # manual-hold mechanism. Release condition, BOTH required: the owner wants fundamentals
    # fields again AND the S&P 500 membership is read from a durable source, not the
    # node-local /data/basket file (Batch nodes mount no durable /data, so the scoped
    # pass cannot resolve its scope there). The scoped-pass code is kept for the release.
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(tiingo_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=TIINGO_TOKEN_ENV,
            secret_group="rivus/{env}/tiingo",
            secret_json_field="api_key",
        ),
    ),
    shared_client=None,
    seed_lookback_days=None,
    seed_start=TIINGO_HISTORY_FLOOR,
    daily_max_window_days=TIINGO_DAILY_MAX_WINDOW_DAYS,
    # Rows refused while the plan was DOW-30 limited predate the upgrade: re-measure
    # them, inside the budget.
    measured_after=TIINGO_PLAN_UPGRADE_DATE,
    request_budget=RequestBudget(
        canary_requests=TIINGO_CANARY_REQUESTS,
        daily_requests=TIINGO_DAILY_REQUESTS,
        max_requests_per_hour=TIINGO_FIELD_HOURLY_CEILING,
        max_requests_per_day=TIINGO_FIELD_DAILY_CEILING,
        refresh_every_days=TIINGO_REFRESH_EVERY_DAYS,
        canary_proof_before=TIINGO_CANARY_PROOF_BEFORE,
        canary_proof_min_names=TIINGO_CANARY_PROOF_MIN_NAMES,
        canary_excluded=TIINGO_FREE_TIER_DOW30,
    ),
    cli_name="tiingo",
    description="Tiingo quarterly fundamentals fields.",
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=TIINGO_REFRESH_EVERY_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
