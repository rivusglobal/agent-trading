"""``SOURCE`` manifest of the ``sec_13f`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    REFRESH_SWEEP_SEC_13F_DAYS,
    SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_13F,
    POLYGON_ONBOARDING_REMEASURE_AFTER,
    SEC_13F_HISTORY_FLOOR,
    SEC_XBRL_USER_AGENT_ENV,
)
from rivus.core.market_data.fields.ingestion.publication_calendar import PublicationCalendar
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

# EVENT-cadence source with a genuinely quarterly (~91-day) cycle: a seed
# lookback wide enough to comfortably reach >=1 full quarterly cycle plus the
# 45-day filing lag (91 + 45 = 136 days) for a net-new instrument, with
# margin; a daily window wide enough to never miss a quarter's newly-current
# report period inside a single rolling run (same documented-rationale style
# as _FINRA_SEED_LOOKBACK_DAYS/_FINRA_DAILY_MAX_WINDOW_DAYS).
_SEC_13F_SEED_LOOKBACK_DAYS = 200


_SEC_13F_DAILY_MAX_WINDOW_DAYS = 100


_SEC_13F_DESCRIPTION_SHARES = (
    "Total shares held by institutions across SEC Form 13F filings for the quarter, amendments "
    "de-duplicated; option and principal-amount rows are excluded. NOT split-adjusted: the count "
    "is on the quarter-end share basis, so it jumps at a stock split and must not be compared "
    "across one or multiplied by the split-adjusted close. Stamped at the latest filing date, no "
    "earlier than 45 days after quarter end, and carried forward."
)


_SEC_13F_DESCRIPTION_HOLDERS = (
    "Number of institutions reporting shares held across SEC Form 13F filings for the quarter, "
    "amendments de-duplicated; option-only and principal-amount-only filers are not counted. "
    "Stamped at the latest filing date, no earlier than 45 days after quarter end, and carried "
    "forward."
)


def sec_13f_field_definitions() -> tuple[FieldDefinition, FieldDefinition]:
    """Return the two 13F :class:`FieldDefinition`s (EVENT / FFILL)."""
    return (
        FieldDefinition(
            name=SEC_13F_INSTITUTIONAL_SHARES_HELD,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_13F_DESCRIPTION_SHARES,
        ),
        FieldDefinition(
            name=SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_13F_DESCRIPTION_HOLDERS,
        ),
    )


SOURCE = IngestionSource(
    client=CLIENT_SEC_13F,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=sec_13f_field_definitions(),
    # No API key, only the contact header SEC requires of every caller.
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=None,
    seed_lookback_days=_SEC_13F_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_13F_DAILY_MAX_WINDOW_DAYS,
    cli_name="sec-13f",
    history_floor=SEC_13F_HISTORY_FLOOR,
    whole_market_download=True,
    measured_after=POLYGON_ONBOARDING_REMEASURE_AFTER,
    description=(
        "SEC Form 13F quarterly institutional ownership (sec_13f_institutional_shares_held, "
        "sec_13f_institutional_holder_count), from the free, no-auth SEC bulk Form 13F dataset. "
        "Amendment-deduped (RESTATEMENT supersedes, NEW HOLDINGS is additive)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_SEC_13F_DAYS,
        publication_dates=PublicationCalendar.sec_13f(),
        filing_forms=frozenset(),
    ),
)
