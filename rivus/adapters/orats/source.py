"""``SOURCE`` manifest of the ``orats`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.orats.constant import (
    CLIENT_ORATS,
    IV_ATM_30D,
    IV_ATM_60D,
    IV_BUTTERFLY_30D,
    ORATS_IV_FIELD_NAMES,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily
from rivus.core.market_data.fields.types import AlignmentPolicy

# DAILY-cadence source: a short seed lookback comfortably reaches ORATS' daily
# EOD surface history for a net-new instrument, and the daily incremental
# window never needs to be wide since the vendor publishes every trading day.
_ORATS_SEED_LOOKBACK_DAYS = 30


_ORATS_DAILY_MAX_WINDOW_DAYS = 14


_ORATS_FIELD_DESCRIPTIONS: dict[str, str] = {
    IV_25P_30D: "ORATS 25-delta put implied vol, 30-day tenor (daily EOD surface).",
    IV_25C_30D: "ORATS 25-delta call implied vol, 30-day tenor (daily EOD surface).",
    IV_ATM_30D: "ORATS at-the-money implied vol, 30-day tenor (daily EOD surface).",
    IV_ATM_60D: "ORATS at-the-money implied vol, 60-day tenor (daily EOD surface).",
    IV_BUTTERFLY_30D: "ORATS 25-delta butterfly, 30-day tenor (daily EOD surface).",
}


def orats_field_definitions() -> list[FieldDefinition]:
    """Return the five ORATS IV :class:`FieldDefinition`s (DAILY / FFILL)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_ORATS_FIELD_DESCRIPTIONS[name],
        )
        for name in ORATS_IV_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_ORATS,
    shape=IngestionShape.WINDOW,
    # MANUAL_ONLY, not BACKFILL_AND_DAILY: HttpOratsClient.fetch_iv_history (orats_client.py)
    # unconditionally raises NotImplementedError -- the live HTTP fetch is blocked on ORATS vendor
    # sign-up, which is itself blocked on an unresolved business-model question (does Rivus ever
    # redistribute derived signals externally? -- ORATS' terms (orats.com/terms-conditions) are
    # internal-use-only: no redistribution/resale/sublicensing and no carve-out for serving derived
    # signals to external end-users). No ORATS secret is provisioned: the vendor decision, not cost,
    # is the blocker. This fails safely at client-construction time regardless. Revert to
    # BACKFILL_AND_DAILY only once fetch_iv_history has a real implementation AND a credential is
    # actually provisioned.
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(orats_field_definitions()),
    # Empty, not a VendorCredential naming ORATS_TOKEN: no secret group is
    # provisioned for this vendor (see the schedule comment above) -- this
    # tuple must stay empty until one actually is, or the credential-parity
    # tests (tests/infra/test_ingestion_credential_parity.py) would demand a
    # _SECRET_MAP entry that doesn't exist.
    credentials=(),
    shared_client=None,
    seed_lookback_days=_ORATS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_ORATS_DAILY_MAX_WINDOW_DAYS,
    cli_name="orats",
    description="ORATS options-IV daily fields.",
)
