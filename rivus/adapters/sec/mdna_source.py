"""``SOURCE`` manifest of the ``sec_mdna`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    SEC_MDNA_FIELD_NAMES,
    SEC_MDNA_TEXT_LENGTH,
    SEC_MDNA_TONE_SCORE,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_MDNA,
    REFRESH_SWEEP_QUARTERLY_DAYS,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_SEC_MDNA_SEED_LOOKBACK_DAYS = 400


_SEC_MDNA_DAILY_MAX_WINDOW_DAYS = 120


_SEC_MDNA_FIELD_DESCRIPTIONS: dict[str, str] = {
    SEC_MDNA_TONE_SCORE: (
        "Tone of the management discussion (MD&A) section in the company's latest 10-Q or 10-K, "
        "positive minus negative, averaged over sentences and weighted by length. The score runs "
        "from -1 to 1, but real text mostly falls between about -0.3 and 0.3. It uses the "
        "general-purpose VADER word list, which is not specific to finance. Stamped when the SEC "
        "accepted the filing. Carried forward until the next filing."
    ),
    SEC_MDNA_TEXT_LENGTH: (
        "Length in characters of the text behind sec_mdna_tone_score. A filing whose MD&A section"
        " is not found gives no value."
    ),
}


def sec_mdna_field_definitions() -> list[FieldDefinition]:
    """Return the two SEC MD&A :class:`FieldDefinition`s (see module docstring)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_MDNA_FIELD_DESCRIPTIONS[name],
        )
        for name in SEC_MDNA_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_SEC_MDNA,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(sec_mdna_field_definitions()),
    # Empty: shares the existing SEC EDGAR pool's already-provisioned
    # SEC_XBRL_USER_AGENT credential (sec_xbrl_source.SOURCE/sec_form4_source.SOURCE
    # already declare it) -- no second declaration of the same credential.
    credentials=(),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=_SEC_MDNA_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_MDNA_DAILY_MAX_WINDOW_DAYS,
    cli_name="sec-mdna",
    description=(
        "SEC EDGAR 10-Q/10-K MD&A tone/length fields, derived from cached "
        "filing artifacts via PeriodCacheCoordinator (sec_mdna_tone_score, "
        "sec_mdna_text_length). VADER tone scoring is "
        "general-purpose/social-media-tuned, not finance-specific."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset({SecFormType.QUARTERLY_REPORT, SecFormType.ANNUAL_REPORT}),
    ),
)
