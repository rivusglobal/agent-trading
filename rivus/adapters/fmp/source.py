"""``SOURCE`` manifest of the ``fmp_transcript`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.fmp.constant import (
    CLIENT_FMP_TRANSCRIPT,
    FMP_API_KEY_ENV,
    FMP_TRANSCRIPT_FIELD_NAMES,
    FMP_TRANSCRIPT_LENGTH,
    FMP_TRANSCRIPT_TONE_SCORE,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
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

_FMP_TRANSCRIPT_SEED_LOOKBACK_DAYS = 400


_FMP_TRANSCRIPT_DAILY_MAX_WINDOW_DAYS = 120


_FMP_TRANSCRIPT_FIELD_DESCRIPTIONS: dict[str, str] = {
    FMP_TRANSCRIPT_TONE_SCORE: (
        "Tone of the company's latest earnings-call transcript, positive minus negative, averaged"
        " over sentences and weighted by length. The score runs from -1 to 1, but real text "
        "mostly falls between about -0.3 and 0.3. It uses the general-purpose VADER word list, "
        "which is not specific to finance. Stamped at 20:00 UTC on the call date and carried "
        "forward until the next call."
    ),
    FMP_TRANSCRIPT_LENGTH: (
        "Length in characters of the transcript behind fmp_transcript_tone_score. An unusually "
        "short or long transcript suggests a data-quality problem. Stamped and carried forward "
        "like the tone score."
    ),
}


def fmp_transcript_field_definitions() -> list[FieldDefinition]:
    """Return the two FMP transcript :class:`FieldDefinition`s (see module docstring)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FMP_TRANSCRIPT_FIELD_DESCRIPTIONS[name],
        )
        for name in FMP_TRANSCRIPT_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_FMP_TRANSCRIPT,
    shape=IngestionShape.WINDOW,
    # MANUAL_ONLY, not BACKFILL_AND_DAILY: no secret group provisions FMP_API_KEY, so a scheduled
    # run would dispatch a guaranteed CredentialsNotConfiguredError across the whole catalog.
    # MANUAL_ONLY is excluded from both scheduled modes and reads as "registered, not yet
    # provisioned".
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(fmp_transcript_field_definitions()),
    # Empty, not a VendorCredential naming FMP_API_KEY_ENV: a declared credential needs a
    # secret-map entry (tests/infra/test_ingestion_credential_parity.py).
    credentials=(),
    shared_client=None,
    seed_lookback_days=_FMP_TRANSCRIPT_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_FMP_TRANSCRIPT_DAILY_MAX_WINDOW_DAYS,
    cli_name="fmp-transcript",
    description=(
        "FMP earnings-call transcript tone/length fields, derived from cached "
        "call artifacts via PeriodCacheCoordinator (fmp_transcript_tone_score, "
        "fmp_transcript_length). VADER tone scoring is "
        "general-purpose/social-media-tuned, not finance-specific. "
        f"Registered, not yet provisioned ({FMP_API_KEY_ENV} unset)."
    ),
)
