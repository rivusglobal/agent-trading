"""``SOURCE`` manifest of the ``intrinio_sentiment`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.intrinio.constant import (
    CLIENT_INTRINIO_SENTIMENT,
    INTRINIO_API_KEY_ENV,
    INTRINIO_ARTICLE_COUNT,
    INTRINIO_SENTIMENT_FIELD_NAMES,
    INTRINIO_SENTIMENT_SCORE,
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

_INTRINIO_SENTIMENT_SEED_LOOKBACK_DAYS = 400


_INTRINIO_SENTIMENT_DAILY_MAX_WINDOW_DAYS = 120


_INTRINIO_SENTIMENT_FIELD_DESCRIPTIONS: dict[str, str] = {
    INTRINIO_SENTIMENT_SCORE: (
        "News sentiment for the calendar month, from published news rather than social media. "
        "Each article counts +1, 0 or -1 weighted by Intrinio's confidence, then articles are "
        "averaged. Stamped at 20:00 UTC on the last day of the month. A month with no articles "
        "keeps the previous value."
    ),
    INTRINIO_ARTICLE_COUNT: (
        "Number of articles behind intrinio_sentiment_score for the calendar month. Stamped and "
        "carried forward like the score."
    ),
}


def intrinio_sentiment_field_definitions() -> list[FieldDefinition]:
    """Return the two Intrinio sentiment :class:`FieldDefinition`s (see module docstring)."""
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_INTRINIO_SENTIMENT_FIELD_DESCRIPTIONS[name],
        )
        for name in INTRINIO_SENTIMENT_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_INTRINIO_SENTIMENT,
    shape=IngestionShape.WINDOW,
    # MANUAL_ONLY, not BACKFILL_AND_DAILY: no secret group provisions INTRINIO_API_KEY yet (same
    # reasoning as the FMP transcript source).
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(intrinio_sentiment_field_definitions()),
    # Empty, not a VendorCredential naming INTRINIO_API_KEY_ENV: no secret group is provisioned
    # for this vendor yet (see the schedule comment above).
    credentials=(),
    shared_client=None,
    seed_lookback_days=_INTRINIO_SENTIMENT_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_INTRINIO_SENTIMENT_DAILY_MAX_WINDOW_DAYS,
    cli_name="intrinio-sentiment",
    description=(
        "Intrinio monthly NEWS-sentiment fields (not social/crowd "
        "sentiment), derived from cached article artifacts via "
        "PeriodCacheCoordinator (intrinio_sentiment_score, "
        "intrinio_article_count). "
        f"Registered, not yet provisioned ({INTRINIO_API_KEY_ENV} unset)."
    ),
)
