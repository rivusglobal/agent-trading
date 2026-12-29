"""Intrinio monthly news-sentiment ingestion job (ownership bridge).

Cadence EVENT (no monthly value exists), alignment FFILL: a month with no articles
writes no observation, so the prior value carries forward instead of a spurious
zero. Stamped at the month's LAST day 20:00 UTC, when the aggregate is first fully
known (point-in-time). ``MANUAL_ONLY``: ``INTRINIO_API_KEY`` is not provisioned.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from enum import StrEnum
from typing import Any

from rivus.adapters.intrinio.constant import (
    CLIENT_INTRINIO_SENTIMENT,
    INTRINIO_ARTICLE_COUNT,
    INTRINIO_SENTIMENT_FETCH_FIELD_ID,
    INTRINIO_SENTIMENT_FIELD_NAMES,
    INTRINIO_SENTIMENT_SCORE,
)
from rivus.adapters.intrinio.sentiment_client import IntrinioSentimentClient
from rivus.adapters.intrinio.source import intrinio_sentiment_field_definitions
from rivus.adapters.local.period_cache_coordinator import DateColumnWindow, PeriodCacheCoordinator
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

_INTRINIO_MONTH_END_TIME_UTC = time(20, 0)


class IntrinioSentimentLabel(StrEnum):
    """Intrinio's per-article categorical ``sentiment`` value, normalized
    (``.strip().lower()``) before lookup."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


# Fixed, named constant map -- never a bare dict literal scattered inline
# (spec AC3 / ARCH_GUIDANCE). An unrecognized raw label raises loudly in
# `_score_article` rather than silently defaulting to 0.0/neutral.
_SENTIMENT_SCORE_BY_LABEL: dict[IntrinioSentimentLabel, float] = {
    IntrinioSentimentLabel.POSITIVE: 1.0,
    IntrinioSentimentLabel.NEUTRAL: 0.0,
    IntrinioSentimentLabel.NEGATIVE: -1.0,
}


def _month_span(start: date, end: date) -> list[CachePeriod]:
    """Enumerate every MONTH `CachePeriod` whose bounds intersect ``[start, end]``."""
    periods: list[CachePeriod] = []
    year, month = start.year, start.month
    while date(year, month, 1) <= end:
        periods.append(CachePeriod(grain=PeriodGrain.MONTH, year=year, index=month))
        if month == 12:
            month = 1
            year += 1
        else:
            month += 1
    return periods


def _month_bounds(period: CachePeriod) -> tuple[date, date]:
    """Return the ``[start, end)`` calendar dates a MONTH `CachePeriod` spans."""
    start = date(period.year, period.index, 1)
    end = date(period.year + (1 if period.index == 12 else 0), (period.index % 12) + 1, 1)
    return start, end


def _month_end_timestamp(month_start: date) -> datetime:
    _, month_end_exclusive = _month_bounds(
        CachePeriod(grain=PeriodGrain.MONTH, year=month_start.year, index=month_start.month)
    )
    last_day_of_month = month_end_exclusive - timedelta(days=1)
    return datetime.combine(last_day_of_month, _INTRINIO_MONTH_END_TIME_UTC, tzinfo=timezone.utc)


def _score_article(row: dict[str, Any], *, symbol: str) -> float:
    raw_label = str(row["sentiment"]).strip().lower()
    try:
        label = IntrinioSentimentLabel(raw_label)
    except ValueError as exc:
        raise ValueError(
            f"Intrinio news-sentiment article {row.get('article_id')!r} for "
            f"{symbol!r} has an unrecognized sentiment label {row['sentiment']!r}"
        ) from exc
    return _SENTIMENT_SCORE_BY_LABEL[label] * float(row["sentiment_confidence"])


def run_intrinio_sentiment_job(
    *,
    sentiment_client: IntrinioSentimentClient,
    coordinator: PeriodCacheCoordinator,
    scope: FieldJobScope,
) -> None:
    """Run Intrinio sentiment ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``.

    Registers the two field definitions, then per instrument reads every intersecting month
    through ``coordinator.read_or_fetch``, filters rows by ``publication_date``, and writes one
    confidence-weighted-mean observation pair per non-empty COMPLETE month, oldest first.

    A month that starts before ``scope.start`` or ends after ``scope.end`` is skipped entirely:
    ``write_field_series`` only appends strictly newer timestamps, so a partial month-end value
    would be frozen forever. A month with zero rows writes nothing (no NaN or zero).
    """
    register_definitions(scope.catalog, intrinio_sentiment_field_definitions())
    months = _month_span(scope.start, scope.end)

    for instrument_id in scope.instruments:
        rows = coordinator.read_window(
            sentiment_client,
            instrument_id,
            months,
            DateColumnWindow("publication_date", scope.start, scope.end),
        ).to_pylist()

        rows_by_month: dict[date, list[dict[str, Any]]] = {}
        for row in rows:
            published = date.fromisoformat(row["publication_date"][:10])
            month_start = date(published.year, published.month, 1)
            rows_by_month.setdefault(month_start, []).append(row)

        observations_by_field: dict[str, list[FieldObservation]] = {
            name: [] for name in INTRINIO_SENTIMENT_FIELD_NAMES
        }
        for month_start in sorted(rows_by_month):
            _, month_end_exclusive = _month_bounds(
                CachePeriod(grain=PeriodGrain.MONTH, year=month_start.year, index=month_start.month)
            )
            month_last_day = month_end_exclusive - timedelta(days=1)
            if month_last_day > scope.end or month_start < scope.start:
                continue
            month_rows = rows_by_month[month_start]
            total_confidence = sum(float(row["sentiment_confidence"]) for row in month_rows)
            score = (
                sum(_score_article(row, symbol=instrument_id) for row in month_rows)
                / total_confidence
                if total_confidence > 0
                else math.nan
            )
            timestamp = _month_end_timestamp(month_start)
            observations_by_field[INTRINIO_SENTIMENT_SCORE].append(
                FieldObservation(timestamp=timestamp, value=score)
            )
            observations_by_field[INTRINIO_ARTICLE_COUNT].append(
                FieldObservation(timestamp=timestamp, value=float(len(month_rows)))
            )

        for field_name in INTRINIO_SENTIMENT_FIELD_NAMES:
            earliest_ts, latest_ts = write_field_series(
                scope.store,
                instrument_id,
                field_name,
                observations_by_field[field_name],
                scope.write_mode,
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_INTRINIO_SENTIMENT,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=AvailabilityStatus.CACHED,
                    fetch_field_id=INTRINIO_SENTIMENT_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("intrinio_sentiment", request, ctx, write_mode=ctx.write_mode)
    coordinator = PeriodCacheCoordinator.for_runtime()
    run_intrinio_sentiment_job(
        sentiment_client=IntrinioSentimentClient(),
        coordinator=coordinator,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_INTRINIO_SENTIMENT,
        field_names=INTRINIO_SENTIMENT_FIELD_NAMES,
        instruments=request.instruments,
    )
