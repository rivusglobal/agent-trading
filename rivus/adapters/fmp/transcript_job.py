"""FMP earnings-call transcript tone-score ingestion job (ownership
bridge).
VADER tone (``pos - neg``) is not finance-specific. Quarterly, forward-filled, stamped at call date
20:00 UTC. ``MANUAL_ONLY`` with no credentials because ``FMP_API_KEY`` is not provisioned: a daily
schedule would fail on every run.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timezone
from typing import Any

import rivus.adapters.local.text_tone as text_tone
from rivus.adapters.fmp.constant import (
    CLIENT_FMP_TRANSCRIPT,
    FMP_TRANSCRIPT_FETCH_FIELD_ID,
    FMP_TRANSCRIPT_FIELD_NAMES,
    FMP_TRANSCRIPT_LENGTH,
    FMP_TRANSCRIPT_TONE_SCORE,
)
from rivus.adapters.fmp.source import fmp_transcript_field_definitions
from rivus.adapters.fmp.transcript_client import FmpTranscriptClient
from rivus.adapters.local.period_cache_coordinator import DateColumnWindow, PeriodCacheCoordinator
from rivus.core.market_data.bars.sources.period_fetch_source import quarter_span
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    oldest_of_latest_observation_timestamps,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)


_FMP_TRANSCRIPT_PUBLISH_TIME_UTC = time(20, 0)


def _call_timestamp(call_date: date) -> datetime:
    return datetime.combine(call_date, _FMP_TRANSCRIPT_PUBLISH_TIME_UTC, tzinfo=timezone.utc)


def _dedup_by_call_date(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse same-day transcript rows to one per ``call_date`` (field series need
    strictly increasing timestamps).

    Picks the longer text; two documents are never blended.
    """
    kept_by_date: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_date = row["call_date"]
        current = kept_by_date.get(call_date)
        if current is None:
            kept_by_date[call_date] = row
            continue
        winner = row if len(row["transcript_text"]) > len(current["transcript_text"]) else current
        loser = current if winner is row else row
        logger.warning(
            "fmp_transcript_same_day_call_collision",
            extra={
                "symbol": row["symbol"],
                "call_date": call_date,
                "kept_length": len(winner["transcript_text"]),
                "dropped_length": len(loser["transcript_text"]),
            },
        )
        kept_by_date[call_date] = winner
    return [kept_by_date[d] for d in sorted(kept_by_date)]


def run_fmp_transcript_job(
    *,
    transcript_client: FmpTranscriptClient,
    coordinator: PeriodCacheCoordinator,
    scope: FieldJobScope,
) -> None:
    """Run FMP transcript ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``."""
    register_definitions(scope.catalog, fmp_transcript_field_definitions())
    quarters = quarter_span(scope.start, scope.end)

    for instrument_id in scope.instruments:
        windowed = coordinator.read_window(
            transcript_client,
            instrument_id,
            quarters,
            DateColumnWindow("call_date", scope.start, scope.end),
        )

        rows = _dedup_by_call_date(windowed.to_pylist())

        # Skip rows already scored and stored on a prior run -- see
        # sec_mdna_job.run_sec_mdna_job's identical pre-scoring filter for
        # the full rationale (VADER-scoring a transcript is expensive; a
        # daily re-run would otherwise re-score and throw the result away).
        # Keyed on the OLDEST of the two fields' own latest timestamps (see
        # `oldest_of_latest_observation_timestamps`) so a prior run that
        # wrote the tone score but failed before writing the length field
        # does not permanently drop that row's length field on the next run.
        already_stored = oldest_of_latest_observation_timestamps(
            scope.store, instrument_id, FMP_TRANSCRIPT_FIELD_NAMES
        )
        if scope.write_mode is FieldSeriesWriteMode.APPEND_NEWER and already_stored is not None:
            rows = [
                row
                for row in rows
                if _call_timestamp(date.fromisoformat(row["call_date"])) > already_stored
            ]

        observations_by_field: dict[str, list[FieldObservation]] = {
            name: [] for name in FMP_TRANSCRIPT_FIELD_NAMES
        }
        for row in rows:
            call_date = date.fromisoformat(row["call_date"])
            timestamp = _call_timestamp(call_date)
            transcript_text = row["transcript_text"]
            observations_by_field[FMP_TRANSCRIPT_TONE_SCORE].append(
                FieldObservation(
                    timestamp=timestamp, value=text_tone.vader_tone_score(transcript_text)
                )
            )
            observations_by_field[FMP_TRANSCRIPT_LENGTH].append(
                FieldObservation(timestamp=timestamp, value=float(len(transcript_text)))
            )

        for field_name in FMP_TRANSCRIPT_FIELD_NAMES:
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
                    client=CLIENT_FMP_TRANSCRIPT,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=AvailabilityStatus.CACHED,
                    fetch_field_id=FMP_TRANSCRIPT_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("fmp_transcript", request, ctx, write_mode=ctx.write_mode)
    coordinator = PeriodCacheCoordinator.for_runtime()
    run_fmp_transcript_job(
        transcript_client=FmpTranscriptClient(),
        coordinator=coordinator,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_FMP_TRANSCRIPT,
        field_names=FMP_TRANSCRIPT_FIELD_NAMES,
        instruments=request.instruments,
    )
