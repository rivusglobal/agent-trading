"""SEC 10-Q/10-K MD&A tone-score ingestion job (ownership bridge).

- ``sec_mdna_tone_score`` -- length-weighted VADER tone score (``pos - neg``,
  sentence-averaged; see ``text_tone.vader_tone_score``) of the MD&A (Item
  2/7, Regulation S-K) text extracted by
  ``sec_mdna_client._extract_mdna_section``. Theoretical range is
  ``[-1, 1]``, but the practical range on real MD&A prose is much narrower
  (roughly ±0.1 to ±0.3). VADER is a general-purpose, social-media-tuned
  lexicon, NOT finance-specific (Loughran-McDonald was rejected: it requires
  a paid commercial license for non-academic use).
- ``sec_mdna_text_length`` -- ``len()`` of that SAME extracted MD&A text (not
  the client's own ``full_text_length`` column, which is the whole-filing raw
  length). A filing whose section cannot be found gives neither value.

Cadence: QUARTERLY (one 10-Q/10-K per fiscal quarter). Alignment: FFILL
(state persists between filings). Point-in-time contract:
every observation is stamped with the filing's own ``acceptanceDateTime``,
the same convention ``sec_form4_job``/``sec_filings_job`` use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pyarrow as pa

import rivus.adapters.local.text_tone as text_tone
from rivus.adapters.local.period_cache_coordinator import DateColumnWindow, PeriodCacheCoordinator
from rivus.adapters.sec.constant import (
    SEC_MDNA_FETCH_FIELD_ID,
    SEC_MDNA_FIELD_NAMES,
    SEC_MDNA_TEXT_LENGTH,
    SEC_MDNA_TONE_SCORE,
)
from rivus.adapters.sec.mdna_client import SecMdnaClient
from rivus.adapters.sec.mdna_source import sec_mdna_field_definitions
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, shared_sec_edgar_client
from rivus.core.market_data.bars.sources.period_fetch_source import quarter_span
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_MDNA
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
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


# The deterministic tiebreak winner when a 10-K and 10-Q collide on the same
# accepted_at and filing_date: the annual filing is the more complete document.
_PREFERRED_FORM_TYPE = "10-K"


def _row_rank(row: dict[str, Any]) -> tuple[str, bool, int, str]:
    """Deterministic total order for rows colliding on ``accepted_at``.

    Prefer the later ``filing_date`` (newer reporting period), then a ``10-K``
    over a ``10-Q`` (the more complete annual filing), then longer extracted
    MD&A text, and finally ``accession_number`` so the winner is independent of
    input order.
    """
    return (
        row["filing_date"],
        row["form_type"] == _PREFERRED_FORM_TYPE,
        len(row["mdna_text"]),
        row["accession_number"],
    )


def _dedup_by_accepted_at(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse rows sharing an ``accepted_at`` to one deterministic winner,
    ordered strictly ascending by ``accepted_at`` (the series timestamp; EDGAR
    may accept filings out of ``filing_date`` order or re-accept multiple
    filings at the same instant).

    Filings with distinct ``accepted_at`` values — including multiple filings on
    the same ``filing_date`` — all survive at their own acceptance instants.
    """
    kept_by_accepted_at: dict[datetime, dict[str, Any]] = {}
    for row in rows:
        accepted_at = row["accepted_at"]
        current = kept_by_accepted_at.get(accepted_at)
        if current is None:
            kept_by_accepted_at[accepted_at] = row
            continue
        winner = row if _row_rank(row) > _row_rank(current) else current
        loser = current if winner is row else row
        logger.warning(
            "sec_mdna_same_accepted_at_collision",
            extra={
                "symbol": row["symbol"],
                "accepted_at": accepted_at.isoformat(),
                "kept_filing_date": winner["filing_date"],
                "kept_accession": winner["accession_number"],
                "kept_form_type": winner["form_type"],
                "dropped_filing_date": loser["filing_date"],
                "dropped_accession": loser["accession_number"],
                "dropped_form_type": loser["form_type"],
            },
        )
        kept_by_accepted_at[accepted_at] = winner
    return [kept_by_accepted_at[ts] for ts in sorted(kept_by_accepted_at)]


@dataclass(frozen=True)
class ScorableMdnaRow:
    """One deduplicated filing with extracted MD&A text ready for scoring."""

    accepted_at: datetime
    mdna_text: str


def scorable_rows(table: pa.Table) -> list[ScorableMdnaRow]:
    """One row per acceptance instant, among the filings whose MD&A section was found."""
    present = [row for row in table.to_pylist() if row["mdna_text"] is not None]
    return [
        ScorableMdnaRow(accepted_at=row["accepted_at"], mdna_text=row["mdna_text"])
        for row in _dedup_by_accepted_at(present)
    ]


def run_sec_mdna_job(
    *,
    edgar: HttpSecXbrlClient,
    mdna_client: SecMdnaClient,
    coordinator: PeriodCacheCoordinator,
    scope: FieldJobScope,
) -> None:
    """Run SEC MD&A ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``."""
    register_definitions(scope.catalog, sec_mdna_field_definitions())
    quarters = quarter_span(scope.start, scope.end)

    for instrument_id in scope.instruments:
        # The ONE narrow reclassification: the SEC symbol ledger having
        # no entry for this symbol is a vendor-coverage fact, not a failure --
        # same disposition sec_form4_job/sec_filings_job use for the same lookup.
        # The resolved CIK itself is intentionally discarded here -- this call
        # is a coverage probe only; `SecMdnaClient.fetch_period` resolves its
        # own CIK internally (its `fetch_period(symbol, period)` signature
        # takes no CIK parameter to thread one through).
        try:
            edgar.resolve_cik(instrument_id)
        except KeyError as exc:
            raise SourceCannotServeInstrumentError(
                client=CLIENT_SEC_MDNA,
                instrument_id=instrument_id,
                reason="SEC symbol ledger has no filer for this symbol",
            ) from exc

        windowed = coordinator.read_window(
            mdna_client,
            instrument_id,
            quarters,
            DateColumnWindow("filing_date", scope.start, scope.end),
        )

        rows = scorable_rows(windowed)

        # Skip rows already scored and stored on a prior run -- VADER-scoring
        # a filing's full text is expensive, and re-running this job every
        # day (BACKFILL_AND_DAILY, daily_max_window_days=120) would otherwise
        # re-score each instrument's last several filings and throw the
        # result away the moment write_field_series discards it as
        # not-strictly-newer. Filtering BEFORE scoring, not after, is what
        # avoids the wasted work. Keyed on the OLDEST of the two fields' own
        # latest timestamps (not just the tone score's) so a prior run that
        # wrote the tone score but failed before writing the length field
        # (write_availability is a network/catalog write and can raise) does
        # not permanently drop that row's length field on the next run --
        # see `oldest_of_latest_observation_timestamps`.
        already_stored = oldest_of_latest_observation_timestamps(
            scope.store, instrument_id, SEC_MDNA_FIELD_NAMES
        )
        if scope.write_mode is FieldSeriesWriteMode.APPEND_NEWER and already_stored is not None:
            rows = [row for row in rows if row.accepted_at > already_stored]

        observations_by_field: dict[str, list[FieldObservation]] = {
            name: [] for name in SEC_MDNA_FIELD_NAMES
        }
        for row in rows:
            observations_by_field[SEC_MDNA_TONE_SCORE].append(
                FieldObservation(
                    timestamp=row.accepted_at, value=text_tone.vader_tone_score(row.mdna_text)
                )
            )
            observations_by_field[SEC_MDNA_TEXT_LENGTH].append(
                FieldObservation(timestamp=row.accepted_at, value=float(len(row.mdna_text)))
            )

        for field_name in SEC_MDNA_FIELD_NAMES:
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
                    client=CLIENT_SEC_MDNA,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=SEC_MDNA_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam.

    Uses the shared EDGAR client from ``ctx.clients`` so all SEC sources share ONE throttle.
    """
    scope = windowed_job_scope("sec_mdna", request, ctx, write_mode=ctx.write_mode)
    edgar = shared_sec_edgar_client(ctx.clients)
    coordinator = PeriodCacheCoordinator.for_runtime()
    run_sec_mdna_job(
        edgar=edgar,
        mdna_client=SecMdnaClient(clients=ctx.clients),
        coordinator=coordinator,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_MDNA,
        field_names=SEC_MDNA_FIELD_NAMES,
        instruments=request.instruments,
    )
