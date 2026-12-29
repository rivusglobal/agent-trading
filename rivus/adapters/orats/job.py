"""ORATS options-IV ingestion job (DAILY / FFILL).

Each observation is stamped at the publish date's US-market close (UTC), when the
end-of-day surface becomes knowable. Idempotent on re-run.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timezone

from rivus.adapters.orats.client import HttpOratsClient, OratsClient
from rivus.adapters.orats.constant import (
    CLIENT_ORATS,
    IV_ATM_30D,
    IV_ATM_60D,
    IV_BUTTERFLY_30D,
    ORATS_FETCH_FIELD_ID,
    ORATS_IV_FIELD_NAMES,
)
from rivus.adapters.orats.source import orats_field_definitions
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.field.filing_observations import observations_for_field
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

logger = logging.getLogger(__name__)

# The end-of-day US-market-close instant (UTC) an ORATS EOD surface for a trade
# date becomes available at. 20:00 UTC ~= 16:00 US/Eastern regular close; the
# surface is available at or after this instant, so it is a sound (conservative)
# availability stamp for point-in-time correctness.
_ORATS_PUBLISH_TIME_UTC = time(20, 0)


# Maps each IV field name to the OratsIvRecord attribute that carries its value.
_ORATS_FIELD_TO_RECORD_ATTR: dict[str, str] = {
    IV_25P_30D: "iv_25p_30d",
    IV_25C_30D: "iv_25c_30d",
    IV_ATM_30D: "iv_atm_30d",
    IV_ATM_60D: "iv_atm_60d",
    IV_BUTTERFLY_30D: "iv_butterfly_30d",
}


def _publish_timestamp(publish_date: date) -> datetime:
    return datetime.combine(publish_date, _ORATS_PUBLISH_TIME_UTC, tzinfo=timezone.utc)


def run_orats_job(
    *,
    client: OratsClient,
    scope: FieldJobScope,
) -> None:
    """Run the ORATS IV ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``."""
    register_definitions(scope.catalog, orats_field_definitions())

    for instrument_id in scope.instruments:
        records = client.fetch_iv_history(instrument_id, scope.start, scope.end)
        records = sorted(records, key=lambda r: r.publish_date)
        logger.info(
            "orats_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "records": len(records),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        for field_name in ORATS_IV_FIELD_NAMES:
            observations = observations_for_field(
                records,
                attr=_ORATS_FIELD_TO_RECORD_ATTR[field_name],
                timestamp_of=lambda record: _publish_timestamp(record.publish_date),
            )
            earliest_ts, latest_ts = write_field_series(
                scope.store, instrument_id, field_name, observations, scope.write_mode
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_ORATS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=AvailabilityStatus.CACHED,
                    fetch_field_id=ORATS_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("orats", request, ctx, write_mode=ctx.write_mode)
    run_orats_job(client=HttpOratsClient(), scope=scope)
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ORATS,
        field_names=ORATS_IV_FIELD_NAMES,
        instruments=request.instruments,
    )
