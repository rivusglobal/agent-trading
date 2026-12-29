"""Deribit options-IV ingestion job (AS_OF / DAILY_ONLY).

Fetches Deribit's public options book summary for BTC and ETH, computes each
row's Black-Scholes delta locally (``r=0``, see ``deribit_options_client.py``),
and interpolates a 30-day/25-delta implied vol for the put and call side
independently -- writing into the SAME ``IV_25P_30D``/``IV_25C_30D`` field
names ORATS owns (equity-only). ORATS and Deribit must therefore register the
same DAILY/FFILL cadence for both names, or ``register_definitions`` raises
``ConflictingFieldDefinitionError``.

Interpolation is bilinear over the real expiries/strikes present in ONE
snapshot -- never extrapolated: a currency with no expiry bracketing 30 days,
or no strike bracket around 25-delta at either bracketing expiry, writes
nothing for that side. Each observation is stamped at Deribit's own ``usOut``
fetch-completion instant (never a nominal date), so the timestamp reproduces
exactly on a replayed fixture.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from rivus.adapters.deribit.constant import CLIENT_DERIBIT_OPTIONS, DERIBIT_OPTIONS_FETCH_FIELD_ID
from rivus.adapters.deribit.options_client import (
    DeribitOptionsClient,
    HttpDeribitOptionsClient,
    black_scholes_delta,
    parse_deribit_instrument_name,
)
from rivus.adapters.deribit.options_source import deribit_options_field_definitions
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
)

logger = logging.getLogger(__name__)

_DERIBIT_CURRENCIES: frozenset[str] = frozenset({"BTC", "ETH"})
_TARGET_DELTA = 0.25
_TARGET_DAYS_TO_EXPIRY = 30.0


@dataclass(frozen=True)
class _ParsedOption:
    days_to_expiry: int
    is_call: bool
    iv_decimal: float
    delta: float


def _strike_bracket_iv(rows: list[_ParsedOption]) -> float | None:
    """25-delta IV at one expiry, linearly interpolated between the two real
    strikes bracketing ``|delta| == 0.25`` (one ``<=``, one ``>``).
    """
    lower: _ParsedOption | None = None
    upper: _ParsedOption | None = None
    for row in rows:
        abs_delta = abs(row.delta)
        if abs_delta <= _TARGET_DELTA and (lower is None or abs_delta > abs(lower.delta)):
            lower = row
        if abs_delta > _TARGET_DELTA and (upper is None or abs_delta < abs(upper.delta)):
            upper = row
    if lower is None or upper is None:
        return None
    if lower.delta == upper.delta:
        return lower.iv_decimal
    frac = (_TARGET_DELTA - abs(lower.delta)) / (abs(upper.delta) - abs(lower.delta))
    return lower.iv_decimal + frac * (upper.iv_decimal - lower.iv_decimal)


def _interpolate_25delta_30d(rows: list[_ParsedOption]) -> float | None:
    """30-day/25-delta IV for one side (put or call), bilinearly interpolated."""
    by_expiry: dict[int, list[_ParsedOption]] = {}
    for row in rows:
        by_expiry.setdefault(row.days_to_expiry, []).append(row)

    lower_days = max((d for d in by_expiry if d <= _TARGET_DAYS_TO_EXPIRY), default=None)
    upper_days = min((d for d in by_expiry if d > _TARGET_DAYS_TO_EXPIRY), default=None)
    if lower_days is None or upper_days is None:
        return None

    lower_iv = _strike_bracket_iv(by_expiry[lower_days])
    upper_iv = _strike_bracket_iv(by_expiry[upper_days])
    if lower_iv is None or upper_iv is None:
        return None
    if lower_days == upper_days:
        return lower_iv
    frac = (_TARGET_DAYS_TO_EXPIRY - lower_days) / (upper_days - lower_days)
    return lower_iv + frac * (upper_iv - lower_iv)


def _parsed_options(fetch_time: datetime, summaries: list) -> list[_ParsedOption]:
    parsed: list[_ParsedOption] = []
    fetch_date = fetch_time.date()
    for summary in summaries:
        # A malformed instrument_name is a deterministic parse failure --
        # propagates raw, never wrapped.
        key = parse_deribit_instrument_name(summary.instrument_name)
        days_to_expiry = (key.expiry - fetch_date).days
        if days_to_expiry <= 0:
            # An already-expired listing still present in the snapshot is a
            # real vendor quirk, not a parse failure -- skip, don't raise.
            continue
        years_to_expiry = days_to_expiry / 365.0
        iv_decimal = float(summary.mark_iv_pct) / 100.0
        delta = black_scholes_delta(
            spot=float(summary.underlying_price),
            strike=float(key.strike),
            years_to_expiry=years_to_expiry,
            iv=iv_decimal,
            is_call=key.is_call,
        )
        parsed.append(
            _ParsedOption(
                days_to_expiry=days_to_expiry,
                is_call=key.is_call,
                iv_decimal=iv_decimal,
                delta=delta,
            )
        )
    return parsed


def run_deribit_options_job(
    *,
    client: DeribitOptionsClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    instruments: list[str],
) -> None:
    """Run the Deribit options-IV ingestion for ``instruments`` (BTC/ETH only).

    Registers the two IV field definitions, then for each requested currency
    fetches one book-summary snapshot, interpolates the 30-day/25-delta IV per
    side, and writes an observation (plus availability row) only for a side
    that had a real bracket -- a currency can produce one, both, or neither IV
    field, purely from whether its bracket existed. An instrument outside
    ``{"BTC", "ETH"}`` raises :class:`SourceCannotServeInstrumentError`.
    """
    register_definitions(catalog, deribit_options_field_definitions())

    for currency in instruments:
        if currency not in _DERIBIT_CURRENCIES:
            raise SourceCannotServeInstrumentError(
                client=CLIENT_DERIBIT_OPTIONS,
                instrument_id=currency,
                reason="Deribit options ingestion only covers BTC and ETH",
            )
        fetch_time, summaries = client.fetch_snapshot(currency)
        parsed = _parsed_options(fetch_time, summaries)
        logger.info(
            "deribit_options_job_fetched",
            extra={"currency": currency, "rows": len(summaries), "usable_rows": len(parsed)},
        )
        for field_name, is_call in ((IV_25P_30D, False), (IV_25C_30D, True)):
            side_rows = [row for row in parsed if row.is_call is is_call]
            interpolated = _interpolate_25delta_30d(side_rows)
            if interpolated is None:
                continue
            observations = [FieldObservation(timestamp=fetch_time, value=interpolated)]
            earliest_ts, latest_ts = write_field_series(store, currency, field_name, observations)
            write_availability(
                catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=currency,
                    client=CLIENT_DERIBIT_OPTIONS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=AvailabilityStatus.CACHED,
                    fetch_field_id=DERIBIT_OPTIONS_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    if request.as_of is None:
        raise ValueError("deribit-options ingestion requires an explicit as_of date")
    run_deribit_options_job(
        client=HttpDeribitOptionsClient(),
        store=ctx.store,
        catalog=ctx.catalog,
        instruments=list(request.instruments),
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_DERIBIT_OPTIONS,
        field_names=(IV_25P_30D, IV_25C_30D),
        instruments=request.instruments,
    )
