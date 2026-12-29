"""SEC Form 4 insider-transaction ingestion job (ownership bridge).

Only Table I ``P`` (open-market buy) and ``S`` (sale) rows count, and only when
``acquiredDisposedCode`` agrees (``P``->``A``, ``S``->``D``); mismatches are logged
and excluded. Point in time: each ``filingDate`` bucket is stamped at the latest
``acceptanceDateTime`` among its filings, so no filing is visible before EDGAR disseminated it.
``sec_form4_net_insider_notional`` is USD, positive = net buying.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime

import pandas as pd
import pyarrow as pa

from rivus.adapters.local.period_cache_coordinator import DateColumnWindow, PeriodCacheCoordinator
from rivus.adapters.sec.constant import (
    SEC_FORM4_FETCH_FIELD_ID,
    SEC_FORM4_FIELD_NAMES,
    SEC_FORM4_INSIDER_BUYER_COUNT,
    SEC_FORM4_INSIDER_SELLER_COUNT,
    SEC_FORM4_NET_INSIDER_NOTIONAL,
    SEC_FORM4_OFFICER_NOTIONAL_SHARE,
)
from rivus.adapters.sec.form4_client import SecForm4Client
from rivus.adapters.sec.form4_source import sec_form4_field_definitions
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, shared_sec_edgar_client
from rivus.core.market_data.bars.sources.period_fetch_source import quarter_span
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_FORM4
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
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


_OPEN_MARKET_BUY_CODE = "P"
_OPEN_MARKET_SALE_CODE = "S"
_ACQUIRED_CODE = "A"
_DISPOSED_CODE = "D"


class Form4DailyAggregate:
    """One filing date's derived P/S transaction aggregate.

    Not a frozen dataclass: this is an internal computation result consumed
    only within this module (never crosses a module boundary), so a plain
    attribute-holder class is proportionate.
    """

    __slots__ = ("net_insider_notional", "buyer_count", "seller_count", "officer_notional_share")

    def __init__(
        self,
        *,
        net_insider_notional: float,
        buyer_count: int,
        seller_count: int,
        officer_notional_share: float,
    ) -> None:
        self.net_insider_notional = net_insider_notional
        self.buyer_count = buyer_count
        self.seller_count = seller_count
        self.officer_notional_share = officer_notional_share


def aggregate_transactions_by_filing_date(
    table: pa.Table,
) -> dict[datetime, Form4DailyAggregate]:
    """Group P/S transaction rows by ``filing_date``, keyed by the group's latest ``accepted_at``.

    A row whose ``acquired_disposed_code`` disagrees (``P``->``A``, ``S``->``D``) is
    logged and excluded.
    """
    if table.num_rows == 0:
        return {}

    df = table.to_pandas()
    ps_only = df[df["transaction_code"].isin((_OPEN_MARKET_BUY_CODE, _OPEN_MARKET_SALE_CODE))]
    is_valid_buy = (ps_only["transaction_code"] == _OPEN_MARKET_BUY_CODE) & (
        ps_only["acquired_disposed_code"] == _ACQUIRED_CODE
    )
    is_valid_sell = (ps_only["transaction_code"] == _OPEN_MARKET_SALE_CODE) & (
        ps_only["acquired_disposed_code"] == _DISPOSED_CODE
    )
    valid = ps_only[is_valid_buy | is_valid_sell].copy()

    mismatched = ps_only[~(is_valid_buy | is_valid_sell)]
    for _, row in mismatched.iterrows():
        logger.warning(
            "sec_form4_code_disposition_mismatch",
            extra={
                "symbol": row["symbol"],
                "accession_number": row["accession_number"],
                "transaction_code": row["transaction_code"],
                "acquired_disposed_code": row["acquired_disposed_code"],
            },
        )

    if valid.empty:
        return {}

    valid["signed_notional"] = valid["notional"].where(
        valid["transaction_code"] == _OPEN_MARKET_BUY_CODE, -valid["notional"]
    )
    valid["abs_notional"] = valid["notional"].abs()
    valid["filing_date"] = pd.to_datetime(valid["filing_date"]).dt.date

    aggregates: dict[datetime, Form4DailyAggregate] = {}
    for _, group in valid.groupby("filing_date"):
        accepted_at = group["accepted_at"].max().to_pydatetime()
        buyer_count = group.loc[
            group["transaction_code"] == _OPEN_MARKET_BUY_CODE, "reporting_owner_cik"
        ].nunique()
        seller_count = group.loc[
            group["transaction_code"] == _OPEN_MARKET_SALE_CODE, "reporting_owner_cik"
        ].nunique()
        total_abs_notional = group["abs_notional"].sum()
        officer_abs_notional = group.loc[group["is_officer"], "abs_notional"].sum()
        officer_notional_share = (
            officer_abs_notional / total_abs_notional if total_abs_notional > 0 else math.nan
        )
        aggregates[accepted_at] = Form4DailyAggregate(
            net_insider_notional=float(group["signed_notional"].sum()),
            buyer_count=int(buyer_count),
            seller_count=int(seller_count),
            officer_notional_share=float(officer_notional_share),
        )
    return aggregates


def _observations_by_field(
    aggregates: dict[datetime, Form4DailyAggregate],
) -> dict[str, list[FieldObservation]]:
    """Build one FFILL observation per filing date per field, oldest-first."""
    observations: dict[str, list[FieldObservation]] = {name: [] for name in SEC_FORM4_FIELD_NAMES}
    for timestamp in sorted(aggregates):
        aggregate = aggregates[timestamp]
        observations[SEC_FORM4_NET_INSIDER_NOTIONAL].append(
            FieldObservation(timestamp=timestamp, value=aggregate.net_insider_notional)
        )
        observations[SEC_FORM4_INSIDER_BUYER_COUNT].append(
            FieldObservation(timestamp=timestamp, value=float(aggregate.buyer_count))
        )
        observations[SEC_FORM4_INSIDER_SELLER_COUNT].append(
            FieldObservation(timestamp=timestamp, value=float(aggregate.seller_count))
        )
        observations[SEC_FORM4_OFFICER_NOTIONAL_SHARE].append(
            FieldObservation(timestamp=timestamp, value=aggregate.officer_notional_share)
        )
    return observations


def run_sec_form4_job(
    *,
    edgar: HttpSecXbrlClient,
    form4_client: SecForm4Client,
    coordinator: PeriodCacheCoordinator,
    scope: FieldJobScope,
) -> None:
    """Run SEC Form 4 ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``."""
    register_definitions(scope.catalog, sec_form4_field_definitions())
    quarters = quarter_span(scope.start, scope.end)

    for instrument_id in scope.instruments:
        # The ONE narrow reclassification: the SEC symbol ledger having
        # no entry for this symbol is a vendor-coverage fact, not a failure --
        # exactly the same disposition sec_filings_job uses for the same lookup.
        try:
            edgar.resolve_cik(instrument_id)
        except KeyError as exc:
            raise SourceCannotServeInstrumentError(
                client=CLIENT_SEC_FORM4,
                instrument_id=instrument_id,
                reason="SEC symbol ledger has no filer for this symbol",
            ) from exc

        # `quarters` is never empty: `quarter_span` always includes at least
        # `start`'s own quarter (`start <= end` is the caller's contract).
        windowed = coordinator.read_window(
            form4_client,
            instrument_id,
            quarters,
            DateColumnWindow("filing_date", scope.start, scope.end),
        )
        aggregates = aggregate_transactions_by_filing_date(windowed)
        observations_by_field = _observations_by_field(aggregates)

        for field_name in SEC_FORM4_FIELD_NAMES:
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
                    client=CLIENT_SEC_FORM4,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=SEC_FORM4_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the ``IngestionSource`` runner seam.

    Uses the shared EDGAR client from ``ctx.clients`` (one throttle per run) and builds
    its own ``PeriodCacheCoordinator``.
    """
    scope = windowed_job_scope("sec_form4", request, ctx, write_mode=ctx.write_mode)
    edgar = shared_sec_edgar_client(ctx.clients)
    coordinator = PeriodCacheCoordinator.for_runtime()
    run_sec_form4_job(
        edgar=edgar,
        form4_client=SecForm4Client(clients=ctx.clients),
        coordinator=coordinator,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_FORM4,
        field_names=SEC_FORM4_FIELD_NAMES,
        instruments=request.instruments,
    )
