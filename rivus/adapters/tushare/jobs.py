"""FieldStore ingestion jobs for the four Tushare Pro A-share non-OHLCV families."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Final

from rivus.adapters.tushare.client import (
    DailyBasicRecord,
    HkHoldRecord,
    MarginDetailRecord,
    TushareSource,
    hk_hold_availability_timestamp,
    is_ashare_etf_code,
    last_session_date,
    next_session_preopen_timestamp,
    post_close_timestamp,
    shared_tushare_client,
    to_tushare_ts_code,
)
from rivus.adapters.tushare.constant import (
    ASHARE_CSRC_SECTOR,
    ASHARE_FLOAT_MARKET_CAP,
    ASHARE_FLOAT_SHARES,
    ASHARE_INDUSTRY_CODE,
    ASHARE_MARGIN_BALANCE,
    ASHARE_MARGIN_BUY,
    ASHARE_NORTHBOUND_HOLD_RATIO,
    ASHARE_NORTHBOUND_HOLD_SHARES,
    ASHARE_PB,
    ASHARE_PE_TTM,
    ASHARE_SHORT_BALANCE,
    ASHARE_SHORT_VOLUME,
    ASHARE_TURNOVER_RATE_F,
    DAILY_BASIC_FIELD_NAMES,
    HK_HOLD_FIELD_NAMES,
    HK_HOLD_QUARTERLY_CUTOVER_DATE,
    MARGIN_DETAIL_FIELD_NAMES,
    STOCK_BASIC_FIELD_NAMES,
    classify_tushare_industry,
)
from rivus.adapters.tushare.sources import (
    daily_basic_field_definitions,
    hk_hold_field_definitions,
    margin_detail_field_definitions,
    stock_basic_field_definitions,
)
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    record_checked_through,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_TUSHARE_DAILY_BASIC,
    CLIENT_TUSHARE_HK_HOLD,
    CLIENT_TUSHARE_MARGIN_DETAIL,
    CLIENT_TUSHARE_STOCK_BASIC,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    assert_strictly_increasing,
    read_full_series,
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

_QUARTER_END_MONTH_DAYS: Final[tuple[tuple[int, int], ...]] = (
    (3, 31),
    (6, 30),
    (9, 30),
    (12, 31),
)

_DAILY_BASIC_FETCH_IDS: Final[dict[str, str]] = {
    ASHARE_FLOAT_MARKET_CAP: "daily_basic.circ_mv",
    ASHARE_FLOAT_SHARES: "daily_basic.float_share",
    ASHARE_TURNOVER_RATE_F: "daily_basic.turnover_rate_f",
    ASHARE_PE_TTM: "daily_basic.pe_ttm",
    ASHARE_PB: "daily_basic.pb",
}

# Valuation multiples whose denominator turns non-positive on loss-making (pe_ttm) or
# negative-equity (pb) trading days: Tushare returns None on those rows, so we emit an
# explicit NaN observation at trade_date 08:00 UTC to break FFILL without phantom carry.
_DAILY_BASIC_NAN_BREAK_FIELDS: Final[frozenset[str]] = frozenset({ASHARE_PE_TTM, ASHARE_PB})

_MARGIN_DETAIL_FETCH_IDS: Final[dict[str, str]] = {
    ASHARE_MARGIN_BALANCE: "margin_detail.rzye",
    ASHARE_MARGIN_BUY: "margin_detail.rzmre",
    ASHARE_SHORT_BALANCE: "margin_detail.rqye",
    ASHARE_SHORT_VOLUME: "margin_detail.rqyl",
}

_STOCK_BASIC_FETCH_IDS: Final[dict[str, str]] = {
    ASHARE_CSRC_SECTOR: "stock_basic.industry:csrc_sector",
    ASHARE_INDUSTRY_CODE: "stock_basic.industry:code",
}

_HK_HOLD_FETCH_IDS: Final[dict[str, str]] = {
    ASHARE_NORTHBOUND_HOLD_RATIO: "hk_hold.ratio",
    ASHARE_NORTHBOUND_HOLD_SHARES: "hk_hold.vol",
}


def _resolve_stock_instrument(client_id: str, instrument_id: str) -> tuple[str, str]:
    try:
        canonical_id, ts_code = to_tushare_ts_code(instrument_id)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(client_id, instrument_id, str(exc)) from exc
    if is_ashare_etf_code(canonical_id):
        raise SourceCannotServeInstrumentError(
            client_id,
            instrument_id,
            f"A-share ETF {ts_code!r} is not served by equity table {client_id!r}",
        )
    return canonical_id, ts_code


def _log_dry_run(
    client_id: str,
    instrument_id: str,
    series_by_field: dict[str, list[FieldObservation]],
    scope: FieldJobScope,
    events: list[dict[str, object]] | None,
) -> None:
    for field_name, observations in series_by_field.items():
        assert_strictly_increasing(instrument_id, field_name, observations)
    counts = {field: len(obs) for field, obs in series_by_field.items()}
    total = sum(counts.values())
    logger.info(
        "tushare_dry_run client=%s instrument=%s start=%s end=%s total_observations=%d counts=%s",
        client_id,
        instrument_id,
        scope.start.isoformat(),
        scope.end.isoformat(),
        total,
        counts,
        extra={
            "client": client_id,
            "instrument_id": instrument_id,
            "start": scope.start.isoformat(),
            "end": scope.end.isoformat(),
            "counts": counts,
        },
    )
    if events is not None:
        events.append(
            {
                "event": "tushare_dry_run",
                "client": client_id,
                "instrument_id": instrument_id,
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
                "total_observations": total,
                "counts": counts,
            }
        )


@dataclass(frozen=True)
class _FamilyWriteSpec:
    client_id: str
    field_names: tuple[str, ...]
    fetch_ids: dict[str, str]


@dataclass(frozen=True)
class _SourceDispatchSpec:
    client_id: str
    source_label: str
    field_names: tuple[str, ...]
    job_fn: Callable[..., None]


_DAILY_BASIC_SPEC: Final = _FamilyWriteSpec(
    CLIENT_TUSHARE_DAILY_BASIC, DAILY_BASIC_FIELD_NAMES, _DAILY_BASIC_FETCH_IDS
)
_MARGIN_DETAIL_SPEC: Final = _FamilyWriteSpec(
    CLIENT_TUSHARE_MARGIN_DETAIL, MARGIN_DETAIL_FIELD_NAMES, _MARGIN_DETAIL_FETCH_IDS
)
_STOCK_BASIC_SPEC: Final = _FamilyWriteSpec(
    CLIENT_TUSHARE_STOCK_BASIC, STOCK_BASIC_FIELD_NAMES, _STOCK_BASIC_FETCH_IDS
)
_HK_HOLD_SPEC: Final = _FamilyWriteSpec(
    CLIENT_TUSHARE_HK_HOLD, HK_HOLD_FIELD_NAMES, _HK_HOLD_FETCH_IDS
)


def _last_session_in_window(start: date, end: date) -> date | None:
    if end < start:
        return None
    session_day = last_session_date(end)
    return session_day if session_day >= start else None


def _latest_in_window_day(days: Iterable[date], start: date, end: date) -> date | None:
    return max((day for day in days if start <= day <= end), default=None)


def _checked_through_day(
    scope_start: date,
    scope_end: date,
    latest_fetched_day: date | None,
    *,
    t_plus_one_preopen: bool = False,
    now: datetime | None = None,
) -> date | None:
    current = datetime.now(timezone.utc) if now is None else now
    today = current.date()
    completed_ceiling = (
        today if current >= post_close_timestamp(today) else today - timedelta(days=1)
    )
    bounded_end = min(scope_end, completed_ceiling)
    requested_bday = _last_session_in_window(scope_start, bounded_end)
    if (
        t_plus_one_preopen
        and requested_bday is not None
        and next_session_preopen_timestamp(requested_bday) > current
    ):
        requested_bday = _last_session_in_window(scope_start, requested_bday - timedelta(days=1))
    clamped_fetched = (
        min(latest_fetched_day, scope_end, today) if latest_fetched_day is not None else None
    )
    if requested_bday is None:
        return clamped_fetched
    if clamped_fetched is None:
        return requested_bday
    return max(requested_bday, clamped_fetched)


def _stamp_checked_through(
    spec: _FamilyWriteSpec,
    canonical_id: str,
    scope: FieldJobScope,
    checked_through: date | None,
) -> None:
    if checked_through is not None and scope.write_mode is not FieldSeriesWriteMode.PREPEND_OLDER:
        record_checked_through(
            scope.catalog,
            field_names=spec.field_names,
            client=spec.client_id,
            instrument_id=canonical_id,
            through=checked_through,
        )


def _write_fields_and_availability(
    spec: _FamilyWriteSpec,
    canonical_id: str,
    series_by_field: dict[str, list[FieldObservation]],
    scope: FieldJobScope,
    *,
    skip_unavailable_when_empty: bool = False,
) -> None:
    for field_name in spec.field_names:
        observations = series_by_field[field_name]
        earliest_ts, latest_ts = write_field_series(
            scope.store,
            canonical_id,
            field_name,
            observations,
            scope.write_mode,
        )
        if latest_ts is None and skip_unavailable_when_empty:
            continue
        write_availability(
            scope.catalog,
            AvailabilityWrite(
                field_name=field_name,
                instrument_id=canonical_id,
                client=spec.client_id,
                earliest_obs=earliest_ts.date() if earliest_ts else None,
                latest_obs=latest_ts.date() if latest_ts else None,
                status=(
                    AvailabilityStatus.UNAVAILABLE
                    if latest_ts is None
                    else AvailabilityStatus.CACHED
                ),
                fetch_field_id=spec.fetch_ids[field_name],
            ),
        )


def _daily_basic_observations(
    records: list[DailyBasicRecord], start: date, end: date
) -> dict[str, list[FieldObservation]]:
    out: dict[str, list[FieldObservation]] = {name: [] for name in DAILY_BASIC_FIELD_NAMES}
    for record in records:
        if not (start <= record.trade_date <= end):
            continue
        ts = post_close_timestamp(record.trade_date)
        pairs = (
            (ASHARE_FLOAT_MARKET_CAP, record.float_market_cap_cny),
            (ASHARE_FLOAT_SHARES, record.float_shares),
            (ASHARE_TURNOVER_RATE_F, record.turnover_rate_f),
            (ASHARE_PE_TTM, record.pe_ttm),
            (ASHARE_PB, record.pb),
        )
        for field_name, value in pairs:
            if value is not None:
                out[field_name].append(FieldObservation(timestamp=ts, value=value))
            elif field_name in _DAILY_BASIC_NAN_BREAK_FIELDS:
                out[field_name].append(FieldObservation(timestamp=ts, value=math.nan))
    return out


def run_tushare_daily_basic_job(
    *,
    client: TushareSource,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
) -> None:
    """Ingest Tushare ``daily_basic`` fields (post-close 08:00 UTC) over ``scope``."""
    if not dry_run:
        register_definitions(scope.catalog, daily_basic_field_definitions())
    for instrument_id in scope.instruments:
        canonical_id, ts_code = _resolve_stock_instrument(CLIENT_TUSHARE_DAILY_BASIC, instrument_id)
        records = client.fetch_daily_basic(ts_code, scope.start, scope.end)
        series_by_field = _daily_basic_observations(records, scope.start, scope.end)
        if dry_run:
            _log_dry_run(CLIENT_TUSHARE_DAILY_BASIC, canonical_id, series_by_field, scope, events)
            continue
        latest_day = _latest_in_window_day((r.trade_date for r in records), scope.start, scope.end)
        _write_fields_and_availability(_DAILY_BASIC_SPEC, canonical_id, series_by_field, scope)
        _stamp_checked_through(
            _DAILY_BASIC_SPEC,
            canonical_id,
            scope,
            _checked_through_day(scope.start, scope.end, latest_day),
        )


def _margin_detail_observations(
    records: list[MarginDetailRecord], start: date, end: date
) -> dict[str, list[FieldObservation]]:
    out: dict[str, list[FieldObservation]] = {name: [] for name in MARGIN_DETAIL_FIELD_NAMES}
    for record in records:
        if not (start <= record.trade_date <= end):
            continue
        ts = next_session_preopen_timestamp(record.trade_date)
        pairs = (
            (ASHARE_MARGIN_BALANCE, record.margin_balance_cny),
            (ASHARE_MARGIN_BUY, record.margin_buy_cny),
            (ASHARE_SHORT_BALANCE, record.short_balance_cny),
            (ASHARE_SHORT_VOLUME, record.short_volume_shares),
        )
        for field_name, value in pairs:
            if value is not None:
                out[field_name].append(FieldObservation(timestamp=ts, value=value))
    return out


def run_tushare_margin_detail_job(
    *,
    client: TushareSource,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
) -> None:
    """Ingest Tushare ``margin_detail`` fields (T+1 pre-open 00:30 UTC) over ``scope``."""
    if not dry_run:
        register_definitions(scope.catalog, margin_detail_field_definitions())
    # ``margin_detail`` stamps trade_date T at T+1 00:30 UTC, so DAILY mode's ``scope.start``
    # (``latest_obs + 1 day``) is T+2 and would skip trade_date T+1 unless widened back one
    # XSHG session; ``APPEND_NEWER`` idempotently skips any already-stored timestamp.
    fetch_start = (
        last_session_date(scope.start - timedelta(days=1))
        if scope.write_mode is FieldSeriesWriteMode.APPEND_NEWER
        else scope.start
    )
    for instrument_id in scope.instruments:
        canonical_id, ts_code = _resolve_stock_instrument(
            CLIENT_TUSHARE_MARGIN_DETAIL, instrument_id
        )
        records = client.fetch_margin_detail(ts_code, fetch_start, scope.end)
        series_by_field = _margin_detail_observations(records, fetch_start, scope.end)
        if dry_run:
            _log_dry_run(CLIENT_TUSHARE_MARGIN_DETAIL, canonical_id, series_by_field, scope, events)
            continue
        latest_day = _latest_in_window_day((r.trade_date for r in records), fetch_start, scope.end)
        _write_fields_and_availability(_MARGIN_DETAIL_SPEC, canonical_id, series_by_field, scope)
        _stamp_checked_through(
            _MARGIN_DETAIL_SPEC,
            canonical_id,
            scope,
            _checked_through_day(fetch_start, scope.end, latest_day, t_plus_one_preopen=True),
        )


def _quarterly_effective_dates(start: date, end: date) -> list[date]:
    if end < start:
        return []
    days: set[date] = {start, end}
    for year in range(start.year, end.year + 1):
        for month, day in _QUARTER_END_MONTH_DAYS:
            candidate = date(year, month, day)
            if start < candidate < end:
                days.add(candidate)
    return sorted(days)


def run_tushare_stock_basic_job(
    *,
    client: TushareSource,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
) -> None:
    """Ingest Tushare ``stock_basic`` numeric CSRC sector & industry codes over ``scope``."""
    if not dry_run:
        register_definitions(scope.catalog, stock_basic_field_definitions())
    catalog_by_ts_code = client.fetch_stock_basic_catalog()
    for instrument_id in scope.instruments:
        canonical_id, ts_code = _resolve_stock_instrument(CLIENT_TUSHARE_STOCK_BASIC, instrument_id)
        record = catalog_by_ts_code.get(ts_code)
        if record is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_TUSHARE_STOCK_BASIC,
                instrument_id,
                f"ts_code {ts_code!r} is absent from Tushare stock_basic",
            )
        classification = classify_tushare_industry(record.industry)
        if classification is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_TUSHARE_STOCK_BASIC,
                instrument_id,
                f"Tushare stock_basic has no industry classification for {ts_code!r}",
            )
        if not classification.is_mapped:
            logger.warning(
                "tushare_stock_basic_unmapped_industry",
                extra={
                    "instrument_id": canonical_id,
                    "ts_code": ts_code,
                    "industry": record.industry,
                    "assigned_code": classification.industry_code,
                },
            )
        effective_start = max(scope.start, record.list_date) if record.list_date else scope.start
        effective_end = min(scope.end, record.delist_date) if record.delist_date else scope.end
        effective_days = _quarterly_effective_dates(effective_start, effective_end)
        series_by_field: dict[str, list[FieldObservation]] = {
            ASHARE_INDUSTRY_CODE: [
                FieldObservation(
                    timestamp=post_close_timestamp(day),
                    value=float(classification.industry_code),
                )
                for day in effective_days
            ],
            ASHARE_CSRC_SECTOR: (
                [
                    FieldObservation(
                        timestamp=post_close_timestamp(day),
                        value=float(classification.csrc_sector),
                    )
                    for day in effective_days
                ]
                if classification.csrc_sector is not None
                else []
            ),
        }
        if dry_run:
            _log_dry_run(CLIENT_TUSHARE_STOCK_BASIC, canonical_id, series_by_field, scope, events)
            continue
        _write_fields_and_availability(
            _STOCK_BASIC_SPEC,
            canonical_id,
            series_by_field,
            scope,
            skip_unavailable_when_empty=bool(effective_days and classification.csrc_sector is None),
        )
        _stamp_checked_through(
            _STOCK_BASIC_SPEC,
            canonical_id,
            scope,
            _checked_through_day(
                scope.start, scope.end, effective_days[-1] if effective_days else None
            ),
        )


def _hk_hold_observations(
    records: list[HkHoldRecord], start: date, end: date
) -> dict[str, list[FieldObservation]]:
    by_field_ts: dict[str, dict[datetime, tuple[date, float]]] = {
        name: {} for name in HK_HOLD_FIELD_NAMES
    }
    for record in records:
        if not (start <= record.trade_date <= end):
            continue
        ts = hk_hold_availability_timestamp(record.trade_date)
        pairs = (
            (ASHARE_NORTHBOUND_HOLD_RATIO, record.hold_ratio),
            (ASHARE_NORTHBOUND_HOLD_SHARES, record.hold_shares),
        )
        for field_name, value in pairs:
            if value is None:
                continue
            existing = by_field_ts[field_name].get(ts)
            if existing is None or record.trade_date >= existing[0]:
                by_field_ts[field_name][ts] = (record.trade_date, value)
    return {
        field_name: [
            FieldObservation(timestamp=ts, value=by_field_ts[field_name][ts][1])
            for ts in sorted(by_field_ts[field_name])
        ]
        for field_name in HK_HOLD_FIELD_NAMES
    }


def run_tushare_hk_hold_job(
    *,
    client: TushareSource,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
) -> None:
    """Ingest Tushare ``hk_hold`` northbound flow (T+1 pre-open 00:30 UTC) over ``scope``.

    Northbound disclosures are daily before ``HK_HOLD_QUARTERLY_CUTOVER_DATE`` and quarterly
    from that date onward; an empty quarterly-era window never fails and never overwrites an
    existing series with ``UNAVAILABLE``.
    """
    if not dry_run:
        register_definitions(scope.catalog, hk_hold_field_definitions())
    post_cutover_only_window = scope.start >= HK_HOLD_QUARTERLY_CUTOVER_DATE
    for instrument_id in scope.instruments:
        canonical_id, ts_code = _resolve_stock_instrument(CLIENT_TUSHARE_HK_HOLD, instrument_id)
        records = client.fetch_hk_hold(ts_code, scope.start, scope.end)
        series_by_field = _hk_hold_observations(records, scope.start, scope.end)
        if dry_run:
            _log_dry_run(CLIENT_TUSHARE_HK_HOLD, canonical_id, series_by_field, scope, events)
            continue
        has_existing = any(
            read_full_series(scope.store, canonical_id, name) for name in HK_HOLD_FIELD_NAMES
        )
        latest_day = _latest_in_window_day((r.trade_date for r in records), scope.start, scope.end)
        _write_fields_and_availability(
            _HK_HOLD_SPEC,
            canonical_id,
            series_by_field,
            scope,
            skip_unavailable_when_empty=post_cutover_only_window or has_existing,
        )
        _stamp_checked_through(
            _HK_HOLD_SPEC,
            canonical_id,
            scope,
            _checked_through_day(scope.start, scope.end, latest_day),
        )


def _run_tushare_source(
    dispatch: _SourceDispatchSpec,
    request: IngestionRequest,
    ctx: IngestionContext,
) -> IngestionOutcome:
    scope = windowed_job_scope(dispatch.source_label, request, ctx, write_mode=ctx.write_mode)
    client = shared_tushare_client(ctx.clients)
    dispatch.job_fn(client=client, scope=scope, dry_run=ctx.dry_run, events=ctx.events)
    if ctx.dry_run:
        return IngestionOutcome(
            client=dispatch.client_id,
            field_names=dispatch.field_names,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=dispatch.client_id,
        field_names=dispatch.field_names,
        instruments=request.instruments,
    )


def run_daily_basic_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return _run_tushare_source(
        _SourceDispatchSpec(
            CLIENT_TUSHARE_DAILY_BASIC,
            "tushare daily_basic",
            DAILY_BASIC_FIELD_NAMES,
            run_tushare_daily_basic_job,
        ),
        request,
        ctx,
    )


def run_margin_detail_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return _run_tushare_source(
        _SourceDispatchSpec(
            CLIENT_TUSHARE_MARGIN_DETAIL,
            "tushare margin_detail",
            MARGIN_DETAIL_FIELD_NAMES,
            run_tushare_margin_detail_job,
        ),
        request,
        ctx,
    )


def run_stock_basic_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return _run_tushare_source(
        _SourceDispatchSpec(
            CLIENT_TUSHARE_STOCK_BASIC,
            "tushare stock_basic",
            STOCK_BASIC_FIELD_NAMES,
            run_tushare_stock_basic_job,
        ),
        request,
        ctx,
    )


def run_hk_hold_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return _run_tushare_source(
        _SourceDispatchSpec(
            CLIENT_TUSHARE_HK_HOLD,
            "tushare hk_hold",
            HK_HOLD_FIELD_NAMES,
            run_tushare_hk_hold_job,
        ),
        request,
        ctx,
    )
