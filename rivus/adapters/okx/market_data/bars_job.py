"""OKX 1h perp BAR ingestion hosted in the ingestion framework.

Bars are core price data in the bar cold store (``bar/consolidated/``), not external fields, so
this source declares NO ``field_definitions``: nothing is written to the ``FieldStore`` or the
field catalog. What the framework still provides is the schedule (the one daily cron, family
``MARKET_DERIVED``), the per-entry isolation and failure accounting, the time-fair run budget and
the manual CLI (``cli ingest --source okx-bars --instruments BTC --start ... --end ...``). The
work itself is :mod:`rivus.adapters.okx.bar_range_backfill`'s insert-if-absent engine.

Scope: crypto instruments carrying a catalog ingest mark at 1h, plus every listed OKX
tokenized equity and commodity perp (no ingest mark required). The source declares that
dimension in its :class:`CatalogCoverage`, so the framework plans exactly the admitted set; the
job re-reads the catalog so an explicit ``--instruments`` request cannot bypass it (unadmitted
ids are skipped and logged; with nothing admitted an explicit request raises and a planned one is
empty). A marked crypto coin without a measured base-unit cutover is
refused by the engine's request validation, naming it, because a new instrument's first shard
written by the tail would later receive older months from the compute-job head top-up and the two
writers must agree on the volume unit. Stock and commodity perps without a cutover row are
written in base units from inception while keeping the overlap unit check.

Tail: with no availability rows every planned instrument is a zero-coverage seed each day, so the
window is ``[today - seed_lookback_days, today]``; stock and commodity perps missing their
listing-month head automatically widen to ``listing_date``. The engine fills EVERY missing hour
in the window, which is the gap detection. The window is clipped to ``now - 24h`` (the cold store
never persists newer bars; the compute-job path covers them). Gaps older than the window for
crypto are the explicit-range job's work, not the tail's.

``schedule=BACKFILL_AND_DAILY``: the one daily cron runs it over the admitted instruments,
provided the run's asset-class allowlist includes the relevant classes. Zero admitted instruments
is a skipped run, not a failure. ``okx_bar_columns`` stays ``MANUAL_ONLY``.
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime

import pandas as pd

from rivus.adapters.okx.bar_range_backfill import constant as bar_c
from rivus.adapters.okx.bar_range_backfill import wiring
from rivus.adapters.okx.bar_range_backfill.candle import OkxHttpCandleSource
from rivus.adapters.okx.bar_range_backfill.request import Mode, RangeBackfillRequest
from rivus.adapters.okx.bar_range_backfill.run import (
    ExitCode,
    MonthReport,
    MonthStatus,
    RunManifest,
    shard_key,
)
from rivus.adapters.okx.bar_range_backfill.run import run as run_bar_range
from rivus.adapters.okx.bar_range_backfill.shards import month_keys
from rivus.adapters.okx.bar_range_backfill.types import RunPorts
from rivus.adapters.okx.catalog_seed import (
    OKX_ALIAS_SUFFIX,
    load_okx_tokenized_equity_seed,
    okx_catalog_symbol,
    okx_spot_fetch_id_for_symbol,
)
from rivus.adapters.okx.market_data.bar_columns_source import CLIENT_VENUE_BAR_COLUMNS
from rivus.adapters.okx.market_data.bars_ports import OkxBarsPorts
from rivus.adapters.okx.market_data.bars_source import (
    CLIENT_VENUE_BARS,
    OKX_BARS_COVERAGE,
    OKX_BARS_UNMARKED_ASSET_CLASSES,
    VENUE_BARS_MARK_FREQUENCY,
)
from rivus.adapters.okx.volume_units import OKX_INST_TYPE_SPOT, OKX_INST_TYPE_SWAP
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    resolve_admitted_ids,
)
from rivus.core.market_data.fields.ingestion.errors import (
    BarBackfillError,
    SourceCannotServeInstrumentError,
    UnmarkedInstrumentsError,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)


@dataclass(frozen=True)
class OkxBarsRunContext:
    now: datetime
    dry_run: bool
    events: list[dict[str, object]]


logger = logging.getLogger(__name__)

# Per instrument per run: 30 days of 1h bars = 720 = 8 pages of 100; 20 leaves 12 for retries.
OKX_BARS_MAX_REQUESTS_PER_ENTRY = 20
# Retry headroom on top of a long (from-listing) range's page count.
_OKX_BARS_MIN_RETRY_HEADROOM = 12


def _request_budget(start: datetime, end: datetime, frequency: str, count: int) -> int:
    """Page budget for ``count`` instruments over ``[start, end)`` with retry headroom."""
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    bars = max(1, math.ceil((end - start) / delta))
    pages = math.ceil(bars / bar_c.PAGE_LIMIT)
    headroom = max(_OKX_BARS_MIN_RETRY_HEADROOM, pages // 4)
    return max(OKX_BARS_MAX_REQUESTS_PER_ENTRY, pages + headroom) * max(1, count)


def _earliest_stored_bar(
    ports: OkxBarsPorts, fetch_id: str, listing_date: date, now: datetime
) -> datetime | None:
    """The first stored 1h bar in the listing month's shards, or ``listing_date``'s midnight when
    the coverage ledger already proves the first day; ``None`` when those shards hold nothing."""
    listing_start = datetime.combine(listing_date, dtime.min, tzinfo=timezone.utc)
    first_day_end = listing_start + timedelta(days=1)
    frequency = bar_c.SUPPORTED_FREQUENCY
    if ports.head_covered is not None and ports.head_covered(
        fetch_id, frequency, listing_start, first_day_end, now
    ):
        return listing_start
    months = month_keys(listing_start, first_day_end + bar_c.BAR_DELTA)
    years = sorted({month[:4] for month in months})
    stamps: list[datetime] = []
    for key in (*months, *(f"{year}_Y" for year in years)):
        path = shard_key(fetch_id, frequency, key)
        if not ports.backend.exists(path):
            continue
        data = io.BytesIO(ports.backend.read_bytes(path))
        column = pd.read_feather(data, columns=[bar_c.COL_TIMESTAMP])
        stored = pd.to_datetime(column[bar_c.COL_TIMESTAMP], utc=True)
        stored = stored[stored >= pd.Timestamp(listing_start)]
        if not stored.empty:
            stamps.append(stored.min().to_pydatetime())
    return min(stamps, default=None)


def _start_for(
    instrument: CanonicalInstrument,
    fetch_id: str,
    window: tuple[datetime, datetime],
    ports: OkxBarsPorts,
    now: datetime,
) -> datetime | None:
    """Where one instrument's fill starts: the window, widened or narrowed to the listing for a
    stock or commodity perp; ``None`` when it listed at or after the window's end."""
    window_start, window_end = window
    if (
        instrument.asset_class not in OKX_BARS_UNMARKED_ASSET_CLASSES
        or instrument.listing_date is None
    ):
        return window_start
    listing_start = datetime.combine(instrument.listing_date, dtime.min, tzinfo=timezone.utc)
    if listing_start >= window_end:
        return None
    if listing_start >= window_start:
        return listing_start
    earliest = _earliest_stored_bar(ports, fetch_id, instrument.listing_date, now)
    if earliest is None or earliest > listing_start + timedelta(days=1):
        return listing_start
    return window_start


_OKX_PERP_PREFIX = "okx_perp:"
_OKX_SPOT_PREFIX = "okx_spot:"
_PREFIX_BY_INST_TYPE: dict[str, str] = {
    OKX_INST_TYPE_SPOT: "okx_spot",
    OKX_INST_TYPE_SWAP: "okx_perp",
}
_TOKENIZED_EQUITY_FETCH_IDS: ProcessCache[str, dict[str, str]] = ProcessCache(
    "rivus.adapters.okx.market_data.bars_job.tokenized_equity_fetch_ids"
)
_TOKENIZED_CACHE_KEY = "tokenized_equities"


def _tokenized_equity_fetch_ids() -> dict[str, str]:
    if _TOKENIZED_CACHE_KEY not in _TOKENIZED_EQUITY_FETCH_IDS:
        _TOKENIZED_EQUITY_FETCH_IDS[_TOKENIZED_CACHE_KEY] = {
            okx_catalog_symbol(entry.symbol): (
                f"{_PREFIX_BY_INST_TYPE[entry.inst_type]}:{entry.inst_id}"
            )
            for entry in load_okx_tokenized_equity_seed()
        }
    return _TOKENIZED_EQUITY_FETCH_IDS[_TOKENIZED_CACHE_KEY]


def instrument_id_for(bare_symbol: str) -> str:
    """Resolve a catalog symbol (crypto spot ``-SPOT``, ``-OKX`` alias, or tokenized equity) to
    its OKX fetch instrument id."""
    crypto_spot = okx_spot_fetch_id_for_symbol(bare_symbol)
    if crypto_spot is not None:
        return crypto_spot
    tokenized = _tokenized_equity_fetch_ids().get(bare_symbol)
    if tokenized is not None:
        return tokenized
    coin = bare_symbol.removesuffix(OKX_ALIAS_SUFFIX)
    return f"{_OKX_PERP_PREFIX}{coin}-USDT-SWAP"


def run_okx_bars(
    mode: Mode,
    request: IngestionRequest,
    *,
    ports: OkxBarsPorts,
    context: OkxBarsRunContext,
) -> IngestionOutcome:
    """Run the bar engine for the allowed instruments of ``request`` over its date window.

    Appends the month events of :func:`_month_events` to ``events`` (the run summary's, since the
    Batch task's stdout is not in Log Analytics) before it raises on an aborted month.

    Scope is re-resolved here, not only by the planner, because the CLI's explicit
    ``--instruments`` skips planning: marks must still name listed catalog rows
    (:func:`resolve_admitted_ids` skips and reports a stale mark and raises when too many are stale,
    before any vendor call; zero marks yields only the unmarked OKX stock/commodity perps). A
    request whose ids are all unadmitted raises; a partly admitted one fetches the admitted ids
    and reports the rest.
    """
    if request.window is None:
        raise ValueError("okx bars ingestion requires an explicit window")
    source_factory, backend, claim, snapshot = (
        ports.source_factory,
        ports.backend,
        ports.claim,
        ports.snapshot,
    )
    now, dry_run, events = context.now, context.dry_run, context.events
    client = CLIENT_VENUE_BARS if mode is Mode.FILL_MISSING else CLIENT_VENUE_BAR_COLUMNS
    scope = resolve_admitted_ids(client, OKX_BARS_COVERAGE, snapshot, now.date())
    marked = scope.admitted
    if scope.stale:
        events.append(
            {
                "event": "okx_bars_skipped_stale_marks",
                "marks": [
                    {"instrument_id": m.instrument_id, "mark_age_days": m.age_days}
                    for m in scope.stale
                ],
            }
        )
    allowed = tuple(i for i in request.instruments if i in marked)
    skipped = tuple(i for i in request.instruments if i not in marked)
    if request.instruments and not allowed:
        raise UnmarkedInstrumentsError(
            f"{client}: none of {list(skipped)} carries a "
            f"{VENUE_BARS_MARK_FREQUENCY.value} ingest mark"
        )
    if skipped:
        logger.info(
            "okx_bars_skip_unmarked_symbols",
            extra={"client": client, "instrument_ids": list(skipped)},
        )
        events.append({"event": "okx_bars_skipped_unmarked", "instrument_ids": list(skipped)})
    instruments_by_id = {
        inst.instrument_id: inst
        for asset_class in OKX_BARS_COVERAGE.asset_classes
        for inst in snapshot.instruments_for(asset_class)
    }
    resolved = [(symbol, instrument_id_for(symbol)) for symbol in allowed]
    first_day, last_day = request.window
    start = datetime.combine(first_day, dtime.min, tzinfo=timezone.utc)
    horizon = (now - bar_c.IMMUTABILITY_LAG).replace(minute=0, second=0, microsecond=0)
    end = min(
        datetime.combine(last_day, dtime.min, tzinfo=timezone.utc) + timedelta(days=1), horizon
    )
    if not resolved or start >= end:
        return _outcome(client, (), 0)

    def _run_frequency(
        frequency: str, from_start: datetime, pairs: list[tuple[str, str]], tag: str
    ) -> RunManifest:
        target_ids = tuple(fetch_id for _, fetch_id in pairs)
        budget = _request_budget(from_start, end, frequency, len(target_ids))
        bar_request = RangeBackfillRequest(
            venue=bar_c.VENUE_OKX,
            instruments=target_ids,
            frequency=frequency,
            start=from_start,
            end=end,
            mode=mode,
            dry_run=dry_run,
            max_requests=budget,
            base_unit_from_inception_instruments=frozenset(
                fetch_id
                for symbol, fetch_id in pairs
                if instruments_by_id[symbol].asset_class in OKX_BARS_UNMARKED_ASSET_CLASSES
            ),
        )
        run_id_suffix = "" if frequency == bar_c.SUPPORTED_FREQUENCY else f"-{frequency}"
        manifest = run_bar_range(
            bar_request,
            run_id=f"{client}-{now:%Y%m%dT%H%M%S}-{tag}{run_id_suffix}",
            ports=RunPorts(
                source=source_factory(),
                backend=backend,
                claim=claim,
                clock=lambda: now,
                record_coverage=ports.record_coverage,
            ),
        )
        events.extend(_month_events(manifest.months))
        if manifest.exit_code != ExitCode.OK:
            _raise_for_failed_manifest(client, pairs, manifest)
        return manifest

    by_start: dict[datetime, list[tuple[str, str]]] = {}
    for symbol, fetch_id in resolved:
        from_start = (
            _start_for(instruments_by_id[symbol], fetch_id, (start, end), ports, now)
            if mode is Mode.FILL_MISSING
            else start
        )
        if from_start is not None:
            by_start.setdefault(from_start, []).append((symbol, fetch_id))
    symbols = tuple(symbol for pairs in by_start.values() for symbol, _ in pairs)
    if not symbols:
        return _outcome(client, (), 0)

    manifests = [
        _run_frequency(bar_c.SUPPORTED_FREQUENCY, from_start, pairs, pairs[0][0])
        for from_start, pairs in by_start.items()
    ]
    if mode is Mode.FILL_MISSING:
        day_marked = {
            mark.instrument_id
            for mark in snapshot.mark_lister()
            if IngestFrequency.DAY_1 in mark.frequencies
        }
        spot_daily_pairs = [
            (symbol, fetch_id)
            for symbol, fetch_id in resolved
            if fetch_id.startswith(_OKX_SPOT_PREFIX) and symbol in day_marked
        ]
        if spot_daily_pairs:
            manifests.append(
                _run_frequency(IngestFrequency.DAY_1.value, start, spot_daily_pairs, symbols[0])
            )
    if dry_run:
        logger.info(
            "okx_bars_dry_run",
            extra={
                "client": client,
                "would_insert_bars": sum(
                    m.rows_added for manifest in manifests for m in manifest.months
                ),
                "would_set_columns": sum(
                    sum(m.columns_set.values()) for manifest in manifests for m in manifest.months
                ),
                "writes": 0,
            },
        )
    total_bars = sum(i.fetched_bars for manifest in manifests for i in manifest.instruments)
    return _outcome(client, symbols, total_bars)


def _raise_for_failed_manifest(
    client: str, pairs: list[tuple[str, str]], manifest: RunManifest
) -> None:
    bad = [
        f"{m.instrument_id}:{m.month}:{m.status.value}"
        for m in manifest.months
        if m.status in (MonthStatus.ABORTED, MonthStatus.FAILED)
    ]
    unavailable = [i for i in manifest.instruments if i.unavailable_code is not None]
    other_errs = [
        f"{i.instrument_id}:{i.error}"
        for i in manifest.instruments
        if i.error and i.unavailable_code is None
    ]
    if unavailable and not bad and not other_errs:
        symbol_by_fetch_id = {fetch_id: symbol for symbol, fetch_id in pairs}
        first = unavailable[0]
        catalog_symbol = symbol_by_fetch_id[first.instrument_id]
        raise SourceCannotServeInstrumentError(
            client=client,
            instrument_id=catalog_symbol,
            reason=(
                f"OKX does not serve bars for {first.instrument_id} (code {first.unavailable_code})"
            ),
        )
    errs = [f"{i.instrument_id}:{i.error}" for i in manifest.instruments if i.error]
    raise BarBackfillError(f"exit={int(manifest.exit_code)} months={bad} instruments={errs}")


def _month_events(months: list[MonthReport]) -> list[dict[str, object]]:
    """The operator events of a run, the same names the engine logs."""
    unit_reasons = (bar_c.UNIT_MISMATCH_REASON, bar_c.UNIT_UNVERIFIABLE_REASON)
    out: list[dict[str, object]] = []
    for m in months:
        where = {"instrument_id": m.instrument_id, "month": m.month}
        if m.status is MonthStatus.ABORTED:
            if m.detail.get("reason") in unit_reasons:
                out.append({"event": f"bar_{m.detail['reason']}", **where})
            continue
        if m.rows_added:
            out.append({"event": "bar_gap_filled", **where, "bars_inserted": m.rows_added})
        if m.holes_after:
            out.append({"event": "bar_gap_unfilled", **where, "holes_after": m.holes_after})
    return out


def _outcome(client: str, instruments: tuple[str, ...], bars: int) -> IngestionOutcome:
    return IngestionOutcome(
        client=client,
        field_names=(),
        instruments_ingested=instruments,
        observations_written=bars,
    )


def _production_request_budget(
    mode: Mode,
    request: IngestionRequest,
    snapshot: CatalogInstrumentSnapshot,
    now: datetime,
) -> int:
    """Upper-bound HTTP request budget for ``run_production``'s ``OkxHttpCandleSource``."""
    count = max(1, len(request.instruments))
    if request.window is None:
        return OKX_BARS_MAX_REQUESTS_PER_ENTRY * count
    first_day, last_day = request.window
    start = datetime.combine(first_day, dtime.min, tzinfo=timezone.utc)
    horizon = (now - bar_c.IMMUTABILITY_LAG).replace(minute=0, second=0, microsecond=0)
    end = min(
        datetime.combine(last_day, dtime.min, tzinfo=timezone.utc) + timedelta(days=1), horizon
    )
    if start >= end:
        return OKX_BARS_MAX_REQUESTS_PER_ENTRY * count
    earliest_start = start
    if mode is Mode.FILL_MISSING:
        requested = set(request.instruments)
        for asset_class in OKX_BARS_UNMARKED_ASSET_CLASSES:
            for inst in snapshot.instruments_for(asset_class):
                if inst.instrument_id in requested and inst.listing_date is not None:
                    listing_start = datetime.combine(
                        inst.listing_date, dtime.min, tzinfo=timezone.utc
                    )
                    earliest_start = min(earliest_start, listing_start)
    return _request_budget(earliest_start, end, bar_c.SUPPORTED_FREQUENCY, count)


def run_production(
    mode: Mode, request: IngestionRequest, ctx: IngestionContext
) -> IngestionOutcome:
    """``run_okx_bars`` wired to the real OKX HTTP source, cold store and claim."""
    now = datetime.now(timezone.utc)
    snapshot = CatalogInstrumentSnapshot(
        lister=ctx.ports.instrument_lister, mark_lister=ctx.ports.mark_lister
    )
    max_requests = _production_request_budget(mode, request, snapshot, now)
    return run_okx_bars(
        mode,
        request,
        ports=OkxBarsPorts(
            source_factory=lambda: OkxHttpCandleSource(
                http_get=wiring.http_get,
                sleep=time.sleep,
                monotonic=time.monotonic,
                max_requests=max_requests,
            ),
            backend=wiring.cold_store_backend(),
            claim=wiring.claim,
            snapshot=snapshot,
            record_coverage=wiring.record_bar_coverage,
            head_covered=wiring.head_interval_covered,
        ),
        context=OkxBarsRunContext(now=now, dry_run=ctx.dry_run, events=ctx.events),
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return run_production(Mode.FILL_MISSING, request, ctx)
