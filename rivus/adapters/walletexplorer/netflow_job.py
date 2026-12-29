"""WalletExplorer cluster BTC netflow -- ``walletexplorer_cluster_netflow_btc``.

The summed per-bar signed netflow of exactly two clusters (Kraken.com and Poloniex.com, the only
labels with live activity), written under ``instrument_id="BTC"``. A transfer between the two nets
toward zero (union semantics). It is not a proxy for market-wide exchange netflow, and covers
neither ETH nor other exchanges. Both clusters are fetched and staleness-checked before any write.

``_STALE_THRESHOLD_DAYS`` leaves a cushion for WalletExplorer's block-indexing lag or a quiet
weekend, while a dead cluster raises within days instead of silently emitting ``netflow ~= 0``.

``SchedulePolicy.MANUAL_ONLY`` because the third-party API is unofficial, undocumented and has no
SLA, and ``executor.py`` has no per-source isolation: a response-shape change or outage would abort
the daily ingestion cron for every other source. It also keeps this ``"BTC"``-universe source (its
``CatalogCoverage`` is declared for the alpha-eval dispatch gate) out of the multi-instrument
backfill and daily batches of ``ingestion_plan.py``.

Field cadence is BAR / LAST_IN_GRID, not SUM_IN_GRID: SUM_IN_GRID would
fabricate ``0.0`` for a grid slot with zero transactions at all, erasing the
distinction from a REAL net-zero bucket where transactions occurred but
happened to cancel out. A bucket with no WalletExplorer activity at all emits
no observation (the grid slot reads NaN).
Positive = net inflow TO the clusters: received minus ``outputs[].amount`` of sends (change
excluded), per 1h bar.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from rivus.adapters.walletexplorer.client import (
    HttpWalletExplorerClient,
    WalletExplorerClient,
    WalletExplorerClusterPage,
    WalletExplorerTx,
)
from rivus.adapters.walletexplorer.constant import (
    CLIENT_WALLETEXPLORER,
    WALLETEXPLORER_FETCH_FIELD_ID,
)
from rivus.adapters.walletexplorer.source import (
    walletexplorer_cluster_netflow_btc_field_definition,
)
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.constant import WALLETEXPLORER_CLUSTER_NETFLOW_BTC
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
)

logger = logging.getLogger(__name__)

# Server maximum: a larger ``count`` answers with an in-body error.
_PAGE_SIZE = 1000
_MAX_PAGES = 500  # loud RuntimeError beyond this rather than an unbounded loop (okx-pattern guard).
_BAR_SECONDS = 3600

# Hardcoded after a live probe. A new
# cluster requires a fresh live probe and a new entry here -- never inferred
# or silently added at runtime (enforced by run_walletexplorer_netflow_job).
_CLUSTER_ALLOWLIST: frozenset[str] = frozenset({"Kraken.com", "Poloniex.com"})

_STALE_THRESHOLD_DAYS = 3


def _verify_not_stale(page: WalletExplorerClusterPage, *, end: date) -> None:
    """Raise :class:`RuntimeError` if ``page``'s newest tx is too old relative to ``end``.

    ``page.txs`` is newest-first, so ``page.txs[0]`` is the cluster's most
    recent known transaction. This is the mechanism that catches silent label
    rot -- a cluster that has gone dead would otherwise read as
    ``netflow ~= 0``, indistinguishable from a real zero.
    """
    if not page.txs:
        raise RuntimeError(
            f"WalletExplorer cluster {page.label!r} returned zero transactions on its "
            "first page -- cannot verify liveness; refusing to compute netflow."
        )
    newest_tx_time = page.txs[0].time
    window_end_instant = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(
        days=1
    )
    age = window_end_instant - newest_tx_time
    if age > timedelta(days=_STALE_THRESHOLD_DAYS):
        raise RuntimeError(
            f"WalletExplorer cluster {page.label!r} appears stale: newest transaction at "
            f"{newest_tx_time.isoformat()} is {age.days} days before window end "
            f"{end.isoformat()}, exceeding the {_STALE_THRESHOLD_DAYS}-day threshold. The "
            "label may have gone dead since its last live probe -- refusing to emit a "
            "silent near-zero netflow series."
        )


def _paginate_cluster(
    client: WalletExplorerClient, label: str, *, start: date, end: date, older: bool
) -> tuple[WalletExplorerClusterPage, list[WalletExplorerTx]]:
    """Page ``label``'s transactions back from newest until crossing ``start``.

    Returns ``(first_page, txs)`` where ``first_page`` (needed for
    :func:`_verify_not_stale`) is the very first page fetched, and ``txs`` is
    every transaction collected across pages, deduped by ``txid`` (cheap
    defensive collection-time dedupe -- live cross-page overlap at ``from``/
    ``count`` boundaries was not exhaustively ruled out, and a dict keyed on
    ``txid`` costs one lookup per row, not a dedupe subsystem).
    """
    collected: dict[str, WalletExplorerTx] = {}
    first_page: Optional[WalletExplorerClusterPage] = None
    from_index = 0
    for _page_num in range(_MAX_PAGES):
        page = client.fetch_cluster_page(label, from_index=from_index, count=_PAGE_SIZE)
        if first_page is None:
            first_page = page
            if not page.found:
                raise RuntimeError(
                    f"WalletExplorer cluster {label!r} returned found:false -- allowlist "
                    "entry may be stale; a fresh live probe is required before retrying."
                )
        if not page.txs:
            break
        for tx in page.txs:
            collected.setdefault(tx.txid, tx)
        oldest_in_page = page.txs[-1].time.date()
        if oldest_in_page < start:
            break
        if len(page.txs) < _PAGE_SIZE:
            break
        from_index += _PAGE_SIZE
    else:
        if older:
            # Out of reach, not empty: left unstamped, and the run is not failed.
            raise SourceCannotServeInstrumentError(
                CLIENT_WALLETEXPLORER, "BTC", f"older rows are beyond {_MAX_PAGES} pages"
            )
        raise RuntimeError(
            f"WalletExplorer pagination exceeded {_MAX_PAGES} pages for cluster {label!r} "
            "-- aborting rather than looping unboundedly."
        )
    assert first_page is not None
    return first_page, list(collected.values())


def _bar_observations(txs: list[WalletExplorerTx]) -> list[tuple[datetime, float]]:
    """Bucket ``txs`` into UTC 1h bars, summing signed netflow per bucket.

    A ``sent`` tx whose ``amount_btc`` could not be resolved (``None``) is
    EXCLUDED from the sum with a logged warning -- never treated as zero. A
    bucket with real transactions that net to zero is a legitimate ``0.0``
    observation; a bucket with no transactions at all emits nothing (the grid
    slot reads NaN under LAST_IN_GRID).
    """
    bucket_sums: dict[datetime, float] = {}
    for tx in txs:
        if tx.amount_btc is None:
            logger.warning(
                "walletexplorer_sent_tx_outflow_excluded",
                extra={"txid": tx.txid, "wallet_id": tx.wallet_id},
            )
            continue
        bucket_index = int(tx.time.timestamp() // _BAR_SECONDS)
        bucket_close = datetime.fromtimestamp((bucket_index + 1) * _BAR_SECONDS, tz=timezone.utc)
        signed = float(tx.amount_btc) if tx.type == "received" else -float(tx.amount_btc)
        bucket_sums[bucket_close] = bucket_sums.get(bucket_close, 0.0) + signed
    return [(ts, bucket_sums[ts]) for ts in sorted(bucket_sums)]


def backfill_combined(*, scope: FieldJobScope, client: WalletExplorerClient) -> None:
    """Backfill ``walletexplorer_cluster_netflow_btc`` combined across the scope's cluster labels.

    Every label in ``scope.instruments`` is fetched, paginated, and staleness-checked
    fully before anything is written -- a failure in any one label (stale or
    fetch error) raises and aborts the whole run with no partial write. Every
    label's transactions are merged before bucketing, so per-bar netflow is
    summed across all of them into ONE series, written once under the
    canonical ``instrument_id="BTC"``.

    Raises :class:`RuntimeError` when any label fails the staleness check or
    when the whole window produces zero observations -- this backfill must
    fail loudly, never fabricate or silently skip a series (matches
    ``bybit_microstructure_job``'s fail-loud-on-empty-window convention).
    """
    start, end, labels = scope.start, scope.end, scope.instruments
    older = scope.write_mode is FieldSeriesWriteMode.PREPEND_OLDER
    combined_txs: list[WalletExplorerTx] = []
    for label in labels:
        first_page, txs = _paginate_cluster(client, label, start=start, end=end, older=older)
        _verify_not_stale(first_page, end=end)
        combined_txs.extend(tx for tx in txs if start <= tx.time.date() <= end)

    pairs = _bar_observations(combined_txs)
    observations = [FieldObservation(timestamp=ts, value=value) for ts, value in pairs]
    if not observations:
        if older:
            return  # nothing older than the stored rows: an answer
        raise RuntimeError(
            f"No WalletExplorer observations produced for clusters {sorted(labels)!r} over "
            f"{start.isoformat()}..{end.isoformat()} -- zero-observation window."
        )

    instrument_id = "BTC"
    earliest_ts, latest_ts = write_field_series(
        scope.store,
        instrument_id,
        WALLETEXPLORER_CLUSTER_NETFLOW_BTC,
        observations,
        scope.write_mode,
    )
    write_availability(
        scope.catalog,
        AvailabilityWrite(
            field_name=WALLETEXPLORER_CLUSTER_NETFLOW_BTC,
            instrument_id=instrument_id,
            client=CLIENT_WALLETEXPLORER,
            earliest_obs=earliest_ts.date() if earliest_ts else None,
            latest_obs=latest_ts.date() if latest_ts else None,
            status=AvailabilityStatus.CACHED,
            fetch_field_id=WALLETEXPLORER_FETCH_FIELD_ID,
        ),
    )
    logger.info(
        "walletexplorer_netflow_combined_done",
        extra={
            "labels": sorted(labels),
            "instrument_id": instrument_id,
            "n_observations": len(observations),
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
    )


def run_walletexplorer_netflow_job(
    *, scope: FieldJobScope, client: Optional[WalletExplorerClient] = None
) -> None:
    """Backfill ``walletexplorer_cluster_netflow_btc`` for the scope's cluster labels.

    ``scope.instruments`` (cluster labels) must be a subset of :data:`_CLUSTER_ALLOWLIST` --
    this is the enforcement point that prevents silently adding an unverified cluster
    later; a name outside the allowlist raises :class:`ValueError` naming it.
    Their combined netflow is written as ONE series under canonical
    ``instrument_id="BTC"`` -- see :func:`backfill_combined`.
    """
    for cluster in scope.instruments:
        if cluster not in _CLUSTER_ALLOWLIST:
            raise ValueError(
                f"WalletExplorer cluster {cluster!r} is not in the verified allowlist "
                f"{sorted(_CLUSTER_ALLOWLIST)}; a new cluster requires a fresh live probe "
                "(see this module's docstring) before being added."
            )
    resolved_client = client if client is not None else HttpWalletExplorerClient()
    register_definitions(scope.catalog, [walletexplorer_cluster_netflow_btc_field_definition()])
    backfill_combined(scope=scope, client=resolved_client)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam.

    This source's vendor-side instrument vocabulary is WalletExplorer cluster
    labels, not canonical symbols, and that vocabulary is fixed at exactly
    two clusters (``_CLUSTER_ALLOWLIST``) -- every manual run backfills both,
    writing the combined result under the canonical ``instrument_id="BTC"``.
    ``request.instruments`` therefore only accepts the empty tuple or
    ``("BTC",)``; anything else raises rather than being silently ignored.
    """
    if request.window is None:
        raise ValueError("walletexplorer-cluster-netflow backfill requires an explicit window.")
    if request.instruments not in ((), ("BTC",)):
        raise ValueError(
            "walletexplorer-cluster-netflow only supports request.instruments of () or "
            f"('BTC',) -- this source always writes the combined series under the canonical "
            f"'BTC' instrument id; got {request.instruments!r}."
        )
    clusters = sorted(_CLUSTER_ALLOWLIST)
    run_walletexplorer_netflow_job(
        scope=FieldJobScope(
            store=ctx.store,
            catalog=ctx.catalog,
            instruments=clusters,
            start=request.window[0],
            end=request.window[1],
            write_mode=ctx.write_mode,
        )
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_WALLETEXPLORER,
        field_names=(WALLETEXPLORER_CLUSTER_NETFLOW_BTC,),
        instruments=("BTC",),
    )
