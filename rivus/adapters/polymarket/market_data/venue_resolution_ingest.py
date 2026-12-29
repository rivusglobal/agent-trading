"""The write-through ingest path for venue resolutions.

One ingest path, deliberately: live, paper, and the backfill all fetch through
:func:`ingest_polymarket_resolution` / :func:`ingest_polymarket_resolutions`. A
backtest-only ingestion path would be a second writer, and two writers are how the
modes drift — which is the failure this single path exists to close. Backtest never calls
this; it reads what live already wrote (see
``venue_resolution_store``).

The store has allowlisted direct callers of ``VenueResolutionStore.write`` beyond this
module: the two closure materializers (durable -> scratch copy) and
``reverify --apply`` (``_apply_overwrites`` in ``scripts/backfill_venue_resolutions.py``),
whose records still come from the venue via ``ingest_polymarket_resolutions``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from rivus.core.prediction_markets.contracts.venue_resolution_lookup import VenueResolutionLookup

if TYPE_CHECKING:
    from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
    from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore


async def ingest_polymarket_resolution(
    client: "PolymarketDataClient",
    store: "VenueResolutionStore",
    condition_id: str,
) -> VenueResolutionLookup:
    """Fetch this condition's resolution from the venue and write it through.

    Returns the venue read verbatim: ``RESOLVED`` carries the stored
    resolution, ``ABSENT`` means the venue has not resolved this market yet (or
    reports it in a shape the boundary adapter refuses), and ``UNREACHABLE`` means
    we could not reach the venue — an outage, which a caller must not report as
    missing coverage.

    Only ``RESOLVED`` writes. An unresolved contract leaves no record, which makes "pending
    settlement" a query over record presence rather than stored state.
    """
    lookup = await client.lookup_venue_resolution(condition_id)
    if lookup.resolution is not None:
        # Non-None resolution and RESOLVED are the same fact — VenueResolutionLookup
        # rejects any other pairing at construction.
        store.write(lookup.resolution)
    return lookup


async def ingest_polymarket_resolutions(
    client: "PolymarketDataClient",
    store: "VenueResolutionStore",
    condition_ids: Sequence[str],
) -> dict[str, VenueResolutionLookup]:
    """Batch form of :func:`ingest_polymarket_resolution`: ONE Gamma request.

    Same contract per id (only ``RESOLVED`` writes, status returned verbatim). The
    result is keyed by the lower-cased condition id. ``condition_ids`` must fit one
    batch (``POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE``); the caller chunks.
    """
    lookups = await client.lookup_venue_resolutions(condition_ids)
    for lookup in lookups.values():
        if lookup.resolution is not None:
            store.write(lookup.resolution)
    return lookups
