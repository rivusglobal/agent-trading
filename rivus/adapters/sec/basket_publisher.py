"""``publish_basket``: the ONE writer of an ETF basket's cold object.

Fetches the N-PORT-P filings in ``[start, end]`` the series lacks, resolves EVERY
equity CUSIP across them (crosswalk, cold overlay, Polygon) before parsing, merges,
writes cold conditionally, then replaces hot. An unresolved CUSIP or missing Polygon
key raises with nothing written, so a basket is never partial. ``BasketClient``
reads never fetch.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from rivus.adapters.openfigi.client import OpenFigiCusipClient
from rivus.adapters.openfigi.cusip_fallback_resolver import resolve_cusips_with_fallback
from rivus.adapters.polygon.reference_client import HttpPolygonReferenceClient
from rivus.adapters.sec.crosswalk_overlay_store import OverlayCusipCrosswalkStore
from rivus.adapters.sec.edgar_client import (
    equity_common_cusips,
    fetch_nport_primary_doc,
    list_nport_filings,
    parse_nport_primary_doc,
)
from rivus.core.infra.storage.base import ABSENT_VERSION, ConditionalWriteBackend
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.baskets.client import (
    BasketClient,
    basket_safe_id,
    get_storage_backend,
    merge_definitions,
)
from rivus.core.market_data.baskets.errors import BasketDeadlineExpiredError
from rivus.core.market_data.baskets.publish_targets import BasketPublishTargets
from rivus.core.market_data.baskets.types import BasketPublishRequest
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker
from rivus.core.market_data.fields.ingestion.constant import (
    CROSSWALK_PROVENANCE_OPENFIGI,
    CROSSWALK_PROVENANCE_POLYGON,
    NPORT_CUSIP_RESOLVE_CHUNK_SIZE,
    OPENFIGI_JOBS_PER_REQUEST,
    TIINGO_SCOPE_START,
)
from rivus.core.market_data.hooks.live_fetch_hook import process_egress
from rivus.core.market_data.instruments.crosswalk_types import UnresolvedCusipsError
from rivus.core.market_data.instruments.types import CusipSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BasketPublishResult:
    """What one :func:`publish_basket` call did for one ETF."""

    etf_instrument_id: str
    filings_new: int
    holdings_new: int
    snapshots_total: int


def publish_basket(
    request: BasketPublishRequest, targets: BasketPublishTargets
) -> BasketPublishResult:
    """Publish the N-PORT-P filings of ``request.etf_instrument_id`` in ``[start, end]``
    not yet stored.

    ``request.deadline`` is checked before each filing document and CUSIP chunk (an
    infinite one for the scheduled job and CLI). ``request.today`` stamps
    ``date_resolved`` on vendor-resolved crosswalk rows. Clients are built only when a
    CUSIP is missing, so a run with no lookups needs no key. On unresolved CUSIPs or a
    passed deadline nothing is written.
    """
    process_egress().require(f"publish_basket({request.etf_instrument_id!r})")
    backend = targets.backend
    if not isinstance(backend, ConditionalWriteBackend):
        raise TypeError(f"{type(backend).__name__} has no conditional writes; cannot publish")

    etf_instrument_id = request.etf_instrument_id
    key = f"basket/{basket_safe_id(etf_instrument_id)}.parquet"
    existing: pd.DataFrame | None = None
    version = ABSENT_VERSION
    if backend.exists(key):
        cold_bytes, version = backend.read_bytes_with_version(key)
        existing = pd.read_parquet(io.BytesIO(cold_bytes))
    known = set() if existing is None else set(existing["accession_number"].astype(str))

    filings = [
        (accession, filed)
        for accession, filed in list_nport_filings(
            etf_instrument_id, start=request.start, end=request.end, deadline=request.deadline
        )
        if accession not in known
    ]
    if not filings:
        logger.info("basket_publish_nothing_new", extra={"etf_instrument_id": etf_instrument_id})
        return BasketPublishResult(etf_instrument_id, 0, 0, 0 if existing is None else len(known))

    docs: dict[str, str] = {}
    for accession, _ in filings:
        if request.deadline.expired():
            raise BasketDeadlineExpiredError(f"deadline expired before filing {accession}")
        docs[accession] = fetch_nport_primary_doc(etf_instrument_id, accession, request.deadline)
    cusips = sorted({c for xml in docs.values() for c in equity_common_cusips(xml)})
    crosswalk = OverlayCusipCrosswalkStore(backend)
    missing = [c for c in cusips if crosswalk.resolve(c) is None]
    logger.info(
        "basket_publish_resolving",
        extra={
            "etf_instrument_id": etf_instrument_id,
            "filings_fetched": len(filings),
            "equity_cusips": len(cusips),
            "missing_from_crosswalk": len(missing),
        },
    )
    if missing:
        # Chunked per source so a rate limit or network failure mid-run keeps the hits already
        # persisted to the overlay: the next run only asks for what is still missing.
        unresolved = resolve_cusips_with_fallback(
            sources=(
                CusipSource(
                    "polygon",
                    CROSSWALK_PROVENANCE_POLYGON,
                    NPORT_CUSIP_RESOLVE_CHUNK_SIZE,
                    lambda deadline: HttpPolygonReferenceClient().bounded_by(deadline),
                    accepts_isin=False,
                ),
                CusipSource(
                    "openfigi",
                    CROSSWALK_PROVENANCE_OPENFIGI,
                    OPENFIGI_JOBS_PER_REQUEST,
                    lambda deadline: OpenFigiCusipClient(deadline=deadline),
                ),
            ),
            store=crosswalk,
            cusips=missing,
            today=request.today,
            deadline=request.deadline,
        )
        if unresolved:
            raise UnresolvedCusipsError(unresolved)

    def resolve_cusip(cusip: str) -> str:
        ticker = crosswalk.resolve(cusip)
        if ticker is None:
            raise KeyError(cusip)
        return f"us_equity:{canonical_us_equity_ticker(ticker)}"

    definitions = [
        parse_nport_primary_doc(
            docs[accession],
            etf_instrument_id=etf_instrument_id,
            filed_at_date=filed,
            accession_number=accession,
            resolve_cusip=resolve_cusip,
        )
        for accession, filed in filings
    ]
    combined = merge_definitions(existing, definitions)
    buffer = io.BytesIO()
    combined.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    backend.write_bytes_if_match(key, data, version)
    targets.client.install_hot_copy(etf_instrument_id, data)
    result = BasketPublishResult(
        etf_instrument_id=etf_instrument_id,
        filings_new=len(definitions),
        holdings_new=sum(len(d.constituents) for d in definitions),
        snapshots_total=int(combined["accession_number"].nunique()),
    )
    logger.info("basket_published", extra={**result.__dict__})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Publish ETF basket (constituent) definitions from SEC EDGAR N-PORT-P filings to the "
            "cold store and the hot copy. Needs POLYGON_KEY when CUSIPs are not in the crosswalk."
        )
    )
    parser.add_argument(
        "--etfs",
        nargs="+",
        required=True,
        help="ETF instrument IDs to publish, e.g. us_equity:SPY us_equity:QQQ",
    )
    parser.add_argument(
        "--start",
        default=TIINGO_SCOPE_START.isoformat(),
        help=(
            f"Start date (YYYY-MM-DD). Default: {TIINGO_SCOPE_START} (index-membership history "
            f"start)."
        ),
    )
    parser.add_argument(
        "--end",
        default=None,
        help="End date for backfill (YYYY-MM-DD). Default: today.",
    )
    parser.add_argument(
        "--basket-root",
        default=None,
        help="Override basket data directory. Default: ${RIVUS_DATA_ROOT}/basket.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else date.today()
    client = BasketClient(basket_root=Path(args.basket_root) if args.basket_root else None)
    backend = get_storage_backend()
    for etf_instrument_id in args.etfs:
        result = publish_basket(
            BasketPublishRequest(
                etf_instrument_id=etf_instrument_id,
                start=start,
                end=end,
                today=date.today(),
                deadline=EnsureDeadline.after(math.inf),
            ),
            BasketPublishTargets(client=client, backend=backend),
        )
        logger.info("basket_publish_complete", extra=dataclasses.asdict(result))


if __name__ == "__main__":
    from rivus.adapters.local.bootstrap import compose_local

    compose_local()
    main()
