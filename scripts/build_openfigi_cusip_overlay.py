"""Batch-enrich ``crosswalk/nport_cusip_overlay.csv`` via OpenFIGI.

Reads candidate CUSIPs from explicit flags, a CUSIP file, local SEC Form 13F bulk ZIPs,
or SEC Form 13F quarter-end downloads; skips any CUSIP or target ticker already present
in the packaged crosswalk or overlay; resolves missing CUSIPs through
:class:`OpenFigiCusipClient` (batch size 100 when ``OPENFIGI_API_KEY`` is set, 10
keyless); and atomically merges new hits into the overlay store.

Examples:
    python scripts/build_openfigi_cusip_overlay.py --13f-zip 01sep2026-30nov2026_form13f.zip \\
        --dry-run --limit 20
    python scripts/build_openfigi_cusip_overlay.py --quarter 2026-09-30 --symbols TSLA BRK-B
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.openfigi.client import OpenFigiCusipClient
from rivus.adapters.openfigi.crosswalk_enrichment import (
    OpenFigiOverlayEnrichmentConfig,
    OpenFigiOverlayEnrichmentResult,
    enrich_cusip_overlay_with_openfigi,
    extract_13f_stock_cusips,
)
from rivus.adapters.sec.constant import SEC_MAX_REQUESTS_PER_SECOND
from rivus.adapters.sec.crosswalk_overlay_store import OverlayCusipCrosswalkStore
from rivus.adapters.sec.crosswalk_store import CusipCrosswalkStore
from rivus.adapters.sec.sec_13f_client import fetch_13f_bulk_zip
from rivus.adapters.sec.sec_13f_job import _sec_13f_window_token
from rivus.core.market_data.baskets.client import get_storage_backend
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter

logger = logging.getLogger(__name__)


def _read_cusips_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = next(csv.reader([lines[0]], skipinitialspace=True))
    normalized_header = [cell.strip().lower() for cell in header]
    if "cusip" in normalized_header:
        reader = csv.DictReader(lines[1:], fieldnames=normalized_header, skipinitialspace=True)
        cusips: list[str] = []
        for row in reader:
            value = (row.get("cusip") or "").strip()
            if value:
                cusips.append(value)
        return cusips
    plain_cusips: list[str] = []
    for cells in csv.reader(lines, skipinitialspace=True):
        if not cells:
            continue
        value = cells[0].strip()
        if value:
            plain_cusips.append(value)
    return plain_cusips


def _collect_candidate_cusips(args: argparse.Namespace) -> list[str]:
    cusips: list[str] = []
    if args.cusips:
        cusips.extend(args.cusips)
    if args.cusips_file is not None:
        cusips.extend(_read_cusips_file(args.cusips_file))
    for zip_path in args.form13f_zips or ():
        cusips.extend(extract_13f_stock_cusips(zip_path.read_bytes()))
    if args.quarters:
        limiter = TokenBucketRateLimiter(rate=SEC_MAX_REQUESTS_PER_SECOND, burst=1)
        for quarter_end in args.quarters:
            token = _sec_13f_window_token(quarter_end)
            cusips.extend(extract_13f_stock_cusips(fetch_13f_bulk_zip(token, limiter=limiter)))
    return cusips


def _resolve_target_tickers(args: argparse.Namespace) -> frozenset[str] | None:
    if args.all_mapped:
        return None
    if args.symbols:
        return frozenset(canonical_us_equity_ticker(symbol) for symbol in args.symbols)
    return frozenset(entry.symbol for entry in load_us_equity_seed())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-enrich crosswalk/nport_cusip_overlay.csv using OpenFIGI "
            "(OPENFIGI_API_KEY -> 100 jobs/request; keyless -> 10 jobs/request)."
        )
    )
    parser.add_argument(
        "--cusips",
        nargs="+",
        default=None,
        help="Explicit 9-character CUSIPs (or 12-character ISINs) to map via OpenFIGI.",
    )
    parser.add_argument(
        "--cusips-file",
        type=Path,
        default=None,
        help="Path to a newline-delimited CUSIP list or CSV with a 'cusip' column.",
    )
    parser.add_argument(
        "--13f-zip",
        dest="form13f_zips",
        nargs="+",
        type=Path,
        default=None,
        help="Local SEC Form 13F bulk ZIP file(s) to extract unique stock-only (SH) CUSIPs from.",
    )
    parser.add_argument(
        "--quarter",
        dest="quarters",
        nargs="+",
        type=date.fromisoformat,
        default=None,
        help="Quarter-end date(s) (YYYY-MM-DD) to download SEC Form 13F bulk ZIPs for.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Restrict written mappings to these US equity tickers (default: US equity seed).",
    )
    parser.add_argument(
        "--all-mapped",
        action="store_true",
        help="Accept any valid US equity ticker returned by OpenFIGI (not just seed symbols).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of unmapped candidate CUSIPs to query in this run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview candidate mappings and log summary counts without writing the overlay.",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Local directory backing crosswalk/nport_cusip_overlay.csv (default: cold store).",
    )
    parser.add_argument(
        "--date",
        dest="as_of_date",
        type=date.fromisoformat,
        default=None,
        help="date_resolved stamp (YYYY-MM-DD). Default: today.",
    )
    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    client: OpenFigiCusipClient | None = None,
    store: CusipCrosswalkStore | None = None,
) -> OpenFigiOverlayEnrichmentResult:
    """Parse CLI arguments and run one OpenFIGI CUSIP overlay enrichment pass."""
    args = _build_parser().parse_args(argv)
    if args.symbols and args.all_mapped:
        raise SystemExit("--symbols and --all-mapped are mutually exclusive")
    cusips = _collect_candidate_cusips(args)
    if not cusips:
        raise SystemExit(
            "Supply at least one CUSIP source (--cusips, --cusips-file, --13f-zip, or --quarter)"
        )

    resolved_client = client if client is not None else OpenFigiCusipClient()
    if store is None:
        backend = (
            LocalStorageBackend(args.storage_root)
            if args.storage_root is not None
            else get_storage_backend()
        )
        resolved_store: CusipCrosswalkStore = OverlayCusipCrosswalkStore(backend)
    else:
        resolved_store = store

    config = OpenFigiOverlayEnrichmentConfig(
        today=args.as_of_date or date.today(),
        target_tickers=_resolve_target_tickers(args),
        dry_run=args.dry_run,
        limit=args.limit,
    )
    return enrich_cusip_overlay_with_openfigi(
        client=resolved_client,
        store=resolved_store,
        cusips=cusips,
        config=config,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
