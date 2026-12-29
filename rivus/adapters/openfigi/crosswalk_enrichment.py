"""Batch OpenFIGI CUSIP-to-ticker crosswalk overlay enrichment.

OpenFIGI's ``/v3/mapping`` endpoint resolves ``ID_CUSIP`` / ``ID_ISIN`` keys to US
equity tickers (it does not return CUSIPs for ticker queries). This module extracts
candidate stock-only CUSIPs from Form 13F ``INFOTABLE.tsv`` bulk ZIPs (or explicit
CUSIP inputs), skips any CUSIP or target ticker already covered by the packaged
crosswalk or existing overlay, queries :class:`OpenFigiCusipClient` in key-aware
chunks (100 with ``OPENFIGI_API_KEY``, 10 keyless), and atomically merges new hits
into ``crosswalk/nport_cusip_overlay.csv`` via :class:`OverlayCusipCrosswalkStore`.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath
from types import MappingProxyType

from rivus.adapters.openfigi.client import OpenFigiCusipClient
from rivus.adapters.sec.crosswalk_store import CusipCrosswalkStore
from rivus.core.market_data.baskets.errors import BasketDeadlineExpiredError
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.constant import CROSSWALK_PROVENANCE_OPENFIGI

logger = logging.getLogger(__name__)

# Standard 9-character CUSIP (8 alphanumeric chars + check digit) and 12-character ISIN.
_CUSIP_RE = re.compile(r"^[A-Z0-9]{8}[0-9]$")
_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_ZERO_CUSIP = "000000000"


@dataclass(frozen=True)
class OpenFigiOverlayEnrichmentConfig:
    """Controls one batch OpenFIGI crosswalk overlay enrichment run."""

    today: date
    target_tickers: frozenset[str] | None = None
    dry_run: bool = False
    limit: int | None = None


@dataclass(frozen=True)
class OpenFigiOverlayEnrichmentResult:
    """Structured counts and newly mapped CUSIPs produced by one enrichment run."""

    dry_run: bool
    batch_size: int
    candidate_cusips: int
    queried_cusips: int
    mapped: Mapping[str, str]
    unmapped_cusips: int
    skipped_existing_cusips: int
    skipped_existing_tickers: int
    skipped_out_of_scope: int
    malformed_cusips: int
    written_rows: int


@dataclass(frozen=True)
class _ChunkSelection:
    to_write: Mapping[str, str]
    unmapped: int
    out_of_scope: int
    existing_tickers: frozenset[str]


def normalize_cusip(raw: str) -> str | None:
    """Return an uppercase valid 9-character CUSIP or 12-character ISIN, else ``None``."""
    candidate = raw.strip().upper()
    if not candidate or candidate == _ZERO_CUSIP:
        return None
    if _CUSIP_RE.fullmatch(candidate) is not None or _ISIN_RE.fullmatch(candidate) is not None:
        return candidate
    return None


def is_valid_cusip(value: str) -> bool:
    """Return ``True`` when ``value`` is a well-formed 9-character CUSIP or 12-character ISIN."""
    return normalize_cusip(value) is not None


def extract_13f_stock_cusips(zip_bytes: bytes) -> tuple[str, ...]:
    """Stream unique valid stock-only (``SH``, no ``PUTCALL``) CUSIPs from a 13F bulk ZIP."""
    cusips: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        members: dict[str, zipfile.ZipInfo] = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            members[PurePosixPath(info.filename).name.upper()] = info
        if "INFOTABLE.TSV" not in members:
            raise ValueError("Form 13F bulk ZIP is missing INFOTABLE.tsv")
        with archive.open(members["INFOTABLE.TSV"]) as handle:
            reader = csv.reader(
                io.TextIOWrapper(handle, encoding="utf-8", errors="replace"),
                delimiter="\t",
            )
            header = next(reader, None)
            if header is None:
                raise ValueError("Form 13F INFOTABLE.tsv is empty")
            cusip_idx = header.index("CUSIP")
            type_idx = header.index("SSHPRNAMTTYPE")
            put_call_idx = header.index("PUTCALL")
            min_cols = max(cusip_idx, type_idx, put_call_idx) + 1
            for row in reader:
                if len(row) < min_cols:
                    continue
                if row[type_idx] != "SH" or row[put_call_idx]:
                    continue
                normalized = normalize_cusip(row[cusip_idx])
                if normalized is not None:
                    cusips.add(normalized)
    return tuple(sorted(cusips))


def _partition_candidates(
    cusips: Sequence[str], store: CusipCrosswalkStore
) -> tuple[list[str], int, int]:
    seen: set[str] = set()
    pending: list[str] = []
    skipped_existing = 0
    malformed = 0
    for raw in cusips:
        normalized = normalize_cusip(raw)
        if normalized is None:
            malformed += 1
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        if store.resolve(normalized) is not None:
            skipped_existing += 1
            continue
        pending.append(normalized)
    return pending, skipped_existing, malformed


def _select_chunk_mappings(
    *,
    chunk: Sequence[str],
    resolved: Mapping[str, str],
    store: CusipCrosswalkStore,
    existing_tickers: set[str],
    missing_targets: set[str] | None,
) -> _ChunkSelection:
    to_write: dict[str, str] = {}
    unmapped = 0
    out_of_scope = 0
    existing_hits: set[str] = set()
    for cusip in chunk:
        raw_ticker = resolved.get(cusip)
        if raw_ticker is None:
            unmapped += 1
            continue
        canonical_ticker = canonical_us_equity_ticker(raw_ticker)
        if not canonical_ticker:
            unmapped += 1
            continue
        if store.resolve(cusip) is not None:
            continue
        if canonical_ticker in existing_tickers:
            existing_hits.add(canonical_ticker)
            continue
        if missing_targets is not None and canonical_ticker not in missing_targets:
            out_of_scope += 1
            continue
        to_write[cusip] = canonical_ticker
    return _ChunkSelection(
        to_write=MappingProxyType(to_write),
        unmapped=unmapped,
        out_of_scope=out_of_scope,
        existing_tickers=frozenset(existing_hits),
    )


def _normalize_target_tickers(
    target_tickers: frozenset[str] | None, existing_tickers: set[str]
) -> tuple[set[str] | None, set[str]]:
    if target_tickers is None:
        return None, set()
    normalized = {canonical_us_equity_ticker(ticker) for ticker in target_tickers if ticker.strip()}
    already_covered = normalized & existing_tickers
    return normalized - existing_tickers, already_covered


def _apply_chunk_mappings(
    *,
    chunk_mapping: dict[str, str],
    store: CusipCrosswalkStore,
    config: OpenFigiOverlayEnrichmentConfig,
) -> tuple[int, set[str]]:
    if config.dry_run:
        return 0, set(chunk_mapping.values())
    before_cusips = store.known_cusips()
    store.add_resolved(
        chunk_mapping,
        date_resolved=config.today,
        provenance=CROSSWALK_PROVENANCE_OPENFIGI,
    )
    added_cusips = (store.known_cusips() - before_cusips) & chunk_mapping.keys()
    return len(added_cusips), {chunk_mapping[cusip] for cusip in added_cusips}


def enrich_cusip_overlay_with_openfigi(
    *,
    client: OpenFigiCusipClient,
    store: CusipCrosswalkStore,
    cusips: Sequence[str],
    config: OpenFigiOverlayEnrichmentConfig,
) -> OpenFigiOverlayEnrichmentResult:
    """Enrich ``store`` with missing CUSIP->ticker rows resolved through ``client``.

    Existing packaged and overlay rows are never overwritten or deleted. Each chunk is
    persisted atomically when ``config.dry_run`` is ``False`` so an interrupted run can
    resume without repeating earlier chunks. Transport and rate-limit failures propagate
    loudly without logging credentials.
    """
    if config.limit is not None and config.limit < 1:
        raise ValueError(f"limit must be >= 1, got {config.limit}")

    existing_tickers: set[str] = set(store.known_tickers())
    missing_targets, skipped_tickers = _normalize_target_tickers(
        config.target_tickers, existing_tickers
    )
    pending, skipped_existing_cusips, malformed_cusips = _partition_candidates(cusips, store)
    batch_size = client.batch_size

    if missing_targets is not None and not missing_targets:
        result = OpenFigiOverlayEnrichmentResult(
            dry_run=config.dry_run,
            batch_size=batch_size,
            candidate_cusips=len(pending) + skipped_existing_cusips,
            queried_cusips=0,
            mapped=MappingProxyType({}),
            unmapped_cusips=0,
            skipped_existing_cusips=skipped_existing_cusips,
            skipped_existing_tickers=len(skipped_tickers),
            skipped_out_of_scope=0,
            malformed_cusips=malformed_cusips,
            written_rows=0,
        )
        logger.info(
            "openfigi_crosswalk_enrichment_complete",
            extra={
                "dry_run": result.dry_run,
                "batch_size": result.batch_size,
                "has_api_key": client.has_api_key,
                "queried": 0,
                "mapped": 0,
                "unmapped": 0,
                "skipped_existing_cusips": result.skipped_existing_cusips,
                "skipped_existing_tickers": result.skipped_existing_tickers,
                "malformed_cusips": result.malformed_cusips,
                "written_rows": 0,
            },
        )
        return result

    to_query = pending[: config.limit] if config.limit is not None else pending
    mapped: dict[str, str] = {}
    queried_cusips = 0
    unmapped_cusips = 0
    skipped_out_of_scope = 0
    written_rows = 0

    for offset in range(0, len(to_query), batch_size):
        chunk = to_query[offset : offset + batch_size]
        # Log secret-free progress context before letting vendor/deadline errors fail loud.
        try:
            resolved = client.map_cusips(chunk)
        except (ConnectionError, BasketDeadlineExpiredError) as exc:
            logger.warning(
                "openfigi_crosswalk_batch_error",
                extra={
                    "offset": offset,
                    "chunk_size": len(chunk),
                    "mapped_so_far": len(mapped),
                    "written_so_far": written_rows,
                    "error_type": stored_class_name(exc),
                },
            )
            raise
        queried_cusips += len(chunk)

        selection = _select_chunk_mappings(
            chunk=chunk,
            resolved=resolved,
            store=store,
            existing_tickers=existing_tickers,
            missing_targets=missing_targets,
        )
        unmapped_cusips += selection.unmapped
        skipped_out_of_scope += selection.out_of_scope
        skipped_tickers.update(selection.existing_tickers)
        if selection.to_write:
            chunk_mapping = dict(selection.to_write)
            mapped.update(chunk_mapping)
            chunk_written, newly_mapped_tickers = _apply_chunk_mappings(
                chunk_mapping=chunk_mapping,
                store=store,
                config=config,
            )
            written_rows += chunk_written
            existing_tickers.update(newly_mapped_tickers)
            if missing_targets is not None:
                missing_targets.difference_update(newly_mapped_tickers)

        logger.info(
            "openfigi_crosswalk_batch_progress",
            extra={
                "processed": min(offset + len(chunk), len(to_query)),
                "total": len(to_query),
                "chunk_mapped": len(selection.to_write),
                "chunk_unmapped": selection.unmapped,
                "written_so_far": written_rows,
                "dry_run": config.dry_run,
            },
        )
        if missing_targets is not None and not missing_targets:
            break

    result = OpenFigiOverlayEnrichmentResult(
        dry_run=config.dry_run,
        batch_size=batch_size,
        candidate_cusips=len(pending) + skipped_existing_cusips,
        queried_cusips=queried_cusips,
        mapped=MappingProxyType(mapped),
        unmapped_cusips=unmapped_cusips,
        skipped_existing_cusips=skipped_existing_cusips,
        skipped_existing_tickers=len(skipped_tickers),
        skipped_out_of_scope=skipped_out_of_scope,
        malformed_cusips=malformed_cusips,
        written_rows=written_rows,
    )
    logger.info(
        "openfigi_crosswalk_enrichment_complete",
        extra={
            "dry_run": result.dry_run,
            "batch_size": result.batch_size,
            "has_api_key": client.has_api_key,
            "candidate_cusips": result.candidate_cusips,
            "queried": result.queried_cusips,
            "mapped": len(result.mapped),
            "unmapped": result.unmapped_cusips,
            "skipped_existing_cusips": result.skipped_existing_cusips,
            "skipped_existing_tickers": result.skipped_existing_tickers,
            "skipped_out_of_scope": result.skipped_out_of_scope,
            "malformed_cusips": result.malformed_cusips,
            "written_rows": result.written_rows,
        },
    )
    return result
