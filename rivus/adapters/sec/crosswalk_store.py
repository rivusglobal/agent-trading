"""CUSIP->ticker crosswalk store with provenance, plus Polygon enrichment.

A ``hand_verified`` row always wins: a conflicting vendor ticker is logged and the
hand-verified one kept. Writes are atomic and idempotent. The vendor is consulted
only before parsing (:func:`resolve_missing_cusips`), so parsing stays network-free.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from datetime import date
from pathlib import Path

from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker
from rivus.core.market_data.fields.ingestion.constant import CROSSWALK_PROVENANCE_POLYGON
from rivus.core.market_data.instruments.crosswalk_types import CusipMappingClientProtocol

logger = logging.getLogger(__name__)

_CROSSWALK_FILENAME = "nport_cusip_crosswalk.csv"
_PRIVATE_CROSSWALK_FILENAME = "nport_cusip_crosswalk_private.csv"


def resolve_crosswalk_path(data_dir: Path | None = None) -> Path:
    """Return the private sibling crosswalk CSV when present, else the public file."""
    base = Path(__file__).parent if data_dir is None else data_dir
    private_path = base / _PRIVATE_CROSSWALK_FILENAME
    return private_path if private_path.is_file() else base / _CROSSWALK_FILENAME


# The shipped static crosswalk (also read by nport_edgar_client).
_PRIVATE_CROSSWALK_PATH = Path(__file__).parent / _PRIVATE_CROSSWALK_FILENAME
DEFAULT_CROSSWALK_PATH = resolve_crosswalk_path()

PROVENANCE_HAND_VERIFIED = "hand_verified"
PROVENANCE_POLYGON = CROSSWALK_PROVENANCE_POLYGON

_FIELDNAMES = ("cusip", "ticker", "issuer_name", "provenance", "date_resolved", "verified_via")


class CusipCrosswalkStore:
    """Static CUSIP->ticker crosswalk backed by a provenance-columned CSV."""

    def __init__(self, path: Path = DEFAULT_CROSSWALK_PATH) -> None:
        self._path = Path(path)
        self._rows: dict[str, dict[str, str]] = self._load()

    def _load(self) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}
        with open(self._path, newline="") as f:
            for row in csv.DictReader(f):
                rows[row["cusip"]] = {name: row.get(name, "") or "" for name in _FIELDNAMES}
        return rows

    def resolve(self, cusip: str) -> str | None:
        """Return the ticker for ``cusip`` or ``None`` if not in the crosswalk."""
        row = self._rows.get(cusip)
        if row is None:
            return None
        return row["ticker"] or None

    def known_cusips(self) -> frozenset[str]:
        """Return every CUSIP currently mapped to a non-empty ticker."""
        return frozenset(cusip for cusip, row in self._rows.items() if row["ticker"])

    def known_tickers(self) -> frozenset[str]:
        """Return every canonical US equity ticker currently present in the crosswalk."""
        return frozenset(
            canonical_us_equity_ticker(row["ticker"])
            for row in self._rows.values()
            if row["ticker"]
        )

    def add_resolved(
        self, mapping: dict[str, str], *, date_resolved: date, provenance: str = PROVENANCE_POLYGON
    ) -> None:
        """Add vendor-resolved rows (stamped ``provenance``); hand-verified rows always win on
        conflict.
        Idempotent; an agreeing vendor row leaves a hand-verified row ``hand_verified``.
        """
        changed = False
        for cusip, ticker in mapping.items():
            existing = self._rows.get(cusip)
            if existing is not None and existing["provenance"] == PROVENANCE_HAND_VERIFIED:
                if existing["ticker"] != ticker:
                    logger.warning(
                        "crosswalk_conflict_hand_verified_wins",
                        extra={
                            "cusip": cusip,
                            "hand_verified_ticker": existing["ticker"],
                            "vendor_ticker": ticker,
                        },
                    )
                # Agree or conflict: hand-verified row is authoritative, untouched.
                continue
            new_row = {
                "cusip": cusip,
                "ticker": ticker,
                "issuer_name": existing["issuer_name"] if existing else "",
                "provenance": provenance,
                "date_resolved": date_resolved.isoformat(),
                "verified_via": existing["verified_via"] if existing else "",
            }
            if existing != new_row:
                self._rows[cusip] = new_row
                changed = True
        if changed:
            self._flush()

    @staticmethod
    def _render(rows: dict[str, dict[str, str]]) -> str:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(_FIELDNAMES), lineterminator="\r\n")
        writer.writeheader()
        for cusip in sorted(rows):
            writer.writerow(rows[cusip])
        return buffer.getvalue()

    def _flush(self) -> None:
        tmp_path = self._path.with_suffix(self._path.suffix + f".tmp.{os.getpid()}")
        with open(tmp_path, "w", newline="") as f:
            f.write(self._render(self._rows))
        os.replace(tmp_path, self._path)
        logger.info("crosswalk_flushed", extra={"path": str(self._path), "rows": len(self._rows)})


def resolve_missing_cusips(
    *,
    client: CusipMappingClientProtocol,
    store: CusipCrosswalkStore,
    cusips: list[str],
    today: date,
    provenance: str = PROVENANCE_POLYGON,
) -> set[str]:
    """Resolve crosswalk-missing CUSIPs via the vendor, persist hits, return the rest."""
    missing = [c for c in dict.fromkeys(cusips) if store.resolve(c) is None]
    if not missing:
        return set()
    resolved = client.map_cusips(missing)
    if resolved:
        store.add_resolved(resolved, date_resolved=today, provenance=provenance)
    still_unresolved = {c for c in missing if c not in resolved}
    logger.info(
        "crosswalk_enrichment_complete",
        extra={
            "requested": len(missing),
            "resolved": len(resolved),
            "unresolved": len(still_unresolved),
        },
    )
    return still_unresolved
