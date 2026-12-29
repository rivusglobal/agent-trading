"""Cold-store overlay of the packaged CUSIP->ticker crosswalk (which is read-only).

Vendor-resolved rows persist to ``crosswalk/nport_cusip_overlay.csv`` with a
conditional write (a lost race raises ``StorageWriteConflictError``). Tickers are
normalised: Polygon's ``BRK.B`` is the catalog's ``BRK-B``.
"""

from __future__ import annotations

import csv
import io
import logging
from datetime import date
from pathlib import Path

from rivus.adapters.sec.crosswalk_store import (
    _FIELDNAMES,
    DEFAULT_CROSSWALK_PATH,
    PROVENANCE_HAND_VERIFIED,
    PROVENANCE_POLYGON,
    CusipCrosswalkStore,
)
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker

logger = logging.getLogger(__name__)

OVERLAY_KEY = "crosswalk/nport_cusip_overlay.csv"
# A flush that loses the conditional write re-reads the winner, unions by CUSIP and retries.
OVERLAY_FLUSH_ATTEMPTS = 3


class OverlayCusipCrosswalkStore(CusipCrosswalkStore):
    """Packaged crosswalk plus the cold-store overlay; writes go to the overlay only."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        packaged_path: Path = DEFAULT_CROSSWALK_PATH,
    ) -> None:
        if not isinstance(backend, ConditionalWriteBackend):
            raise TypeError(
                f"{type(backend).__name__} has no conditional writes; the crosswalk overlay "
                "cannot be written safely"
            )
        self._backend = backend
        self._overlay_version = ABSENT_VERSION
        self._packaged: dict[str, dict[str, str]] = {}
        super().__init__(packaged_path)

    def _load(self) -> dict[str, dict[str, str]]:
        rows = super()._load()
        self._packaged = {cusip: dict(row) for cusip, row in rows.items()}
        if not self._backend.exists(OVERLAY_KEY):
            return rows
        data, self._overlay_version = self._backend.read_bytes_with_version(OVERLAY_KEY)
        for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
            existing = rows.get(row["cusip"])
            if existing is not None and existing["provenance"] == PROVENANCE_HAND_VERIFIED:
                continue
            rows[row["cusip"]] = {name: row[name] for name in _FIELDNAMES}
        return rows

    def add_resolved(
        self, mapping: dict[str, str], *, date_resolved: date, provenance: str = PROVENANCE_POLYGON
    ) -> None:
        super().add_resolved(
            {cusip: canonical_us_equity_ticker(ticker) for cusip, ticker in mapping.items()},
            date_resolved=date_resolved,
            provenance=provenance,
        )

    def _merge_winner(self) -> None:
        """Re-read the overlay another publisher advanced and keep its rows we do not hold."""
        data, self._overlay_version = self._backend.read_bytes_with_version(OVERLAY_KEY)
        for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
            held = self._rows.get(row["cusip"])
            if held is not None and held != self._packaged.get(row["cusip"]):
                continue  # our own overlay row for this CUSIP wins
            if held is not None and held["provenance"] == PROVENANCE_HAND_VERIFIED:
                continue
            self._rows[row["cusip"]] = {name: row[name] for name in _FIELDNAMES}

    def _flush(self) -> None:
        for attempt in range(OVERLAY_FLUSH_ATTEMPTS):
            overlay = {
                cusip: row for cusip, row in self._rows.items() if row != self._packaged.get(cusip)
            }
            try:
                self._overlay_version = self._backend.write_bytes_if_match(
                    OVERLAY_KEY, self._render(overlay).encode("utf-8"), self._overlay_version
                )
            except StorageWriteConflictError:
                if attempt == OVERLAY_FLUSH_ATTEMPTS - 1:
                    raise
                self._merge_winner()
                continue
            logger.info(
                "crosswalk_overlay_flushed", extra={"key": OVERLAY_KEY, "rows": len(overlay)}
            )
            return
