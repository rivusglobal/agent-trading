"""``BasketClient``: the ONLY reader/writer of the ETF basket (constituent) store.

One flat parquet per ETF of all filing snapshots (deduped on ``(etf_instrument_id,
period_end, accession_number)``, sorted by ``filed_at``). Source: SEC N-PORT-P only; missing
data raises, never synthesized.

The cold store (written by ``basket_publisher``) is authoritative; the hot copy
``${RIVUS_DATA_ROOT}/basket/<safe_etf_id>.parquet`` (same relative key in cold) is refreshed
when cold is newer, compared once per client per ETF. Reads never touch EDGAR or Polygon.

``get_basket(etf_id, as_of)`` returns the LATEST ``filed_at <= as_of`` snapshot, NOT
``period_end`` (N-PORT lags ~60 days: ``period_end`` would be lookahead); ties by latest
``period_end``.

Honors ``RIVUS_BAR_NO_BACKFILL``: in the net-isolated child a hot miss fails loud and no
cold copy is attempted.

CSI 300 and CSI 500 live readers derive both baskets from one read of the spans object
(``csi_spans.SPANS_KEY``) held for the client's lifetime, without consulting or writing
shared hot copies or legacy cold basket objects. A sandboxed child reads the parquet its
parent prewarmed from that same spans snapshot.
"""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.storage.base import LastModifiedBackend, StorageBackend
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.baskets.csi_spans import (
    CSI_INDEX_CODE_BY_ETF,
    SPANS_KEY,
    csi_definitions,
    spans_from_bytes,
)
from rivus.core.market_data.baskets.errors import BasketNotFoundError
from rivus.core.market_data.baskets.types import (
    BasketConstituent,
    BasketDefinition,
    BasketSeries,
    BasketSource,
)
from rivus.core.market_data.hooks.live_fetch_hook import BAR_NO_BACKFILL_ENV, process_egress
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import get_rivus_data_root, s3_bucket_configured

logger = logging.getLogger(__name__)

# Mirrors RIVUS_BAR_CACHE_ROOT's role for HistoricalBarProvider: when set (by
# the sandboxed eval child, wired in rivus/application/research/alpha/alpha_eval.py), a
# BasketClient constructed with basket_root=None points at the parent's
# pre-warmed scratch cache instead of ${RIVUS_DATA_ROOT}/basket.
_BASKET_CACHE_ROOT_ENV = "RIVUS_BASKET_CACHE_ROOT"

_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9_\-]")

_PARQUET_COLUMNS = (
    "etf_instrument_id",
    "period_end",
    "filed_at",
    "source",
    "accession_number",
    "instrument_id",
    "weight",
    "shares",
    "market_value_usd",
)


def basket_safe_id(instrument_id: str) -> str:
    """Convert an instrument id to a filesystem-safe slug (mirrors bar/funding convention)."""
    return _UNSAFE_PATH_CHARS.sub("_", instrument_id)


def basket_cold_key(etf_instrument_id: str) -> str:
    """The cold-store key of this ETF's parquet."""
    return f"basket/{basket_safe_id(etf_instrument_id)}.parquet"


def _basket_parquet_path(etf_instrument_id: str, root: Path) -> Path:
    return root / f"{basket_safe_id(etf_instrument_id)}.parquet"


def _rows_from_definition(definition: BasketDefinition) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for constituent in definition.constituents:
        rows.append(
            {
                "etf_instrument_id": definition.etf_instrument_id,
                "period_end": pd.Timestamp(definition.period_end, tz="UTC"),
                "filed_at": pd.Timestamp(definition.filed_at).tz_convert("UTC"),
                "source": str(definition.source),
                "accession_number": definition.accession_number,
                "instrument_id": constituent.instrument_id,
                "weight": constituent.weight,
                "shares": constituent.shares,
                "market_value_usd": constituent.market_value_usd,
            }
        )
    return rows


def _series_from_frame(etf_instrument_id: str, frame: pd.DataFrame) -> BasketSeries:
    definitions: list[BasketDefinition] = []
    grouped = frame.groupby(["accession_number", "period_end", "filed_at"], sort=False)
    for (accession_number, period_end_ts, filed_at_ts), group in grouped:
        constituents = tuple(
            BasketConstituent(
                instrument_id=str(row.instrument_id),
                weight=None if pd.isna(row.weight) else float(row.weight),
                shares=None if pd.isna(row.shares) else float(row.shares),
                market_value_usd=(
                    None if pd.isna(row.market_value_usd) else float(row.market_value_usd)
                ),
            )
            for row in group.itertuples(index=False)
        )
        definitions.append(
            BasketDefinition(
                etf_instrument_id=etf_instrument_id,
                period_end=pd.Timestamp(period_end_ts).date(),
                filed_at=pd.Timestamp(filed_at_ts).to_pydatetime(),
                source=BasketSource(str(group["source"].iloc[0])),
                constituents=constituents,
                accession_number=str(accession_number),
            )
        )
    definitions.sort(key=lambda d: d.filed_at)
    return BasketSeries(etf_instrument_id=etf_instrument_id, definitions=tuple(definitions))


def merge_definitions(
    existing: pd.DataFrame | None, definitions: Sequence[BasketDefinition]
) -> pd.DataFrame:
    """Upsert ``definitions`` (ONE ETF, ONE source) into ``existing`` rows, sorted by ``filed_at``.

    Idempotent on ``(etf_instrument_id, period_end, accession_number, instrument_id)``. Refuses to
    mix sources: ``get_basket`` would otherwise pick across them silently.
    """
    etf_instrument_id = definitions[0].etf_instrument_id
    sources = {str(d.source) for d in definitions}
    new_rows = pd.concat(
        [
            pd.DataFrame(_rows_from_definition(d), columns=list(_PARQUET_COLUMNS))
            for d in definitions
        ],
        ignore_index=True,
    )
    if existing is None:
        combined = new_rows
    else:
        other_sources = set(existing["source"].astype(str)) - sources
        if other_sources or len(sources) > 1:
            raise ValueError(
                f"{etf_instrument_id!r} already holds snapshots from source(s) "
                f"{sorted(set(existing['source'].astype(str)))}; refusing to mix in "
                f"{sorted(sources)!r} (get_basket would pick across sources silently)"
            )
        combined = pd.concat([existing, new_rows], ignore_index=True)
    return combined.drop_duplicates(
        subset=["etf_instrument_id", "period_end", "accession_number", "instrument_id"],
        keep="last",
    ).sort_values(["filed_at", "instrument_id"])


def _get_cold_store_backend() -> StorageBackend | None:
    if not s3_bucket_configured():
        return None
    return get_storage_backend()


def _csi_parquet_from_spans(spans_bytes: bytes, index_code: str) -> bytes | None:
    definitions = csi_definitions(spans_from_bytes(spans_bytes), index_code)
    if not definitions:
        return None
    buffer = io.BytesIO()
    merge_definitions(None, definitions).to_parquet(buffer, index=False)
    return buffer.getvalue()


def get_storage_backend() -> StorageBackend:
    return market_paths.get_storage_backend()


class BasketClient:
    """The ONLY reader/writer of the ETF basket store."""

    def __init__(self, basket_root: Path | None = None) -> None:
        self._explicit_basket_root = basket_root is not None
        if basket_root is not None:
            self._basket_root = basket_root
        else:
            explicit = (read_process_env(_BASKET_CACHE_ROOT_ENV) or "").strip()
            self._basket_root = (
                Path(explicit).expanduser() if explicit else get_rivus_data_root() / "basket"
            )
        # Lazy per-ETF series cache (analogous to funding's ``_funding_cache``):
        # the parsed BasketSeries loads at most once per run per ETF. get_basket
        # does the as_of filtering client-side against this cached series — no
        # repeated disk I/O across a multi-timestamp replay.
        self._series_cache: dict[str, BasketSeries] = {}
        self._cold_checked: set[str] = set()
        self._csi_publication: bytes | None = None

    def has_coverage(self, etf_instrument_id: str) -> bool:
        """Return True iff the hot store, refreshed from the cold store, has this ETF's parquet."""
        if process_egress().open and etf_instrument_id in CSI_INDEX_CODE_BY_ETF:
            if self._csi_publication is not None:
                return True
            backend = _get_cold_store_backend()
            if backend is not None:
                if backend.exists(SPANS_KEY):
                    return True
                if not self._explicit_basket_root:
                    return False
                return _basket_parquet_path(etf_instrument_id, self._basket_root).exists()
        if process_egress().open:
            self._refresh_hot_from_cold(etf_instrument_id)
        path = _basket_parquet_path(etf_instrument_id, self._basket_root)
        return path.exists()

    def get_basket(self, etf_instrument_id: str, as_of: datetime) -> BasketDefinition:
        """Return the basket snapshot effective at ``as_of`` (AC3 no-lookahead policy)."""
        series = self._load_series(etf_instrument_id)
        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize("UTC")
        else:
            as_of_ts = as_of_ts.tz_convert("UTC")

        eligible = [
            d for d in series.definitions if pd.Timestamp(d.filed_at).tz_convert("UTC") <= as_of_ts
        ]
        if not eligible:
            earliest = series.definitions[0].filed_at if series.definitions else None
            raise ValueError(
                f"BasketClient.get_basket: no basket snapshot effective at or before "
                f"{as_of_ts.isoformat()} for {etf_instrument_id!r}. "
                f"Earliest available filed_at: {earliest}."
            )
        # Latest filed_at wins; ties break on latest period_end.
        best = max(eligible, key=lambda d: (d.filed_at, d.period_end))
        return best

    def earliest_filed_date(self, etf_instrument_id: str) -> date:
        """Return the UTC date of the earliest snapshot (the
        first date ``get_basket`` can answer).
        """
        series = self._load_series(etf_instrument_id)
        if not series.definitions:
            raise ValueError(
                f"BasketClient.earliest_filed_date: {etf_instrument_id!r} has no snapshots"
            )
        return pd.Timestamp(min(d.filed_at for d in series.definitions)).tz_convert("UTC").date()

    def earliest_filed_date_if_stored(self, etf_instrument_id: str) -> date | None:
        """``earliest_filed_date``, or ``None`` when no basket (or an empty one) is stored."""
        if etf_instrument_id not in self._series_cache and not self.has_coverage(etf_instrument_id):
            return None
        series = self._load_series(etf_instrument_id)
        if not series.definitions:
            return None
        return pd.Timestamp(min(d.filed_at for d in series.definitions)).tz_convert("UTC").date()

    def list_baskets(
        self, etf_instrument_id: str, start: date, end: date
    ) -> tuple[BasketDefinition, ...]:
        """Every snapshot effective at some point in ``[start, end]``: the one effective at
        ``start`` plus each filed in ``(start, end]``, ordered by ``filed_at`` (dates
        UTC-midnight anchored, ``end`` inclusive).
        """
        if start > end:
            raise ValueError(f"list_baskets requires start <= end, got {start} > {end}")
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC")
        opening = self.get_basket(etf_instrument_id, as_of=start_ts)
        later = [
            d
            for d in self._load_series(etf_instrument_id).definitions
            if start_ts < pd.Timestamp(d.filed_at).tz_convert("UTC") <= end_ts
        ]
        return (opening, *later)

    def ingest_filing(self, definition: BasketDefinition) -> None:
        """Append/upsert one filing snapshot (see ``ingest_filings``)."""
        self.ingest_filings((definition,))

    def ingest_filings(self, definitions: Sequence[BasketDefinition]) -> None:
        """Append/upsert snapshots of ONE ETF into its hot parquet in a single write."""
        etf_ids = {d.etf_instrument_id for d in definitions}
        if len(etf_ids) != 1:
            raise ValueError(
                f"BasketClient.ingest_filings needs exactly one ETF, got {sorted(etf_ids)}"
            )
        etf_instrument_id = next(iter(etf_ids))
        path = _basket_parquet_path(etf_instrument_id, self._basket_root)
        combined = merge_definitions(pd.read_parquet(path) if path.exists() else None, definitions)
        buffer = io.BytesIO()
        combined.to_parquet(buffer, index=False)
        self.install_hot_copy(etf_instrument_id, buffer.getvalue())

    def install_hot_copy(self, etf_instrument_id: str, parquet_bytes: bytes) -> None:
        """Atomically replace this ETF's hot parquet and drop its in-memory series."""
        dest = _basket_parquet_path(etf_instrument_id, self._basket_root)
        file_port = require_local_file_io()
        file_port.atomic_write_bytes(dest, parquet_bytes)
        self._series_cache.pop(etf_instrument_id, None)

    def _csi_publication_bytes(self, backend: StorageBackend) -> bytes:
        if self._csi_publication is None:
            try:
                self._csi_publication = backend.read_bytes(SPANS_KEY)
            except FileNotFoundError as exc:
                raise BasketNotFoundError(
                    f"CSI spans not found at {SPANS_KEY!r}; bootstrap the membership "
                    "store before reading a CSI basket."
                ) from exc
        return self._csi_publication

    def _load_csi_series(self, etf_instrument_id: str, backend: StorageBackend) -> BasketSeries:
        index_code = CSI_INDEX_CODE_BY_ETF[etf_instrument_id]
        series = BasketSeries(
            etf_instrument_id=etf_instrument_id,
            definitions=csi_definitions(
                spans_from_bytes(self._csi_publication_bytes(backend)), index_code
            ),
        )
        self._series_cache[etf_instrument_id] = series
        return series

    def _load_series(self, etf_instrument_id: str) -> BasketSeries:
        if etf_instrument_id in self._series_cache:
            return self._series_cache[etf_instrument_id]

        if process_egress().open and etf_instrument_id in CSI_INDEX_CODE_BY_ETF:
            backend = _get_cold_store_backend()
            if backend is not None:
                try:
                    return self._load_csi_series(etf_instrument_id, backend)
                except BasketNotFoundError:
                    path = _basket_parquet_path(etf_instrument_id, self._basket_root)
                    if not (self._explicit_basket_root and path.exists()):
                        raise
                    frame = pd.read_parquet(path)
                    series = _series_from_frame(etf_instrument_id, frame)
                    self._series_cache[etf_instrument_id] = series
                    return series

        path = _basket_parquet_path(etf_instrument_id, self._basket_root)
        if not process_egress().open:
            if not path.exists():
                raise BasketNotFoundError(
                    f"Basket parquet not found for {etf_instrument_id!r} at {path} and "
                    "basket backfill is disabled in this sandboxed process "
                    f"({BAR_NO_BACKFILL_ENV}=1). The trusted parent must prewarm the "
                    "basket cache before spawning this child."
                )
        else:
            self._refresh_hot_from_cold(etf_instrument_id)
            if not path.exists():
                raise BasketNotFoundError(
                    f"Basket parquet not found for {etf_instrument_id!r} in the hot store "
                    f"({path}) or the cold store. Baskets are published by the scheduled "
                    "nport_basket ingestion source; publish one into the local store with "
                    f"python -m rivus.adapters.sec.basket_publisher --etfs {etf_instrument_id}"
                )

        frame = pd.read_parquet(path)
        series = _series_from_frame(etf_instrument_id, frame)
        self._series_cache[etf_instrument_id] = series
        return series

    def _refresh_hot_from_cold(self, etf_instrument_id: str) -> None:
        """Copy the cold object over the hot parquet when it is missing or older (once per ETF)."""
        if etf_instrument_id in self._cold_checked:
            return
        self._install_hot_copy_if_stale(etf_instrument_id)
        self._cold_checked.add(etf_instrument_id)

    def _install_hot_copy_if_stale(self, etf_instrument_id: str) -> None:
        if etf_instrument_id in CSI_INDEX_CODE_BY_ETF:
            return
        backend = _get_cold_store_backend()
        if backend is None:
            return
        key = basket_cold_key(etf_instrument_id)
        if not backend.exists(key):
            return
        dest = _basket_parquet_path(etf_instrument_id, self._basket_root)
        if dest.exists():
            if not isinstance(backend, LastModifiedBackend):
                raise TypeError(
                    f"{type(backend).__name__} reports no last_modified; cannot compare"
                )
            hot_written = datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc)
            if hot_written >= backend.last_modified(key):
                return
        self.install_hot_copy(etf_instrument_id, backend.read_bytes(key))


def _read_prewarm_spans(cold_store_root: Path | None) -> bytes | None:
    if cold_store_root is not None:
        spans_path = cold_store_root / SPANS_KEY
        if spans_path.exists():
            file_port = require_local_file_io()
            return file_port.read_bytes(spans_path)
        return None
    backend = _get_cold_store_backend()
    if backend is not None and backend.exists(SPANS_KEY):
        return backend.read_bytes(SPANS_KEY)
    return None


def _prewarm_payload(
    etf_instrument_id: str, cold_store_root: Path | None, csi_spans: bytes | None
) -> bytes | None:
    if etf_instrument_id in CSI_INDEX_CODE_BY_ETF:
        if csi_spans is None:
            return None
        return _csi_parquet_from_spans(csi_spans, CSI_INDEX_CODE_BY_ETF[etf_instrument_id])
    if cold_store_root is not None:
        src = _basket_parquet_path(etf_instrument_id, cold_store_root)
        if src.exists():
            file_port = require_local_file_io()
            return file_port.read_bytes(src)
        return None
    backend = _get_cold_store_backend()
    key = basket_cold_key(etf_instrument_id)
    if backend is not None and backend.exists(key):
        return backend.read_bytes(key)
    return None


def prewarm_basket_cache(
    etf_instrument_ids: list[str],
    *,
    basket_root: Path,
    cold_store_root: Path | None = None,
) -> None:
    """Materialize every ETF's basket parquet into ``basket_root``.

    Never fetches EDGAR (the parent fetched before spawning); missing cold coverage fails
    loud.
    """
    file_port = require_local_file_io()
    csi_spans = (
        _read_prewarm_spans(cold_store_root)
        if any(etf in CSI_INDEX_CODE_BY_ETF for etf in etf_instrument_ids)
        else None
    )
    for etf_instrument_id in etf_instrument_ids:
        data = _prewarm_payload(etf_instrument_id, cold_store_root, csi_spans)
        if data is None:
            raise RuntimeError(
                f"prewarm_basket_cache: no basket data available for {etf_instrument_id!r} "
                "in the cold store; the trusted parent must ensure it "
                "(ensure_index_membership_covers) before prewarming."
            )
        file_port.atomic_write_bytes(_basket_parquet_path(etf_instrument_id, basket_root), data)
