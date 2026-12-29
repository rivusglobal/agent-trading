r"""Databento US-equity historical MBP-10 depth (schema ``mbp-10``) -> tick archive.

Top-10 book snapshots are stored as ``BookL2Tick`` via :class:`TickArchiveStore`, in the same
layout as the OKX capture path:
``tick_archive/book_l2/databento_equity__AAPL/<YYYY-MM-DD>.parquet``.

Same HTTP auth and ``ts_event`` paging as ``tick_download``. A requested trading day with zero
snapshots raises; nothing is fabricated.

Usage:
    RIVUS_DATA_ROOT=/data python -m rivus.entry.jobs.market_data.databento_download_main \
        --channel depth --symbol AAPL --start <YYYY-MM-DD> --end <YYYY-MM-DD>
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Iterable

import requests

from rivus.adapters.databento.adapter import (
    DATABENTO_EQUITY_PROVIDER_NAME,
    VENUE_TIMESERIES_URL,
)
from rivus.adapters.databento.tick_download import (
    DATABENTO_DEFAULT_PAGE_SIZE,
    DATABENTO_ENCODING_JSON,
    DATABENTO_NS_PER_SECOND,
    NANO_PRICE_SCALE,
    _iso_from_ns,
    _iso_ns,
)
from rivus.adapters.local.http import (
    require_http_success,
    vendor_key,
)
from rivus.core.market_data.ticks.day_range import EmptyDayError, SkippedDay, run_day_range
from rivus.core.market_data.ticks.records import BookL2Tick

logger = logging.getLogger(__name__)

MBP10_LEVEL_COUNT = 10


def databento_rows_to_books(instrument_id: str, rows: Iterable[dict]) -> list[BookL2Tick]:
    """Map Databento MBP-10 JSON rows to :class:`BookL2Tick` archive records.

    Each row already carries the full top-10 book state as of that event
    (``levels``, best-first per side, as reported by the vendor). A level with
    ``size == 0`` is an undefined/empty slot (e.g. fewer than 10 resting
    orders) and is dropped rather than archived as a real quote.
    """
    books: list[BookL2Tick] = []
    for row in rows:
        ts_event = int(row["hd"]["ts_event"])
        timestamp = datetime.fromtimestamp(ts_event / DATABENTO_NS_PER_SECOND, tz=timezone.utc)
        bids: list[tuple[Decimal, Decimal]] = []
        asks: list[tuple[Decimal, Decimal]] = []
        for level in row["levels"][:MBP10_LEVEL_COUNT]:
            if int(level["bid_sz"]) > 0:
                bids.append(
                    (
                        Decimal(str(level["bid_px"])) / NANO_PRICE_SCALE,
                        Decimal(str(level["bid_sz"])),
                    )
                )
            if int(level["ask_sz"]) > 0:
                asks.append(
                    (
                        Decimal(str(level["ask_px"])) / NANO_PRICE_SCALE,
                        Decimal(str(level["ask_sz"])),
                    )
                )
        books.append(
            BookL2Tick(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=int(row["sequence"]),
                bids=bids,
                asks=asks,
            )
        )
    return books


class DatabentoHistoricalDepthClient:
    """Dependency-free client for Databento MBP-10 historical downloads."""

    def __init__(
        self,
        api_key: str,
        dataset: str = "DBEQ.BASIC",
        session: requests.Session | None = None,
        page_size: int = DATABENTO_DEFAULT_PAGE_SIZE,
    ) -> None:
        if not api_key:
            raise ValueError("DatabentoHistoricalDepthClient requires api_key")
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        self._api_key = vendor_key(api_key)
        self.dataset = dataset
        self._session = session or requests.Session()
        self._page_size = page_size

    def _fetch_window(self, symbols: str, start_iso: str, end_iso: str) -> list[dict]:
        auth = base64.b64encode(f"{self._api_key}:".encode()).decode()
        response = self._session.get(
            VENUE_TIMESERIES_URL,
            params={
                "dataset": self.dataset,
                "symbols": symbols,
                "schema": "mbp-10",
                "start": start_iso,
                "end": end_iso,
                "encoding": DATABENTO_ENCODING_JSON,
                "stype_in": "raw_symbol",
                "limit": str(self._page_size),
            },
            headers={"Authorization": f"Basic {auth}"},
            timeout=60,
        )
        require_http_success("databento_equity", response)
        rows: list[dict] = []
        for line in response.text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def get_snapshots(self, symbols: str, start: datetime, end: datetime) -> list[dict]:
        """Fetch all MBP-10 rows in ``[start, end)``, paging by ``ts_event``."""
        if end <= start:
            raise ValueError(f"end ({end}) must be after start ({start})")
        cursor_ns = int(start.timestamp() * DATABENTO_NS_PER_SECOND)
        end_ns = int(end.timestamp() * DATABENTO_NS_PER_SECOND)
        end_iso = _iso_ns(end)
        rows: list[dict] = []
        while cursor_ns < end_ns:
            page = self._fetch_window(symbols, _iso_from_ns(cursor_ns), end_iso)
            if not page:
                break
            rows.extend(page)
            last_ts = max(int(row["hd"]["ts_event"]) for row in page)
            cursor_ns = last_ts + 1
            if len(page) < self._page_size:
                break
        return rows


class DatabentoDepthDownloader:
    """Downloads Databento MBP-10 depth day-by-day into the tick archive."""

    def __init__(self, store, client: DatabentoHistoricalDepthClient) -> None:
        self._store = store
        self._client = client
        #: Empty days skipped by the last ``download_range`` (standing order 13).
        self.skipped_days: list[SkippedDay] = []

    def download_day(self, symbol: str, day: date) -> int:
        """Download one UTC day of MBP-10 snapshots for ``symbol``."""
        instrument_id = f"{DATABENTO_EQUITY_PROVIDER_NAME}:{symbol}"
        start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        rows = self._client.get_snapshots(symbol, start, end)
        if not rows:
            raise EmptyDayError(
                f"Databento returned no MBP-10 snapshots for {instrument_id} on "
                f"{day.isoformat()} (dataset {self._client.dataset}). "
                "Failing loud — never synthesize data."
            )
        books = databento_rows_to_books(instrument_id, rows)
        self._store.append_books(books)
        logger.info(
            "Archived %d Databento MBP-10 snapshots for %s on %s",
            len(books),
            instrument_id,
            day.isoformat(),
        )
        return len(books)

    def download_range(self, symbol: str, start_day: date, end_day: date) -> int:
        """Download an inclusive UTC day range. Returns total snapshots written."""
        self.skipped_days.clear()
        return run_day_range(
            lambda day: self.download_day(symbol, day),
            start_day,
            end_day,
            label=f"databento_depth:{symbol}",
            skipped=self.skipped_days,
        )
