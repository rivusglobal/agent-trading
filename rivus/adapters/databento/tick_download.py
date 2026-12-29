r"""Databento US-equity historical trades (schema ``trades``) -> tick archive.

Trade prints are stored as ``TradeTick`` via :class:`TickArchiveStore`:
``tick_archive/trade/databento_equity__AAPL/<YYYY-MM-DD>.parquet``.

Raw ``requests`` only (no ``databento`` client dependency). The API has no cursor: paging
advances ``start`` past the last ``ts_event`` (nanoseconds); page overlap is harmless because
:meth:`TickArchiveStore.append_trades` de-duplicates on ``trade_id``. A requested trading day
with zero prints raises; nothing is fabricated.

Usage:
    RIVUS_DATA_ROOT=/data python -m rivus.entry.jobs.market_data.databento_download_main \
        --channel trades --symbol AAPL --start <YYYY-MM-DD> --end <YYYY-MM-DD>

The API key is ``DATABENTO_KEY`` (env, else ``~/.env`` or ``$RIVUS_ENV_FILE``);
``DATABENTO_DATASET`` defaults to ``DBEQ.BASIC``.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import requests

from rivus.adapters.databento.adapter import (
    DATABENTO_EQUITY_PROVIDER_NAME,
    VENUE_TIMESERIES_URL,
)
from rivus.adapters.local.http import (
    require_http_success,
    vendor_key,
)
from rivus.core.market_data.ticks.day_range import EmptyDayError, SkippedDay, run_day_range
from rivus.core.market_data.ticks.records import TradeTick

logger = logging.getLogger(__name__)

NANO_PRICE_SCALE = Decimal(10) ** 9
DATABENTO_NS_PER_SECOND = 1_000_000_000
DATABENTO_DEFAULT_PAGE_SIZE = 10_000
DATABENTO_ENCODING_JSON = "json"

# Databento normalized trade side -> archive side contract ("buy"/"sell").
_SIDE_MAP = {"B": "buy", "S": "sell"}


def _iso_ns(ts: datetime) -> str:
    """ISO-8601 with 9 fractional digits from a datetime (microsecond source)."""
    ts = ts.astimezone(timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond * 1000:09d}Z"


def _iso_from_ns(ns: int) -> str:
    """ISO-8601 with full 9-digit fractional seconds from an epoch-ns integer."""
    seconds, nanos = divmod(ns, DATABENTO_NS_PER_SECOND)
    base = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return base.strftime("%Y-%m-%dT%H:%M:%S.") + f"{nanos:09d}Z"


def _env_or_envfile(name: str, default: str | None = None) -> str | None:
    """Resolve ``name`` from the environment, then from a dotenv-style file.

    The value is never logged or printed.
    """
    value = (os.environ.get(name) or "").strip()
    if value:
        return value
    env_file = Path((os.environ.get("RIVUS_ENV_FILE") or "").strip() or Path.home() / ".env")
    if not env_file.exists():
        return default
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        if key.strip() == name:
            return raw.strip().strip("\"'")
    return default


def databento_rows_to_ticks(instrument_id: str, rows: Iterable[dict]) -> list[TradeTick]:
    """Map Databento JSON trade records to :class:`TradeTick` archive records.

    Keeps executed prints only (``action == "T"`` when present) and converts 1e-9
    fixed-point prices to ``Decimal``. ``trade_id`` is ``publisher_id:sequence`` (there
    is no exchange trade id, and price/size/side/ts can collide on distinct prints);
    that composite is used only when ``sequence`` is absent. Side ``B``/``S`` map to
    ``buy``/``sell``; ``N`` (no aggressor) is preserved, replay does not use side.
    """
    pending: list[tuple[datetime, str, dict]] = []
    dropped_actions: dict[str, int] = {}
    for row in rows:
        header = row.get("hd") or {}
        action = row.get("action")
        if action is not None and action != "T":
            dropped_actions[str(action)] = dropped_actions.get(str(action), 0) + 1
            continue
        ts_event = int(header["ts_event"])
        timestamp = datetime.fromtimestamp(ts_event / DATABENTO_NS_PER_SECOND, tz=timezone.utc)
        publisher_id = int(header["publisher_id"])
        if row.get("sequence") is not None:
            trade_id = f"{publisher_id}:{row['sequence']}"
        else:
            trade_id = f"{publisher_id}:{ts_event}:{row['price']}:{row['size']}:{row['side']}"
        pending.append((timestamp, trade_id, row))
    for action, count in sorted(dropped_actions.items()):
        logger.info("Dropped %d non-trade action=%s rows", count, action)

    pending.sort(key=lambda item: (item[0], item[1]))
    ticks: list[TradeTick] = []
    for sequence, (timestamp, trade_id, row) in enumerate(pending):
        ticks.append(
            TradeTick(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                price=Decimal(str(row["price"])) / NANO_PRICE_SCALE,
                size=Decimal(str(row["size"])),
                side=_SIDE_MAP.get(str(row["side"]), str(row["side"]).lower()),
                trade_id=trade_id,
            )
        )
    return ticks


class DatabentoHistoricalTradeClient:
    """Dependency-free client for Databento historical trade downloads."""

    def __init__(
        self,
        api_key: str,
        dataset: str = "DBEQ.BASIC",
        session: requests.Session | None = None,
        page_size: int = DATABENTO_DEFAULT_PAGE_SIZE,
    ) -> None:
        if not api_key:
            raise ValueError("DatabentoHistoricalTradeClient requires api_key")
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
                "schema": "trades",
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

    def get_trades(self, symbols: str, start: datetime, end: datetime) -> list[dict]:
        """Fetch all trade rows in ``[start, end)``, paging by ``ts_event``."""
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


class DatabentoTickDownloader:
    """Downloads Databento trades day-by-day into the tick archive."""

    def __init__(self, store, client: DatabentoHistoricalTradeClient) -> None:
        self._store = store
        self._client = client
        #: Empty days skipped by the last ``download_range`` (standing order 13).
        self.skipped_days: list[SkippedDay] = []

    def download_day(self, symbol: str, day: date) -> int:
        """Download one UTC day of trades for ``symbol``. Returns prints written."""
        instrument_id = f"{DATABENTO_EQUITY_PROVIDER_NAME}:{symbol}"
        start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        rows = self._client.get_trades(symbol, start, end)
        if not rows:
            raise EmptyDayError(
                f"Databento returned no trades for {instrument_id} on "
                f"{day.isoformat()} (dataset {self._client.dataset}). "
                "Failing loud — never synthesize data."
            )
        ticks = databento_rows_to_ticks(instrument_id, rows)
        self._store.append_trades(ticks)
        logger.info(
            "Archived %d Databento trades for %s on %s",
            len(ticks),
            instrument_id,
            day.isoformat(),
        )
        return len(ticks)

    def download_range(self, symbol: str, start_day: date, end_day: date) -> int:
        """Download an inclusive UTC day range. Returns total prints written."""
        self.skipped_days.clear()
        return run_day_range(
            lambda day: self.download_day(symbol, day),
            start_day,
            end_day,
            label=f"databento_tick:{symbol}",
            skipped=self.skipped_days,
        )
