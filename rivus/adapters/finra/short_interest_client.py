"""FINRA consolidated short interest client (bi-monthly settlement position).

Public Query API (no key, quoted CSV), at most 5000 rows per request, paged by
``offset`` until a short page. A settlement date with no data returns 204 with an
empty body (never 404): the fetch returns ``None`` only then; other non-2xx raise.
"""

from __future__ import annotations

import csv
import io
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

import requests

from rivus.adapters.finra.constant import (
    FINRA_HTTP_MAX_ATTEMPTS,
    FINRA_HTTP_RETRY_AFTER_CAP_SECONDS,
    FINRA_HTTP_RETRY_BASE_DELAY_SECONDS,
    FINRA_HTTP_RETRY_MAX_DELAY_SECONDS,
    FINRA_HTTP_RETRYABLE_STATUSES,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER, parse_retry_after_seconds
from rivus.core.market_data.fields.ingestion.vendor_decimal import (
    MalformedVendorNumericError,
    parse_vendor_decimal,
)

logger = logging.getLogger(__name__)

FINRA_SHORT_INTEREST_URL = (
    "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
)

_HTTP_TIMEOUT_SECONDS = 30
_PAGE_LIMIT = 5000  # FINRA's confirmed record-max-limit.
_NO_CONTENT_STATUS = 204
# Sanity cap on pagination: FINRA's whole-market OTC short-interest universe
# is a few thousand symbols (well under 50 * 5000 = 250,000 rows). A
# pathological response that never shrinks below _PAGE_LIMIT must raise
# loudly rather than loop unboundedly.
_MAX_PAGES = 50

_SYMBOL_COLUMN = "symbolCode"
_SHORT_POSITION_COLUMN = "currentShortPositionQuantity"
_STOCK_SPLIT_FLAG_COLUMN = "stockSplitFlag"
_STOCK_SPLIT_FLAG_VALUE = "S"


@dataclass(frozen=True)
class FinraShortInterestRecord:
    """One symbol's reported short position for one FINRA settlement date."""

    symbol: str
    settlement_date: date
    current_short_position: Decimal
    stock_split: bool = False

    def __post_init__(self) -> None:
        if self.current_short_position < 0:
            raise ValueError(
                f"current_short_position for {self.symbol!r} on {self.settlement_date} "
                f"must be non-negative, got {self.current_short_position}"
            )


@dataclass(frozen=True)
class FinraMalformedRow:
    """A snapshot row whose numeric cell failed the parse rule (``error`` says which).

    Kept in the snapshot under its symbol instead of raised while parsing: one bad row of
    the whole-market snapshot must fail only the entry that needs that symbol, never every
    entry that fetched the snapshot.
    """

    symbol: str
    settlement_date: date
    error: MalformedVendorNumericError


FinraSnapshotRow = FinraShortInterestRecord | FinraMalformedRow


@runtime_checkable
class FinraShortInterestClient(Protocol):
    """Fetches FINRA's whole-market short-interest snapshot for one settlement date."""

    def fetch_settlement_snapshot(
        self, settlement_date: date
    ) -> dict[str, FinraSnapshotRow] | None:
        """Return ``{raw_ticker: record-or-malformed-row}`` for every symbol reported on
        ``settlement_date``, or ``None`` when FINRA has no data for that exact
        date (confirmed empty, e.g. not a real settlement date)."""
        ...


class HttpFinraShortInterestClient:
    """Real FINRA Query API client. No credential; ``session`` and ``sleep`` injectable for tests.

    Caches completed whole-market snapshots by ``settlement_date`` for the lifetime of this client
    instance (one per ingestion run via ``SharedClientPool``), so per-instrument entries do not
    re-download the entire 20k-symbol FINRA table hundreds of times per run. Failed fetches are
    never cached.
    """

    def __init__(
        self,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._session = session or requests.Session()
        self._sleep = sleep
        self._cache_lock = threading.Lock()
        self._snapshot_cache: dict[date, dict[str, FinraSnapshotRow] | None] = {}

    def fetch_settlement_snapshot(
        self, settlement_date: date
    ) -> dict[str, FinraSnapshotRow] | None:
        with self._cache_lock:
            if settlement_date in self._snapshot_cache:
                return self._snapshot_cache[settlement_date]
            snapshot = self._download_settlement_snapshot(settlement_date)
            self._snapshot_cache[settlement_date] = snapshot
            return snapshot

    def _download_settlement_snapshot(
        self, settlement_date: date
    ) -> dict[str, FinraSnapshotRow] | None:
        records: dict[str, FinraSnapshotRow] = {}
        for row in self.fetch_settlement_rows(settlement_date):
            record = _record_from_row(row, settlement_date)
            records[record.symbol] = record
        if not records:
            return None
        logger.info(
            "finra_short_interest_snapshot_fetched",
            extra={"settlement_date": settlement_date.isoformat(), "symbols": len(records)},
        )
        return records

    def fetch_settlement_rows(self, settlement_date: date) -> list[dict[str, str]]:
        """Every raw CSV row FINRA holds for ``settlement_date`` (uncached); empty when none."""
        collected: list[dict[str, str]] = []
        offset = 0
        for _page in range(_MAX_PAGES):
            rows = self._fetch_page(settlement_date, offset=offset)
            collected.extend(rows)
            if len(rows) < _PAGE_LIMIT:
                return collected
            offset += _PAGE_LIMIT
        else:
            raise RuntimeError(
                f"FINRA short interest pagination exceeded {_MAX_PAGES} pages for "
                f"settlement_date={settlement_date.isoformat()} -- pathological response, "
                "aborting rather than looping unboundedly."
            )

    def _fetch_page(self, settlement_date: date, *, offset: int) -> list[dict[str, str]]:
        body: dict[str, Any] = {
            "limit": _PAGE_LIMIT,
            "offset": offset,
            "compareFilters": [
                {
                    "compareType": "EQUAL",
                    "fieldName": "settlementDate",
                    "fieldValue": settlement_date.isoformat(),
                }
            ],
        }
        for attempt in range(1, FINRA_HTTP_MAX_ATTEMPTS + 1):
            last = attempt == FINRA_HTTP_MAX_ATTEMPTS
            # try/except confined to the HTTP boundary (indeterministic I/O).
            try:
                response = self._session.post(
                    FINRA_SHORT_INTEREST_URL, json=body, timeout=_HTTP_TIMEOUT_SECONDS
                )
            except requests.RequestException as exc:
                if last:
                    raise ConnectionError(
                        f"FINRA short interest request failed for {FINRA_SHORT_INTEREST_URL}: {exc}"
                    ) from exc
                self._backoff(attempt, stored_class_name(exc), None, settlement_date, offset)
                continue

            if response.status_code == _NO_CONTENT_STATUS:
                return []
            if response.status_code == 200:
                if not response.text.strip():
                    return []
                return list(csv.DictReader(io.StringIO(response.text)))
            if response.status_code in FINRA_HTTP_RETRYABLE_STATUSES and not last:
                self._backoff(
                    attempt,
                    f"HTTP {response.status_code}",
                    response.headers.get(RETRY_AFTER_HEADER),
                    settlement_date,
                    offset,
                )
                continue
            raise ConnectionError(
                f"FINRA short interest request failed with HTTP {response.status_code} for "
                f"{FINRA_SHORT_INTEREST_URL}: {response.text[:240]}"
            )
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _backoff(
        self,
        attempt: int,
        cause: str,
        retry_after: str | None,
        settlement_date: date,
        offset: int,
    ) -> None:
        delay = min(
            FINRA_HTTP_RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1),
            FINRA_HTTP_RETRY_MAX_DELAY_SECONDS,
        )
        hinted = parse_retry_after_seconds(retry_after)
        if hinted is not None:
            delay = min(max(delay, hinted), FINRA_HTTP_RETRY_AFTER_CAP_SECONDS)
        logger.warning(
            "finra_short_interest_http_retry",
            extra={
                "attempt": attempt,
                "max_attempts": FINRA_HTTP_MAX_ATTEMPTS,
                "cause": cause,
                "delay_s": delay,
                "settlement_date": settlement_date.isoformat(),
                "offset": offset,
            },
        )
        self._sleep(delay)


def _record_from_row(row: dict[str, str], settlement_date: date) -> FinraSnapshotRow:
    symbol = row[_SYMBOL_COLUMN]
    # Vendor-parse boundary: the only try/except here. A bad numeric cell becomes a typed
    # marker for this symbol, not a raise, so it cannot abort the whole-market snapshot.
    try:
        shares = parse_vendor_decimal(row[_SHORT_POSITION_COLUMN], field=_SHORT_POSITION_COLUMN)
        if shares < 0:
            raise MalformedVendorNumericError(
                _SHORT_POSITION_COLUMN, row[_SHORT_POSITION_COLUMN], "negative short position"
            )
    except MalformedVendorNumericError as exc:
        return FinraMalformedRow(symbol=symbol, settlement_date=settlement_date, error=exc)
    raw_split_flag = row[_STOCK_SPLIT_FLAG_COLUMN] if _STOCK_SPLIT_FLAG_COLUMN in row else ""
    stock_split = bool(raw_split_flag) and raw_split_flag.strip().upper() == _STOCK_SPLIT_FLAG_VALUE
    return FinraShortInterestRecord(
        symbol=symbol,
        settlement_date=settlement_date,
        current_short_position=shares,
        stock_split=stock_split,
    )
