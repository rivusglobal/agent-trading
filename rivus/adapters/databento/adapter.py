"""Databento US Equities Mini bar fetch source."""

from __future__ import annotations

import base64
import functools
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import List

import requests

from rivus.adapters.databento.constant import VENUE_TIMESERIES_URL
from rivus.adapters.local.http import (
    HTTP_TIMEOUT_SECONDS,
    BarRowTally,
    databento_price_to_float,
    date_string_utc,
    filter_sort_bars,
    normalize_datetime,
    require_http_success,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.row_cap import require_below_row_cap

DATABENTO_EQUITY_PROVIDER_NAME = "databento_equity"
DATABENTO_DEFAULT_DATASET = "DBEQ.BASIC"
DATABENTO_STYPE_RAW_SYMBOL = "raw_symbol"
DATABENTO_ENCODING_JSON = "json"
DATABENTO_ROW_LIMIT = 10000
DATABENTO_LIMIT = str(DATABENTO_ROW_LIMIT)
DATABENTO_TS_EVENT_NANOSECONDS = 1_000_000_000

DATABENTO_SCHEMA_BY_FREQUENCY = {
    "1m": "ohlcv-1m",
    "1h": "ohlcv-1h",
    "1d": "ohlcv-1d",
}

# Databento's ohlcv ``ts_event`` marks the interval START, matching the repo bar contract
# (``Bar.timestamp`` = interval start), so vendor timestamps pass through unchanged.


class DatabentoEquityBarFetchSource(BarFetchSource):
    """Databento historical API-backed US equity bar source."""

    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        dataset: str = DATABENTO_DEFAULT_DATASET,
    ) -> None:
        if not api_key:
            raise ValueError("DatabentoEquityBarFetchSource requires api_key")
        if not dataset:
            raise ValueError("DatabentoEquityBarFetchSource requires dataset")
        self._api_key = vendor_key(api_key)
        self._session = session or requests.Session()
        self._dataset = dataset

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        del kwargs
        schema = DATABENTO_SCHEMA_BY_FREQUENCY.get(frequency)
        if schema is None:
            raise ValueError(f"Unsupported Databento bar frequency {frequency!r}")
        symbol = symbol_from_instrument_id(instrument_id, DATABENTO_EQUITY_PROVIDER_NAME)
        auth = base64.b64encode(f"{self._api_key}:".encode()).decode()
        response = self._session.get(
            VENUE_TIMESERIES_URL,
            params={
                "dataset": self._dataset,
                "symbols": symbol,
                "schema": schema,
                "start": date_string_utc(start),
                "end": date_string_utc(end),
                "encoding": DATABENTO_ENCODING_JSON,
                "stype_in": DATABENTO_STYPE_RAW_SYMBOL,
                "limit": DATABENTO_LIMIT,
            },
            headers={"Authorization": f"Basic {auth}"},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        require_http_success(DATABENTO_EQUITY_PROVIDER_NAME, response)
        require_below_row_cap(
            DATABENTO_EQUITY_PROVIDER_NAME,
            instrument_id,
            sum(1 for line in response.text.splitlines() if line.strip()),
            DATABENTO_ROW_LIMIT,
        )
        return filter_sort_bars(
            _aggregate_databento_jsonl(instrument_id, response.text, frequency),
            start,
            end,
        )


def _databento_timestamp_from_row(row: dict) -> datetime:
    return datetime.fromtimestamp(
        int(row["hd"]["ts_event"]) / DATABENTO_TS_EVENT_NANOSECONDS,
        tz=timezone.utc,
    )


def _aggregate_databento_jsonl(instrument_id: str, text: str, frequency: str = "") -> list[Bar]:
    # Standing order 13: a malformed line, or a timestamp group whose rows cannot be
    # aggregated, is skipped loudly (BarRowTally); nothing usable at all still raises.
    tally = BarRowTally(DATABENTO_EQUITY_PROVIDER_NAME, instrument_id, frequency)
    grouped: defaultdict[datetime, list[dict]] = defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue

        def _parse(raw: str) -> tuple[datetime, dict]:
            row = json.loads(raw)
            # Vendor ``ts_event`` is the interval start and is preserved as
            # ``Bar.timestamp`` (start-aligned convention).
            return _databento_timestamp_from_row(row), row

        # tally.build counts a bad line; a good line is not a Bar yet, so it is routed
        # through the tally and unpacked below.
        parsed = tally.build(line, _parse)
        if parsed is not None:
            grouped[parsed[0]].append(parsed[1])

    bars: list[Bar] = []
    for timestamp, rows in grouped.items():
        bar = tally.build(rows, functools.partial(_bar_from_group, instrument_id, timestamp))
        if bar is not None:
            bars.append(bar)
    tally.finish(bars)
    return bars


def _bar_from_group(instrument_id: str, timestamp: datetime, rows: list[dict]) -> Bar:
    ordered_rows = sorted(rows, key=lambda row: int(row["hd"]["publisher_id"]))
    return Bar(
        instrument_id=instrument_id,
        timestamp=normalize_datetime(timestamp),
        open=databento_price_to_float(ordered_rows[0]["open"]),
        high=max(databento_price_to_float(row["high"]) for row in ordered_rows),
        low=min(databento_price_to_float(row["low"]) for row in ordered_rows),
        close=databento_price_to_float(ordered_rows[-1]["close"]),
        volume=float(sum(int(row["volume"]) for row in ordered_rows)),
    )
