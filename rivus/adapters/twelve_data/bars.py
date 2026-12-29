"""Twelve Data US equity bar fetch source.

Daily/weekly/monthly bars are split- AND dividend-adjusted at the source with no
parameter to change it; intraday bars are unadjusted. The extra dividend adjustment
is accepted within the split-only daily-bar contract
(``TWELVE_DATA_DAILY_ADJUSTED``).
"""

from __future__ import annotations

from datetime import datetime
from typing import List, NotRequired, TypedDict

import requests

from rivus.adapters.local.http import (
    bar_from_values,
    date_string_utc,
    filter_sort_bars,
    get_bar_response,
    parse_provider_datetime,
    require_json_object,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.adapters.twelve_data.constant import TWELVE_DATA_TIME_SERIES_URL
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.row_cap import require_below_row_cap
from rivus.core.market_data.clients.types import OhlcvValues

TWELVE_DATA_EQUITY_PROVIDER_NAME = "twelve_data_equity"
TWELVE_DATA_ROW_LIMIT = 5000
TWELVE_DATA_OUTPUT_SIZE = str(TWELVE_DATA_ROW_LIMIT)

TWELVE_DATA_INTERVAL_BY_FREQUENCY = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "1d": "1day",
    "1w": "1week",
}

# Twelve Data returns HTTP 400 with this exact message when a requested window
# has no data for the instrument (e.g. the window predates its listing date),
# not to signal a genuine fetch failure. Empirically confirmed against the
# live API with the production credential. Any other HTTP 400 (bad symbol,
# bad API key) or non-400 status must continue to raise ``ConnectionError``.
TWELVE_DATA_NO_DATA_HTTP_STATUS = 400
TWELVE_DATA_NO_DATA_MESSAGE = "No data is available on the specified dates"


def _is_twelve_data_no_data_error(error: ConnectionError) -> bool:
    message = str(error)
    return (
        f"HTTP {TWELVE_DATA_NO_DATA_HTTP_STATUS}:" in message
        and TWELVE_DATA_NO_DATA_MESSAGE in message
    )


_DATE_ONLY_LENGTH = len("YYYY-MM-DD")


def _parse_row_datetime(value: str) -> datetime:
    """Date-only labels (daily/weekly rows) are UTC session dates, never host-local time."""
    if len(value) == _DATE_ONLY_LENGTH:
        value = f"{value}T00:00:00Z"
    return parse_provider_datetime(value)


class _TwelveDataRow(TypedDict):
    datetime: str
    open: str
    high: str
    low: str
    close: str
    volume: str


class _TwelveDataSeries(TypedDict):
    status: NotRequired[str]
    message: NotRequired[str]
    values: NotRequired[list[_TwelveDataRow]]


class TwelveDataEquityBarFetchSource(BarFetchSource):
    """Twelve Data time-series API-backed US equity bar source."""

    def __init__(self, api_key: str, session: requests.Session | None = None) -> None:
        if not api_key:
            raise ValueError("TwelveDataEquityBarFetchSource requires api_key")
        self._api_key = vendor_key(api_key)
        self._session = session or requests.Session()

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        del kwargs
        interval = TWELVE_DATA_INTERVAL_BY_FREQUENCY.get(frequency)
        if interval is None:
            raise ValueError(f"Unsupported Twelve Data bar frequency {frequency!r}")
        symbol = symbol_from_instrument_id(instrument_id, TWELVE_DATA_EQUITY_PROVIDER_NAME)
        try:
            payload: _TwelveDataSeries = get_bar_response(
                self._session,
                TWELVE_DATA_EQUITY_PROVIDER_NAME,
                TWELVE_DATA_TIME_SERIES_URL,
                params={
                    "symbol": symbol,
                    "interval": interval,
                    "start_date": date_string_utc(start),
                    "end_date": date_string_utc(end),
                    "outputsize": TWELVE_DATA_OUTPUT_SIZE,
                    "apikey": self._api_key,
                },
            ).json()
            require_json_object(TWELVE_DATA_EQUITY_PROVIDER_NAME, payload)
        except ConnectionError as error:
            # Builtin ConnectionError, not requests.exceptions.ConnectionError
            # (an unrelated class) -- this is exactly what require_http_success
            # raises for a non-2xx status. A real dropped-connection/DNS fault
            # raises requests.exceptions.ConnectionError instead and is
            # correctly NOT caught here.
            if _is_twelve_data_no_data_error(error):
                return []
            raise
        if payload.get("status") == "error":
            raise ConnectionError(
                f"Twelve Data bar request failed: {redact_vendor_text(payload['message'])}"
            )
        require_below_row_cap(
            TWELVE_DATA_EQUITY_PROVIDER_NAME,
            instrument_id,
            len(payload.get("values", [])),
            TWELVE_DATA_ROW_LIMIT,
        )
        bars = [
            bar_from_values(
                instrument_id,
                _parse_row_datetime(row["datetime"]),
                OhlcvValues(row["open"], row["high"], row["low"], row["close"], row["volume"]),
            )
            for row in payload.get("values", [])
        ]
        return filter_sort_bars(bars, start, end)
