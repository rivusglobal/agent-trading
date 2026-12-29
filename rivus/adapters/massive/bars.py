"""Massive US equity bar fetch source, also the Polygon adapter's backend.

Requests ``adjusted=true`` explicitly: split-adjusted only (no dividends), the
declared daily-bar contract. As-traded closes are never requested.
"""

from __future__ import annotations

from datetime import datetime, time
from typing import List, NotRequired, TypedDict

import requests

from rivus.adapters.local.http import (
    BarRowTally,
    date_string_utc,
    filter_sort_bars,
    get_bar_response,
    parse_epoch_milliseconds,
    parse_optional_positive_vwap,
    parse_session_epoch_milliseconds,
    require_json_object,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.adapters.massive.constant import MASSIVE_API_BASE_URL
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.row_cap import require_below_row_cap
from rivus.core.market_data.constant import US_EQUITY_HISTORICAL_TICKERS

MASSIVE_EQUITY_PROVIDER_NAME = "massive_equity"
# Rows per aggregates answer; next_url paging is not followed, so an answer at the limit is refused.
MASSIVE_ROW_LIMIT = 50000

MASSIVE_AGG_FREQUENCY = {
    "1m": ("1", "minute"),
    "5m": ("5", "minute"),
    "15m": ("15", "minute"),
    "30m": ("30", "minute"),
    "1h": ("1", "hour"),
    "1d": ("1", "day"),
    "1w": ("1", "week"),
}


_MassiveBarRow = TypedDict(
    "_MassiveBarRow",
    {
        "t": int,
        "o": float,
        "h": float,
        "l": float,
        "c": float,
        "v": float,
        "vw": NotRequired[float | int | None],
    },
)


class _MassiveAggsPage(TypedDict):
    status: NotRequired[str]
    results: NotRequired[list[_MassiveBarRow]]


class MassiveEquityBarFetchSource(BarFetchSource):
    """Massive aggregate-bar API-backed US equity bar source."""

    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        api_base_url: str = MASSIVE_API_BASE_URL,
    ) -> None:
        if not api_key:
            raise ValueError("MassiveEquityBarFetchSource requires api_key")
        self._api_key = vendor_key(api_key)
        self._session = session or requests.Session()
        self._api_base_url = api_base_url.rstrip("/")

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        del kwargs
        multiplier_timespan = MASSIVE_AGG_FREQUENCY.get(frequency)
        if multiplier_timespan is None:
            raise ValueError(f"Unsupported Massive bar frequency {frequency!r}")
        multiplier, timespan = multiplier_timespan
        series = instrument_id.removeprefix(f"{MASSIVE_EQUITY_PROVIDER_NAME}:")
        if series in US_EQUITY_HISTORICAL_TICKERS:
            symbol, last_day = US_EQUITY_HISTORICAL_TICKERS[series]
            if start.date() > last_day:
                return []
            end = min(end, datetime.combine(last_day, time.max, tzinfo=end.tzinfo))
        else:
            symbol = symbol_from_instrument_id(instrument_id, MASSIVE_EQUITY_PROVIDER_NAME)
        url = (
            f"{self._api_base_url}/v2/aggs/ticker/{symbol}/range/"
            f"{multiplier}/{timespan}/{date_string_utc(start)}/{date_string_utc(end)}"
        )
        payload: _MassiveAggsPage = get_bar_response(
            self._session,
            MASSIVE_EQUITY_PROVIDER_NAME,
            url,
            params={
                # Split-adjusted (splits only, no dividends) — explicit contract.
                "adjusted": "true",
                "sort": "asc",
                "limit": str(MASSIVE_ROW_LIMIT),
            },
            headers={"Authorization": f"Bearer {self._api_key}"},
        ).json()
        require_json_object(MASSIVE_EQUITY_PROVIDER_NAME, payload)
        require_below_row_cap(
            MASSIVE_EQUITY_PROVIDER_NAME,
            instrument_id,
            len(payload.get("results", [])),
            MASSIVE_ROW_LIMIT,
        )
        if payload.get("status") not in {"OK", "DELAYED"}:
            raise ConnectionError(f"Massive bar request failed with status {payload.get('status')}")
        # Daily/weekly rows start at ET midnight (04:00Z/05:00Z); stamp the
        # session date at UTC midnight. Intraday rows are instants.
        parse_timestamp = (
            parse_session_epoch_milliseconds
            if frequency in SESSION_DATED_FREQUENCIES
            else parse_epoch_milliseconds
        )
        tally = BarRowTally(MASSIVE_EQUITY_PROVIDER_NAME, instrument_id, frequency)
        built = (
            tally.build(
                row,
                lambda r: Bar(
                    instrument_id=instrument_id,
                    timestamp=parse_timestamp(r["t"]),
                    open=float(r["o"]),
                    high=float(r["h"]),
                    low=float(r["l"]),
                    close=float(r["c"]),
                    volume=float(r["v"]),
                    vwap=parse_optional_positive_vwap(r.get("vw")),
                ),
            )
            for row in payload.get("results", [])
        )
        bars = [bar for bar in built if bar is not None]
        tally.finish(bars)
        stamps = [bar.timestamp for bar in bars]
        # Polygon's weekly-bar start day is unverified in-repo: a non-Monday
        # session date would be off the canonical grid, so refuse it.
        if frequency == "1w" and any(stamp.weekday() != 0 for stamp in stamps):
            raise ValueError(f"Massive returned non-Monday 1w session for {instrument_id!r}")
        if len(set(stamps)) != len(stamps):
            raise ValueError(
                f"Massive returned duplicate {frequency} sessions for {instrument_id!r}"
            )
        return filter_sort_bars(bars, start, end)
