"""Alpaca US equity bar fetch source."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, NotRequired, TypedDict

import requests

from rivus.adapters.alpaca.constant import VENUE_STOCK_BARS_URL
from rivus.adapters.alpaca.trading.gateway_port import require_unmanaged_alpaca_direct_signing
from rivus.adapters.local.http import (
    US_EQUITY_SESSION_TIMEZONE,
    BarRowTally,
    filter_sort_bars,
    get_bar_response,
    isoformat_utc,
    parse_optional_positive_vwap,
    parse_provider_datetime,
    require_json_object,
    session_date_at_utc_midnight,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.fetch.errors import VenueHTTPError

ALPACA_EQUITY_PROVIDER_NAME = "alpaca_equity"
# Split-adjusted, dividend-unadjusted daily bars are the declared US-equity contract. Alpaca's
# ``adjustment`` parameter accepts raw|split|dividend|all and defaults to ``raw``; we send ``split``
# EXPLICITLY so a vendor default change can never silently reintroduce as-traded closes that show a
# fake -90% day on split dates (e.g. NVDA's 10:1 split). ``split`` adjusts for stock splits only —
# not dividends — which is exactly the split-only contract.
ALPACA_ADJUSTMENT_SPLIT = "split"
ALPACA_PAGE_LIMIT = "10000"
# Alpaca refuses SIP data newer than 15 minutes on a plan without the real-time SIP subscription
# (HTTP 403 with this text). The refusal depends on the request's ``end``, so the one retry asks
# for the delayed window the plan allows instead of a vendor with different bars.
ALPACA_RECENT_SIP_REFUSAL = "subscription does not permit querying recent SIP data"
ALPACA_SIP_DELAY = timedelta(minutes=16)
HTTP_FORBIDDEN = 403

ALPACA_FREQUENCY_TO_TIMEFRAME = {
    "1m": "1Min",
    "5m": "5Min",
    "10m": "10Min",
    "15m": "15Min",
    "30m": "30Min",
    "1h": "1Hour",
    "1d": "1Day",
    "1w": "1Week",
}


_AlpacaBarRow = TypedDict(
    "_AlpacaBarRow",
    {
        "t": str,
        "o": float,
        "h": float,
        "l": float,
        "c": float,
        "v": float,
        "vw": NotRequired[float | int | None],
    },
)


class _AlpacaBarsPage(TypedDict):
    bars: NotRequired[dict[str, list[_AlpacaBarRow]]]
    next_page_token: NotRequired[str | None]


class AlpacaEquityBarFetchSource(BarFetchSource):
    """Alpaca Market Data API-backed US equity bar source."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("AlpacaEquityBarFetchSource requires api_key")
        if not api_secret:
            raise ValueError("AlpacaEquityBarFetchSource requires api_secret")
        self._api_key = vendor_key(api_key)
        self._api_secret = vendor_key(api_secret)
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
        require_unmanaged_alpaca_direct_signing("AlpacaEquityBarFetchSource.fetch_window")
        timeframe = ALPACA_FREQUENCY_TO_TIMEFRAME.get(frequency)
        if timeframe is None:
            raise ValueError(f"Unsupported Alpaca bar frequency {frequency!r}")
        symbol = symbol_from_instrument_id(instrument_id, ALPACA_EQUITY_PROVIDER_NAME)
        headers = {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._api_secret,
        }
        params = {
            "symbols": symbol,
            "timeframe": timeframe,
            "start": isoformat_utc(start),
            "end": isoformat_utc(end),
            "limit": ALPACA_PAGE_LIMIT,
            "adjustment": ALPACA_ADJUSTMENT_SPLIT,
        }
        bars: list[Bar] = []
        tally = BarRowTally(ALPACA_EQUITY_PROVIDER_NAME, instrument_id, frequency)
        next_page_token: str | None = None
        while True:
            page_params = dict(params)
            if next_page_token is not None:
                page_params["page_token"] = next_page_token
            try:
                response = get_bar_response(
                    self._session,
                    ALPACA_EQUITY_PROVIDER_NAME,
                    VENUE_STOCK_BARS_URL,
                    params=page_params,
                    headers=headers,
                )
            except VenueHTTPError as refusal:
                delayed_end = isoformat_utc(datetime.now(timezone.utc) - ALPACA_SIP_DELAY)
                if (
                    refusal.http_status != HTTP_FORBIDDEN
                    or ALPACA_RECENT_SIP_REFUSAL not in str(refusal)
                    or page_params["end"] <= delayed_end
                    or page_params["start"] >= delayed_end
                ):
                    raise
                params["end"] = delayed_end
                continue
            payload: _AlpacaBarsPage = response.json()
            require_json_object(ALPACA_EQUITY_PROVIDER_NAME, payload)
            for row in payload.get("bars", {}).get(symbol, []):
                bar = tally.build(row, lambda r: self._bar_from_row(instrument_id, frequency, r))
                if bar is not None:
                    bars.append(bar)
            next_page_token = payload.get("next_page_token")
            if not next_page_token:
                break
        tally.finish(bars)
        return filter_sort_bars(bars, start, end)

    @staticmethod
    def _bar_from_row(instrument_id: str, frequency: str, row: _AlpacaBarRow) -> Bar:
        stamp = parse_provider_datetime(row["t"])
        if frequency in SESSION_DATED_FREQUENCIES:
            # Daily/weekly rows are labelled ET midnight (04:00Z/05:00Z);
            # stamp the session date at UTC midnight.
            stamp = session_date_at_utc_midnight(stamp.astimezone(US_EQUITY_SESSION_TIMEZONE))
        return Bar(
            instrument_id=instrument_id,
            timestamp=stamp,
            open=float(row["o"]),
            high=float(row["h"]),
            low=float(row["l"]),
            close=float(row["c"]),
            volume=float(row["v"]),
            vwap=parse_optional_positive_vwap(row.get("vw")),
        )
