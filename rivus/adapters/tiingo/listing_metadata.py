"""Tiingo US-equity listing probe: ``/tiingo/daily/<ticker>`` metadata plus a recent daily bar."""

from __future__ import annotations

import calendar
import os
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone

import requests

from rivus.adapters.local.http import (
    HTTP_STATUS_SERVER_ERROR_MIN,
    HTTP_STATUS_TOO_MANY_REQUESTS,
    HTTP_TIMEOUT_SECONDS,
    RETRY_AFTER_HEADER,
    parse_retry_after_seconds,
    raise_for_venue_status,
    vendor_key,
)
from rivus.adapters.tiingo.adapter import TIINGO_DAILY_FREQUENCY, TiingoIexBarFetchSource
from rivus.adapters.tiingo.seed_us_equity import TIINGO_EXCHANGE_TO_SEED_CODE
from rivus.adapters.tiingo.symbol_url import symbol_url
from rivus.core.market_data.catalog.delisting_refresh import normalize_us_ticker
from rivus.core.market_data.catalog.listing_metadata import ListingMetadata, ListingProbeError
from rivus.core.market_data.fields.ingestion.constant import POLYGON_API_KEY_ENV

TIINGO_DAILY_META_URL_TEMPLATE = "https://api.tiingo.com/tiingo/daily/{symbol}"
POLYGON_TICKER_EVENTS_URL = "https://api.polygon.io/vX/reference/tickers"
POLYGON_TICKER_EVENTS_URL_TEMPLATE = f"{POLYGON_TICKER_EVENTS_URL}/{{symbol}}/events"
_RECENT_BAR_WINDOW_DAYS = 14
_MASSIVE_API_KEY_ENV = "MASSIVE_KEY"


def _polygon_api_key() -> str:
    for env_name in (_MASSIVE_API_KEY_ENV, POLYGON_API_KEY_ENV):
        value = os.environ.get(env_name)
        if value:
            return vendor_key(value)
    raise ListingProbeError(
        "US listing probe requires MASSIVE_KEY or POLYGON_KEY to detect ticker renames"
    )


def _event_ticker(event: Mapping[str, object]) -> str | None:
    change = event.get("ticker_change")
    if not isinstance(change, Mapping):
        return None
    ticker = change.get("ticker")
    if not isinstance(ticker, str) or not ticker.strip():
        return None
    return normalize_us_ticker(ticker)


def _event_date(event: Mapping[str, object]) -> date | None:
    raw = event.get("date")
    if not isinstance(raw, str) or len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        return None
    year, month, day = raw.split("-")
    if not (year.isdigit() and month.isdigit() and day.isdigit()):
        return None
    year_i, month_i, day_i = int(year), int(month), int(day)
    if not (1 <= year_i <= 9999 and 1 <= month_i <= 12):
        return None
    if not (1 <= day_i <= calendar.monthrange(year_i, month_i)[1]):
        return None
    return date(year_i, month_i, day_i)


def _raise_if_transient_status(response: requests.Response, label: str) -> None:
    if (
        response.status_code == HTTP_STATUS_TOO_MANY_REQUESTS
        or response.status_code >= HTTP_STATUS_SERVER_ERROR_MIN
    ):
        raise_for_venue_status(
            f"{label} returned HTTP {response.status_code}",
            response.status_code,
            retry_after_seconds=parse_retry_after_seconds(response.headers.get(RETRY_AFTER_HEADER)),
        )


def _rename_effective_date(
    session: requests.Session,
    api_key: str,
    ticker: str,
    as_of: date,
) -> date | None:
    """Return the Polygon rename date when ``ticker`` is the current name of an older ticker."""
    polygon_ticker = ticker.strip().upper().replace("-", ".")
    response = session.get(
        symbol_url(POLYGON_TICKER_EVENTS_URL_TEMPLATE, polygon_ticker),
        params={"types": "ticker_change"},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if response.status_code == requests.codes.not_found:
        return None
    _raise_if_transient_status(response, f"Polygon ticker events for {polygon_ticker!r}")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, Mapping):
        raise ListingProbeError(f"Polygon ticker events for {ticker!r} were not a JSON object")
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return None
    events = results.get("events")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return None
    history: list[tuple[date, str]] = []
    for raw_event in events:
        if not isinstance(raw_event, Mapping):
            continue
        event_date = _event_date(raw_event)
        event_ticker = _event_ticker(raw_event)
        if event_date is None or event_ticker is None or event_date > as_of:
            continue
        history.append((event_date, event_ticker))
    history.sort(key=lambda item: item[0])
    if len(history) < 2:
        return None
    previous_ticker = history[-2][1]
    current_date, current_ticker = history[-1]
    if current_ticker != normalize_us_ticker(ticker) or previous_ticker == current_ticker:
        return None
    return current_date


class TiingoListingMetadata:
    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        *,
        polygon_api_key: str | None = None,
    ) -> None:
        self._token = vendor_key(api_key)
        self._polygon_api_key = vendor_key(polygon_api_key) if polygon_api_key else None
        self._session = session or requests.Session()
        self._bars = TiingoIexBarFetchSource(api_key=api_key, session=self._session)

    def fetch_instrument_id(self, symbol: str) -> str:
        return f"tiingo_iex:{symbol}"

    def _resolve_polygon_api_key(self) -> str:
        if self._polygon_api_key is not None:
            return self._polygon_api_key
        return _polygon_api_key()

    def probe(self, symbol: str) -> ListingMetadata:
        response = self._session.get(
            symbol_url(TIINGO_DAILY_META_URL_TEMPLATE, symbol),
            headers={"Authorization": f"Token {self._token}"},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if response.status_code == requests.codes.not_found:
            raise ListingProbeError(f"Tiingo has no ticker {symbol!r}")
        _raise_if_transient_status(response, f"Tiingo daily metadata for {symbol!r}")
        response.raise_for_status()
        meta = response.json()
        if not meta["startDate"]:
            raise ListingProbeError(f"Tiingo reports no start date for {symbol!r}")
        exchange = TIINGO_EXCHANGE_TO_SEED_CODE.get(meta["exchangeCode"])
        if exchange is None:
            raise ListingProbeError(
                f"Tiingo exchange {meta['exchangeCode']!r} of {symbol!r} has no seed exchange code"
            )
        end = datetime.now(timezone.utc)
        bars = self._bars.fetch_window(
            self.fetch_instrument_id(symbol),
            end - timedelta(days=_RECENT_BAR_WINDOW_DAYS),
            end,
            TIINGO_DAILY_FREQUENCY,
        )
        if not bars:
            raise ListingProbeError(
                f"Tiingo returned no daily bar for {symbol!r} in the last "
                f"{_RECENT_BAR_WINDOW_DAYS} days (delisted or not served)"
            )
        tiingo_start = date.fromisoformat(meta["startDate"])
        rename_date = _rename_effective_date(
            self._session, self._resolve_polygon_api_key(), symbol, end.date()
        )
        listing_date = rename_date if rename_date is not None else tiingo_start
        return ListingMetadata(
            name=meta["name"],
            listing_date=listing_date,
            delisting_date=None,
            last_bar_date=bars[-1].timestamp.date(),
            exchange=exchange,
        )
