"""Tencent A-share listing probe: quote name, first-ever qfq bar as the listing date."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import requests

from rivus.adapters.local.http import HTTP_TIMEOUT_SECONDS, require_http_success
from rivus.adapters.tencent.bars import (
    ASHARE_PROVIDER_NAME,
    ASHARE_QUOTE_URL_TEMPLATE,
    AShareBarFetchSource,
    _parse_quote_fields,
    _tencent_code_from_instrument_id,
)
from rivus.core.market_data.catalog.listing_metadata import ListingMetadata, ListingProbeError
from rivus.core.market_data.clients.symbology import ASHARE_VENUE

_QUOTE_FIELD_NAME = 1
_FIRST_SSE_TRADING_DAY = datetime(1990, 12, 19, tzinfo=timezone.utc)
_RECENT_BAR_WINDOW_DAYS = 14
_MONTH_DAYS = 31


class TencentListingMetadata:
    def __init__(self, session: requests.Session | None = None) -> None:
        self._session = session or requests.Session()
        self._bars = AShareBarFetchSource(session=self._session)

    def fetch_instrument_id(self, symbol: str) -> str:
        return f"{ASHARE_VENUE}:{symbol}"

    def probe(self, symbol: str) -> ListingMetadata:
        instrument_id = self.fetch_instrument_id(symbol)
        try:
            code = _tencent_code_from_instrument_id(instrument_id)
        except ValueError as exc:
            raise ListingProbeError(str(exc)) from exc
        response = self._session.get(
            ASHARE_QUOTE_URL_TEMPLATE.format(code=code), timeout=HTTP_TIMEOUT_SECONDS
        )
        require_http_success(ASHARE_PROVIDER_NAME, response)
        try:
            name = _parse_quote_fields(response.content.decode("gbk"), code)[_QUOTE_FIELD_NAME]
        except ValueError as exc:
            raise ListingProbeError(f"Tencent has no quote for {symbol!r}: {exc}") from exc
        now = datetime.now(timezone.utc)
        recent = self._bars.fetch_window(
            instrument_id, now - timedelta(days=_RECENT_BAR_WINDOW_DAYS), now, "1d"
        )
        if not recent:
            raise ListingProbeError(
                f"Tencent returned no daily bar for {symbol!r} in the last "
                f"{_RECENT_BAR_WINDOW_DAYS} days (suspended, delisted or not served)"
            )
        first_month = self._bars.fetch_window(instrument_id, _FIRST_SSE_TRADING_DAY, now, "1M")
        month_start = first_month[0].timestamp.replace(day=1)
        first_day = self._bars.fetch_window(
            instrument_id, month_start, month_start + timedelta(days=_MONTH_DAYS), "1d"
        )
        return ListingMetadata(
            name=name,
            listing_date=first_day[0].timestamp.date(),
            delisting_date=None,
            last_bar_date=recent[-1].timestamp.date(),
            exchange=symbol.rpartition(".")[2],
        )
