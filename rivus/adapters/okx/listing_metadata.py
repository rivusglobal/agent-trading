"""OKX perp listing probe: public instrument record (``listTime``) plus a recent daily candle."""

from __future__ import annotations

import datetime as dt
from typing import cast

import requests

from rivus.core.market_data.catalog.listing_metadata import ListingMetadata, ListingProbeError

_OKX_INSTRUMENTS_URL = "https://www.okx.com/api/v5/public/instruments"
_OKX_CANDLES_URL = "https://www.okx.com/api/v5/market/candles"
_OKX_TIMEOUT_SECONDS = 30
_SWAP_SUFFIX = "-USDT-SWAP"
_EXCHANGE = "OKX"


def _utc_date(epoch_millis: str) -> dt.date:
    return dt.datetime.fromtimestamp(int(epoch_millis) / 1000, tz=dt.UTC).date()


class OkxListingMetadata:
    def __init__(self, session: requests.Session | None = None) -> None:
        self._session = session or requests.Session()

    def fetch_instrument_id(self, symbol: str) -> str:
        return f"okx_perp:{symbol}"

    def _data(self, url: str, params: dict[str, str]) -> object:
        response = self._session.get(url, params=params, timeout=_OKX_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
        if payload["code"] != "0":
            raise ListingProbeError(
                f"OKX refused {params['instId']!r}: {payload['code']} {payload['msg']}"
            )
        return payload["data"]

    def probe(self, symbol: str) -> ListingMetadata:
        if not symbol.endswith(_SWAP_SUFFIX):
            raise ListingProbeError(f"OKX perp symbol must end in {_SWAP_SUFFIX}, got {symbol!r}")
        rows = cast(
            list[dict[str, str]],
            self._data(_OKX_INSTRUMENTS_URL, {"instType": "SWAP", "instId": symbol}),
        )
        if not rows or rows[0]["state"] != "live":
            raise ListingProbeError(f"OKX has no live swap {symbol!r}")
        candles = cast(
            list[list[str]],
            self._data(_OKX_CANDLES_URL, {"instId": symbol, "bar": "1D", "limit": "3"}),
        )
        if not candles:
            raise ListingProbeError(f"OKX returned no daily candle for {symbol!r}")
        coin = symbol.removesuffix(_SWAP_SUFFIX)
        return ListingMetadata(
            name=f"{coin}/USDT perpetual swap",
            listing_date=_utc_date(rows[0]["listTime"]),
            delisting_date=None,
            last_bar_date=_utc_date(candles[0][0]),
            exchange=_EXCHANGE,
        )
