"""Regression tests ensuring Tushare A-share sources retain delisted instruments."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from typing import cast

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.local.http import VendorHttpResponse
from rivus.adapters.tushare.client import HttpTushareClient, TushareClientConfig
from rivus.adapters.tushare.constant import (
    DAILY_BASIC_API_NAME,
    HK_HOLD_API_NAME,
    MARGIN_DETAIL_API_NAME,
)
from rivus.adapters.tushare.sources import (
    DAILY_BASIC_SOURCE,
    HK_HOLD_SOURCE,
    MARGIN_DETAIL_SOURCE,
    STOCK_BASIC_SOURCE,
)
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_instruments_by_source,
)

_AS_OF = date(2026, 6, 30)
_TRADE_DAY = date(2023, 5, 10)
_TRADE_DAY_STR = "20230510"


class _SnapshotSession:
    """Minimal session serving whole-market Tushare trade_date payloads."""

    def __init__(self, payloads_by_api: Mapping[str, dict[str, object]]) -> None:
        self._payloads_by_api = payloads_by_api
        self.calls: list[dict[str, object]] = []

    def post(
        self,
        url: str,
        *,
        json: dict[str, object],
        timeout: float,
    ) -> VendorHttpResponse:
        del url, timeout
        self.calls.append(json)
        api_name = str(json["api_name"])
        params = cast(dict[str, object], json["params"])
        if "trade_date" in params:
            payload = self._payloads_by_api[api_name]
        else:
            ts_code = str(params["ts_code"])
            base = self._payloads_by_api[api_name]
            data = cast(dict[str, object], base["data"])
            fields = cast(list[str], data["fields"])
            items = cast(list[list[object]], data["items"])
            code_idx = fields.index("ts_code")
            filtered = [row for row in items if row[code_idx] == ts_code]
            payload = {
                "code": 0,
                "msg": "",
                "data": {"fields": fields, "items": filtered, "has_more": False},
            }
        return VendorHttpResponse(status_code=200, text=_dumps(payload))


def _dumps(payload: dict[str, object]) -> str:
    return json.dumps(payload)


def _ashare(instrument_id: str, *, delisting_date: date | None) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=instrument_id,
        asset_class=AssetClass.A_SHARE,
        name=instrument_id,
        display_name=instrument_id,
        exchange="XSHG" if instrument_id.startswith("6") else "XSHE",
        currency="CNY",
        listing_date=date(2005, 1, 1),
        delisting_date=delisting_date,
    )


def _payloads() -> dict[str, dict[str, object]]:
    return {
        DAILY_BASIC_API_NAME: {
            "code": 0,
            "msg": "",
            "data": {
                "fields": [
                    "ts_code",
                    "trade_date",
                    "circ_mv",
                    "float_share",
                    "turnover_rate_f",
                    "pe_ttm",
                    "pb",
                ],
                "items": [
                    ["600519.SH", _TRADE_DAY_STR, 200000.0, 12500.0, 1.5, 30.0, 10.0],
                    ["000001.SZ", _TRADE_DAY_STR, 150000.0, 19400.0, 2.0, 5.5, 0.7],
                    ["600036.SH", _TRADE_DAY_STR, 180000.0, 20600.0, 1.1, 6.2, 1.0],
                    ["000540.SZ", _TRADE_DAY_STR, 3000.0, 4000.0, 4.2, None, 1.8],
                ],
                "has_more": False,
            },
        },
        MARGIN_DETAIL_API_NAME: {
            "code": 0,
            "msg": "",
            "data": {
                "fields": ["ts_code", "trade_date", "rzye", "rzmre", "rqye", "rqyl"],
                "items": [
                    ["600519.SH", _TRADE_DAY_STR, 1.0e9, 5.0e7, 2.0e7, 10000.0],
                    ["000001.SZ", _TRADE_DAY_STR, 8.0e8, 4.0e7, 1.0e7, 50000.0],
                    ["600036.SH", _TRADE_DAY_STR, 6.0e8, 3.0e7, 1.5e7, 20000.0],
                    ["000540.SZ", _TRADE_DAY_STR, 2.5e7, 1.2e6, 3.0e5, 4000.0],
                ],
                "has_more": False,
            },
        },
        HK_HOLD_API_NAME: {
            "code": 0,
            "msg": "",
            "data": {
                "fields": ["code", "ts_code", "trade_date", "vol", "ratio", "exchange"],
                "items": [
                    ["600519", "600519.SH", _TRADE_DAY_STR, 90_000_000.0, 7.1, "SH"],
                    ["000001", "000001.SZ", _TRADE_DAY_STR, 50_000_000.0, 2.6, "SZ"],
                    ["600036", "600036.SH", _TRADE_DAY_STR, 80_000_000.0, 4.0, "SH"],
                    ["000540", "000540.SZ", _TRADE_DAY_STR, 12_345_000.0, 0.45, "SZ"],
                ],
                "has_more": False,
            },
        },
    }


def test_all_tushare_sources_retain_delisted_ashares_in_scope() -> None:
    all_sources = (
        DAILY_BASIC_SOURCE,
        MARGIN_DETAIL_SOURCE,
        STOCK_BASIC_SOURCE,
        HK_HOLD_SOURCE,
    )
    for source in all_sources:
        assert source.coverage.listed_only is False

    instruments = (
        _ashare("600519", delisting_date=None),
        _ashare("000001", delisting_date=None),
        _ashare("000540", delisting_date=date(2023, 6, 30)),
        _ashare("600074", delisting_date=date(2020, 6, 2)),
    )
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: instruments if ac is AssetClass.A_SHARE else (),
        mark_lister=lambda: (),
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.A_SHARE}),
        as_of=_AS_OF,
    )

    resolved = resolve_instruments_by_source(all_sources, declaration, snapshot)

    expected = ("000001", "000540", "600074", "600519")
    for source in (DAILY_BASIC_SOURCE, MARGIN_DETAIL_SOURCE, HK_HOLD_SOURCE):
        assert resolved[source.client] == expected


@pytest.mark.parametrize(
    "api_name", [DAILY_BASIC_API_NAME, MARGIN_DETAIL_API_NAME, HK_HOLD_API_NAME]
)
def test_bulk_trade_date_cache_returns_delisted_ashare_without_extra_http_call(
    api_name: str,
) -> None:
    session = _SnapshotSession(_payloads())
    client = HttpTushareClient(
        api_token="offline-unit-test-token",
        session=cast(requests.Session, session),
        config=TushareClientConfig(
            pause_seconds=0.0,
            bulk_trade_date_max_sessions=30,
            bulk_trade_date_min_instruments=3,
            bulk_cache_max_dates=64,
        ),
    )

    if api_name == DAILY_BASIC_API_NAME:
        assert len(client.fetch_daily_basic("600519.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_daily_basic("000001.SZ", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_daily_basic("600036.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(session.calls) == 3
        delisted = client.fetch_daily_basic("000540.SZ", _TRADE_DAY, _TRADE_DAY)
        assert len(session.calls) == 3
        assert len(delisted) == 1
        assert_allclose(delisted[0].float_market_cap_cny or 0.0, 30_000_000.0)
        assert_allclose(delisted[0].float_shares or 0.0, 40_000_000.0)
        assert_allclose(delisted[0].turnover_rate_f or 0.0, 0.042)
        assert delisted[0].pe_ttm is None
        assert_allclose(delisted[0].pb or 0.0, 1.8)
    elif api_name == MARGIN_DETAIL_API_NAME:
        assert len(client.fetch_margin_detail("600519.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_margin_detail("000001.SZ", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_margin_detail("600036.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(session.calls) == 3
        delisted_margin = client.fetch_margin_detail("000540.SZ", _TRADE_DAY, _TRADE_DAY)
        assert len(session.calls) == 3
        assert len(delisted_margin) == 1
        assert_allclose(delisted_margin[0].margin_balance_cny or 0.0, 2.5e7)
        assert_allclose(delisted_margin[0].margin_buy_cny or 0.0, 1.2e6)
        assert_allclose(delisted_margin[0].short_balance_cny or 0.0, 3.0e5)
        assert_allclose(delisted_margin[0].short_volume_shares or 0.0, 4000.0)
    else:
        assert len(client.fetch_hk_hold("600519.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_hk_hold("000001.SZ", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(client.fetch_hk_hold("600036.SH", _TRADE_DAY, _TRADE_DAY)) == 1
        assert len(session.calls) == 3
        delisted_hk = client.fetch_hk_hold("000540.SZ", _TRADE_DAY, _TRADE_DAY)
        assert len(session.calls) == 3
        assert len(delisted_hk) == 1
        assert_allclose(delisted_hk[0].hold_ratio or 0.0, 0.0045)
        assert_allclose(delisted_hk[0].hold_shares or 0.0, 12_345_000.0)
        assert delisted_hk[0].exchange == "SZ"

    bulk_params = cast(dict[str, object], session.calls[2]["params"])
    assert bulk_params["trade_date"] == _TRADE_DAY_STR
