"""Live authority fetchers and wire parsers for daily catalog synchronization.

Each authority function fetches read-only reference metadata from an external
listing directory or venue endpoint and projects it into the pure-domain models
in :mod:`rivus.core.market_data.catalog.daily_sync`. Pure wire parsers are
exposed separately so tests can verify payload parsing without network I/O.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import os
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from xml.etree.ElementTree import ParseError

import pandas as pd
import requests
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeElementTree
from pydantic import BaseModel, ConfigDict, Field

from rivus.adapters.alpaca.constant import ALPACA_PAPER_TRADING_URL
from rivus.adapters.okx.catalog_seed import (
    load_okx_commodity_seed,
    load_okx_tokenized_equity_seed,
)
from rivus.adapters.okx.constant import OKX_INST_CATEGORY_CRYPTO
from rivus.adapters.polygon.constant import (
    HTTP_STATUS_NOT_FOUND,
    POLYGON_MAX_REQUESTS_PER_WINDOW,
    POLYGON_RATE_LIMIT_WINDOW_SECONDS,
)
from rivus.adapters.tushare.client import (
    HttpTushareClient,
    StockBasicRecord,
    TushareSource,
)
from rivus.core.market_data.catalog.canonical import (
    CanonicalInstrument,
    us_equity_ticker_from_canonical,
)
from rivus.core.market_data.catalog.daily_sync import (
    AShareAuthoritySnapshot,
    AShareCsiConstituent,
    AShareDelistingEvidence,
    CryptoAuthoritySnapshot,
    CryptoNewSwapCandidate,
    CryptoRetirementEvidence,
    USEquityAuthoritySnapshot,
    USEquityDirectoryEntry,
    USEquityReferenceTicker,
    is_clean_us_equity_addition,
)
from rivus.core.market_data.catalog.delisting_refresh import (
    BrokerAssetStatus,
    DelistingEvidence,
    normalize_us_ticker,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fetch.pacer import RollingWindowRateLimiter
from rivus.core.market_data.fetch.retry import parse_retry_after_seconds
from rivus.core.market_data.fields.ingestion.constant import TUSHARE_TOKEN_ENV

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT_SECONDS = 30.0
_POLYGON_ALLOWED_ORIGIN = "https://api.polygon.io/"
_HTTP_STATUS_TOO_MANY_REQUESTS = 429
_POLYGON_MAX_RETRIES = 4
_POLYGON_BASE_BACKOFF_SECONDS = 15.0
_POLYGON_MAX_BACKOFF_SECONDS = 120.0
# 50 tickers x up to 2 Polygon calls (detail + ticker_change) at 5 req/min stays <=20m
# (inside the 28m catalog_refresh timeout) and keeps daily US additions below max_us_additions.
_MAX_POLYGON_DETAIL_LOOKUPS = 50
# Reserve a small ETF floor whenever ETFs are waiting so >=50 unresolved non-ETFs never starve ETFs.
_ETF_DETAIL_LOOKUP_FLOOR = 5
_SZSE_MAX_ATTEMPTS = 3
_SZSE_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0)

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
NASDAQ_TRADE_HALTS_RSS_URL = "https://www.nasdaqtrader.com/rss.aspx?feed=tradehalts"
POLYGON_TICKERS_URL = "https://api.polygon.io/v3/reference/tickers"
POLYGON_TICKER_EVENTS_URL = "https://api.polygon.io/vX/reference/tickers"
# The platform's data key is a paper key: the live host answers it 401.
ALPACA_ASSETS_URL = f"{ALPACA_PAPER_TRADING_URL}/v2/assets"
TIINGO_SUPPORTED_TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"

OKX_INSTRUMENTS_URL = "https://www.okx.com/api/v5/public/instruments"
OKX_HISTORY_CANDLES_URL = "https://www.okx.com/api/v5/market/history-candles"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
GATE_FUTURES_CONTRACTS_URL = "https://api.gateio.ws/api/v4/futures/usdt/contracts"
LIGHTER_ORDER_BOOKS_URL = "https://mainnet.zklighter.elliot.ai/api/v1/orderBooks"

CSINDEX_CSI300_XLS_URL = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/"
    "autofile/cons/000300cons.xls"
)
SSE_QUERY_URL = "https://query.sse.com.cn/sseQuery/commonQuery.do"
SSE_DELIST_QUERY_URL = "https://query.sse.com.cn/commonQuery.do"
SZSE_REPORT_URL = "https://www.szse.cn/api/report/ShowReport"
TENCENT_QUOTE_URL_TEMPLATE = "https://qt.gtimg.cn/q={code}"

_OKX_INSTRUMENT_NOT_FOUND_CODE = "51001"
_SSE_HEADERS = {
    "Accept": "*/*",
    "Referer": "https://www.sse.com.cn/",
    "User-Agent": "Mozilla/5.0 (compatible; RivusCatalogSync/1.0)",
}
_SZSE_HEADERS = {
    "Accept": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,"
        "application/octet-stream,*/*;q=0.8"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.szse.cn/market/product/stock/list/index.html",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}
_CRYPTO_ASSET_CLASSES = frozenset(
    {
        AssetClass.CRYPTO_PERP,
        AssetClass.CRYPTO_SPOT,
        AssetClass.TOKENIZED_EQUITY,
        AssetClass.COMMODITY_PERP,
    }
)


class CryptoVenueId(StrEnum):
    """Supported crypto venues queried by the daily catalog sync adapter."""

    OKX = "OKX"
    HYPERLIQUID = "HYPERLIQUID"
    GATE = "GATE"
    LIGHTER = "LIGHTER"


class _HyperliquidMetaItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = ""
    is_delisted: bool = Field(default=False, alias="isDelisted")


class _HyperliquidMetaPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    universe: list[_HyperliquidMetaItem] = Field(default_factory=list)


class _OkxInstrumentState(StrEnum):
    LIVE = "live"


class _OkxInstrumentType(StrEnum):
    SWAP = "SWAP"


class _LighterOrderBookStatus(StrEnum):
    ACTIVE = "active"


class _TushareListStatus(StrEnum):
    DELISTED = "D"


@dataclass(frozen=True)
class USEquityAuthorityCredentials:
    """Credentials needed to query US equity listing/delisting authorities."""

    polygon_api_key: str
    alpaca_api_key: str
    alpaca_api_secret: str
    tiingo_api_key: str | None = None


def _str_field(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if value is None:
        return ""
    return str(value).strip()


def _parse_iso_date(raw: str | None) -> dt.date | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    head = text[:10]
    if len(head) == 10 and head[4] == "-" and head[7] == "-":
        return dt.date.fromisoformat(head)
    if len(text) == 8 and text.isdigit():
        return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return None


def _parse_ms_utc_date(raw: str) -> dt.date | None:
    if not raw or not raw.isdigit():
        return None
    millis = int(raw)
    if millis <= 0:
        return None
    return dt.datetime.fromtimestamp(millis / 1000.0, tz=dt.timezone.utc).date()


def _require_whole_directory(text: str) -> None:
    """A cut-off download would retire every name it lost: the footer proves it is whole."""
    lines = text.rstrip().splitlines()
    if not lines or not lines[-1].startswith("File Creation Time"):
        raise ValueError("symbol directory lacks its closing 'File Creation Time' line")


def parse_nasdaq_listed_text(text: str) -> dict[str, USEquityDirectoryEntry]:
    """Parse Nasdaq Trader ``nasdaqlisted.txt`` into normalized directory rows."""
    _require_whole_directory(text)
    out: dict[str, USEquityDirectoryEntry] = {}
    reader = csv.DictReader(io.StringIO(text), delimiter="|")
    for row in reader:
        raw_symbol = (row.get("Symbol") or "").strip()
        if not raw_symbol or raw_symbol.startswith("File Creation Time"):
            continue
        norm = normalize_us_ticker(raw_symbol)
        out[norm] = USEquityDirectoryEntry(
            ticker=norm,
            name=(row.get("Security Name") or "").strip(),
            exchange="Q",
            is_etf=(row.get("ETF") or "").strip().upper() == "Y",
            is_test_issue=(row.get("Test Issue") or "").strip().upper() == "Y",
        )
    return out


_NASDAQ_HALT_NS = {"ndaq": "http://www.nasdaqtrader.com/"}


def _parse_mmddyyyy_date(raw: str | None) -> dt.date | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    parts = text.split("/")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return None
    month, day, year = (int(part) for part in parts)
    return dt.date(year, month, day)


def parse_nasdaq_trade_halts_rss(payload: bytes) -> dict[str, dt.date]:
    """Parse Nasdaq Trader ``tradehalts`` RSS into ``{ticker: earliest_open_halt_date}``.

    Only open halts (empty ``<ndaq:ResumptionDate />``) are returned; resumed halts are ignored.
    Takes raw bytes: the feed opens with a BOM and declares no HTTP charset.

    Raises:
        ValueError: the payload is not the halts feed, which must never read as "no halts".
    """
    root = SafeElementTree.fromstring(payload, forbid_dtd=True)
    if root.tag != "rss" or root.find("channel") is None:
        raise ValueError(f"not a trade halts RSS document: root <{root.tag}>")
    items = root.findall("./channel/item")
    declared = root.findtext("./channel/ndaq:numItems", "", _NASDAQ_HALT_NS).strip()
    if declared != str(len(items)):
        raise ValueError(f"trade halt feed declares {declared!r} items, holds {len(items)}")
    open_halts: dict[str, dt.date] = {}
    for item in items:
        resumption = (item.findtext("ndaq:ResumptionDate", "", _NASDAQ_HALT_NS) or "").strip()
        if resumption:
            continue
        raw_symbol = (item.findtext("ndaq:IssueSymbol", "", _NASDAQ_HALT_NS) or "").strip()
        halt_date = _parse_mmddyyyy_date(item.findtext("ndaq:HaltDate", "", _NASDAQ_HALT_NS))
        if not raw_symbol or halt_date is None:
            raise ValueError("open trade halt item lacks IssueSymbol or HaltDate")
        norm = normalize_us_ticker(raw_symbol)
        prev = open_halts.get(norm)
        if prev is None or halt_date < prev:
            open_halts[norm] = halt_date
    return open_halts


def _fetch_nasdaq_open_halts(session: requests.Session) -> dict[str, dt.date] | None:
    """Fetch open US equity trading halts from Nasdaq Trader RSS; ``None`` on feed fault."""
    try:
        resp = session.get(NASDAQ_TRADE_HALTS_RSS_URL, timeout=_HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return parse_nasdaq_trade_halts_rss(resp.content)
    except (
        requests.RequestException,
        DefusedXmlException,
        ParseError,
        ValueError,
        LookupError,
        OverflowError,
    ) as exc:
        logger.warning(
            "catalog_sync_nasdaq_halts_unavailable",
            extra={"error_type": type(exc).__name__, "error": str(exc)},
        )
        return None


def parse_other_listed_text(text: str) -> dict[str, USEquityDirectoryEntry]:
    """Parse Nasdaq Trader ``otherlisted.txt`` into normalized directory rows."""
    _require_whole_directory(text)
    out: dict[str, USEquityDirectoryEntry] = {}
    reader = csv.DictReader(io.StringIO(text), delimiter="|")
    for row in reader:
        raw_symbol = (row.get("ACT Symbol") or row.get("CQS Symbol") or "").strip()
        if not raw_symbol or raw_symbol.startswith("File Creation Time"):
            continue
        norm = normalize_us_ticker(raw_symbol)
        exchange = (row.get("Exchange") or "").strip().upper()
        out[norm] = USEquityDirectoryEntry(
            ticker=norm,
            name=(row.get("Security Name") or "").strip(),
            exchange=exchange,
            is_etf=(row.get("ETF") or "").strip().upper() == "Y",
            is_test_issue=(row.get("Test Issue") or "").strip().upper() == "Y",
        )
    return out


def parse_polygon_tickers_payload(
    results: Sequence[Mapping[str, object]],
) -> dict[str, USEquityReferenceTicker]:
    """Parse Polygon ``/v3/reference/tickers`` result rows."""
    out: dict[str, USEquityReferenceTicker] = {}
    for row in results:
        raw_ticker = _str_field(row, "ticker")
        if not raw_ticker:
            continue
        norm = normalize_us_ticker(raw_ticker)
        out[norm] = USEquityReferenceTicker(
            ticker=raw_ticker.upper(),
            name=_str_field(row, "name"),
            primary_exchange=_str_field(row, "primary_exchange").upper(),
            security_type=_str_field(row, "type").upper(),
            active=bool(row.get("active", False)),
            listing_date=_parse_iso_date(_str_field(row, "list_date")),
            delisted_date=_parse_iso_date(_str_field(row, "delisted_utc")),
        )
    return out


def parse_tiingo_supported_tickers_dates(
    csv_text: str,
) -> tuple[dict[str, dt.date], dict[str, dt.date]]:
    """Parse Tiingo ``supported_tickers.csv`` into ``(start_dates, end_dates)`` by ticker.

    When a ticker appears on multiple rows (ticker reuse), both ``startDate`` and
    ``endDate`` are taken from the row with the latest ``endDate``.
    """
    latest_end: dict[str, dt.date] = {}
    latest_start: dict[str, dt.date] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_ticker = (row.get("ticker") or "").strip()
        if not raw_ticker:
            continue
        end_date = _parse_iso_date(row.get("endDate"))
        if end_date is None:
            continue
        norm = normalize_us_ticker(raw_ticker)
        prev = latest_end.get(norm)
        if prev is None or end_date > prev:
            latest_end[norm] = end_date
            start_date = _parse_iso_date(row.get("startDate"))
            if start_date is not None:
                latest_start[norm] = start_date
            else:
                latest_start.pop(norm, None)
    return latest_start, latest_end


def parse_tiingo_supported_tickers_csv(csv_text: str) -> dict[str, dt.date]:
    """Parse Tiingo ``supported_tickers.csv`` keeping the latest ``endDate`` per ticker."""
    _, latest_end = parse_tiingo_supported_tickers_dates(csv_text)
    return latest_end


def parse_alpaca_assets_payload(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, tuple[BrokerAssetStatus, bool]]:
    """Parse Alpaca ``/v2/assets`` rows into ``(status, tradable)`` by normalized ticker."""
    out: dict[str, tuple[BrokerAssetStatus, bool]] = {}
    for row in rows:
        raw_symbol = _str_field(row, "symbol")
        if not raw_symbol:
            continue
        norm = normalize_us_ticker(raw_symbol)
        raw_status = _str_field(row, "status").lower()
        status = (
            BrokerAssetStatus.ACTIVE
            if raw_status == BrokerAssetStatus.ACTIVE.value
            else BrokerAssetStatus.INACTIVE
        )
        tradable = bool(row.get("tradable", False))
        # Prefer an active listing if Alpaca returns both inactive and active rows for a ticker.
        existing = out.get(norm)
        if existing is None or (
            existing[0] is not BrokerAssetStatus.ACTIVE and status is BrokerAssetStatus.ACTIVE
        ):
            out[norm] = (status, tradable)
    return out


def _okx_non_crypto_swap_coins() -> frozenset[str]:
    """Bare OKX symbols reserved for tokenized-equity or commodity SWAPs (never CRYPTO_PERP)."""
    return frozenset(
        entry.symbol.upper()
        for entry in load_okx_tokenized_equity_seed()
        if entry.inst_type == _OkxInstrumentType.SWAP.value
    ) | frozenset(entry.symbol.upper() for entry in load_okx_commodity_seed())


def parse_okx_instruments_payload(
    rows: Sequence[Mapping[str, object]],
) -> tuple[dict[str, CryptoNewSwapCandidate], frozenset[str]]:
    """Parse OKX ``/public/instruments`` rows into live crypto USDT-SWAP candidates and live ids.

    Only USDT-margined SWAPs explicitly tagged ``instCategory="1"`` (crypto) and absent from the
    tokenized-equity/commodity seeds enter ``swaps`` (fail-closed on missing or non-crypto
    categories). All live ``instId``s still enter ``live_inst_ids`` for retirement checks.
    """
    swaps: dict[str, CryptoNewSwapCandidate] = {}
    live_inst_ids: set[str] = set()
    non_crypto_coins = _okx_non_crypto_swap_coins()
    for row in rows:
        inst_id = _str_field(row, "instId")
        if not inst_id:
            continue
        state = _str_field(row, "state").lower()
        is_live = state == _OkxInstrumentState.LIVE.value
        if is_live:
            live_inst_ids.add(inst_id)
        inst_type = _str_field(row, "instType").upper()
        settle_ccy = _str_field(row, "settleCcy").upper()
        inst_category = _str_field(row, "instCategory")
        if (
            inst_type == _OkxInstrumentType.SWAP.value
            and is_live
            and settle_ccy == "USDT"
            and inst_category == OKX_INST_CATEGORY_CRYPTO
        ):
            coin = inst_id.split("-", 1)[0].upper()
            if coin in non_crypto_coins:
                continue
            list_date = _parse_ms_utc_date(_str_field(row, "listTime"))
            ct_val_raw = _str_field(row, "ctVal")
            if list_date is None or not ct_val_raw:
                continue
            swaps[coin] = CryptoNewSwapCandidate(
                coin=coin,
                inst_id=inst_id,
                venue=CryptoVenueId.OKX.value,
                listing_date=list_date,
                ct_val=float(ct_val_raw),
            )
    return swaps, frozenset(live_inst_ids)


def parse_hyperliquid_meta_payload(
    payload: Mapping[str, object],
    *,
    dex_prefix: str = "",
) -> dict[str, bool]:
    """Parse Hyperliquid ``meta`` response into ``coin -> is_delisted``."""
    parsed = _HyperliquidMetaPayload.model_validate(payload)
    out: dict[str, bool] = {}
    for item in parsed.universe:
        name = item.name.strip()
        if not name:
            continue
        key = f"{dex_prefix}:{name}" if dex_prefix and ":" not in name else name
        out[key] = item.is_delisted
    return out


def parse_gate_futures_payload(rows: Sequence[Mapping[str, object]]) -> dict[str, bool]:
    """Parse Gate USDT futures contracts into ``contract_name -> in_delisting``."""
    out: dict[str, bool] = {}
    for row in rows:
        name = _str_field(row, "name")
        if not name:
            continue
        out[name] = bool(row.get("in_delisting", False))
    return out


def parse_lighter_order_books_payload(payload: Mapping[str, object]) -> dict[str, str]:
    """Parse Lighter ``/api/v1/orderBooks`` response into ``symbol -> status``."""
    books = payload.get("order_books")
    if not isinstance(books, list):
        return {}
    out: dict[str, str] = {}
    for item in books:
        if not isinstance(item, Mapping):
            continue
        symbol = _str_field(item, "symbol")
        if not symbol:
            continue
        out[symbol] = _str_field(item, "status").lower()
    return out


def parse_tencent_quote_is_halted_or_zero_vol(raw_text: str) -> bool:
    """Return True when Tencent ``qt.gtimg.cn`` reports no quote, zero price, or zero volume."""
    text = raw_text.strip()
    if not text or "v_pv_none_match" in text:
        return True
    first_quote = text.find('"')
    last_quote = text.rfind('"')
    if first_quote < 0 or last_quote <= first_quote + 1:
        return True
    fields = text[first_quote + 1 : last_quote].split("~")
    if len(fields) < 7:
        return True
    price_str = fields[3].strip()
    volume_str = fields[6].strip()
    if not price_str or not volume_str:
        return True
    return float(price_str) <= 0.0 or float(volume_str) <= 0.0


@dataclass(frozen=True)
class _PolygonRequestPacer:
    """Shared rolling-window pacing and 429 retry configuration for Polygon REST calls."""

    rate_limiter: RollingWindowRateLimiter
    sleep: Callable[[float], None] = time.sleep
    max_retries: int = _POLYGON_MAX_RETRIES
    base_backoff_seconds: float = _POLYGON_BASE_BACKOFF_SECONDS
    max_backoff_seconds: float = _POLYGON_MAX_BACKOFF_SECONDS

    def get_json(
        self,
        session: requests.Session,
        api_key: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        allow_not_found: bool = False,
    ) -> Mapping[str, object] | None:
        """GET a Polygon URL with origin validation, rolling-window pacing, and 429 backoff."""
        if not url.startswith(_POLYGON_ALLOWED_ORIGIN):
            raise ValueError(f"Refusing to send Polygon credentials to unexpected origin: {url!r}")
        headers = {"Authorization": f"Bearer {api_key}"}
        shown_url = url.partition("?")[0]
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait(self.sleep)
            resp = session.get(url, params=params, headers=headers, timeout=_HTTP_TIMEOUT_SECONDS)
            if allow_not_found and resp.status_code == HTTP_STATUS_NOT_FOUND:
                return None
            if resp.status_code == _HTTP_STATUS_TOO_MANY_REQUESTS and attempt < self.max_retries:
                retry_after = parse_retry_after_seconds(resp.headers.get("Retry-After"))
                if retry_after is not None and retry_after > 0:
                    delay = min(retry_after, self.max_backoff_seconds)
                else:
                    delay = min(
                        self.base_backoff_seconds * (2**attempt),
                        self.max_backoff_seconds,
                    )
                logger.warning(
                    "catalog_sync_polygon_rate_limited",
                    extra={"attempt": attempt + 1, "backoff_seconds": delay, "url": shown_url},
                )
                self.sleep(delay)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, Mapping):
                raise TypeError(f"Polygon response for {shown_url!r} was not a JSON object")
            return payload
        raise RuntimeError(f"Polygon request exhausted retries for {shown_url!r}")


def _make_polygon_pacer(
    *,
    max_requests: int = POLYGON_MAX_REQUESTS_PER_WINDOW,
    window_seconds: float = POLYGON_RATE_LIMIT_WINDOW_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> _PolygonRequestPacer:
    return _PolygonRequestPacer(
        rate_limiter=RollingWindowRateLimiter(
            max_requests=max_requests,
            window_seconds=window_seconds,
            clock=clock,
        ),
        sleep=sleep,
    )


def _fetch_polygon_active_tickers(
    session: requests.Session,
    api_key: str,
    *,
    pacer: _PolygonRequestPacer | None = None,
) -> dict[str, USEquityReferenceTicker]:
    active_pacer = pacer or _make_polygon_pacer()
    params: dict[str, str] | None = {
        "market": "stocks",
        "active": "true",
        "limit": "1000",
    }
    url: str | None = POLYGON_TICKERS_URL
    all_rows: list[Mapping[str, object]] = []
    pages = 0
    while url is not None:
        payload = active_pacer.get_json(session, api_key, url, params=params)
        pages += 1
        if payload is None:
            break
        results = payload.get("results")
        if isinstance(results, list):
            all_rows.extend(item for item in results if isinstance(item, Mapping))
        next_url = payload.get("next_url")
        url = str(next_url) if isinstance(next_url, str) and next_url else None
        params = None
    logger.info(
        "catalog_sync_polygon_active_scan_complete",
        extra={"pages": pages, "rows": len(all_rows)},
    )
    return parse_polygon_tickers_payload(all_rows)


def _fetch_polygon_ticker_detail_list_date(
    session: requests.Session,
    api_key: str,
    ticker: str,
    *,
    pacer: _PolygonRequestPacer | None = None,
) -> dt.date | None:
    active_pacer = pacer or _make_polygon_pacer()
    payload = active_pacer.get_json(
        session,
        api_key,
        f"{POLYGON_TICKERS_URL}/{ticker}",
        allow_not_found=True,
    )
    if payload is None:
        return None
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return None
    return _parse_iso_date(_str_field(results, "list_date"))


@dataclass(frozen=True)
class _TickerRename:
    old_ticker: str
    changed_on: dt.date


class _TickerChange(BaseModel):
    ticker: str


class _TickerEvent(BaseModel):
    date: dt.date
    ticker_change: _TickerChange


class _TickerEvents(BaseModel):
    events: list[_TickerEvent] | None = None


class _TickerEventsResponse(BaseModel):
    results: _TickerEvents | None = None


def _fetch_polygon_ticker_rename(
    session: requests.Session,
    api_key: str,
    ticker: str,
    as_of: dt.date,
    *,
    pacer: _PolygonRequestPacer,
) -> _TickerRename | None:
    """Return the vendor's record that ``ticker`` is the current new name of an older ticker."""
    payload = pacer.get_json(
        session,
        api_key,
        f"{POLYGON_TICKER_EVENTS_URL}/{ticker}/events",
        params={"types": "ticker_change"},
        allow_not_found=True,
    )
    if payload is None:
        return None
    parsed = _TickerEventsResponse.model_validate(payload)
    if parsed.results is None or not parsed.results.events:
        return None
    history = sorted(
        (e for e in parsed.results.events if e.date <= as_of),
        key=lambda event: event.date,
    )
    if len(history) < 2:
        return None
    previous, current = history[-2:]
    new_ticker = normalize_us_ticker(current.ticker_change.ticker)
    old_ticker = normalize_us_ticker(previous.ticker_change.ticker)
    if new_ticker != normalize_us_ticker(ticker) or old_ticker == new_ticker:
        return None
    return _TickerRename(old_ticker=old_ticker, changed_on=current.date)


@dataclass(frozen=True)
class _DetailEnrichmentContext:
    directory: Mapping[str, USEquityDirectoryEntry]
    active_reference: Mapping[str, USEquityReferenceTicker]
    existing_us_tickers: frozenset[str]
    as_of: dt.date
    allowlisted_etfs: frozenset[str] | None = None
    tiingo_start_dates: Mapping[str, dt.date] | None = None
    max_detail_lookups: int = _MAX_POLYGON_DETAIL_LOOKUPS


def _partition_eligible_missing_date_tickers(
    context: _DetailEnrichmentContext,
) -> tuple[list[str], list[str]]:
    """Split eligible missing-date US tickers into ``(non_etf, etf)`` queues.

    Common stocks and ADRs (IPOs and rename successors) stay isolated from the ETF
    backlog so newly listed or renamed stocks are dated on their first daily run.
    """
    normalized_etfs = (
        None
        if context.allowlisted_etfs is None
        else frozenset(normalize_us_ticker(t) for t in context.allowlisted_etfs)
    )
    non_etfs: list[str] = []
    etfs: list[str] = []
    for norm_ticker in sorted(context.active_reference):
        if norm_ticker in context.existing_us_tickers:
            continue
        dir_entry = context.directory.get(norm_ticker)
        if dir_entry is None:
            continue
        ref = context.active_reference[norm_ticker]
        if ref.listing_date is not None:
            continue
        if not is_clean_us_equity_addition(dir_entry, ref, allowlisted_etfs=normalized_etfs):
            continue
        if dir_entry.is_etf:
            etfs.append(norm_ticker)
        else:
            non_etfs.append(norm_ticker)
    return non_etfs, etfs


def _select_detail_lookup_batch(
    eligible: Sequence[str],
    *,
    as_of: dt.date,
    max_lookups: int,
) -> tuple[list[str], int, int]:
    """Select up to ``max_lookups`` tickers via a daily rotating cursor to avoid starvation."""
    total = len(eligible)
    if max_lookups <= 0 or total == 0:
        return [], 0, total
    if total <= max_lookups:
        return list(eligible), 0, 0
    offset = (as_of.toordinal() * max_lookups) % total
    rotated = [*eligible[offset:], *eligible[:offset]]
    return rotated[:max_lookups], offset, total - max_lookups


def _enrich_missing_us_listing_dates(
    session: requests.Session,
    api_key: str,
    context: _DetailEnrichmentContext,
    *,
    pacer: _PolygonRequestPacer | None = None,
) -> dict[str, USEquityReferenceTicker]:
    """Enrich missing ``list_date`` ONLY for clean addition candidates using shared pacing.

    Always checks Polygon ticker detail and ticker-change events BEFORE consulting Tiingo
    ``supported_tickers`` ``startDate``, because Tiingo carries the predecessor company's
    history under a renamed ticker. A renamed ticker has no ``list_date`` on detail: it is
    listed from the day of the change only when Polygon's ticker-change record names a
    predecessor already in the catalog (uncorroborated renames stay unadmitted and never
    fall back to Tiingo). When neither detail nor a rename record exists, Tiingo ``startDate``
    fills the missing listing date.

    Non-ETF listings (CS/ADRC IPOs and renames) are selected ahead of the ETF queue, with a
    small ETF floor reserved whenever ``etf_eligible`` is non-empty. Each queue rotates
    independently by ``context.as_of`` so neither a large ETF backlog nor >=50 permanently
    unresolved non-ETF listings can starve the other queue.
    """
    active_pacer = pacer or _make_polygon_pacer()
    tiingo_starts = context.tiingo_start_dates or {}
    non_etf_eligible, etf_eligible = _partition_eligible_missing_date_tickers(context)
    etf_floor = (
        min(_ETF_DETAIL_LOOKUP_FLOOR, len(etf_eligible), context.max_detail_lookups // 2)
        if etf_eligible
        else 0
    )
    non_etf_budget = max(0, context.max_detail_lookups - etf_floor)
    selected_non_etfs, non_etf_offset, non_etf_capped = _select_detail_lookup_batch(
        non_etf_eligible, as_of=context.as_of, max_lookups=non_etf_budget
    )
    etf_budget = max(0, context.max_detail_lookups - len(selected_non_etfs))
    selected_etfs, etf_offset, etf_capped = _select_detail_lookup_batch(
        etf_eligible, as_of=context.as_of, max_lookups=etf_budget
    )
    selected = [*selected_non_etfs, *selected_etfs]
    enriched = dict(context.active_reference)
    tiingo_fills = 0
    detail_lookups = 0
    for norm_ticker in selected:
        ref = context.active_reference[norm_ticker]
        detail_lookups += 1
        list_date = _fetch_polygon_ticker_detail_list_date(
            session, api_key, ref.ticker, pacer=active_pacer
        )
        renamed_from: str | None = None
        if list_date is None:
            rename = _fetch_polygon_ticker_rename(
                session, api_key, ref.ticker, context.as_of, pacer=active_pacer
            )
            if rename is not None:
                if rename.old_ticker in context.existing_us_tickers:
                    list_date, renamed_from = rename.changed_on, rename.old_ticker
            else:
                tiingo_start = tiingo_starts.get(norm_ticker)
                if tiingo_start is not None:
                    tiingo_fills += 1
                    list_date = tiingo_start
        if list_date is not None:
            enriched[norm_ticker] = replace(ref, listing_date=list_date, renamed_from=renamed_from)
    logger.info(
        "catalog_sync_polygon_detail_enrichment_complete",
        extra={
            "detail_lookups": detail_lookups,
            "non_etf_lookups": len(selected_non_etfs),
            "etf_lookups": len(selected_etfs),
            "tiingo_start_fills": tiingo_fills,
            "detail_lookups_capped": non_etf_capped + etf_capped,
            "non_etf_rotation_offset": non_etf_offset,
            "etf_rotation_offset": etf_offset,
        },
    )
    return enriched


def _fetch_polygon_inactive_delisted_date(
    session: requests.Session,
    api_key: str,
    ticker: str,
    as_of: dt.date,
    *,
    pacer: _PolygonRequestPacer | None = None,
) -> dt.date | None:
    active_pacer = pacer or _make_polygon_pacer()
    payload = active_pacer.get_json(
        session,
        api_key,
        POLYGON_TICKERS_URL,
        params={
            "ticker": ticker,
            "market": "stocks",
            "active": "false",
            "limit": "10",
            "sort": "delisted_utc",
            "order": "desc",
        },
    )
    if payload is None:
        return None
    results = payload.get("results")
    if not isinstance(results, list):
        return None
    best: dt.date | None = None
    for row in results:
        if not isinstance(row, Mapping):
            continue
        delisted = _parse_iso_date(_str_field(row, "delisted_utc"))
        if delisted is not None and delisted <= as_of:
            if best is None or delisted > best:
                best = delisted
    return best


def fetch_us_equity_authority_snapshot(
    existing_instruments: Sequence[CanonicalInstrument],
    credentials: USEquityAuthorityCredentials,
    *,
    as_of: dt.date,
    allowlisted_etfs: frozenset[str] | None = None,
    session: requests.Session | None = None,
) -> USEquityAuthoritySnapshot:
    """Fetch live US equity directory, reference, broker, and EOD authorities."""
    http = session or requests.Session()
    pacer = _make_polygon_pacer()

    nasdaq_resp = http.get(NASDAQ_LISTED_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    nasdaq_resp.raise_for_status()
    other_resp = http.get(OTHER_LISTED_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    other_resp.raise_for_status()
    directory = parse_nasdaq_listed_text(nasdaq_resp.text)
    directory.update(parse_other_listed_text(other_resp.text))

    active_reference = _fetch_polygon_active_tickers(http, credentials.polygon_api_key, pacer=pacer)

    alpaca_headers = {
        "APCA-API-KEY-ID": credentials.alpaca_api_key,
        "APCA-API-SECRET-KEY": credentials.alpaca_api_secret,
    }
    alpaca_rows: list[Mapping[str, object]] = []
    for status_param in ("active", "inactive"):
        alpaca_resp = http.get(
            ALPACA_ASSETS_URL,
            params={"status": status_param, "asset_class": "us_equity"},
            headers=alpaca_headers,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        alpaca_resp.raise_for_status()
        parsed_rows = alpaca_resp.json()
        if isinstance(parsed_rows, list):
            alpaca_rows.extend(item for item in parsed_rows if isinstance(item, Mapping))
    alpaca_by_ticker = parse_alpaca_assets_payload(alpaca_rows)

    tiingo_resp = http.get(TIINGO_SUPPORTED_TICKERS_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    tiingo_resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(tiingo_resp.content)) as zf:
        csv_name = next(name for name in zf.namelist() if name.endswith(".csv"))
        tiingo_start_dates, tiingo_end_dates = parse_tiingo_supported_tickers_dates(
            zf.read(csv_name).decode("utf-8", errors="replace")
        )

    # Enrich newly listed clean 2-authority candidates that lack list_date on the bulk endpoint.
    existing_us_tickers = frozenset(
        normalize_us_ticker(us_equity_ticker_from_canonical(inst.instrument_id))
        for inst in existing_instruments
        if inst.asset_class is AssetClass.US_EQUITY
    )
    enriched_reference = _enrich_missing_us_listing_dates(
        http,
        credentials.polygon_api_key,
        _DetailEnrichmentContext(
            directory=directory,
            active_reference=active_reference,
            existing_us_tickers=existing_us_tickers,
            as_of=as_of,
            allowlisted_etfs=allowlisted_etfs,
            tiingo_start_dates=tiingo_start_dates,
        ),
        pacer=pacer,
    )

    delisting_evidence: dict[str, DelistingEvidence] = {}
    inactive_lookups = 0
    for inst in existing_instruments:
        if inst.asset_class is not AssetClass.US_EQUITY or inst.delisting_date is not None:
            continue
        fetch_ticker = normalize_us_ticker(us_equity_ticker_from_canonical(inst.instrument_id))
        in_dir = fetch_ticker in directory
        ref_active = fetch_ticker in enriched_reference and enriched_reference[fetch_ticker].active
        broker_pair = alpaca_by_ticker.get(fetch_ticker)
        broker_status = broker_pair[0] if broker_pair is not None else BrokerAssetStatus.ABSENT
        broker_tradable = broker_pair[1] if broker_pair is not None else False
        ref_delisted: dt.date | None = None
        if not in_dir and not ref_active:
            inactive_lookups += 1
            ref_delisted = _fetch_polygon_inactive_delisted_date(
                http,
                credentials.polygon_api_key,
                fetch_ticker.replace("-", "."),
                as_of,
                pacer=pacer,
            )
        delisting_evidence[inst.instrument_id] = DelistingEvidence(
            in_exchange_directory=in_dir,
            broker_status=broker_status,
            broker_tradable=broker_tradable,
            reference_delisted_date=ref_delisted,
            reference_active=ref_active,
            eod_last_bar_date=tiingo_end_dates.get(fetch_ticker),
        )
    logger.info(
        "catalog_sync_polygon_inactive_scan_complete",
        extra={"inactive_lookups": inactive_lookups},
    )

    open_halts = _fetch_nasdaq_open_halts(http)

    return USEquityAuthoritySnapshot(
        directory=directory,
        active_reference=enriched_reference,
        delisting_evidence=delisting_evidence,
        open_halts=open_halts,
    )


def _okx_history_candles_reports_51001(session: requests.Session, inst_id: str) -> bool:
    resp = session.get(
        OKX_HISTORY_CANDLES_URL,
        params={"instId": inst_id, "bar": "1D", "limit": "1"},
        timeout=_HTTP_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    payload = resp.json()
    return isinstance(payload, Mapping) and _str_field(payload, "code") == (
        _OKX_INSTRUMENT_NOT_FOUND_CODE
    )


def fetch_live_venue_listings() -> dict[str, frozenset[str]]:
    """``{fetch-id prefix: live native ids}`` for OKX USDT spot and swaps and Hyperliquid perps."""
    listings: dict[str, frozenset[str]] = {}
    for inst_type, prefix, suffix in (
        ("SWAP", "okx_perp", "-USDT-SWAP"),
        ("SPOT", "okx_spot", "-USDT"),
    ):
        resp = requests.get(
            OKX_INSTRUMENTS_URL, params={"instType": inst_type}, timeout=_HTTP_TIMEOUT_SECONDS
        )
        resp.raise_for_status()
        listings[prefix] = frozenset(
            row["instId"]
            for row in resp.json()["data"]
            if row["state"] == _OkxInstrumentState.LIVE.value and row["instId"].endswith(suffix)
        )
    hl = requests.post(HYPERLIQUID_INFO_URL, json={"type": "meta"}, timeout=_HTTP_TIMEOUT_SECONDS)
    hl.raise_for_status()
    listings["hyperliquid_perp"] = frozenset(
        coin for coin, delisted in parse_hyperliquid_meta_payload(hl.json()).items() if not delisted
    )
    empty = sorted(prefix for prefix, ids in listings.items() if not ids)
    if empty:
        raise RuntimeError(f"venue listing came back empty: {empty}")
    return listings


def _infer_native_venue_id(
    inst: CanonicalInstrument,
    fetch_id_by_instrument: Mapping[str, str],
) -> str:
    raw = fetch_id_by_instrument.get(inst.instrument_id)
    if raw:
        _prefix, sep, tail = raw.partition(":")
        return tail if sep else raw
    exchange = (inst.exchange or "").upper()
    if exchange == CryptoVenueId.OKX.value:
        base = inst.instrument_id.removesuffix("-OKX").removesuffix("-SPOT")
        if inst.asset_class is AssetClass.CRYPTO_SPOT:
            return f"{base}-USDT"
        return f"{base}-USDT-SWAP"
    if exchange == CryptoVenueId.HYPERLIQUID.value:
        return inst.instrument_id.removesuffix("-HL")
    if exchange == CryptoVenueId.GATE.value:
        base = inst.instrument_id.removesuffix("-GATE")
        return f"{base}_USDT"
    return inst.instrument_id.removesuffix("-LIGHTER")


def fetch_crypto_authority_snapshot(
    existing_instruments: Sequence[CanonicalInstrument],
    *,
    fetch_id_by_instrument: Mapping[str, str] | None = None,
    as_of: dt.date,
    session: requests.Session | None = None,
) -> CryptoAuthoritySnapshot:
    """Fetch live OKX, Hyperliquid, Gate, and Lighter instrument directories."""
    http = session or requests.Session()
    fetch_ids: Mapping[str, str] = fetch_id_by_instrument or {}

    okx_rows: list[Mapping[str, object]] = []
    for inst_type in ("SWAP", "SPOT"):
        resp = http.get(
            OKX_INSTRUMENTS_URL,
            params={"instType": inst_type},
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json().get("data")
        if isinstance(data, list):
            okx_rows.extend(item for item in data if isinstance(item, Mapping))
    okx_swaps, okx_live_ids = parse_okx_instruments_payload(okx_rows)

    hl_meta_resp = http.post(
        HYPERLIQUID_INFO_URL,
        json={"type": "meta"},
        timeout=_HTTP_TIMEOUT_SECONDS,
    )
    hl_meta_resp.raise_for_status()
    hl_delisted = parse_hyperliquid_meta_payload(hl_meta_resp.json())

    hl_xyz_resp = http.post(
        HYPERLIQUID_INFO_URL,
        json={"type": "meta", "dex": "xyz"},
        timeout=_HTTP_TIMEOUT_SECONDS,
    )
    hl_xyz_resp.raise_for_status()
    hl_delisted.update(parse_hyperliquid_meta_payload(hl_xyz_resp.json(), dex_prefix="xyz"))

    gate_resp = http.get(GATE_FUTURES_CONTRACTS_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    gate_resp.raise_for_status()
    gate_payload = gate_resp.json()
    gate_delisting = parse_gate_futures_payload(
        [item for item in gate_payload if isinstance(item, Mapping)]
        if isinstance(gate_payload, list)
        else ()
    )

    lighter_resp = http.get(LIGHTER_ORDER_BOOKS_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    lighter_resp.raise_for_status()
    lighter_status = parse_lighter_order_books_payload(lighter_resp.json())

    authority_row_counts: dict[str, int] = {
        CryptoVenueId.OKX.value: len(okx_live_ids),
        CryptoVenueId.HYPERLIQUID.value: len(hl_delisted),
        CryptoVenueId.GATE.value: len(gate_delisting),
        CryptoVenueId.LIGHTER.value: len(lighter_status),
    }

    evidence_list: list[CryptoRetirementEvidence] = []
    for inst in existing_instruments:
        if inst.asset_class not in _CRYPTO_ASSET_CLASSES or inst.delisting_date is not None:
            continue
        exchange_upper = (inst.exchange or "").upper()
        native_id = _infer_native_venue_id(inst, fetch_ids)

        if exchange_upper == CryptoVenueId.OKX.value:
            absent_from_instruments = native_id not in okx_live_ids
            if absent_from_instruments:
                confirmed_51001 = _okx_history_candles_reports_51001(http, native_id)
                evidence_list.append(
                    CryptoRetirementEvidence(
                        instrument_id=inst.instrument_id,
                        venue=CryptoVenueId.OKX.value,
                        asset_class=inst.asset_class,
                        venue_primary_delisted=True,
                        venue_secondary_confirmed=confirmed_51001,
                        delisting_date=as_of,
                        detail=f"instId={native_id} absent from public/instruments, "
                        f"candles_51001={confirmed_51001}",
                    )
                )
        elif exchange_upper == CryptoVenueId.HYPERLIQUID.value:
            is_delisted = hl_delisted.get(native_id)
            if is_delisted is True:
                evidence_list.append(
                    CryptoRetirementEvidence(
                        instrument_id=inst.instrument_id,
                        venue=CryptoVenueId.HYPERLIQUID.value,
                        asset_class=inst.asset_class,
                        venue_primary_delisted=True,
                        venue_secondary_confirmed=True,
                        delisting_date=as_of,
                        detail=f"HL meta reports isDelisted=true for {native_id}",
                    )
                )
        elif exchange_upper == CryptoVenueId.GATE.value:
            in_delisting = gate_delisting.get(native_id)
            if in_delisting is True:
                evidence_list.append(
                    CryptoRetirementEvidence(
                        instrument_id=inst.instrument_id,
                        venue=CryptoVenueId.GATE.value,
                        asset_class=inst.asset_class,
                        venue_primary_delisted=True,
                        venue_secondary_confirmed=True,
                        delisting_date=as_of,
                        detail=f"Gate futures reports in_delisting=true for {native_id}",
                    )
                )
        elif exchange_upper == CryptoVenueId.LIGHTER.value:
            book_status = lighter_status.get(native_id)
            if book_status is not None and book_status != _LighterOrderBookStatus.ACTIVE.value:
                evidence_list.append(
                    CryptoRetirementEvidence(
                        instrument_id=inst.instrument_id,
                        venue=CryptoVenueId.LIGHTER.value,
                        asset_class=inst.asset_class,
                        venue_primary_delisted=True,
                        venue_secondary_confirmed=True,
                        delisting_date=as_of,
                        detail=(
                            f"Lighter orderBooks reports status={book_status!r} for {native_id}"
                        ),
                    )
                )

    return CryptoAuthoritySnapshot(
        authority_row_counts=authority_row_counts,
        retirement_evidence=tuple(evidence_list),
        live_crypto_swaps=tuple(okx_swaps.values()),
    )


def _fetch_sse_listings(
    session: requests.Session,
) -> tuple[dict[str, dt.date], dict[str, str]]:
    dates: dict[str, dt.date] = {}
    names: dict[str, str] = {}
    for stock_type in ("1", "8"):
        resp = session.get(
            SSE_QUERY_URL,
            params={
                "STOCK_TYPE": stock_type,
                "REG_PROVINCE": "",
                "CSRC_CODE": "",
                "STOCK_CODE": "",
                "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
                "COMPANY_STATUS": "2,4,5,7,8",
                "type": "inParams",
                "isPagination": "true",
                "pageHelp.cacheSize": "1",
                "pageHelp.beginPage": "1",
                "pageHelp.pageSize": "10000",
                "pageHelp.pageNo": "1",
                "pageHelp.endPage": "1",
            },
            headers=_SSE_HEADERS,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        rows = resp.json().get("result")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            raw_code = _str_field(row, "A_STOCK_CODE")
            if not raw_code or not raw_code.isdigit():
                continue
            code = raw_code.zfill(6)
            listed = _parse_iso_date(_str_field(row, "LIST_DATE"))
            if listed is not None:
                dates[code] = listed
                abbr = _str_field(row, "SECURITY_ABBR_A") or _str_field(row, "COMPANY_ABBR")
                if abbr:
                    names[code] = abbr
    return dates, names


def _fetch_sse_listing_dates(session: requests.Session) -> dict[str, dt.date]:
    dates, _ = _fetch_sse_listings(session)
    return dates


def _fetch_sse_delisted(session: requests.Session) -> dict[str, dt.date | None]:
    resp = session.get(
        SSE_DELIST_QUERY_URL,
        params={
            "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
            "isPagination": "true",
            "STOCK_CODE": "",
            "CSRC_CODE": "",
            "REG_PROVINCE": "",
            "STOCK_TYPE": "1,2,8",
            "COMPANY_STATUS": "3",
            "type": "inParams",
            "pageHelp.cacheSize": "1",
            "pageHelp.beginPage": "1",
            "pageHelp.pageSize": "500",
            "pageHelp.pageNo": "1",
            "pageHelp.endPage": "1",
        },
        headers=_SSE_HEADERS,
        timeout=_HTTP_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    rows = resp.json().get("result")
    out: dict[str, dt.date | None] = {}
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            raw_code = _str_field(row, "COMPANY_CODE")
            if not raw_code or not raw_code.isdigit():
                continue
            code = raw_code.zfill(6)
            out[code] = _parse_iso_date(_str_field(row, "DELIST_DATE"))
    return out


def _fetch_szse_report_bytes(
    session: requests.Session,
    *,
    url: str,
    params: Mapping[str, str],
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET an SZSE ShowReport workbook with browser headers and bounded transient retries."""
    for attempt in range(_SZSE_MAX_ATTEMPTS):
        try:
            resp = session.get(
                url,
                params=params,
                headers=_SZSE_HEADERS,
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt >= _SZSE_MAX_ATTEMPTS - 1:
                raise
            delay = _SZSE_RETRY_BACKOFF_SECONDS[min(attempt, len(_SZSE_RETRY_BACKOFF_SECONDS) - 1)]
            logger.warning(
                "catalog_sync_szse_retrying",
                extra={
                    "attempt": attempt + 1,
                    "backoff_seconds": delay,
                    "error_type": type(exc).__name__,
                    "url": url,
                },
            )
            sleep(delay)
            continue
        if resp.status_code >= 500 and attempt < _SZSE_MAX_ATTEMPTS - 1:
            delay = _SZSE_RETRY_BACKOFF_SECONDS[min(attempt, len(_SZSE_RETRY_BACKOFF_SECONDS) - 1)]
            logger.warning(
                "catalog_sync_szse_retrying",
                extra={
                    "attempt": attempt + 1,
                    "backoff_seconds": delay,
                    "http_status": resp.status_code,
                    "url": url,
                },
            )
            sleep(delay)
            continue
        resp.raise_for_status()
        return resp.content
    raise RuntimeError(f"SZSE report request exhausted retries for {url!r}")


def _parse_szse_listings_excel(
    content: bytes,
) -> tuple[dict[str, dt.date], dict[str, str]]:
    df = pd.read_excel(io.BytesIO(content))
    out: dict[str, dt.date] = {}
    names: dict[str, str] = {}
    if "A股代码" not in df.columns or "A股上市日期" not in df.columns:
        return out, names
    name_col = "A股简称" if "A股简称" in df.columns else None
    for idx, (code_raw, date_raw) in enumerate(zip(df["A股代码"], df["A股上市日期"], strict=False)):
        raw_code = str(code_raw).split(".", 1)[0].strip()
        if not raw_code or not raw_code.isdigit():
            continue
        code = raw_code.zfill(6)
        listed = _parse_iso_date(str(date_raw))
        if listed is not None:
            out[code] = listed
            if name_col is not None:
                raw_name = df[name_col].iloc[idx]
                if pd.notna(raw_name):
                    cleaned_name = str(raw_name).strip()
                    if cleaned_name:
                        names[code] = cleaned_name
    return out, names


def _parse_szse_listing_excel(content: bytes) -> dict[str, dt.date]:
    dates, _ = _parse_szse_listings_excel(content)
    return dates


def _parse_szse_delisted_excel(content: bytes) -> dict[str, dt.date | None]:
    df = pd.read_excel(io.BytesIO(content))
    out: dict[str, dt.date | None] = {}
    if "证券代码" not in df.columns:
        return out
    delist_col = "终止上市日期" if "终止上市日期" in df.columns else None
    for idx, code_raw in enumerate(df["证券代码"]):
        raw_code = str(code_raw).split(".", 1)[0].strip()
        if not raw_code or not raw_code.isdigit():
            continue
        code = raw_code.zfill(6)
        delist_date = _parse_iso_date(str(df[delist_col].iloc[idx])) if delist_col else None
        out[code] = delist_date
    return out


def _fetch_szse_listings(
    session: requests.Session,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, dt.date], dict[str, str]]:
    content = _fetch_szse_report_bytes(
        session,
        url=SZSE_REPORT_URL,
        params={"SHOWTYPE": "xlsx", "CATALOGID": "1110", "TABKEY": "tab1"},
        sleep=sleep,
    )
    return _parse_szse_listings_excel(content)


def _fetch_szse_delisted(
    session: requests.Session,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dt.date | None]:
    content = _fetch_szse_report_bytes(
        session,
        url=SZSE_REPORT_URL,
        params={"SHOWTYPE": "xlsx", "CATALOGID": "1793_ssgs", "TABKEY": "tab2"},
        sleep=sleep,
    )
    return _parse_szse_delisted_excel(content)


def _parse_tushare_szse_stock_basic_with_names(
    catalog: Mapping[str, StockBasicRecord],
) -> tuple[dict[str, dt.date], dict[str, dt.date | None], dict[str, str]]:
    """Project Tushare ``stock_basic`` records into SZSE ``(listing_dates, delisted, names)``."""
    listed: dict[str, dt.date] = {}
    delisted: dict[str, dt.date | None] = {}
    names: dict[str, str] = {}
    for record in catalog.values():
        if not record.ts_code.upper().endswith(".SZ"):
            continue
        raw_code = record.symbol.strip() or record.ts_code.split(".", 1)[0].strip()
        if not raw_code or not raw_code.isdigit():
            continue
        code = raw_code.zfill(6)
        if record.list_status == _TushareListStatus.DELISTED.value:
            delisted[code] = record.delist_date
        elif record.list_date is not None:
            listed[code] = record.list_date
            if record.name:
                names[code] = record.name.strip()
    return listed, delisted, names


def parse_tushare_szse_stock_basic(
    catalog: Mapping[str, StockBasicRecord],
) -> tuple[dict[str, dt.date], dict[str, dt.date | None]]:
    """Project Tushare ``stock_basic`` records into SZSE ``(listing_dates, delisted)`` maps."""
    listed, delisted, _ = _parse_tushare_szse_stock_basic_with_names(catalog)
    return listed, delisted


def _resolve_tushare_fallback_client(
    session: requests.Session,
    *,
    tushare_client: TushareSource | None,
    tushare_token: str | None,
    sleep: Callable[[float], None],
) -> TushareSource | None:
    if tushare_client is not None:
        return tushare_client
    token = tushare_token if tushare_token is not None else os.environ.get(TUSHARE_TOKEN_ENV)
    if token is None or not token.strip():
        return None
    return HttpTushareClient(api_token=token, session=session, sleep=sleep)


def _fetch_szse_authority_tables_with_names(
    session: requests.Session,
    *,
    tushare_client: TushareSource | None = None,
    tushare_token: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, dt.date], dict[str, dt.date | None], dict[str, str]]:
    """Fetch SZSE listing dates, delisted rows, and short names."""
    fallback_client = _resolve_tushare_fallback_client(
        session, tushare_client=tushare_client, tushare_token=tushare_token, sleep=sleep
    )
    try:
        szse_listed, szse_names = _fetch_szse_listings(session, sleep=sleep)
        szse_delisted = _fetch_szse_delisted(session, sleep=sleep)
    except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
        if fallback_client is None:
            raise
        logger.warning(
            "catalog_sync_szse_fallback_tushare",
            extra={"reason": "szse_https_error", "error_type": type(exc).__name__},
        )
        return _parse_tushare_szse_stock_basic_with_names(
            fallback_client.fetch_stock_basic_catalog()
        )

    if not szse_listed and fallback_client is not None:
        logger.warning(
            "catalog_sync_szse_fallback_tushare",
            extra={"reason": "szse_empty_listing_table"},
        )
        return _parse_tushare_szse_stock_basic_with_names(
            fallback_client.fetch_stock_basic_catalog()
        )
    return szse_listed, szse_delisted, szse_names


def _fetch_szse_authority_tables(
    session: requests.Session,
    *,
    tushare_client: TushareSource | None = None,
    tushare_token: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, dt.date], dict[str, dt.date | None]]:
    """Fetch SZSE listing dates and delisted rows.

    Order:
    1. Official ``https://www.szse.cn`` with browser headers and bounded transient retries.
    2. On transport/HTTP/workbook failure (e.g. TLS ``ConnectionResetError(104)`` from Azure
       Central US) or an empty active listing table, HTTPS Tushare ``stock_basic`` when it is
       configured (``tushare_client``, ``tushare_token``, or ``TUSHARE_TOKEN``).
    3. Otherwise a failure propagates, so no catalog change is applied, and an empty active
       table flows through as ``szse_directory_count=0`` to trip the circuit breaker.
    """
    szse_listed, szse_delisted, _ = _fetch_szse_authority_tables_with_names(
        session,
        tushare_client=tushare_client,
        tushare_token=tushare_token,
        sleep=sleep,
    )
    return szse_listed, szse_delisted


def fetch_ashare_authority_snapshot(
    existing_instruments: Sequence[CanonicalInstrument],
    *,
    session: requests.Session | None = None,
    tushare_client: TushareSource | None = None,
    tushare_token: str | None = None,
) -> AShareAuthoritySnapshot:
    """Fetch live CSI 300 constituents, official SSE/SZSE listings, and delistings."""
    http = session or requests.Session()

    csi_resp = http.get(CSINDEX_CSI300_XLS_URL, timeout=_HTTP_TIMEOUT_SECONDS)
    csi_resp.raise_for_status()
    csi_df = pd.read_excel(io.BytesIO(csi_resp.content))

    sse_listed, sse_names = _fetch_sse_listings(http)
    sse_delisted = _fetch_sse_delisted(http)
    szse_listed, szse_delisted, szse_names = _fetch_szse_authority_tables_with_names(
        http,
        tushare_client=tushare_client,
        tushare_token=tushare_token,
    )
    all_listing_dates: dict[str, dt.date] = {**sse_listed, **szse_listed}
    all_delisted: dict[str, dt.date | None] = {**sse_delisted, **szse_delisted}

    constituents: list[AShareCsiConstituent] = []
    if len(csi_df.columns) >= 8:
        code_col = csi_df.columns[4]
        name_col = csi_df.columns[5]
        exch_col = csi_df.columns[7]
        for code_raw, name_raw, exch_raw in zip(
            csi_df[code_col], csi_df[name_col], csi_df[exch_col], strict=False
        ):
            code = str(code_raw).split(".", 1)[0].strip().zfill(6)
            if not code.isdigit():
                continue
            exch_text = str(exch_raw).strip()
            exchange = "SH" if ("上海" in exch_text or code.startswith("6")) else "SZ"
            constituents.append(
                AShareCsiConstituent(
                    symbol=code,
                    fetch_symbol=f"{code}.{exchange}",
                    name=str(name_raw).strip(),
                    exchange=exchange,
                    listing_date=all_listing_dates.get(code),
                )
            )

    exchange_listings: list[AShareCsiConstituent] = []
    for exchange, listed_map, names_map in (
        ("SH", sse_listed, sse_names),
        ("SZ", szse_listed, szse_names),
    ):
        for code in sorted(listed_map):
            if code in all_delisted:
                continue
            exchange_listings.append(
                AShareCsiConstituent(
                    symbol=code,
                    fetch_symbol=f"{code}.{exchange}",
                    name=names_map.get(code, code),
                    exchange=exchange,
                    listing_date=listed_map[code],
                )
            )

    delisting_evidence: list[AShareDelistingEvidence] = []
    for inst in existing_instruments:
        if inst.asset_class is not AssetClass.A_SHARE or inst.delisting_date is not None:
            continue
        code = inst.instrument_id.strip()
        if code not in all_delisted:
            continue
        exchange = (inst.exchange or ("SH" if code.startswith("6") else "SZ")).upper()
        tencent_prefix = "sh" if exchange == "SH" else "sz"
        quote_resp = http.get(
            TENCENT_QUOTE_URL_TEMPLATE.format(code=f"{tencent_prefix}{code}"),
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        quote_resp.raise_for_status()
        quote_text = quote_resp.content.decode("gbk", errors="replace")
        halted_or_zero_vol = parse_tencent_quote_is_halted_or_zero_vol(quote_text)
        delisting_evidence.append(
            AShareDelistingEvidence(
                symbol=code,
                in_exchange_delisted_list=True,
                halted_or_zero_vol_quote=halted_or_zero_vol,
                delisting_date=all_delisted[code],
                detail=(
                    f"{exchange} delisted list + tencent_halted_or_zero_vol={halted_or_zero_vol}"
                ),
            )
        )

    sse_directory_count = len(sse_listed) + len(sse_delisted) if sse_listed else 0
    szse_directory_count = len(szse_listed) + len(szse_delisted) if szse_listed else 0

    return AShareAuthoritySnapshot(
        csi300_constituents=tuple(constituents),
        delisting_evidence=tuple(delisting_evidence),
        exchange_directory_count=len(all_listing_dates) + len(all_delisted),
        sse_directory_count=sse_directory_count,
        szse_directory_count=szse_directory_count,
        exchange_listings=tuple(exchange_listings),
    )
