"""A-share (CN equity) bar + quote adapter: Tencent raw OHLCV + Sina multiplicative factors.

Endpoint shapes and field layouts are informed by the ``a-stock-data`` project
(Apache-2.0, https://github.com/simonlin1212/a-stock-data). Raw OHLCV comes from
Tencent (``web.ifzq.gtimg.cn``) and real-time quotes from ``qt.gtimg.cn``;
multiplicative total-return adjustment factors come from Sina Finance's static
``hfq.js`` factor table (``finance.sina.com.cn``). Neither source requires paid
credentials or suffers EastMoney IP bans.

* **History is always multiplicative forward-adjusted (proportional qfq).**
  Tencent's native ``qfq`` / ``hfq`` endpoints subtract cash dividends additively,
  which drives high-dividend A-shares negative and distorts returns. Instead,
  this adapter fetches unadjusted Tencent OHLCV and multiplies each bar by
  ``factor(bar_date) / factor_latest`` from Sina's cumulative multiplicative
  ``hfq.js`` schedule (and converts ETF ``(split, cumulative_dividend)`` schedules
  to the exact same multiplicative total-return convention). Thus:

  1. Non-ex-date returns equal raw returns to float64 precision (zero additive drift).
  2. Ex-date returns equal exact dividend-reinvested total returns.
  3. Latest prices match raw/live prices (``factor == factor_latest`` -> multiplier ``1.0``).
  4. Every OHLC price is strictly positive (``open, high, low, close > 0``); any
     non-positive price or missing factor schedule fails loudly rather than
     falling back to unadjusted or additive prices.
* **Bar.timestamp is a nominal CN trading-calendar date, stamped at UTC
  midnight** — not a real UTC instant. Tencent returns naive
  ``"YYYY-MM-DD"`` trading-day strings; this adapter attaches
  ``tzinfo=timezone.utc`` directly (no Asia/Shanghai-to-UTC shift), exactly
  like ``parse_provider_datetime`` does for other daily-frequency vendors
  (e.g. Tiingo) elsewhere in this codebase. Treat it as a trading-day label,
  not a precise instant.
* **Bar.volume is in shares.** Tencent reports 手 (lots of 100 shares) for main-board,
  ChiNext, BSE stocks and every ETF (SSE ``51``/``58``, SZSE ``15``), but plain shares for
  STAR-market stocks (``68``); verified live as ``amount / (close * volume)`` ~100 vs 1.0.
  ``_volume_scale`` is the one place that converts, so a stored A-share bar is always shares.
  Quote order-book sizes are lots on every board (STAR included: a 45 or 8 size cannot be shares
  under the 200-share STAR minimum), so ``get_latest_quote`` always scales them.
* **Quote payload is GBK-encoded, not UTF-8/JSON.** ``response.content`` must
  be decoded with ``.decode("gbk")`` explicitly — ``response.text`` guesses
  the wrong encoding because Tencent does not send a correct charset header.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import List

import requests

from rivus.adapters.local.http import (
    HTTP_TIMEOUT_SECONDS,
    BarRowTally,
    bar_from_values,
    filter_sort_bars,
    require_http_success,
)
from rivus.core.market_data.bars.ashare_volume_rebase import RequestBudgetExhaustedError
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.constant import (
    ASHARE_HISTORY_COUNT,
    ASHARE_MAX_REQUEST_SPAN_DAYS,
)
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.models.types import Quote
from rivus.core.market_data.clients.protocols.quote_provider import QuoteProvider
from rivus.core.market_data.clients.symbology import ASHARE_VENUE, CanonicalSymbol
from rivus.core.market_data.clients.types import OhlcvValues
from rivus.core.market_data.fetch.errors import VenueRateLimitError


class AshareHistoryPayloadError(ValueError):
    pass


logger = logging.getLogger(__name__)

ASHARE_PROVIDER_NAME = "ashare"
ASHARE_INSTRUMENT_PREFIX = ASHARE_VENUE

ASHARE_HISTORY_URL_TEMPLATE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
ASHARE_FACTOR_URL_TEMPLATE = "https://finance.sina.com.cn/realstock/company/{code}/hfq.js"
ASHARE_QUOTE_URL_TEMPLATE = "https://qt.gtimg.cn/q={code}"

# Over this many rows Tencent silently drops the OLDEST (600519 2001..2006 came back from 2003-07).
ASHARE_VENDOR_ROW_CAP = 640

# Calendar lookback before an ETF ex-dividend date when fetching its preceding raw close;
# 20 calendar days always spans CN Spring Festival / National Day market holidays.
_ETF_PRE_EX_LOOKBACK_DAYS = 20

# Tencent's firewall answers a burst from one IP with HTTP 501 and an HTML redirect to
# ``waf.tencent.com`` (web.ifzq.gtimg.cn, after ~6 requests in a few
# seconds). That is a per-IP throttle, not a server fault: it is raised as VenueRateLimitError so
# the bounded retry layer applies the venue's long rate-limit backoff instead of the 0.5-4s
# transient schedule, which only re-triggers the block.
ASHARE_FIREWALL_BLOCK_STATUS = 501
ASHARE_FIREWALL_BLOCK_MARKER = "waf.tencent.com"

# Default inter-request pacing for operator backfill sessions against Tencent's WAF.
TENCENT_DEFAULT_REQUEST_INTERVAL_SECONDS = 6.0
TENCENT_MAX_REQUEST_INTERVAL_SECONDS = 120.0
TENCENT_INTERVAL_EASE = 0.8

# At most this many Tencent HTTP requests in flight per process, whatever the caller's
# threading; the venue governor paces the request RATE, this bounds the burst.
ASHARE_MAX_CONCURRENT_REQUESTS = 2
_TENCENT_REQUEST_SLOTS = threading.BoundedSemaphore(ASHARE_MAX_CONCURRENT_REQUESTS)

ASHARE_SHARES_PER_LOT = 100
# Code prefix of STAR-market stocks, the one board whose Tencent volume is already in shares.
ASHARE_STAR_STOCK_PREFIX = "68"

# frequency -> Tencent period token. Any other frequency is unsupported and
# must raise -- no fallback, no silent downgrade to daily.
ASHARE_FREQUENCY_TO_PERIOD = {
    "1d": "day",
    "1w": "week",
    "1M": "month",
}

# Quote payload field indices (0-based, split on "~"). Verified against a
# live-captured ``qt.gtimg.cn`` response (see plan D4 / SKILL.md §1.2).
_QUOTE_FIELD_BID = 9
_QUOTE_FIELD_BID_SIZE = 10
_QUOTE_FIELD_ASK = 19
_QUOTE_FIELD_ASK_SIZE = 20
_QUOTE_FIELD_TIMESTAMP = 30
_QUOTE_MIN_FIELD_COUNT = 31

# Tencent's quote text takes the shape ``v_sh600519="...";`` (optionally with
# a trailing newline). This module parses it with plain string ops, not a
# regex, since the grammar is fixed and trivial.
_QUOTE_VALUE_PREFIX_SEPARATOR = '="'
_QUOTE_VALUE_SUFFIX_CHARS = '";\n'
_QUOTE_FIELD_SEPARATOR = "~"

_QUOTE_TIMESTAMP_FORMAT = "%Y%m%d%H%M%S"


@dataclass(frozen=True)
class _StockFactorPoint:
    ex_date: str
    factor: float


@dataclass(frozen=True)
class _EtfFactorPoint:
    ex_date: str
    split: float
    cumulative_dividend: float


@dataclass(frozen=True)
class _FactorSchedule:
    stock_points: tuple[_StockFactorPoint, ...] = ()
    etf_points: tuple[_EtfFactorPoint, ...] = ()


class PacedSession(requests.Session):
    """One vendor request at a time, spaced apart, budgeted; doubles delay after errors."""

    def __init__(
        self,
        base_interval: float,
        max_requests: int,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self._base = base_interval
        self._interval = base_interval
        self._remaining = max_requests
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def get(self, url, params=None, **kwargs) -> requests.Response:
        if self._remaining <= 0:
            raise RequestBudgetExhaustedError("per-run vendor request budget is spent")
        if self._last is not None:
            self._sleep(max(0.0, self._last + self._interval - self._clock()))
        self._remaining -= 1
        try:
            response = super().get(url, params=params, **kwargs)
        finally:
            self._last = self._clock()
        if response.ok:
            self._interval = max(self._base, self._interval * TENCENT_INTERVAL_EASE)
        else:
            self._interval = min(TENCENT_MAX_REQUEST_INTERVAL_SECONDS, self._interval * 2)
        return response


class AShareBarFetchSource(BarFetchSource):
    """Tencent raw OHLCV + Sina multiplicative total-return A-share bar source.

    Supports daily/weekly/monthly frequencies only; any other frequency
    raises ``ValueError`` before any HTTP call is made.
    """

    def __init__(self, session: requests.Session | None = None) -> None:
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
        period = ASHARE_FREQUENCY_TO_PERIOD.get(frequency)
        if period is None:
            raise ValueError(f"Unsupported ashare bar frequency {frequency!r}")

        code = _tencent_code_from_instrument_id(instrument_id)
        rows = self._fetch_raw_rows_in_spans(code, period, start, end, instrument_id)
        if not rows:
            return []
        volume_scale = _volume_scale(code)
        tally = BarRowTally(ASHARE_PROVIDER_NAME, instrument_id, frequency)
        raw_bars = [
            bar
            for bar in (
                tally.build(row, lambda r: _parse_raw_bar_row(instrument_id, r, volume_scale))
                for row in rows
            )
            if bar is not None
        ]
        tally.finish(raw_bars)
        _require_positive_prices(raw_bars, instrument_id)

        schedule = self._fetch_factor_schedule(code, instrument_id)
        adjusted = self._apply_multiplicative_factors(
            raw_bars, schedule, code, period, instrument_id
        )
        _require_positive_prices(adjusted, instrument_id)
        return filter_sort_bars(adjusted, start, end)

    def _fetch_raw_rows_in_spans(
        self,
        code: str,
        period: str,
        start: datetime,
        end: datetime,
        instrument_id: str,
    ) -> list:
        rows = []
        for chunk_start, chunk_end in _request_spans(start, end):
            payload = self._fetch_raw_payload(code, period, chunk_start, chunk_end)
            chunk = _raw_rows(payload, code, period, instrument_id)
            if len(chunk) >= ASHARE_VENDOR_ROW_CAP:
                raise AshareHistoryPayloadError(
                    f"ashare history for {instrument_id!r} {chunk_start:%Y-%m-%d}.."
                    f"{chunk_end:%Y-%m-%d} returned {len(chunk)} rows, the vendor cap: "
                    "the oldest rows were dropped"
                )
            rows.extend(chunk)
        return _dedupe_rows_by_date(rows)

    def _fetch_raw_payload(self, code: str, period: str, start: datetime, end: datetime) -> dict:
        start_date = start.astimezone(timezone.utc).date().isoformat()
        end_date = end.astimezone(timezone.utc).date().isoformat()
        # Tencent fqkline/get requires 6 comma-separated fields; empty 6th field requests raw OHLCV.
        param = f"{code},{period},{start_date},{end_date},{ASHARE_HISTORY_COUNT},"
        with _TENCENT_REQUEST_SLOTS:
            response = self._session.get(
                ASHARE_HISTORY_URL_TEMPLATE,
                params={"param": param},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        _raise_for_firewall_block(response, code)
        require_http_success(ASHARE_PROVIDER_NAME, response)
        return response.json()

    def _fetch_factor_schedule(self, code: str, instrument_id: str) -> _FactorSchedule:
        url = ASHARE_FACTOR_URL_TEMPLATE.format(code=code)
        response = self._session.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        require_http_success(ASHARE_PROVIDER_NAME, response)
        return _parse_sina_factor_schedule(response.text, code, instrument_id)

    def _apply_multiplicative_factors(
        self,
        raw_bars: list[Bar],
        schedule: _FactorSchedule,
        code: str,
        period: str,
        instrument_id: str,
    ) -> list[Bar]:
        if schedule.stock_points:
            return _scale_bars_by_stock_factors(raw_bars, schedule.stock_points)
        if schedule.etf_points:
            return self._scale_bars_by_etf_factors(
                raw_bars, schedule.etf_points, code, period, instrument_id
            )
        return list(raw_bars)

    def _scale_bars_by_etf_factors(
        self,
        raw_bars: list[Bar],
        points: tuple[_EtfFactorPoint, ...],
        code: str,
        period: str,
        instrument_id: str,
    ) -> list[Bar]:
        min_date = min(bar.timestamp.date().isoformat() for bar in raw_bars)
        daily_closes = (
            {bar.timestamp.date().isoformat(): bar.close for bar in raw_bars}
            if period == "day"
            else {}
        )
        max_daily_date = max(daily_closes) if daily_closes else ""
        step_events = _etf_step_events(points, min_date)
        missing_ex_dates = [
            ex_date
            for ex_date, _split_mult, cash_div in step_events
            if cash_div > 0.0 and (not daily_closes or ex_date > max_daily_date)
        ]
        if missing_ex_dates:
            daily_closes.update(
                self._fetch_etf_pre_ex_closes(code, missing_ex_dates, instrument_id)
            )
        sorted_close_dates = sorted(daily_closes)
        resolved_steps: list[tuple[str, float]] = []
        for ex_date, split_mult, cash_div in step_events:
            if cash_div <= 0.0:
                resolved_steps.append((ex_date, split_mult))
                continue
            prev_close = _prev_close_before(
                ex_date, sorted_close_dates, daily_closes, instrument_id
            )
            if prev_close <= cash_div:
                raise AshareHistoryPayloadError(
                    f"ashare ETF {instrument_id!r} pre-ex close {prev_close} <= dividend "
                    f"{cash_div} on {ex_date}"
                )
            div_mult = prev_close / (prev_close - cash_div)
            resolved_steps.append((ex_date, split_mult * div_mult))
        return _scale_bars_by_step_multipliers(raw_bars, resolved_steps)

    def _fetch_etf_pre_ex_closes(
        self, code: str, ex_dates: list[str], instrument_id: str
    ) -> dict[str, float]:
        first_dt = datetime.fromisoformat(min(ex_dates)).replace(tzinfo=timezone.utc)
        last_dt = datetime.fromisoformat(max(ex_dates)).replace(tzinfo=timezone.utc)
        coalesced_start = first_dt - timedelta(days=_ETF_PRE_EX_LOOKBACK_DAYS)
        coalesced_spans = _request_spans(coalesced_start, last_dt)
        if len(coalesced_spans) < len(ex_dates):
            windows = [(coalesced_start, last_dt)]
        else:
            windows = [
                (
                    datetime.fromisoformat(ex_date).replace(tzinfo=timezone.utc)
                    - timedelta(days=_ETF_PRE_EX_LOOKBACK_DAYS),
                    datetime.fromisoformat(ex_date).replace(tzinfo=timezone.utc),
                )
                for ex_date in ex_dates
            ]
        closes: dict[str, float] = {}
        for win_start, win_end in windows:
            rows = self._fetch_raw_rows_in_spans(code, "day", win_start, win_end, instrument_id)
            for row in rows:
                bar = _parse_raw_bar_row(instrument_id, row, 1)
                _require_positive_prices([bar], instrument_id)
                closes[bar.timestamp.date().isoformat()] = bar.close
        return closes


class AShareQuoteProvider(QuoteProvider):
    """Tencent ``qt.gtimg.cn``-backed A-share top-of-book quote provider."""

    def __init__(self, session: requests.Session | None = None) -> None:
        self._session = session or requests.Session()

    def get_latest_quote(self, instrument_id: str) -> Quote:
        code = _tencent_code_from_instrument_id(instrument_id)
        url = ASHARE_QUOTE_URL_TEMPLATE.format(code=code)
        response = self._session.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        require_http_success(ASHARE_PROVIDER_NAME, response)
        text = response.content.decode("gbk")
        fields = _parse_quote_fields(text, code)
        return Quote(
            instrument_id=instrument_id,
            timestamp=_parse_quote_timestamp(fields[_QUOTE_FIELD_TIMESTAMP]),
            bid=_required_decimal(fields, _QUOTE_FIELD_BID, code),
            ask=_required_decimal(fields, _QUOTE_FIELD_ASK, code),
            bid_size=_required_decimal(fields, _QUOTE_FIELD_BID_SIZE, code) * ASHARE_SHARES_PER_LOT,
            ask_size=_required_decimal(fields, _QUOTE_FIELD_ASK_SIZE, code) * ASHARE_SHARES_PER_LOT,
        )

    @property
    def provider_name(self) -> str:
        return ASHARE_PROVIDER_NAME


def _tencent_code_from_instrument_id(instrument_id: str) -> str:
    prefix = f"{ASHARE_INSTRUMENT_PREFIX}:"
    if not instrument_id.startswith(prefix):
        raise ValueError(
            f"ashare instrument_id must use {ASHARE_INSTRUMENT_PREFIX}: prefix, "
            f"got {instrument_id!r}"
        )
    feedcode = instrument_id.removeprefix(prefix)
    return CanonicalSymbol.from_ashare_symbol(feedcode).to_tencent_code()


def _request_spans(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """``[start, end)`` as consecutive spans of at most ``ASHARE_MAX_REQUEST_SPAN_DAYS``."""
    span = timedelta(days=ASHARE_MAX_REQUEST_SPAN_DAYS)
    spans = []
    cursor = start
    while end - cursor > span:
        spans.append((cursor, cursor + span))
        cursor += span
    spans.append((cursor, end))
    return spans


def _dedupe_rows_by_date(rows: list) -> list:
    """Rows keyed by their date string, last one wins: adjacent request spans share an edge day."""
    by_date: dict[str, list | tuple] = {}
    unkeyed = []
    for row in rows:
        if isinstance(row, (list, tuple)) and row and isinstance(row[0], str):
            by_date[row[0]] = row
        else:
            unkeyed.append(row)
    return [by_date[key] for key in sorted(by_date)] + unkeyed


def _raise_for_firewall_block(response: requests.Response, code: str) -> None:
    """Raise VenueRateLimitError for Tencent's firewall HTTP 501 (see the constant's note)."""
    if response.status_code != ASHARE_FIREWALL_BLOCK_STATUS:
        return
    waf_marker = ASHARE_FIREWALL_BLOCK_MARKER in response.text.lower()
    logger.warning(
        "ashare_tencent_firewall_block",
        extra={"code": code, "status": response.status_code, "waf_marker": waf_marker},
    )
    raise VenueRateLimitError(
        f"{ASHARE_PROVIDER_NAME} bar request for {code} blocked by the Tencent firewall "
        f"(HTTP {response.status_code})",
        http_status=response.status_code,
    )


def _raw_rows(payload: dict, code: str, period: str, instrument_id: str) -> list:
    """The unadjusted rows of a Tencent kline payload; ``[]`` for an empty window."""
    vendor_code = payload.get("code")
    if vendor_code not in (None, 0):
        raise AshareHistoryPayloadError(
            f"ashare history payload for {instrument_id!r} failed "
            f"(code={vendor_code!r}, msg={payload.get('msg')!r})"
        )
    data = payload.get("data")
    entry = data.get(code) if isinstance(data, dict) else None
    if not isinstance(entry, dict):
        raise AshareHistoryPayloadError(
            f"ashare history payload for {instrument_id!r} has no {code!r} entry "
            f"(code={payload.get('code')!r}, msg={payload.get('msg')!r})"
        )
    if period in entry:
        return entry[period] or []
    raise AshareHistoryPayloadError(
        f"ashare history payload for {instrument_id!r} has no raw {period!r} series "
        f"(keys {sorted(entry)!r})"
    )


def _extract_sina_factor_payload(text: str, code: str, instrument_id: str) -> dict[str, object]:
    prefix, sep, remainder = text.partition("=")
    if not sep:
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) missing '=' assignment"
        )
    expected_prefix = f"var {code}hfq"
    actual_prefix = prefix.strip().lstrip("\ufeff")
    if actual_prefix != expected_prefix:
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) has unexpected prefix "
            f"{actual_prefix!r}, expected {expected_prefix!r}"
        )
    lines = remainder.splitlines()
    if not lines:
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) has empty JSON body"
        )
    json_line = lines[0].strip().rstrip(";")
    try:
        payload = json.loads(json_line)
    except json.JSONDecodeError as exc:
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) must be a JSON object"
        )
    return payload


def _parse_sina_factor_schedule(text: str, code: str, instrument_id: str) -> _FactorSchedule:
    """Parse Sina ``hfq.js`` into an ascending multiplicative schedule (stock or ETF).

    An explicit zero-event payload (``var <code>hfq={"total":0,"data":[]}``) is valid for
    names with no corporate actions since listing (e.g. CDRs or new listings) and resolves
    to an empty schedule (factor 1.0). Malformed, wrong-symbol, truncated, or inconsistent
    payloads fail closed with :class:`AshareHistoryPayloadError`.
    """
    payload = _extract_sina_factor_payload(text, code, instrument_id)
    data = payload.get("data")
    if not isinstance(data, list):
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) has no adjustment rows"
        )
    if not data:
        total = payload.get("total")
        if type(total) is int and total == 0:
            return _FactorSchedule()
        raise AshareHistoryPayloadError(
            f"ashare factor payload for {instrument_id!r} ({code}) has no adjustment rows "
            f"(total={total!r})"
        )
    if isinstance(data[0], dict) and "s" in data[0] and "u" in data[0]:
        return _FactorSchedule(etf_points=_parse_etf_factor_points(data, instrument_id))
    return _FactorSchedule(stock_points=_parse_stock_factor_points(data, instrument_id))


def _parse_stock_factor_points(data: list, instrument_id: str) -> tuple[_StockFactorPoint, ...]:
    # Sina lists rows newest-first; keep the first entry seen for any duplicate date.
    by_date: dict[str, _StockFactorPoint] = {}
    for item in data:
        if not isinstance(item, dict) or "d" not in item or "f" not in item:
            raise AshareHistoryPayloadError(
                f"ashare factor row for {instrument_id!r} missing 'd'/'f': {item!r}"
            )
        ex_date = _validate_iso_date(str(item["d"]), instrument_id)
        factor = _require_positive_float(item["f"], "factor", instrument_id, ex_date)
        by_date.setdefault(ex_date, _StockFactorPoint(ex_date=ex_date, factor=factor))
    return tuple(by_date[key] for key in sorted(by_date))


def _parse_etf_factor_points(data: list, instrument_id: str) -> tuple[_EtfFactorPoint, ...]:
    by_date: dict[str, _EtfFactorPoint] = {}
    for item in data:
        if not isinstance(item, dict) or "d" not in item or "s" not in item or "u" not in item:
            raise AshareHistoryPayloadError(
                f"ashare ETF factor row for {instrument_id!r} missing 'd'/'s'/'u': {item!r}"
            )
        ex_date = _validate_iso_date(str(item["d"]), instrument_id)
        split = _require_positive_float(item["s"], "split", instrument_id, ex_date)
        try:
            cumulative_div = float(item["u"])
        except (TypeError, ValueError) as exc:
            raise AshareHistoryPayloadError(
                f"ashare ETF cumulative dividend for {instrument_id!r} on {ex_date} is invalid"
            ) from exc
        if not math.isfinite(cumulative_div) or cumulative_div < 0.0:
            raise AshareHistoryPayloadError(
                f"ashare ETF cumulative dividend for {instrument_id!r} on {ex_date} must be >= 0, "
                f"got {cumulative_div}"
            )
        by_date.setdefault(
            ex_date,
            _EtfFactorPoint(ex_date=ex_date, split=split, cumulative_dividend=cumulative_div),
        )
    return tuple(by_date[key] for key in sorted(by_date))


def _validate_iso_date(raw: str, instrument_id: str) -> str:
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError as exc:
        raise AshareHistoryPayloadError(
            f"ashare factor date for {instrument_id!r} is not YYYY-MM-DD: {raw!r}"
        ) from exc


def _require_positive_float(raw: object, label: str, instrument_id: str, ex_date: str) -> float:
    try:
        value = float(str(raw))
    except ValueError as exc:
        raise AshareHistoryPayloadError(
            f"ashare {label} for {instrument_id!r} on {ex_date} is not a number: {raw!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise AshareHistoryPayloadError(
            f"ashare {label} for {instrument_id!r} on {ex_date} must be > 0, got {value}"
        )
    return value


def _scale_bars_by_stock_factors(
    raw_bars: list[Bar], points: tuple[_StockFactorPoint, ...]
) -> list[Bar]:
    dates = [point.ex_date for point in points]
    latest_factor = points[-1].factor
    scaled: list[Bar] = []
    for bar in raw_bars:
        bar_date = bar.timestamp.date().isoformat()
        idx = bisect_right(dates, bar_date) - 1
        factor = points[idx].factor if idx >= 0 else 1.0
        rel = factor / latest_factor
        scaled.append(_scale_bar(bar, rel))
    return scaled


def _etf_step_events(
    points: tuple[_EtfFactorPoint, ...], min_bar_date: str
) -> list[tuple[str, float, float]]:
    """Per-ex-date ``(ex_date, split_mult, cash_div)`` strictly after ``min_bar_date``."""
    steps: list[tuple[str, float, float]] = []
    for prev, curr in zip(points, points[1:], strict=False):
        if curr.ex_date <= min_bar_date:
            continue
        split_mult = curr.split / prev.split
        cash_div = max(0.0, curr.cumulative_dividend - prev.cumulative_dividend)
        if split_mult != 1.0 or cash_div > 0.0:
            steps.append((curr.ex_date, split_mult, cash_div))
    return steps


def _prev_close_before(
    ex_date: str,
    sorted_dates: list[str],
    closes_by_date: dict[str, float],
    instrument_id: str,
) -> float:
    idx = bisect_right(sorted_dates, ex_date) - 1
    while idx >= 0 and sorted_dates[idx] >= ex_date:
        idx -= 1
    if idx < 0:
        raise AshareHistoryPayloadError(
            f"ashare ETF {instrument_id!r} has no raw close before ex-dividend date {ex_date}"
        )
    return closes_by_date[sorted_dates[idx]]


def _scale_bars_by_step_multipliers(
    raw_bars: list[Bar], steps: list[tuple[str, float]]
) -> list[Bar]:
    """Scale each bar by ``1 / prod(step_mult for ex_date > bar_date)``."""
    if not steps:
        return list(raw_bars)
    step_dates = [ex_date for ex_date, _mult in steps]
    suffix_product = [1.0] * (len(steps) + 1)
    for idx in range(len(steps) - 1, -1, -1):
        suffix_product[idx] = suffix_product[idx + 1] * steps[idx][1]
    scaled: list[Bar] = []
    for bar in raw_bars:
        bar_date = bar.timestamp.date().isoformat()
        first_after = bisect_right(step_dates, bar_date)
        rel = 1.0 / suffix_product[first_after]
        scaled.append(_scale_bar(bar, rel))
    return scaled


def _scale_bar(bar: Bar, multiplier: float) -> Bar:
    if isinstance(multiplier, bool) or not math.isfinite(multiplier) or multiplier <= 0.0:
        raise AshareHistoryPayloadError(
            f"ashare price scale multiplier for {bar.instrument_id!r} on "
            f"{bar.timestamp.date().isoformat()} must be finite and > 0, got {multiplier!r}"
        )
    if multiplier == 1.0:
        return bar
    return Bar(
        instrument_id=bar.instrument_id,
        timestamp=bar.timestamp,
        open=bar.open * multiplier,
        high=bar.high * multiplier,
        low=bar.low * multiplier,
        close=bar.close * multiplier,
        volume=bar.volume,
        price_scale_factor=multiplier,
    )


def _require_positive_prices(bars: list[Bar], instrument_id: str) -> None:
    """Refuse any A-share bar with non-finite or non-positive OHLC prices."""
    for bar in bars:
        prices = (bar.open, bar.high, bar.low, bar.close)
        if not all(math.isfinite(price) and price > 0.0 for price in prices):
            raise AshareHistoryPayloadError(
                f"ashare bar for {instrument_id!r} on {bar.timestamp.date().isoformat()} has "
                f"non-positive OHLC price (o={bar.open}, h={bar.high}, l={bar.low}, c={bar.close})"
            )


def _volume_scale(tencent_code: str) -> int:
    """Multiplier from Tencent's volume unit to shares for a ``sh``/``sz``/``bj`` code."""
    if tencent_code[2:].startswith(ASHARE_STAR_STOCK_PREFIX):
        return 1
    return ASHARE_SHARES_PER_LOT


def _parse_raw_bar_row(instrument_id: str, row: list, volume_scale: int = 1) -> Bar:
    # Tencent's row shape is [date, open, close, high, low, volume] — note
    # open/close are swapped relative to natural OHLC order (index 1 is
    # open, index 2 is close, index 3 is high, index 4 is low).
    date_str, open_value, close_value, high_value, low_value, volume_value = row[:6]
    timestamp = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return bar_from_values(
        instrument_id,
        timestamp,
        OhlcvValues(
            open_value, high_value, low_value, close_value, float(volume_value) * volume_scale
        ),
    )


def _bar_from_qfq_row(instrument_id: str, row: list, volume_scale: int = 1) -> Bar:
    bar = _parse_raw_bar_row(instrument_id, row, volume_scale)
    _require_positive_prices([bar], instrument_id)
    return bar


def _parse_quote_fields(text: str, code: str) -> list[str]:
    marker = f"v_{code}"
    if marker not in text:
        raise ValueError(f"ashare quote payload missing {marker!r} entry: {text[:120]!r}")
    _, _, remainder = text.partition(marker)
    _, separator, value = remainder.partition(_QUOTE_VALUE_PREFIX_SEPARATOR)
    if not separator:
        raise ValueError(f"ashare quote payload malformed for {code}: {remainder[:120]!r}")
    value = value.split(";", 1)[0].rstrip(_QUOTE_VALUE_SUFFIX_CHARS)
    fields = value.split(_QUOTE_FIELD_SEPARATOR)
    if len(fields) < _QUOTE_MIN_FIELD_COUNT:
        raise ValueError(
            f"ashare quote payload for {code} has {len(fields)} fields, "
            f"expected at least {_QUOTE_MIN_FIELD_COUNT}"
        )
    return fields


def _required_decimal(fields: list[str], index: int, code: str) -> Decimal:
    raw = fields[index]
    if not raw:
        raise ValueError(
            f"ashare quote for {code} is missing required field at index {index} "
            "(empty string, e.g. locked-limit/no-liquidity print) — no fallback value"
        )
    return Decimal(raw)


def _parse_quote_timestamp(raw: str) -> datetime:
    # CN local wall-clock "YYYYMMDDHHMMSS" stamped at UTC per the same
    # nominal-label convention as bar timestamps (see module docstring).
    return datetime.strptime(raw, _QUOTE_TIMESTAMP_FORMAT).replace(tzinfo=timezone.utc)
