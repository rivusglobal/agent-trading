"""Public REST client for Hyperliquid ``/info`` (candles + fundingHistory, HIP-3 aware)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from typing import Any

import requests

from rivus.adapters.hyperliquid.catalog_seed import hyperliquid_listing_date
from rivus.adapters.hyperliquid.constant import (
    HYPERLIQUID_CANDLE_CHUNK_BARS,
    HYPERLIQUID_FUNDING_PAGE_LIMIT,
    HYPERLIQUID_HTTP_TIMEOUT_SECONDS,
    HYPERLIQUID_INFO_URL,
    HYPERLIQUID_INTERVAL_DELTAS,
    HYPERLIQUID_INTERVALS,
    HYPERLIQUID_MAX_FUNDING_PAGES,
    HYPERLIQUID_PERP_PREFIX,
    HYPERLIQUID_PROVIDER_NAME,
    HYPERLIQUID_RETRY_POLICY,
    HYPERLIQUID_USER_AGENT,
)
from rivus.adapters.hyperliquid.descriptor import HYPERLIQUID_BUCKET, HYPERLIQUID_FUNDING_BUCKET
from rivus.adapters.local.cold_bar_ingest import ColdBarRecord
from rivus.adapters.local.http import (
    BarRowTally,
    bar_from_values,
    filter_sort_bars,
    normalize_datetime,
    parse_epoch_milliseconds,
    require_http_success,
    require_json_array,
    send_without_url_secrets,
)
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.client import Bar
from rivus.core.market_data.clients.errors import VendorPayloadShapeError
from rivus.core.market_data.clients.types import OhlcvValues
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fetch.request_bucket import RequestBucket
from rivus.core.market_data.fetch.retry import RetryHooks, retry_transient
from rivus.core.market_data.funding_types import FundingRate

logger = logging.getLogger(__name__)

_TRANSIENT_ERRORS = (TransientVenueError, VenueRateLimitError, requests.RequestException)


def parse_hyperliquid_coin(instrument_id: str) -> str:
    """Extract the Hyperliquid ``coin`` from ``hyperliquid_perp:<coin>``.

    Preserves any HIP-3 deployer prefix (e.g. ``hyperliquid_perp:io:OAI`` -> ``io:OAI`` and
    ``hyperliquid_perp:vntl:OPENAI`` -> ``vntl:OPENAI``).
    """
    prefix, separator, coin = instrument_id.partition(":")
    if not separator or prefix != HYPERLIQUID_PERP_PREFIX or not coin.strip():
        raise ValueError(
            f"Hyperliquid instrument_id must have prefix {HYPERLIQUID_PERP_PREFIX + ':'!r} "
            f"and a non-empty coin, got {instrument_id!r}"
        )
    return coin.strip()


def _clamp_to_listing_window(
    instrument_id: str, start: datetime, end: datetime
) -> tuple[datetime, datetime] | None:
    start_utc = normalize_datetime(start)
    end_utc = normalize_datetime(end)
    listing_date = hyperliquid_listing_date(instrument_id)
    if listing_date is not None:
        listing_start = datetime.combine(listing_date, dt_time.min, tzinfo=timezone.utc)
        if end_utc <= listing_start:
            return None
        start_utc = max(start_utc, listing_start)
    if start_utc >= end_utc:
        return None
    return start_utc, end_utc


def _candle_spans(
    start: datetime, end: datetime, bar_delta: timedelta
) -> list[tuple[datetime, datetime]]:
    """Return ``(chunk_start, chunk_end)`` spans walking newest-first from ``end`` to ``start``.

    Anchoring full ``HYPERLIQUID_CANDLE_CHUNK_BARS`` spans at ``end`` keeps any partial remainder
    at the oldest edge (``start``), avoiding an empty sub-bar newest tail sliver.
    """
    max_span = bar_delta * HYPERLIQUID_CANDLE_CHUNK_BARS
    spans: list[tuple[datetime, datetime]] = []
    cursor = end
    while cursor - start > max_span:
        chunk_start = cursor - max_span
        spans.append((chunk_start, cursor))
        cursor = chunk_start
    spans.append((start, cursor))
    return spans


def _bar_from_candle_row(instrument_id: str, row: object) -> Bar:
    if not isinstance(row, Mapping):
        raise TypeError(f"candle row must be an object, got {type(row).__name__}")
    timestamp = parse_epoch_milliseconds(int(row["t"]))
    return bar_from_values(
        instrument_id,
        timestamp,
        OhlcvValues(
            open_value=row["o"],
            high_value=row["h"],
            low_value=row["l"],
            close_value=row["c"],
            volume_value=row["v"],
        ),
    )


def _funding_from_row(coin: str, row: object) -> tuple[int, FundingRate]:
    if not isinstance(row, Mapping):
        raise VendorPayloadShapeError(
            f"hyperliquid funding row for {coin!r} must be an object, got {type(row).__name__}"
        )
    raw_time = row.get("time")
    raw_rate = row.get("fundingRate")
    if raw_time is None or raw_rate is None:
        raise VendorPayloadShapeError(
            f"hyperliquid funding row for {coin!r} missing required time/fundingRate fields"
        )
    try:
        time_ms = int(raw_time)
        rate = float(raw_rate)
    except (TypeError, ValueError) as exc:
        raise VendorPayloadShapeError(
            f"hyperliquid funding row for {coin!r} has unparseable fields: {exc}"
        ) from exc
    if not math.isfinite(rate):
        raise VendorPayloadShapeError(
            f"hyperliquid funding rate for {coin!r} at {time_ms} is not finite: {rate!r}"
        )
    ts = datetime.fromtimestamp(time_ms / 1000.0, tz=timezone.utc)
    return time_ms, FundingRate(timestamp=ts, rate=rate)


class HyperliquidClient:
    """Credential-free public REST client for Hyperliquid ``POST /info``."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        info_url: str = HYPERLIQUID_INFO_URL,
        timeout_seconds: float = HYPERLIQUID_HTTP_TIMEOUT_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        governor: JobRequestGovernor | None = None,
    ) -> None:
        self._session = session or requests.Session()
        self._info_url = info_url
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._governor = governor

    def _post_info(self, payload: Mapping[str, Any], *, bucket: RequestBucket) -> object:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": HYPERLIQUID_USER_AGENT,
        }

        def _once() -> object:
            if self._governor is not None:
                self._governor.charge(bucket)
            response = send_without_url_secrets(
                lambda: self._session.post(
                    self._info_url,
                    json=dict(payload),
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            )
            require_http_success(HYPERLIQUID_PROVIDER_NAME, response)
            try:
                return response.json()
            except ValueError as exc:
                raise VendorPayloadShapeError(
                    "hyperliquid /info returned non-JSON body: "
                    f"{redact_vendor_text(response.text)[:200]}"
                ) from exc

        return retry_transient(
            _once,
            policy=HYPERLIQUID_RETRY_POLICY,
            transient_errors=_TRANSIENT_ERRORS,
            on_exhausted=lambda attempts, error: TransientVenueError(
                f"hyperliquid /info failed after {attempts} attempts: "
                f"{redact_vendor_text(str(error))[:200]}"
            ),
            hooks=RetryHooks(sleep=self._sleep),
        )

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        """Fetch historical OHLCV bars over ``[start, end)`` in base-asset volume units."""
        interval = HYPERLIQUID_INTERVALS.get(frequency)
        if interval is None:
            raise ValueError(
                f"Unsupported Hyperliquid bar frequency {frequency!r}; "
                f"supported: {sorted(HYPERLIQUID_INTERVALS)}"
            )
        coin = parse_hyperliquid_coin(instrument_id)
        window = _clamp_to_listing_window(instrument_id, start, end)
        if window is None:
            return []
        start_utc, end_utc = window

        bar_delta = HYPERLIQUID_INTERVAL_DELTAS[frequency]
        max_span = bar_delta * HYPERLIQUID_CANDLE_CHUNK_BARS
        by_open_ms: dict[int, object] = {}
        unkeyed: list[object] = []
        # Walk full 4,800-bar spans newest-first anchored at end_utc; only an empty full span
        # proves we crossed Hyperliquid's 5,000-candle retention horizon.
        for chunk_start, chunk_end in _candle_spans(start_utc, end_utc, bar_delta):
            payload = {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": int(chunk_start.timestamp() * 1000),
                    "endTime": int(chunk_end.timestamp() * 1000),
                },
            }
            raw = self._post_info(payload, bucket=HYPERLIQUID_BUCKET)
            require_json_array(HYPERLIQUID_PROVIDER_NAME, raw)
            assert isinstance(raw, list)
            if not raw and chunk_end - chunk_start >= max_span:
                break
            for row in raw:
                if isinstance(row, Mapping) and "t" in row:
                    try:
                        by_open_ms[int(row["t"])] = row
                    except (TypeError, ValueError):
                        unkeyed.append(row)
                else:
                    unkeyed.append(row)

        rows: list[object] = [by_open_ms[key] for key in sorted(by_open_ms)] + unkeyed
        if not rows:
            return []
        tally = BarRowTally(HYPERLIQUID_PROVIDER_NAME, instrument_id, frequency)
        bars: list[Bar] = []
        for row in rows:
            bar = tally.build(row, lambda item: _bar_from_candle_row(instrument_id, item))
            if bar is not None:
                bars.append(bar)
        tally.finish(bars)
        return filter_sort_bars(bars, start_utc, end_utc)

    def get_historical_candle_records(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[ColdBarRecord]:
        """Fetch bars projected to :class:`ColdBarRecord` for cold-store persistence."""
        bars = self.get_historical_bars(instrument_id, start, end, frequency)
        return [ColdBarRecord.from_bar(bar) for bar in bars]

    def get_funding_history(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]:
        """Fetch hourly perp funding settlements over ``[start, end]``, ascending."""
        coin = parse_hyperliquid_coin(instrument_id)
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        if start_utc > end_utc:
            return []

        start_ms = int(start_utc.timestamp() * 1000)
        end_ms = int(end_utc.timestamp() * 1000)
        cursor_ms = start_ms
        by_time_ms: dict[int, FundingRate] = {}

        for _page in range(HYPERLIQUID_MAX_FUNDING_PAGES):
            if cursor_ms > end_ms:
                break
            payload = {
                "type": "fundingHistory",
                "coin": coin,
                "startTime": cursor_ms,
                "endTime": end_ms,
            }
            raw = self._post_info(payload, bucket=HYPERLIQUID_FUNDING_BUCKET)
            require_json_array(HYPERLIQUID_PROVIDER_NAME, raw)
            assert isinstance(raw, list)
            if not raw:
                break
            newest_ms = -1
            for row in raw:
                time_ms, record = _funding_from_row(coin, row)
                by_time_ms[time_ms] = record
                if time_ms > newest_ms:
                    newest_ms = time_ms
            if len(raw) < HYPERLIQUID_FUNDING_PAGE_LIMIT:
                break
            if newest_ms < cursor_ms:
                raise VendorPayloadShapeError(
                    f"hyperliquid fundingHistory for {coin!r} did not advance past {cursor_ms}"
                )
            cursor_ms = newest_ms + 1
        else:
            raise VendorPayloadShapeError(
                f"hyperliquid fundingHistory for {coin!r} exceeded "
                f"{HYPERLIQUID_MAX_FUNDING_PAGES} pages"
            )

        return [by_time_ms[ms] for ms in sorted(by_time_ms) if start_ms <= ms <= end_ms]
