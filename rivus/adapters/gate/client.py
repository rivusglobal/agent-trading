"""Public REST client for Gate.io USDT futures (contracts, candlesticks, funding_rate)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests

from rivus.adapters.gate.catalog_seed import gate_known_quanto_multiplier
from rivus.adapters.gate.constant import (
    GATE_CANDLE_MAX_POINTS,
    GATE_CANDLE_PAGE_LIMIT,
    GATE_CANDLE_RECENCY_MARGIN_POINTS,
    GATE_FUNDING_MAX_LOOKBACK_DAYS,
    GATE_FUNDING_PAGE_LIMIT,
    GATE_FUTURES_USDT_BASE_URL,
    GATE_HTTP_TIMEOUT_SECONDS,
    GATE_INTERVAL_DELTAS,
    GATE_INTERVALS,
    GATE_MAX_FUNDING_PAGES,
    GATE_PERP_PREFIX,
    GATE_PROVIDER_NAME,
    GATE_RETRY_POLICY,
    GATE_USER_AGENT,
)
from rivus.adapters.gate.descriptor import GATE_BUCKET, GATE_FUNDING_BUCKET
from rivus.adapters.local.cold_bar_ingest import ColdBarRecord
from rivus.adapters.local.http import (
    BarRowTally,
    bar_from_values,
    filter_sort_bars,
    normalize_datetime,
    require_http_success,
    require_json_array,
    require_json_object,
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


@dataclass(frozen=True)
class GateContractMetadata:
    """Subset of Gate.io ``GET /futures/usdt/contracts/{contract}`` metadata."""

    name: str
    quanto_multiplier: float
    funding_interval_seconds: int
    funding_rate_limit: float
    status: str


def parse_gate_contract(instrument_id: str) -> str:
    """Extract the Gate USDT contract name from ``gate_perp:<contract>``."""
    prefix, separator, contract = instrument_id.partition(":")
    if not separator or prefix != GATE_PERP_PREFIX or not contract.strip():
        raise ValueError(
            f"Gate instrument_id must have prefix {GATE_PERP_PREFIX + ':'!r} "
            f"and a non-empty contract, got {instrument_id!r}"
        )
    return contract.strip()


def _candle_spans(
    start: datetime, end: datetime, bar_delta: timedelta
) -> list[tuple[datetime, datetime]]:
    max_span = bar_delta * GATE_CANDLE_PAGE_LIMIT
    spans: list[tuple[datetime, datetime]] = []
    cursor = start
    while end - cursor > max_span:
        spans.append((cursor, cursor + max_span))
        cursor = cursor + max_span
    spans.append((cursor, end))
    return spans


def _parse_gate_candle(
    instrument_id: str, row: object, quanto_multiplier: float
) -> tuple[Bar, float]:
    if not isinstance(row, Mapping):
        raise TypeError(f"candle row must be an object, got {type(row).__name__}")
    timestamp = datetime.fromtimestamp(int(row["t"]), tz=timezone.utc)
    contracts_vol = float(row["v"])
    base_volume = contracts_vol * quanto_multiplier
    bar = bar_from_values(
        instrument_id,
        timestamp,
        OhlcvValues(
            open_value=row["o"],
            high_value=row["h"],
            low_value=row["l"],
            close_value=row["c"],
            volume_value=base_volume,
        ),
    )
    raw_sum = row.get("sum")
    quote_volume = float(raw_sum) if raw_sum is not None else base_volume * bar.close
    return bar, quote_volume


def _funding_from_row(contract: str, row: object) -> tuple[int, FundingRate]:
    if not isinstance(row, Mapping):
        raise VendorPayloadShapeError(
            f"gate funding row for {contract!r} must be an object, got {type(row).__name__}"
        )
    raw_t = row.get("t")
    raw_r = row.get("r")
    if raw_t is None or raw_r is None:
        raise VendorPayloadShapeError(
            f"gate funding row for {contract!r} missing required t/r fields"
        )
    try:
        ts_sec = int(raw_t)
        rate = float(raw_r)
    except (TypeError, ValueError) as exc:
        raise VendorPayloadShapeError(
            f"gate funding row for {contract!r} has unparseable fields: {exc}"
        ) from exc
    if not math.isfinite(rate):
        raise VendorPayloadShapeError(
            f"gate funding rate for {contract!r} at {ts_sec} is not finite: {rate!r}"
        )
    return ts_sec, FundingRate(
        timestamp=datetime.fromtimestamp(ts_sec, tz=timezone.utc),
        rate=rate,
    )


class GateClient:
    """Credential-free public REST client for Gate.io USDT perpetual futures."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        base_url: str = GATE_FUTURES_USDT_BASE_URL,
        timeout_seconds: float = GATE_HTTP_TIMEOUT_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        governor: JobRequestGovernor | None = None,
    ) -> None:
        self._session = session or requests.Session()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._governor = governor
        self._contract_cache: dict[str, GateContractMetadata] = {}

    def _get_json(
        self,
        path: str,
        params: Mapping[str, str] | None = None,
        *,
        bucket: RequestBucket,
    ) -> object:
        url = f"{self._base_url}/{path.lstrip('/')}"
        headers = {
            "Accept": "application/json",
            "User-Agent": GATE_USER_AGENT,
        }
        query = dict(params) if params is not None else {}

        def _once() -> object:
            if self._governor is not None:
                self._governor.charge(bucket)
            response = send_without_url_secrets(
                lambda: self._session.get(
                    url,
                    params=query,
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            )
            require_http_success(GATE_PROVIDER_NAME, response)
            try:
                return response.json()
            except ValueError as exc:
                raise VendorPayloadShapeError(
                    f"gate {path} returned non-JSON body: {redact_vendor_text(response.text)[:200]}"
                ) from exc

        return retry_transient(
            _once,
            policy=GATE_RETRY_POLICY,
            transient_errors=_TRANSIENT_ERRORS,
            on_exhausted=lambda attempts, error: TransientVenueError(
                f"gate {path} failed after {attempts} attempts: "
                f"{redact_vendor_text(str(error))[:200]}"
            ),
            hooks=RetryHooks(sleep=self._sleep),
        )

    def get_contract_metadata(self, contract: str) -> GateContractMetadata:
        """Fetch and cache contract metadata including ``quanto_multiplier`` and cadence."""
        cached = self._contract_cache.get(contract)
        if cached is not None:
            return cached
        raw = self._get_json(f"contracts/{contract}", bucket=GATE_BUCKET)
        require_json_object(GATE_PROVIDER_NAME, raw)
        assert isinstance(raw, Mapping)
        try:
            quanto = float(raw["quanto_multiplier"])
            interval_s = int(raw["funding_interval"])
            rate_limit = float(raw["funding_rate_limit"])
            status = str(raw["status"])
            name = str(raw["name"])
        except (KeyError, TypeError, ValueError) as exc:
            raise VendorPayloadShapeError(
                f"gate contract metadata for {contract!r} is missing or malformed: {exc}"
            ) from exc
        if not math.isfinite(quanto) or quanto <= 0.0:
            raise VendorPayloadShapeError(
                f"gate contract {contract!r} has invalid quanto_multiplier {quanto!r}"
            )
        meta = GateContractMetadata(
            name=name,
            quanto_multiplier=quanto,
            funding_interval_seconds=interval_s,
            funding_rate_limit=rate_limit,
            status=status,
        )
        self._contract_cache[contract] = meta
        return meta

    def get_quanto_multiplier(self, contract: str) -> float:
        """Return ``quanto_multiplier`` (base units per contract) from seed or live metadata."""
        seeded = gate_known_quanto_multiplier(contract)
        if seeded is not None:
            return seeded
        return self.get_contract_metadata(contract).quanto_multiplier

    def _fetch_candle_pairs(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        *,
        now: datetime | None = None,
    ) -> list[tuple[Bar, float]]:
        interval = GATE_INTERVALS.get(frequency)
        if interval is None:
            raise ValueError(
                f"Unsupported Gate bar frequency {frequency!r}; supported: {sorted(GATE_INTERVALS)}"
            )
        contract = parse_gate_contract(instrument_id)
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        if start_utc >= end_utc:
            return []

        bar_delta = GATE_INTERVAL_DELTAS[frequency]
        ref_now = normalize_datetime(now) if now is not None else datetime.now(timezone.utc)
        usable_points = GATE_CANDLE_MAX_POINTS - GATE_CANDLE_RECENCY_MARGIN_POINTS
        recency_floor = ref_now - bar_delta * usable_points
        if end_utc <= recency_floor:
            return []
        effective_start = max(start_utc, recency_floor)
        quanto = self.get_quanto_multiplier(contract)

        by_ts_sec: dict[int, object] = {}
        unkeyed: list[object] = []
        for chunk_start, chunk_end in _candle_spans(effective_start, end_utc, bar_delta):
            params = {
                "contract": contract,
                "interval": interval,
                "from": str(int(chunk_start.timestamp())),
                "to": str(int(chunk_end.timestamp())),
            }
            raw = self._get_json("candlesticks", params, bucket=GATE_BUCKET)
            require_json_array(GATE_PROVIDER_NAME, raw)
            assert isinstance(raw, list)
            for row in raw:
                if isinstance(row, Mapping) and "t" in row:
                    try:
                        by_ts_sec[int(row["t"])] = row
                    except (TypeError, ValueError):
                        unkeyed.append(row)
                else:
                    unkeyed.append(row)

        rows: list[object] = [by_ts_sec[key] for key in sorted(by_ts_sec)] + unkeyed
        if not rows:
            return []
        tally = BarRowTally(GATE_PROVIDER_NAME, instrument_id, frequency)
        pairs: list[tuple[Bar, float]] = []
        for row in rows:
            parsed = tally.build(row, lambda item: _parse_gate_candle(instrument_id, item, quanto))
            if parsed is not None:
                pairs.append(parsed)
        tally.finish([bar for bar, _ in pairs])
        return sorted(
            (
                (bar, quote_vol)
                for bar, quote_vol in pairs
                if start_utc <= normalize_datetime(bar.timestamp) < end_utc
            ),
            key=lambda pair: pair[0].timestamp,
        )

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        *,
        now: datetime | None = None,
    ) -> list[Bar]:
        """Fetch historical OHLCV bars over ``[start, end)`` with base-unit volume."""
        pairs = self._fetch_candle_pairs(instrument_id, start, end, frequency, now=now)
        return filter_sort_bars([bar for bar, _ in pairs], start, end)

    def get_historical_candle_records(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        *,
        now: datetime | None = None,
    ) -> list[ColdBarRecord]:
        """Fetch bars projected to :class:`ColdBarRecord` preserving Gate's quote ``sum``."""
        pairs = self._fetch_candle_pairs(instrument_id, start, end, frequency, now=now)
        return [ColdBarRecord.from_bar(bar, quote_volume=quote_vol) for bar, quote_vol in pairs]

    def get_funding_history(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        *,
        now: datetime | None = None,
    ) -> list[FundingRate]:
        """Fetch perp funding settlements over ``[start, end]``, ascending.

        Respects Gate's 180-day ``from`` server limit by clamping ``from`` to
        ``now - 179 days`` and paginating backwards when a page is full.
        """
        contract = parse_gate_contract(instrument_id)
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        if start_utc > end_utc:
            return []

        ref_now = normalize_datetime(now) if now is not None else datetime.now(timezone.utc)
        lookback_floor = ref_now - timedelta(days=GATE_FUNDING_MAX_LOOKBACK_DAYS)
        if end_utc < lookback_floor:
            return []
        effective_start = max(start_utc, lookback_floor)

        start_s = int(effective_start.timestamp())
        end_s = int(end_utc.timestamp())
        cursor_end_s = end_s
        by_ts_sec: dict[int, FundingRate] = {}

        for _page in range(GATE_MAX_FUNDING_PAGES):
            if cursor_end_s < start_s:
                break
            params = {
                "contract": contract,
                "from": str(start_s),
                "to": str(cursor_end_s),
                "limit": str(GATE_FUNDING_PAGE_LIMIT),
            }
            raw = self._get_json("funding_rate", params, bucket=GATE_FUNDING_BUCKET)
            require_json_array(GATE_PROVIDER_NAME, raw)
            assert isinstance(raw, list)
            if not raw:
                break
            oldest_s = cursor_end_s + 1
            for row in raw:
                ts_sec, record = _funding_from_row(contract, row)
                by_ts_sec[ts_sec] = record
                if ts_sec < oldest_s:
                    oldest_s = ts_sec
            if len(raw) < GATE_FUNDING_PAGE_LIMIT or oldest_s <= start_s:
                break
            if oldest_s > cursor_end_s:
                raise VendorPayloadShapeError(
                    f"gate funding_rate for {contract!r} did not page backwards past {cursor_end_s}"
                )
            cursor_end_s = oldest_s - 1
        else:
            raise VendorPayloadShapeError(
                f"gate funding_rate for {contract!r} exceeded {GATE_MAX_FUNDING_PAGES} pages"
            )

        req_start_s = int(start_utc.timestamp())
        return [by_ts_sec[ts] for ts in sorted(by_ts_sec) if req_start_s <= ts <= end_s]
