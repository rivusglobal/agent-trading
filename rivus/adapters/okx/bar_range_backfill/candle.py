"""OKX history-candles source: raw candles with all three volume columns, paced and budgeted."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from rivus.adapters.okx.bar_range_backfill import constant as c
from rivus.adapters.okx.constant import (
    OKX_CODE_RATE_LIMIT,
    OKX_CODE_SUCCESS,
    OKX_INSTRUMENT_UNAVAILABLE_CODES,
    OKX_TRANSIENT_BODY_ERROR_CODES,
)
from rivus.core.market_data.fetch.retry import HTTP_STATUS_SERVER_ERROR_MIN

logger = logging.getLogger(__name__)

# (url, params) -> (http status, parsed json body)
HttpGet = Callable[[str, dict[str, str]], tuple[int, Any]]


@dataclass(frozen=True)
class Candle:
    """One confirmed OKX candle.

    ``volume`` is idx 5 (CONTRACTS for swaps), the unit of the stored history before the
    cutover, so inserted rows stay consistent with it.
    """

    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    base_volume: float
    quote_volume: float


def bare_symbol(instrument_id: str) -> str:
    """``okx_perp:BTC-USDT-SWAP`` -> ``BTC``."""
    return instrument_id.split(":", 1)[1].split("-", 1)[0]


def stored_volume(candle: Candle, cutover: datetime) -> float:
    """The ``volume`` column value for ``candle`` in the unit its month is stored in.

    Bars before ``cutover`` are in CONTRACT units (idx 5), from it BASE units (idx 6); callers
    re-check against the stored rows and refuse to write on a mismatch.
    """
    return candle.base_volume if candle.ts >= cutover else candle.volume


@dataclass(frozen=True)
class FetchResult:
    candles: tuple[Candle, ...]  # ascending, bar_start in [start, end)
    history_limited: bool  # the venue ran out of history before reaching ``start``
    first_bar: datetime | None


class RequestBudgetExceededError(RuntimeError):
    pass


class VenueError(RuntimeError):
    pass


class InstrumentUnavailableError(VenueError):
    """OKX reported that this instrument does not exist or is delisted (51001/51014)."""

    def __init__(
        self,
        okx_inst_id: str,
        code: str,
        msg: str | None,
        *,
        status: int = 200,
        after_ms: int = 0,
    ) -> None:
        self.okx_inst_id = okx_inst_id
        self.code = code
        self.msg = msg
        super().__init__(
            f"OKX history-candles {okx_inst_id} after={after_ms}: "
            f"http={status} code={code} msg={msg}"
        )


class CandleSource(Protocol):
    requests_used: int

    def fetch(
        self, okx_inst_id: str, start: datetime, end: datetime, frequency: str
    ) -> FetchResult: ...


def parse_candle(row: Sequence[Any], *, is_spot: bool = False) -> tuple[Candle, bool]:
    if len(row) < c.CANDLE_MIN_LEN:
        raise VenueError(
            f"OKX candle has {len(row)} fields, need {c.CANDLE_MIN_LEN}: {list(row)!r}"
        )
    raw_vol = float(row[c.IDX_VOL_CONTRACTS])
    # SPOT carries base volume in idx 5 (vol) and quote in idx 6/7; SWAP carries contracts in
    # idx 5, base volume in idx 6, and quote in idx 7.
    base_vol = raw_vol if is_spot else float(row[c.IDX_VOL_BASE])
    candle = Candle(
        ts=datetime.fromtimestamp(int(row[c.IDX_TS]) / 1000, tz=timezone.utc),
        open=float(row[c.IDX_OPEN]),
        high=float(row[c.IDX_HIGH]),
        low=float(row[c.IDX_LOW]),
        close=float(row[c.IDX_CLOSE]),
        volume=raw_vol,
        base_volume=base_vol,
        quote_volume=float(row[c.IDX_VOL_QUOTE]),
    )
    return candle, str(row[c.IDX_CONFIRM]) == c.CONFIRMED


class OkxHttpCandleSource:
    def __init__(
        self,
        *,
        http_get: HttpGet,
        sleep: Callable[[float], None],
        monotonic: Callable[[], float],
        max_requests: int,
    ) -> None:
        self._get = http_get
        self._sleep = sleep
        self._monotonic = monotonic
        self._max_requests = max_requests
        self._last_request_at: float | None = None
        self.requests_used = 0

    def _pace(self) -> None:
        if self._last_request_at is not None:
            wait = c.MIN_REQUEST_INTERVAL_SECONDS - (self._monotonic() - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = self._monotonic()

    def _page(self, okx_inst_id: str, after_ms: int, okx_bar: str) -> list[Sequence[Any]]:
        params = {
            "instId": okx_inst_id,
            "bar": okx_bar,
            "after": str(after_ms),
            "limit": str(c.PAGE_LIMIT),
        }
        url = c.OKX_BASE_URL + c.OKX_HISTORY_CANDLES_PATH
        for attempt in range(c.MAX_RETRIES + 1):
            if self.requests_used >= self._max_requests:
                raise RequestBudgetExceededError(f"request budget {self._max_requests} exhausted")
            self._pace()
            self.requests_used += 1
            try:
                status, body = self._get(url, params)
            except OSError as exc:
                if attempt < c.MAX_RETRIES:
                    delay = min(c.BACKOFF_BASE_SECONDS * 2**attempt, c.BACKOFF_MAX_SECONDS)
                    logger.warning(
                        "bar_range_backfill_transport_retry",
                        extra={
                            "inst_id": okx_inst_id,
                            "attempt": attempt,
                            "delay_seconds": delay,
                            "error_type": type(exc).__name__,
                        },
                    )
                    self._sleep(delay)
                    continue
                raise VenueError(
                    f"OKX history-candles {okx_inst_id} after={after_ms}: "
                    f"transport error {type(exc).__name__}: {exc}"
                ) from exc
            code = body.get("code") if isinstance(body, dict) else None
            limited = status == c.HTTP_TOO_MANY_REQUESTS or code == OKX_CODE_RATE_LIMIT
            transient_server = status >= HTTP_STATUS_SERVER_ERROR_MIN or (
                status == 200 and code in OKX_TRANSIENT_BODY_ERROR_CODES
            )
            if (limited or transient_server) and attempt < c.MAX_RETRIES:
                delay = min(c.BACKOFF_BASE_SECONDS * 2**attempt, c.BACKOFF_MAX_SECONDS)
                logger.warning(
                    "bar_range_backfill_rate_limited"
                    if limited
                    else "bar_range_backfill_server_error",
                    extra={
                        "inst_id": okx_inst_id,
                        "status": status,
                        "code": code,
                        "attempt": attempt,
                        "delay_seconds": delay,
                    },
                )
                self._sleep(delay)
                continue
            if (
                code is not None
                and status < HTTP_STATUS_SERVER_ERROR_MIN
                and str(code) in OKX_INSTRUMENT_UNAVAILABLE_CODES
            ):
                msg = body.get("msg") if isinstance(body, dict) else None
                raise InstrumentUnavailableError(
                    okx_inst_id=okx_inst_id,
                    code=str(code),
                    msg=None if msg is None else str(msg),
                    status=status,
                    after_ms=after_ms,
                )
            if status != 200 or code != OKX_CODE_SUCCESS:
                msg = body.get("msg") if isinstance(body, dict) else None
                raise VenueError(
                    f"OKX history-candles {okx_inst_id} after={after_ms}: "
                    f"http={status} code={code} msg={msg}"
                )
            return list(body["data"])
        raise AssertionError("unreachable: the last attempt returns or raises")

    def fetch(
        self, okx_inst_id: str, start: datetime, end: datetime, frequency: str
    ) -> FetchResult:
        """Confirmed candles with ``start <= bar_start < end``."""
        start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        kept: dict[datetime, Candle] = {}
        cursor = end_ms
        history_limited = False
        is_spot = not okx_inst_id.endswith("-SWAP")
        while True:
            rows = self._page(okx_inst_id, cursor, c.OKX_BARS[frequency])
            if not rows:
                history_limited = True
                break
            oldest_ms = min(int(r[c.IDX_TS]) for r in rows)
            if oldest_ms >= cursor:
                raise VenueError(f"{okx_inst_id}: pagination cursor did not advance past {cursor}")
            for row in rows:
                candle, confirmed = parse_candle(row, is_spot=is_spot)
                if confirmed and start <= candle.ts < end:
                    kept[candle.ts] = candle
            if oldest_ms <= start_ms:
                break
            cursor = oldest_ms
        ordered = tuple(kept[ts] for ts in sorted(kept))
        return FetchResult(
            candles=ordered,
            history_limited=history_limited,
            first_bar=ordered[0].ts if ordered else None,
        )
