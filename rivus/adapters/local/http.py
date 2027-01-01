"""Shared helpers for US equity HTTP bar-source adapters."""

from __future__ import annotations

import http.client
import json
import logging
import math
import ssl
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Final, TypeVar
from zoneinfo import ZoneInfo

import requests
import urllib3.exceptions

from rivus.adapters.local.instrument_id_parsing import PREFIX_SEPARATOR as PREFIX_SEPARATOR
from rivus.adapters.local.instrument_id_parsing import (
    symbol_from_instrument_id as symbol_from_instrument_id,
)
from rivus.core.infra.log.redaction import mask_secret_values, register_secret_values
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.clients.bar_row_skip_collector import record_skipped_bar_rows
from rivus.core.market_data.clients.errors import VendorPayloadShapeError
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.types import OhlcvValues
from rivus.core.market_data.fetch.quota import match_quota_marker
from rivus.core.market_data.fetch.retry import (
    HTTP_STATUS_SERVER_ERROR_MIN as _HTTP_STATUS_SERVER_ERROR_MIN,
)
from rivus.core.market_data.fetch.retry import (
    HTTP_STATUS_TOO_MANY_REQUESTS as _HTTP_STATUS_TOO_MANY_REQUESTS,
)
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER as _RETRY_AFTER_HEADER
from rivus.core.market_data.fetch.retry import parse_retry_after_seconds, raise_for_venue_status
from rivus.core.market_data.http_pool import (
    BoundedClientLeasePool,
    configure_stateless_http_session,
)

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 20
NANO_PRICE_SCALE = 1_000_000_000
SECONDS_PER_MILLISECOND = 1000
# Same zone as rivus.core.market_data.constant.ET_MIDNIGHT_ZONE (common/ cannot import it).
US_EQUITY_SESSION_TIMEZONE = ZoneInfo("America/New_York")
# Re-exported from the single declaration in ``loaders.base`` so this module's
# existing importers keep working while there is only one definition.
HTTP_STATUS_TOO_MANY_REQUESTS = _HTTP_STATUS_TOO_MANY_REQUESTS
HTTP_STATUS_SERVER_ERROR_MIN = _HTTP_STATUS_SERVER_ERROR_MIN
RETRY_AFTER_HEADER = _RETRY_AFTER_HEADER


@dataclass(frozen=True)
class VendorHttpResponse:
    """Small response boundary used by tests and requests responses."""

    status_code: int
    text: str
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> JsonValue:
        return json.loads(self.text)


def normalize_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def parse_provider_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_epoch_milliseconds(value: int | float) -> datetime:
    return datetime.fromtimestamp(float(value) / SECONDS_PER_MILLISECOND, tz=timezone.utc)


def session_date_at_utc_midnight(local_label: datetime) -> datetime:
    """Canonical start-aligned stamp for a session-dated row.

    Returns that date at UTC midnight. The date is read directly off the label, never via a UTC
    conversion, which would roll the session for any exchange east of UTC.
    """
    return datetime(local_label.year, local_label.month, local_label.day, tzinfo=timezone.utc)


def parse_session_epoch_milliseconds(value: int | float) -> datetime:
    """UTC-midnight stamp of the America/New_York session date of an epoch-ms bar start."""
    return session_date_at_utc_midnight(
        parse_epoch_milliseconds(value).astimezone(US_EQUITY_SESSION_TIMEZONE)
    )


def isoformat_utc(value: datetime) -> str:
    return normalize_datetime(value).isoformat().replace("+00:00", "Z")


def date_string_utc(value: datetime) -> str:
    return normalize_datetime(value).date().isoformat()


def vendor_key(value: str) -> str:
    """``value`` as a vendor client holds it: stripped (``http.client`` refuses a header with a
    newline and prints it) and registered, so an echo of it is masked."""
    key = value.strip()
    register_secret_values([key])
    return key


def _mask_urllib3_record(record: logging.LogRecord) -> bool:
    # urllib3 logs request URLs, and not every entry point's handler masks.
    message = record.getMessage()
    masked = mask_secret_values(message)
    if masked != message:
        record.msg, record.args = masked, None
    return True


for _urllib3_logger in ("urllib3.connection", "urllib3.connectionpool", "urllib3.poolmanager"):
    logging.getLogger(_urllib3_logger).addFilter(_mask_urllib3_record)


_SentT = TypeVar("_SentT")


_STALE_SOCKET_ERRORS: Final = (
    http.client.RemoteDisconnected,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)
_NON_RETRYABLE_CHAIN_ERRORS: Final = (
    TimeoutError,
    requests.exceptions.Timeout,
    urllib3.exceptions.TimeoutError,
    ssl.SSLError,
    urllib3.exceptions.SSLError,
    http.client.IncompleteRead,
)
_NON_RETRYABLE_REQUEST_ERRORS: Final = (
    requests.exceptions.Timeout,
    requests.exceptions.HTTPError,
    requests.exceptions.SSLError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.TooManyRedirects,
    requests.exceptions.URLRequired,
    requests.exceptions.InvalidURL,
)
_STALE_CONNECTION_CATCH: Final = (
    requests.RequestException,
    urllib3.exceptions.HTTPError,
    OSError,
)


def create_stateless_http_session(*, user_agent: str | None = None) -> requests.Session:
    """Create a ``requests.Session`` that never stores or replays ``Set-Cookie`` headers."""
    return configure_stateless_http_session(requests.Session(), user_agent=user_agent)


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        yield current
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
        if isinstance(current, urllib3.exceptions.MaxRetryError) and isinstance(
            current.reason, BaseException
        ):
            stack.append(current.reason)
        if isinstance(current, urllib3.exceptions.ProxyError) and isinstance(
            current.original_error, BaseException
        ):
            stack.append(current.original_error)
        for arg in current.args:
            if isinstance(arg, BaseException):
                stack.append(arg)


def is_stale_pooled_connection_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a concrete pre-response dropped pooled socket.

    Excludes HTTP status errors, chunked/incomplete body reads, TLS/SSL errors, URL/redirect
    errors, and timeouts so only a concrete dropped socket (``RemoteDisconnected``,
    ``ConnectionResetError``, ``BrokenPipeError``, ``ConnectionAbortedError``) is eligible for
    a single idempotent GET retry.
    """
    if isinstance(exc, _NON_RETRYABLE_REQUEST_ERRORS):
        return False
    chain = tuple(_iter_exception_chain(exc))
    if any(isinstance(node, _NON_RETRYABLE_CHAIN_ERRORS) for node in chain):
        return False
    return any(isinstance(node, _STALE_SOCKET_ERRORS) for node in chain)


@dataclass(frozen=True)
class PooledGetRequest:
    """Typed parameters for one idempotent pooled HTTP GET."""

    url: str
    timeout: float
    params: Mapping[str, str | int | float] | Sequence[tuple[str, str]] | None = None
    headers: Mapping[str, str] | None = None
    allow_redirects: bool = True


def _invoke_session_get(
    session: requests.Session,
    request: PooledGetRequest,
    *,
    stream: bool,
) -> requests.Response:
    if (
        request.params is None
        and request.headers is None
        and request.allow_redirects
        and not stream
    ):
        return session.get(request.url, timeout=request.timeout)
    if request.headers is None and request.allow_redirects and not stream:
        return session.get(request.url, params=request.params, timeout=request.timeout)
    return session.get(
        request.url,
        params=request.params,
        headers=request.headers,
        timeout=request.timeout,
        allow_redirects=request.allow_redirects,
        stream=stream,
    )


def pooled_http_get(
    pool: BoundedClientLeasePool[requests.Session],
    request: PooledGetRequest,
) -> requests.Response:
    """GET ``request.url`` on a pooled session, retrying once on a dropped idle connection.

    When the first attempt fails with a stale-connection error, drains the pool while
    still holding the lease so the dead session is closed instead of returned to idle,
    then opens a fresh pooled session for the single retry.
    """
    with pool.borrow() as session:
        try:
            return _invoke_session_get(session, request, stream=False)
        except _STALE_CONNECTION_CATCH as exc:
            if not is_stale_pooled_connection_error(exc):
                raise
            pool.drain()
    with pool.borrow() as session:
        try:
            return _invoke_session_get(session, request, stream=False)
        except _STALE_CONNECTION_CATCH as exc:
            if is_stale_pooled_connection_error(exc):
                pool.drain()
            raise


@contextmanager
def pooled_http_get_stream(
    pool: BoundedClientLeasePool[requests.Session],
    request: PooledGetRequest,
) -> Iterator[requests.Response]:
    """Streaming GET ``request.url`` on a pooled session, retrying once on a dropped idle socket.

    Only transport failures while establishing the response trigger the single retry;
    once headers arrive and the response is yielded, status or body-read errors propagate
    directly without retrying.
    """
    with pool.borrow() as session:
        try:
            response = _invoke_session_get(session, request, stream=True)
        except _STALE_CONNECTION_CATCH as exc:
            if not is_stale_pooled_connection_error(exc):
                raise
            pool.drain()
        else:
            with closing(response):
                yield response
            return
    with pool.borrow() as session:
        try:
            response = _invoke_session_get(session, request, stream=True)
        except _STALE_CONNECTION_CATCH as exc:
            if is_stale_pooled_connection_error(exc):
                pool.drain()
            raise
        with closing(response):
            yield response


def send_without_url_secrets(send: Callable[[], _SentT]) -> _SentT:
    """``send()``; a ``requests`` fault keeps its type but not the key in the URL it prints.

    Both the fault's text and the urllib3 errors chained under it name the full request URL.
    """
    try:
        return send()
    except requests.RequestException as exc:
        exc.args = (redact_vendor_text(str(exc)),)
        if exc.request is not None:
            # The path stays for WarmupSeedError; the query and headers carry the key.
            bare = requests.PreparedRequest()
            bare.url = str(exc.request.url).partition("?")[0]
            exc.request = bare
        exc.response = None
        exc.__context__ = None
        raise exc from None


def require_http_success(
    provider_name: str, response: requests.Response | VendorHttpResponse
) -> None:
    """Raise for a non-2xx vendor HTTP response, classifying transient throttling."""
    if response.ok:
        return
    message = (
        f"{provider_name} bar request failed with HTTP {response.status_code}: "
        f"{redact_vendor_text(response.text)[:240]}"
    )
    raise_for_venue_status(
        message,
        response.status_code,
        retry_after_seconds=parse_retry_after_seconds(response.headers.get(RETRY_AFTER_HEADER)),
        # The raw body is matched against typed, observed markers only; an
        # unmatched 429 stays an ordinary VenueRateLimitError.
        quota_marker=match_quota_marker(provider_name, response.status_code, response.text),
    )


def get_bar_response(
    session: requests.Session,
    provider_name: str,
    url: str,
    *,
    params: dict[str, str],
    headers: dict[str, str] | None = None,
) -> requests.Response:
    """GET a bar request, raising for a non-2xx status."""
    response = send_without_url_secrets(
        lambda: session.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
    )
    require_http_success(provider_name, response)
    return response


def require_json_object(provider_name: str, payload: object) -> None:
    if not isinstance(payload, dict):
        raise VendorPayloadShapeError(
            f"{provider_name} payload is not a JSON object: got {type(payload).__name__}"
        )


def require_json_array(provider_name: str, payload: object) -> None:
    if not isinstance(payload, list):
        raise VendorPayloadShapeError(
            f"{provider_name} payload is not a JSON array: got {type(payload).__name__}"
        )


def filter_sort_bars(bars: list[Bar], start: datetime, end: datetime) -> list[Bar]:
    start_utc = normalize_datetime(start)
    end_utc = normalize_datetime(end)
    return sorted(
        (bar for bar in bars if start_utc <= normalize_datetime(bar.timestamp) < end_utc),
        key=lambda bar: bar.timestamp,
    )


def bar_from_values(instrument_id: str, timestamp: datetime, values: OhlcvValues) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=normalize_datetime(timestamp),
        open=float(values.open_value),
        high=float(values.high_value),
        low=float(values.low_value),
        close=float(values.close_value),
        volume=float(values.volume_value),
    )


def databento_price_to_float(value: str | int | float) -> float:
    return float(value) / NANO_PRICE_SCALE


def parse_optional_positive_vwap(raw: float | int | str | None) -> float | None:
    """Parse an optional vendor bar VWAP; return finite positive float or ``None``.

    Non-positive or non-finite values (e.g. ``0`` on a zero-volume bar) map to ``None``
    so shards store ``NaN`` rather than a zero or negative price.
    """
    if raw is None:
        return None
    if type(raw) is bool:
        raise TypeError("vwap must be a number, not bool")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


#: Aggregated structured event emitted once per fetch window that skipped at
#: least one vendor row (never per row — a systematically broken vendor field
#: re-fetched across a multi-year window would otherwise emit one line per bar).
BAR_ROW_SKIPPED_EVENT = "bar_row_skipped_from_fetch_window"


class BarRowSkipReason(StrEnum):
    """Why a single raw vendor row cannot become a ``Bar`` and is excluded.

    A closed set: only these named, recognized defects are excluded. Every
    other row failure still raises out of the adapter exactly as before.
    """

    #: A field the bar builder must read is absent from the row. The vendor
    #: served a structurally incomplete observation, not a wrong one, so the
    #: instrument simply has no bar for that timestamp.
    MISSING_REQUIRED_FIELD = "missing_required_field"
    #: A volume field the adapter divides by (or derives an adjustment factor
    #: from) is zero or negative, making the derivation undefined. Confirmed
    #: live on Tiingo daily rows carrying ``volume=0``/``adjVolume=0``.
    NON_POSITIVE_VOLUME = "non_positive_volume"
    #: The row could not be parsed into a ``Bar`` at all (missing/ill-typed field, bad
    #: number or timestamp). Only produced by :class:`BarRowTally`, which the adapters
    #: without a vendor-confirmed defect list use (standing order 13).
    MALFORMED_ROW = "malformed_row"
    #: A vendor daily row carried forward a prior active close with a flat OHLC range
    #: across a trading halt rather than representing a traded session.
    HALTED_CARRY_FORWARD = "halted_carry_forward"
    #: A raw vendor row violates the OHLC envelope invariant (``high < low``,
    #: ``high < max(open, close)``, or ``low > min(open, close)``). Confirmed
    #: live on historical Tiingo IEX intraday rows where raw ``close`` falls
    #: outside ``[low, high]``. Dropped without clamping or altering prices.
    INCONSISTENT_OHLC = "inconsistent_ohlc"


def classify_bar_row_skip_reason(
    row: Mapping[str, object],
    required_fields: Sequence[str],
    *,
    check_positive_volume_fields: Sequence[str] = (),
    check_ohlc_fields: tuple[str, str, str, str] | None = None,
) -> BarRowSkipReason | None:
    """Return the reason this row must be excluded, or ``None`` to build it.

    ``required_fields``, ``check_positive_volume_fields``, and
    ``check_ohlc_fields`` (``(open, high, low, close)``) are parameters rather
    than constants because vendor payload shapes differ (``close`` vs ``c``,
    ``adjVolume`` only on Tiingo daily).
    """
    for field_name in required_fields:
        if field_name not in row:
            return BarRowSkipReason.MISSING_REQUIRED_FIELD
    for field_name in check_positive_volume_fields:
        if float(str(row[field_name])) <= 0.0:
            return BarRowSkipReason.NON_POSITIVE_VOLUME
    if check_ohlc_fields is not None:
        open_field, high_field, low_field, close_field = check_ohlc_fields
        open_val = float(str(row[open_field]))
        high_val = float(str(row[high_field]))
        low_val = float(str(row[low_field]))
        close_val = float(str(row[close_field]))
        if all(math.isfinite(v) for v in (open_val, high_val, low_val, close_val)) and (
            high_val < low_val
            or high_val < max(open_val, close_val)
            or low_val > min(open_val, close_val)
        ):
            return BarRowSkipReason.INCONSISTENT_OHLC
    return None


def log_skipped_bar_rows(
    *,
    provider_name: str,
    instrument_id: str,
    frequency: str,
    skipped_by_reason: Mapping[BarRowSkipReason, int],
    sample_error: str | None = None,
) -> None:
    """Emit one aggregated warning for a fetch window's excluded rows.

    The same counts go to the active :func:`collect_skipped_bar_rows` collector, so a
    skipped row reaches the ``Outcome`` and not only this warning (SO-13).
    """
    if not skipped_by_reason:
        return
    record_skipped_bar_rows({reason.value: count for reason, count in skipped_by_reason.items()})
    logger.warning(
        BAR_ROW_SKIPPED_EVENT,
        extra={
            "provider_name": provider_name,
            "instrument_id": instrument_id,
            "frequency": frequency,
            "skipped_row_count": sum(skipped_by_reason.values()),
            "skipped_by_reason": {
                reason.value: count for reason, count in skipped_by_reason.items()
            },
            "sample_error": sample_error,
        },
    )


#: What a single unparseable vendor row raises (``json`` decode errors and
#: ``decimal.InvalidOperation`` are ValueError / ArithmeticError subclasses).
MALFORMED_ROW_ERRORS: Final = (KeyError, IndexError, ValueError, TypeError, ArithmeticError)
_SAMPLE_ERROR_MAX_CHARS: Final = 200

_RowT = TypeVar("_RowT")
_BuiltT = TypeVar("_BuiltT")


class NoUsableBarRowsError(ValueError):
    """The vendor returned rows but none could be parsed into a ``Bar``."""


class BarRowTally:
    """Skip one bad row loudly in a bar adapter's row parse.

    ``build(row, builder)`` returns ``builder``'s ``Bar`` or ``None`` (counted as
    ``MALFORMED_ROW``, first error sampled). ``finish(bars)`` logs the aggregate once
    and raises :class:`NoUsableBarRowsError` only when rows were seen and none produced
    a bar; an empty vendor response stays an empty result.
    """

    def __init__(self, provider_name: str, instrument_id: str, frequency: str) -> None:
        self._provider_name = provider_name
        self._instrument_id = instrument_id
        self._frequency = frequency
        self._seen = 0
        self._skipped: dict[BarRowSkipReason, int] = {}
        self._sample_error: str | None = None

    def build(self, row: _RowT, builder: Callable[[_RowT], _BuiltT]) -> _BuiltT | None:
        self._seen += 1
        try:
            return builder(row)
        except MALFORMED_ROW_ERRORS as exc:
            self._skipped[BarRowSkipReason.MALFORMED_ROW] = (
                self._skipped.get(BarRowSkipReason.MALFORMED_ROW, 0) + 1
            )
            if self._sample_error is None:
                self._sample_error = f"{type(exc).__name__}: {exc}"[:_SAMPLE_ERROR_MAX_CHARS]
            return None

    def finish(self, bars: Sequence[Bar]) -> Counter[BarRowSkipReason]:
        """Log the aggregate once and return the skipped counts (empty when nothing was skipped)."""
        log_skipped_bar_rows(
            provider_name=self._provider_name,
            instrument_id=self._instrument_id,
            frequency=self._frequency,
            skipped_by_reason=self._skipped,
            sample_error=self._sample_error,
        )
        if self._seen and not bars:
            raise NoUsableBarRowsError(
                f"{self._provider_name} returned {self._seen} rows for "
                f"{self._instrument_id!r} {self._frequency} but none could be parsed "
                f"(first error: {self._sample_error})"
            )
        return Counter(self._skipped)
