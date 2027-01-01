"""Bounded HTTP retry (sleeps, wall-clock budgets, ``requests``); adapters ring."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from enum import StrEnum
from typing import Callable, Final, TypeVar

import requests

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

DEFAULT_BACKOFF: tuple[float, ...] = (0.5, 1.5, 4.0)
DEFAULT_MAX_RETRIES = 3
IDENTITY_ENCODINGS: Final = frozenset({"", "identity"})
DEFAULT_MAX_RESPONSE_BYTES: Final = 2 * 1024 * 1024
DEFAULT_CHUNK_BYTES: Final = 65_536
HTTP_REQUEST_TIMEOUT_SECONDS: Final = 30.0
HTTP_STATUS_FORBIDDEN: Final = 403
HTTP_STATUS_TOO_MANY_REQUESTS: Final = 429
_HTML_SNIFF_BYTES: Final = 4096
_MAX_CONTENT_LENGTH_DIGITS: Final = 20
_EXCEL_MAGIC_PREFIXES: Final = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", b"PK\x03\x04")
_JS_CONTENT_TYPES: Final = frozenset(
    {
        "application/javascript",
        "text/javascript",
        "application/x-javascript",
        "text/x-javascript",
        "text/ecmascript",
        "application/ecmascript",
    }
)
_HTML_CONTENT_TYPES: Final = frozenset({"text/html", "application/xhtml+xml"})
_HTML_JS_CONTENT_TYPES: Final = _HTML_CONTENT_TYPES | _JS_CONTENT_TYPES
_HTML_PREFIXES: Final = (
    "<!doctype",
    "<!--",
    "<html",
    "<head",
    "<script",
    "<body",
    "<meta",
    "<title",
)
_STRONG_JS_CHALLENGE_MARKERS: Final[tuple[str, ...]] = (
    "__cf_chl",
    "cf-chl-",
    "challenge-platform",
    "jschl_vc",
)
_CHALLENGE_MARKERS: Final[tuple[str, ...]] = (
    *_STRONG_JS_CHALLENGE_MARKERS,
    "captcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
    "cf-browser-verification",
    "just a moment",
    "attention required",
    "checking your browser",
    "enable javascript",
    "ddos-guard",
    "incapsula",
    "request blocked",
    "access denied",
    "bot verification",
    "verify you are human",
    "security check",
    "akamai",
    'http-equiv="refresh"',
    "http-equiv='refresh'",
    "<script",
)


class HttpBlockReason(StrEnum):
    """Reason a remote HTTP endpoint refused or challenged a request."""

    HTTP_403 = "http_403"
    HTTP_429 = "http_429"
    CHALLENGE_RESPONSE = "challenge_response"


class HttpAccessBlockedError(RuntimeError):
    """Raised when an endpoint returns HTTP 403, HTTP 429, or an HTML/JS challenge page."""

    def __init__(
        self,
        reason: HttpBlockReason,
        *,
        status_code: int,
        url: str,
        detail: str | None = None,
    ) -> None:
        self.reason = reason
        self.status_code = status_code
        self.url = url
        self.detail = detail
        suffix = f" ({detail})" if detail else ""
        super().__init__(
            f"http_access_blocked reason={reason.value} status={status_code} url={url}{suffix}"
        )


def _log_and_raise_access_block(
    reason: HttpBlockReason,
    *,
    status_code: int,
    url: str,
    detail: str | None = None,
) -> None:
    logger.error(
        "http_access_blocked",
        extra={
            "reason": reason.value,
            "status_code": status_code,
            "url": url,
            "detail": detail,
        },
    )
    raise HttpAccessBlockedError(reason, status_code=status_code, url=url, detail=detail)


def _is_cf_mitigated_challenge(header_value: str) -> bool:
    return any(
        part.split(";", 1)[0].strip() == "challenge" for part in header_value.lower().split(",")
    )


def _media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _peek_bounded_prefix(response: requests.Response, max_bytes: int) -> bytes:
    encoding = response.headers.get("Content-Encoding", "").strip(" \t").lower()
    if encoding not in IDENTITY_ENCODINGS:
        return b""
    buf = bytearray()
    for chunk in response.iter_content(chunk_size=min(DEFAULT_CHUNK_BYTES, max_bytes)):
        if not chunk:
            continue
        remaining = max_bytes - len(buf)
        if remaining <= 0:
            break
        buf.extend(chunk[:remaining])
        if len(buf) >= max_bytes:
            break
    return bytes(buf)


def raise_for_access_block(response: requests.Response, url: str) -> None:
    """Close and raise :class:`HttpAccessBlockedError` on HTTP 403, 429, or challenge responses."""
    if response.status_code == HTTP_STATUS_FORBIDDEN:
        response.close()
        _log_and_raise_access_block(
            HttpBlockReason.HTTP_403, status_code=response.status_code, url=url
        )
    if response.status_code == HTTP_STATUS_TOO_MANY_REQUESTS:
        response.close()
        _log_and_raise_access_block(
            HttpBlockReason.HTTP_429, status_code=response.status_code, url=url
        )
    if _is_cf_mitigated_challenge(response.headers.get("cf-mitigated", "")):
        response.close()
        _log_and_raise_access_block(
            HttpBlockReason.CHALLENGE_RESPONSE,
            status_code=response.status_code,
            url=url,
            detail="cf-mitigated challenge header",
        )
    content_type = response.headers.get("Content-Type", "")
    if response.status_code >= 400 and _media_type(content_type) in _HTML_JS_CONTENT_TYPES:
        try:
            prefix = _peek_bounded_prefix(response, _HTML_SNIFF_BYTES)
        finally:
            response.close()
        raise_for_challenge_body(
            prefix, content_type=content_type, url=url, status_code=response.status_code
        )


def raise_for_challenge_body(
    body: bytes,
    *,
    content_type: str,
    url: str,
    status_code: int,
) -> None:
    """Raise :class:`HttpAccessBlockedError` on HTML/JS challenge pages from non-HTML endpoints."""
    if body.startswith(_EXCEL_MAGIC_PREFIXES):
        return
    media_type = _media_type(content_type)
    head = body[:_HTML_SNIFF_BYTES].decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n").lower()
    if head.startswith(("{", "[")):
        return
    if media_type in _JS_CONTENT_TYPES:
        _log_and_raise_access_block(
            HttpBlockReason.CHALLENGE_RESPONSE,
            status_code=status_code,
            url=url,
            detail=f"unexpected content-type {media_type!r}",
        )
    if media_type in _HTML_CONTENT_TYPES or head.startswith(_HTML_PREFIXES):
        text = body.decode("utf-8", errors="ignore").lower()
        matched = next((marker for marker in _CHALLENGE_MARKERS if marker in text), None)
    else:
        matched = next(
            (marker for marker in _STRONG_JS_CHALLENGE_MARKERS if marker in head),
            None,
        )
    if matched is not None:
        _log_and_raise_access_block(
            HttpBlockReason.CHALLENGE_RESPONSE,
            status_code=status_code,
            url=url,
            detail=f"matched {matched!r}",
        )


def read_bounded_response_bytes(
    response: requests.Response,
    *,
    url: str,
    deadline: float,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> bytes:
    """Stream ``response`` (identity encoding), failing past ``max_bytes`` or ``deadline``."""
    encoding = response.headers.get("Content-Encoding", "").strip(" \t").lower()
    if encoding not in IDENTITY_ENCODINGS:
        raise ValueError(f"Unexpected Content-Encoding {encoding!r} for {url}")
    raw_length = response.headers.get("Content-Length")
    if raw_length is not None:
        length_text = raw_length.strip(" \t")
        if (
            not length_text.isascii()
            or not length_text.isdigit()
            or len(length_text) > _MAX_CONTENT_LENGTH_DIGITS
        ):
            raise ValueError(f"Malformed Content-Length {raw_length!r} for {url}")
        if int(length_text) > max_bytes:
            raise ValueError(f"Response exceeds {max_bytes} bytes for {url}")
    buf = bytearray()
    for chunk in response.iter_content(chunk_size=DEFAULT_CHUNK_BYTES):
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise ValueError(f"Response exceeds {max_bytes} bytes for {url}")
        buf.extend(chunk)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Response budget exhausted for {url}")
    return bytes(buf)


def retry_with_budget(
    fn: Callable[[], _T],
    *,
    transient: type[BaseException] | tuple[type[BaseException], ...],
    deadline: float,
    label: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> _T:
    """Call ``fn``, retrying ``transient`` errors on ``DEFAULT_BACKOFF`` until ``deadline``."""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError(f"max_retries must be an int, got {type(max_retries).__name__}")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except transient as exc:
            remaining = deadline - time.monotonic()
            if attempt == max_retries or remaining <= 0:
                raise TimeoutError(f"{label} failed after {attempt + 1} attempt(s): {exc}") from exc
            backoff = DEFAULT_BACKOFF[min(attempt, len(DEFAULT_BACKOFF) - 1)]
            time.sleep(min(backoff, max(0.0, remaining)))
    raise AssertionError("unreachable")  # pragma: no cover


class TransientHTTPError(Exception):
    """5xx response from an external HTTP API; retry-eligible."""


_HTTP_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    requests.exceptions.ReadTimeout,
    requests.exceptions.ConnectionError,  # covers ProxyError (subclass)
    TransientHTTPError,
)

# Wall-clock ceiling for retry_with_budget on a bounded HTTP GET.
# retry_with_budget's max_retries (default 3, i.e. 4 attempts) is the real
# bound; this budget must never fire before max_retries is reached. Worst
# case is 4 attempts x 30s HTTP timeout + ~6s of DEFAULT_BACKOFF sleep
# (0.5 + 1.5 + 4.0) ~= 126s, so 150s leaves headroom without ever cutting
# retries short.
HTTP_RETRY_BUDGET_SECONDS: Final[float] = 150.0


def get_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: Mapping[str, str | int],
    label: str,
    budget_seconds: float,
) -> requests.Response:
    """GET ``url`` with bounded retry on transient transport/5xx errors.

    Retries connection/proxy/read-timeout and 5xx responses; returns the
    Response for any non-5xx status (2xx, 4xx, 422) so callers keep their
    own raise_for_status / specific-status-code handling. Budget exhaustion
    raises TimeoutError (logged) — no cached/synthetic fallback.
    """

    def _once() -> requests.Response:
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code >= 500:
            raise TransientHTTPError(f"{resp.status_code} for {url}")
        return resp

    deadline = time.monotonic() + budget_seconds
    try:
        return retry_with_budget(
            _once,
            transient=_HTTP_TRANSIENT_ERRORS,
            deadline=deadline,
            label=label,
        )
    except TimeoutError:
        logger.warning("http_get_with_retry_exhausted", extra={"url": url, "label": label})
        raise
