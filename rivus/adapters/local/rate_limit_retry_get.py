"""One bounded GET for HTTP clients that retry 429, 5xx, and transient transport faults
(Polygon, OKX, Deribit, WalletExplorer).

HTTP 429 raises ``VenueRateLimitError`` via ``raise_for_venue_status`` and is retried on the
caller's ``VenueRetryPolicy`` rate-limit schedule; HTTP 5xx (500..599), transient
``requests.RequestException`` faults (``ConnectionError``, ``Timeout``, ``ChunkedEncodingError``),
and transient in-body faults raised as ``TransientVenueError`` by ``endpoint.body_error`` are
retried on the same bounded ``VenueRetryPolicy`` transient schedule. Every other non-2xx status
(non-429 4xx), every non-transient ``requests.RequestException``, and every permanent
error-in-body response fails closed at once and is never retried. Exhaustion preserves each
fault's contract: rate-limit faults raise the vendor's ``rate_limit_error``, HTTP 5xx raises
``HttpStatusError``, and transient transport or body faults raise ``ConnectionError``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, NamedTuple, Protocol

import requests

from rivus.adapters.local.http import send_without_url_secrets
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.fetch.errors import TransientVenueError, is_rate_limit_fault
from rivus.core.market_data.fetch.retry import (
    HTTP_STATUS_SERVER_ERROR_MIN,
    HTTP_STATUS_TOO_MANY_REQUESTS,
    RETRY_AFTER_HEADER,
    RetryHooks,
    VenueRetryPolicy,
    parse_retry_after_seconds,
    raise_for_venue_status,
    retry_transient,
)
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError

HTTP_TIMEOUT_SECONDS: Final = 30
# The per-venue ceiling request_governor uses; none of these vendors sends a parseable retry hint.
RETRY_AFTER_CAP_SECONDS: Final = 300.0
_ERROR_BODY_CHARS: Final = 240
_HTTP_STATUS_SERVER_ERROR_MAX_EXCLUSIVE: Final = 600
# Transient 5xx / transport retries use a short bounded exponential schedule so vendors with large
# 429 penalty-window bases (e.g. Polygon's 15 s) do not inflate transient wall time.
_TRANSIENT_BACKOFF_BASE_CAP_SECONDS: Final = 1.0
_TRANSIENT_BACKOFF_MAX_SECONDS: Final = 16.0
_TRANSIENT_REQUEST_EXCEPTIONS: Final[tuple[type[requests.RequestException], ...]] = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def exponential_rate_limit_policy(
    max_attempts: int, backoff_base_seconds: float
) -> VenueRetryPolicy:
    """``backoff_base_seconds * 2**i`` for 429 rate limits and bounded short exponential backoff
    for transient 5xx / transport / in-body faults.
    """
    rate_limit_schedule = tuple(backoff_base_seconds * (2**i) for i in range(max_attempts - 1))
    transient_base = min(backoff_base_seconds, _TRANSIENT_BACKOFF_BASE_CAP_SECONDS)
    transient_schedule = tuple(
        min(transient_base * (2**i), _TRANSIENT_BACKOFF_MAX_SECONDS)
        for i in range(max_attempts - 1)
    )
    return VenueRetryPolicy(
        max_attempts=max_attempts,
        rate_limit_backoff_seconds=rate_limit_schedule,
        transient_backoff_seconds=transient_schedule,
        retry_after_cap_seconds=RETRY_AFTER_CAP_SECONDS,
    )


@dataclass(frozen=True)
class RateLimitRetryEndpoint:
    """What differs per vendor: its name in messages, its
    exhaustion error, its log and body rule.
    """

    vendor: str
    rate_limit_error: Callable[[int], BaseException]
    logger: logging.Logger
    backoff_log_event: str
    body_error: Callable[[Mapping[str, object], str], str | None] | None


class RequestPacing(NamedTuple):
    """``before_request`` runs before every attempt; ``after_response`` as soon as a response is
    received, before its status is classified."""

    before_request: Callable[[], None]
    after_response: Callable[[], None]


@dataclass(frozen=True)
class JsonGetRequest:
    """One GET: ``subject`` names the request in errors."""

    url: str
    params: dict[str, str]
    subject: str


class HttpGetSession(Protocol):
    """Minimal GET-only session contract shared by ``requests.Session`` and wrappers."""

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> requests.Response: ...


@dataclass(frozen=True)
class RateLimitRetryTransport:
    """How the caller's client sends and retries: its session, 429 policy, sleep and pacing."""

    session: HttpGetSession
    policy: VenueRetryPolicy
    sleep: Callable[[float], None]
    pacing: RequestPacing | None


def get_retrying_rate_limit(
    endpoint: RateLimitRetryEndpoint,
    request: JsonGetRequest,
    transport: RateLimitRetryTransport,
) -> requests.Response:
    """GET ``request.url``, retrying 429, 5xx, transient transport and transient body faults."""
    pacing = transport.pacing
    # A vendor's ``next_url`` is a URL it wrote: messages never repeat its query.
    shown_url, subject = request.url.partition("?")[0], request.subject.partition("?")[0]

    def _once() -> requests.Response:
        if pacing is not None:
            pacing.before_request()
        # try/except confined to the HTTP boundary (indeterministic I/O).
        try:
            response = send_without_url_secrets(
                lambda: transport.session.get(
                    request.url, params=request.params, timeout=HTTP_TIMEOUT_SECONDS
                )
            )
        except _TRANSIENT_REQUEST_EXCEPTIONS as exc:
            raise TransientVenueError(
                f"{endpoint.vendor} request failed for {shown_url}: {exc}"
            ) from exc
        except requests.RequestException as exc:
            raise ConnectionError(
                f"{endpoint.vendor} request failed for {shown_url}: {exc}"
            ) from exc
        if pacing is not None:
            pacing.after_response()

        if response.status_code == HTTP_STATUS_TOO_MANY_REQUESTS:
            raise_for_venue_status(
                f"{endpoint.vendor} rate-limited request for {subject}",
                response.status_code,
                retry_after_seconds=parse_retry_after_seconds(
                    response.headers.get(RETRY_AFTER_HEADER)
                ),
            )
        if not 200 <= response.status_code < 300:
            message = (
                f"{endpoint.vendor} request failed with HTTP {response.status_code} for "
                f"{subject}: {redact_vendor_text(response.text)[:_ERROR_BODY_CHARS]}"
            )
            if (
                HTTP_STATUS_SERVER_ERROR_MIN
                <= response.status_code
                < _HTTP_STATUS_SERVER_ERROR_MAX_EXCLUSIVE
            ):
                raise_for_venue_status(message, response.status_code)
            raise HttpStatusError(message, http_status=response.status_code)
        if endpoint.body_error is not None:
            error = endpoint.body_error(response.json(), subject)
            if error is not None:
                raise ConnectionError(error)
        return response

    def _log_backoff(attempt: int, error: BaseException, delay: float) -> None:
        endpoint.logger.warning(
            endpoint.backoff_log_event,
            extra={
                "attempt": attempt,
                "backoff_seconds": delay,
                "error_type": type(error).__name__,
            },
        )

    def _on_exhausted(attempts: int, last_error: BaseException) -> BaseException:
        if is_rate_limit_fault(last_error):
            return endpoint.rate_limit_error(attempts)
        if isinstance(last_error, TransientVenueError) and last_error.http_status is not None:
            return HttpStatusError(str(last_error), http_status=last_error.http_status)
        return ConnectionError(str(last_error))

    return retry_transient(
        _once,
        policy=transport.policy,
        transient_errors=(TransientVenueError,),
        on_exhausted=_on_exhausted,
        hooks=RetryHooks(on_retry=_log_backoff, sleep=transport.sleep),
    )
