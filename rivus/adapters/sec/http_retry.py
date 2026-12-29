"""The one bounded transient-fault retry loop for SEC HTTP GETs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from urllib.parse import urlparse

import requests

from rivus.adapters.sec.constant import (
    SEC_HTTP_MAX_ATTEMPTS,
    SEC_HTTP_RETRY_AFTER_CAP_SECONDS,
    SEC_HTTP_RETRY_BASE_DELAY_SECONDS,
    SEC_HTTP_RETRY_MAX_DELAY_SECONDS,
    SEC_HTTP_RETRYABLE_STATUSES,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER, parse_retry_after_seconds

logger = logging.getLogger(__name__)


def _noop() -> None:
    return None


def get_with_transient_retry(
    attempt_get: Callable[[], requests.Response],
    url: str,
    sleep: Callable[[float], None],
    before_attempt: Callable[[], None] = _noop,
    after_attempt: Callable[[], None] = _noop,
) -> requests.Response:
    """Run ``attempt_get`` up to ``SEC_HTTP_MAX_ATTEMPTS`` times on transient faults
    (connection error, timeout, 429/502/503/504), capped backoff honouring
    ``Retry-After``.

    On exhaustion the original exception is re-raised, or the last retryable response
    returned for the caller to raise on. Other statuses return at once.
    ``before_attempt``/``after_attempt`` bracket every attempt (the EDGAR throttle).
    """
    for attempt in range(1, SEC_HTTP_MAX_ATTEMPTS + 1):
        before_attempt()
        last = attempt == SEC_HTTP_MAX_ATTEMPTS
        # HTTP vendor boundary: only connection faults and timeouts are transient.
        try:
            response = attempt_get()
        except (requests.ConnectionError, requests.Timeout) as exc:
            after_attempt()
            if last:
                raise
            _backoff(attempt, stored_class_name(exc), None, url, sleep)
            continue
        after_attempt()
        if response.status_code not in SEC_HTTP_RETRYABLE_STATUSES or last:
            return response
        _backoff(
            attempt,
            f"HTTP {response.status_code}",
            response.headers.get(RETRY_AFTER_HEADER),
            url,
            sleep,
        )
    raise AssertionError("unreachable: the last attempt returns or raises")


def _backoff(
    attempt: int,
    cause: str,
    retry_after: str | None,
    url: str,
    sleep: Callable[[float], None],
) -> None:
    delay = min(
        SEC_HTTP_RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1), SEC_HTTP_RETRY_MAX_DELAY_SECONDS
    )
    hinted = parse_retry_after_seconds(retry_after)
    if hinted is not None:
        delay = min(max(delay, hinted), SEC_HTTP_RETRY_AFTER_CAP_SECONDS)
    logger.warning(
        "sec_http_retry",
        extra={
            "attempt": attempt,
            "max_attempts": SEC_HTTP_MAX_ATTEMPTS,
            "cause": cause,
            "delay_s": delay,
            "host": urlparse(url).hostname,
        },
    )
    sleep(delay)
