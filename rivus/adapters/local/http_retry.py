"""Bounded HTTP retry (sleeps, wall-clock budgets, ``requests``); adapters ring."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Callable, Final, TypeVar

import requests

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

DEFAULT_BACKOFF: tuple[float, ...] = (0.5, 1.5, 4.0)
DEFAULT_MAX_RETRIES = 3


def retry_with_budget(
    fn: Callable[[], _T],
    *,
    transient: type[BaseException] | tuple[type[BaseException], ...],
    deadline: float,
    label: str,
) -> _T:
    """Call ``fn``, retrying ``transient`` errors on ``DEFAULT_BACKOFF`` until ``deadline``."""
    for attempt in range(DEFAULT_MAX_RETRIES + 1):
        try:
            return fn()
        except transient as exc:
            remaining = deadline - time.monotonic()
            if attempt == DEFAULT_MAX_RETRIES or remaining <= 0:
                raise TimeoutError(f"{label} failed after {attempt + 1} attempt(s): {exc}") from exc
            time.sleep(min(DEFAULT_BACKOFF[attempt], max(0.0, remaining)))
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
