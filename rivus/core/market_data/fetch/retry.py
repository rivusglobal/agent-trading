"""Bounded retry of venue calls: the Retry-After parser, the HTTP-status classifier, the backoff."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Final, NamedTuple, NoReturn, TypeVar

from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueQuotaExhaustedError,
    VenueRateLimitError,
    is_rate_limit_fault,
)
from rivus.core.market_data.fetch.quota import QuotaMarker

# Retry-After's plain integer/float "seconds" form (e.g. "30", "1.5"). An
# HTTP-date form (e.g. "Wed, 21 Oct 2026 07:28:00 GMT") is explicitly out of
# scope — it is treated as absent rather than parsed. Shared by every venue
# client that raises :class:`VenueRateLimitError` off an HTTP 429 (the crypto
# venues and every ``rivus/core/market_data/clients`` US-equity vendor adapter via
# ``require_http_success``) so there is exactly one Retry-After parser in the
# codebase, not a second, subtly different one per venue.
_RETRY_AFTER_SECONDS_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\d+(?:\.\d+)?$")


def parse_retry_after_seconds(value: object) -> float | None:
    """Parse a ``Retry-After`` header into seconds, or ``None`` if absent or not a plain
    number (``value`` is ``object``: it is an untyped header lookup).
    """
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not _RETRY_AFTER_SECONDS_PATTERN.fullmatch(stripped):
        return None
    return float(stripped)


# The single HTTP-status -> venue-fault mapping for every outbound venue request.
# Declared here, next to the fault types themselves, so there is exactly one place
# that decides what "throttled", "temporarily broken", and "permanently rejected"
# mean on the wire — mirroring the single-parser rule above.
HTTP_STATUS_TOO_MANY_REQUESTS: Final[int] = 429
HTTP_STATUS_SERVER_ERROR_MIN: Final[int] = 500
RETRY_AFTER_HEADER: Final[str] = "Retry-After"


def raise_for_venue_status(
    message: str,
    status_code: int,
    *,
    retry_after_seconds: float | None = None,
    quota_marker: QuotaMarker | None = None,
) -> NoReturn:
    """Raise the venue-fault type that ``status_code`` classifies to. Always raises.

    - 429: :class:`VenueRateLimitError` with ``retry_after_seconds`` (parse with
      :func:`parse_retry_after_seconds`), or :class:`VenueQuotaExhaustedError` when the caller
      passes the ``quota_marker`` it matched in the raw body.
    - 5xx: :class:`TransientVenueError`.
    - anything else: :class:`VenueHTTPError` (a builtin ``ConnectionError``), never retried.

    Callers must not branch on ``status_code`` themselves: mapping a status to a bare builtin
    ``ConnectionError`` silently opts out of retry (it is not caught by a handler for
    ``requests.exceptions.ConnectionError``).
    """
    if quota_marker is not None:
        if status_code != quota_marker.http_status:
            raise ValueError(
                f"quota marker is for HTTP {quota_marker.http_status}, got {status_code}"
            )
        raise VenueQuotaExhaustedError(
            message,
            window=quota_marker.window,
            evidence=quota_marker.body_fragment,
            retry_after_seconds=retry_after_seconds,
            http_status=status_code,
        )
    if status_code == HTTP_STATUS_TOO_MANY_REQUESTS:
        raise VenueRateLimitError(
            message, retry_after_seconds=retry_after_seconds, http_status=status_code
        )
    if status_code >= HTTP_STATUS_SERVER_ERROR_MIN:
        raise TransientVenueError(message, http_status=status_code)
    raise VenueHTTPError(message, http_status=status_code)


_T = TypeVar("_T")


@dataclass(frozen=True)
class VenueRetryPolicy:
    """One venue's bounded-retry schedule.

    ``rate_limit_backoff_seconds`` for 429 (a per-IP penalty window outlasts a short
    exponential), ``transient_backoff_seconds`` for 5xx or dropped connections. Each
    holds delays BETWEEN attempts, so needs ``max_attempts - 1`` entries (checked).
    """

    max_attempts: int
    rate_limit_backoff_seconds: tuple[float, ...]
    transient_backoff_seconds: tuple[float, ...]
    retry_after_cap_seconds: float

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")
        needed = self.max_attempts - 1
        for name, schedule in (
            ("rate_limit_backoff_seconds", self.rate_limit_backoff_seconds),
            ("transient_backoff_seconds", self.transient_backoff_seconds),
        ):
            if len(schedule) < needed:
                raise ValueError(
                    f"{name} has {len(schedule)} delays but max_attempts="
                    f"{self.max_attempts} needs at least {needed}"
                )
            if any(delay < 0 for delay in schedule):
                raise ValueError(f"{name} contains a negative delay: {schedule}")
        if self.retry_after_cap_seconds <= 0:
            raise ValueError(
                f"retry_after_cap_seconds must be positive, got {self.retry_after_cap_seconds}"
            )

    def delay_for(self, error: BaseException, attempt: int) -> float:
        """Delay before retrying ``attempt`` (1-based), chosen by THIS attempt's fault class.
        ``Retry-After`` is a lower bound, hard-capped against a hostile header.
        """
        index = attempt - 1
        if is_rate_limit_fault(error):
            delay = self.rate_limit_backoff_seconds[index]
            if error.retry_after_seconds is not None:
                return min(max(delay, error.retry_after_seconds), self.retry_after_cap_seconds)
            return delay
        return self.transient_backoff_seconds[index]


class RetryHooks(NamedTuple):
    """What surrounds each attempt of :func:`retry_transient`: the sleep between attempts
    (injected by the caller, so this module never sleeps), a pre-attempt callback and a
    callback on each scheduled retry."""

    sleep: Callable[[float], None]
    before_attempt: Callable[[int], None] | None = None
    on_retry: Callable[[int, BaseException, float], None] | None = None


def retry_transient(
    call: Callable[[], _T],
    *,
    policy: VenueRetryPolicy,
    transient_errors: tuple[type[BaseException], ...],
    on_exhausted: Callable[[int, BaseException], BaseException],
    hooks: RetryHooks,
) -> _T:
    """Call ``call``, retrying ``transient_errors`` on ``policy``'s schedule.

    A free function on purpose: limiters pace each page while retry wraps a whole
    multi-page fetch, and a client that must not auto-retry (an order submit can
    double-fill) can share the pacer without inheriting retry.

    ``hooks.before_attempt`` runs before every attempt (retries cannot bypass pacing) and
    its errors propagate. Exhaustion raises ``on_exhausted``'s error chained from the
    last; never a partial result.
    """
    last_error: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        if hooks.before_attempt is not None:
            hooks.before_attempt(attempt)
        try:
            return call()
        except transient_errors as exc:
            last_error = exc
            if attempt == policy.max_attempts:
                break
            delay = policy.delay_for(exc, attempt)
            if hooks.on_retry is not None:
                hooks.on_retry(attempt, exc, delay)
            hooks.sleep(delay)
    assert last_error is not None  # only reachable after a transient failure
    raise on_exhausted(policy.max_attempts, last_error) from last_error
