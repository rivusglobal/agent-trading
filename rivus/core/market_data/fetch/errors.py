"""Venue-call faults: the transient, rate-limit, quota-exhaustion and permanent-HTTP error types."""

from __future__ import annotations

from typing import Final, TypeGuard, cast

from rivus.core.market_data.fetch.quota import QuotaWindow


class TransientVenueError(RuntimeError):
    """A transient, retryable venue failure: 429/5xx, an in-band throttle code in a 200
    body (e.g. ``"50011"``), a dropped connection or timeout. Permanent failures are not
    retried.

    ``http_status`` is set when it came off a response (read by the ingestion ledger).
    """

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class VenueRateLimitError(TransientVenueError):
    """A rate-limit fault, with its own longer backoff schedule for per-IP penalty windows.
    ``retry_after_seconds`` is the venue's ``Retry-After`` when sent (often absent).
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message, http_status=http_status)
        self.retry_after_seconds = retry_after_seconds


class VenueQuotaExhaustedError(TransientVenueError):
    """A vendor QUOTA is spent, not a burst: a sibling (not subclass) of
    :class:`VenueRateLimitError`, since seconds of backoff do not cure it.

    Raised only from a matched ``QuotaMarker``. Outside a backfill ``IngestionRun`` it is
    treated as a rate limit (:func:`is_rate_limit_fault`).
    """

    def __init__(
        self,
        message: str,
        *,
        window: QuotaWindow,
        evidence: str,
        retry_after_seconds: float | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message, http_status=http_status)
        self.window = window
        self.evidence = evidence
        self.retry_after_seconds = retry_after_seconds

    def __reduce__(self):
        # keyword-only constructor arguments break the default BaseException reconstruction;
        # pickle/copy/deepcopy (multiprocessing, retry wrappers) must round-trip every field.
        return (
            _rebuild_quota_error,
            (
                str(self),
                self.window,
                self.evidence,
                self.retry_after_seconds,
                self.http_status,
            ),
        )


def _rebuild_quota_error(
    message: str,
    window: QuotaWindow,
    evidence: str,
    retry_after_seconds: float | None,
    http_status: int | None,
) -> VenueQuotaExhaustedError:
    return VenueQuotaExhaustedError(
        message,
        window=window,
        evidence=evidence,
        retry_after_seconds=retry_after_seconds,
        http_status=http_status,
    )


class SportsGamesNotFetchedError(TransientVenueError):
    """An on-demand sports resolve ran out of time or lost a fetch before every game was stored.
    What was fetched stays stored, so the next attempt continues from it."""


def is_rate_limit_fault(
    exc: BaseException,
) -> TypeGuard[VenueRateLimitError | VenueQuotaExhaustedError]:
    """Every "this venue throttled us" handler must treat a burst rate limit and a spent quota
    alike outside a backfill run; they ask THIS function so a new throttle-shaped fault is added
    in one place. The single class-dispatch site for the pair."""
    return issubclass(type(exc), (VenueRateLimitError, VenueQuotaExhaustedError))


def is_unknown_symbol_fault(exc: BaseException) -> bool:
    """The venue answered HTTP 404: it does not list the symbol."""
    return issubclass(type(exc), VenueHTTPError) and cast(VenueHTTPError, exc).http_status == 404


def is_quota_exhaustion(exc: BaseException) -> TypeGuard[VenueQuotaExhaustedError]:
    return issubclass(type(exc), VenueQuotaExhaustedError)


class VenueHTTPError(ConnectionError):
    """A permanent HTTP status (4xx other than 429), never retried. A ``ConnectionError``
    subclass so existing handlers match; keeps the status after message text is withheld.
    """

    def __init__(self, message: str, *, http_status: int) -> None:
        super().__init__(message)
        self.http_status = http_status


# HTTP statuses of a vendor that refused the request itself (credential or plan), not the symbol.
VENDOR_ACCESS_DENIED_STATUSES: Final[frozenset[int]] = frozenset({401, 403})


def is_access_denied_fault(exc: BaseException) -> bool:
    """The venue refused the request itself (HTTP 401/403: credential or plan), not the symbol."""
    return (
        issubclass(type(exc), VenueHTTPError)
        and cast(VenueHTTPError, exc).http_status in VENDOR_ACCESS_DENIED_STATUSES
    )
