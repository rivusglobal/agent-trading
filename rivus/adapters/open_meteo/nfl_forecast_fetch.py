"""Bounded HTTPS fetcher for Open-Meteo Previous Runs NFL weather forecasts."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

import requests

from rivus.adapters.local.http import send_without_url_secrets, vendor_key
from rivus.adapters.open_meteo.constant import (
    OPEN_METEO_ALLOWED_HOSTS,
    OPEN_METEO_API_KEY_ENV,
    OPEN_METEO_BATCH_MAX_VENUES,
    OPEN_METEO_BATCH_MAX_WINDOW_DAYS,
    OPEN_METEO_CHUNK_BYTES,
    OPEN_METEO_CUSTOMER_PREVIOUS_RUNS_URL,
    OPEN_METEO_HOURLY_VARIABLES,
    OPEN_METEO_MAX_BODY_BYTES,
    OPEN_METEO_MAX_RETRY_ATTEMPTS,
    OPEN_METEO_MODEL,
    OPEN_METEO_PREVIOUS_RUNS_URL,
    OPEN_METEO_RATE_LIMIT_BACKOFF_SECONDS,
    OPEN_METEO_RETRY_AFTER_CAP_SECONDS,
    OPEN_METEO_TEMPERATURE_UNIT,
    OPEN_METEO_TIMEOUT_SECONDS,
    OPEN_METEO_TIMEZONE,
    OPEN_METEO_TRANSIENT_BACKOFF_SECONDS,
    OPEN_METEO_WIND_SPEED_UNIT,
)
from rivus.adapters.open_meteo.errors import OpenMeteoFetchError
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError
from rivus.core.market_data.fetch.retry import (
    HTTP_STATUS_SERVER_ERROR_MIN,
    HTTP_STATUS_TOO_MANY_REQUESTS,
    RETRY_AFTER_HEADER,
    RetryHooks,
    VenueRetryPolicy,
    parse_retry_after_seconds,
    retry_transient,
)

logger = logging.getLogger(__name__)

_HTTP_OK = 200
_ERROR_BODY_CHARS = 240
_DEFAULT_RETRY_POLICY = VenueRetryPolicy(
    max_attempts=OPEN_METEO_MAX_RETRY_ATTEMPTS,
    rate_limit_backoff_seconds=OPEN_METEO_RATE_LIMIT_BACKOFF_SECONDS,
    transient_backoff_seconds=OPEN_METEO_TRANSIENT_BACKOFF_SECONDS,
    retry_after_cap_seconds=OPEN_METEO_RETRY_AFTER_CAP_SECONDS,
)


@dataclass(frozen=True)
class OpenMeteoLocation:
    """One NFL stadium location sent in an Open-Meteo Previous Runs batch."""

    venue_id: str
    latitude: float
    longitude: float

    def __post_init__(self) -> None:
        if not self.venue_id.strip():
            raise ValueError("OpenMeteoLocation.venue_id must be non-empty")
        if not math.isfinite(self.latitude) or not -90.0 <= self.latitude <= 90.0:
            raise ValueError(f"Invalid latitude {self.latitude!r} for venue {self.venue_id!r}")
        if not math.isfinite(self.longitude) or not -180.0 <= self.longitude <= 180.0:
            raise ValueError(f"Invalid longitude {self.longitude!r} for venue {self.venue_id!r}")


@dataclass(frozen=True)
class OpenMeteoBatchRequest:
    """One bounded Open-Meteo Previous Runs HTTP GET (<= 8 unique venues x <= 14 days)."""

    locations: tuple[OpenMeteoLocation, ...]
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if not self.locations:
            raise ValueError("OpenMeteoBatchRequest requires at least one location")
        if len(self.locations) > OPEN_METEO_BATCH_MAX_VENUES:
            raise ValueError(
                f"OpenMeteoBatchRequest has {len(self.locations)} locations; "
                f"maximum is {OPEN_METEO_BATCH_MAX_VENUES}"
            )
        venue_ids = [loc.venue_id for loc in self.locations]
        if len(set(venue_ids)) != len(venue_ids):
            raise ValueError(f"OpenMeteoBatchRequest contains duplicate venue_ids: {venue_ids}")
        if self.end_date < self.start_date:
            raise ValueError(
                f"OpenMeteoBatchRequest end_date {self.end_date.isoformat()} precedes "
                f"start_date {self.start_date.isoformat()}"
            )
        span_days = (self.end_date - self.start_date).days + 1
        if span_days > OPEN_METEO_BATCH_MAX_WINDOW_DAYS:
            raise ValueError(
                f"OpenMeteoBatchRequest spans {span_days} days; "
                f"maximum is {OPEN_METEO_BATCH_MAX_WINDOW_DAYS}"
            )


def resolve_open_meteo_endpoint(api_key: str | None = None) -> tuple[str, str | None]:
    """Return ``(url, api_key)``, using the customer endpoint when ``OPEN_METEO_API_KEY`` is set."""
    raw = os.environ.get(OPEN_METEO_API_KEY_ENV, "") if api_key is None else api_key
    stripped = raw.strip()
    if stripped:
        return OPEN_METEO_CUSTOMER_PREVIOUS_RUNS_URL, vendor_key(stripped)
    return OPEN_METEO_PREVIOUS_RUNS_URL, None


def _validate_open_meteo_url(url: str) -> str:
    if any(c == "\\" or c.isspace() or not c.isprintable() for c in url):
        raise OpenMeteoFetchError("Refusing Open-Meteo URL containing control characters")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or host not in OPEN_METEO_ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or "?" in url
        or "#" in url
    ):
        raise OpenMeteoFetchError(f"Disallowed Open-Meteo URL {parsed.scheme}://{host}")
    return url


def build_open_meteo_query_params(
    batch: OpenMeteoBatchRequest,
    *,
    api_key: str | None = None,
) -> dict[str, str]:
    """Build Previous Runs query parameters (``models=best_match``, ``*_previous_day1`` only)."""
    params: dict[str, str] = {
        "latitude": ",".join(f"{loc.latitude:.4f}" for loc in batch.locations),
        "longitude": ",".join(f"{loc.longitude:.4f}" for loc in batch.locations),
        "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
        "models": OPEN_METEO_MODEL,
        "temperature_unit": OPEN_METEO_TEMPERATURE_UNIT,
        "wind_speed_unit": OPEN_METEO_WIND_SPEED_UNIT,
        "timezone": OPEN_METEO_TIMEZONE,
        "start_date": batch.start_date.isoformat(),
        "end_date": batch.end_date.isoformat(),
    }
    if api_key is not None and api_key.strip():
        params["apikey"] = api_key.strip()
    return params


def _read_bounded_json_body(
    resp: requests.Response,
    *,
    url: str,
    deadline: float,
    monotonic: Callable[[], float],
) -> dict[str, JsonValue] | list[JsonValue]:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=OPEN_METEO_CHUNK_BYTES):
        if monotonic() > deadline:
            raise TransientVenueError(f"Open-Meteo response body deadline exceeded for {url}")
        if not chunk:
            continue
        total += len(chunk)
        if total > OPEN_METEO_MAX_BODY_BYTES:
            raise OpenMeteoFetchError(
                f"Open-Meteo response exceeded {OPEN_METEO_MAX_BODY_BYTES} bytes ({url})"
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise OpenMeteoFetchError(f"Open-Meteo returned invalid JSON ({url}): {exc}") from exc
    if not isinstance(payload, (dict, list)):
        raise OpenMeteoFetchError(
            f"Open-Meteo payload must be a JSON object or array, got {type(payload).__name__}"
        )
    return payload


def _on_exhausted(attempts: int, last_error: BaseException) -> BaseException:
    if isinstance(last_error, VenueRateLimitError):
        return VenueRateLimitError(
            f"Open-Meteo rate limit exhausted after {attempts} attempt(s): {last_error}",
            retry_after_seconds=last_error.retry_after_seconds,
            http_status=last_error.http_status,
        )
    status_code = last_error.http_status if isinstance(last_error, TransientVenueError) else None
    return OpenMeteoFetchError(
        f"Open-Meteo request failed after {attempts} attempt(s): {last_error}",
        status_code=status_code,
    )


@dataclass(frozen=True)
class OpenMeteoFetchTransport:
    """Injectable HTTP transport, retry schedule, and clock hooks for deterministic tests."""

    session: requests.Session | None = None
    policy: VenueRetryPolicy = _DEFAULT_RETRY_POLICY
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic


_DEFAULT_TRANSPORT = OpenMeteoFetchTransport()


def fetch_open_meteo_forecast_batch(
    batch: OpenMeteoBatchRequest,
    *,
    timeout_s: float = OPEN_METEO_TIMEOUT_SECONDS,
    api_key: str | None = None,
    transport: OpenMeteoFetchTransport = _DEFAULT_TRANSPORT,
) -> dict[str, JsonValue] | list[JsonValue]:
    """Fetch one bounded Open-Meteo Previous Runs batch with retry on 5xx, 429, and timeouts."""
    url, resolved_key = resolve_open_meteo_endpoint(api_key)
    validated_url = _validate_open_meteo_url(url)
    params = build_open_meteo_query_params(batch, api_key=resolved_key)
    http_get = transport.session.get if transport.session is not None else requests.get
    monotonic = transport.monotonic

    def _attempt() -> dict[str, JsonValue] | list[JsonValue]:
        deadline = monotonic() + timeout_s
        try:
            resp = send_without_url_secrets(
                lambda: http_get(
                    validated_url,
                    params=params,
                    timeout=timeout_s,
                    stream=True,
                    allow_redirects=False,
                    headers={"User-Agent": "rivus-open-meteo-ingest/1.0"},
                )
            )
        except (requests.Timeout, TimeoutError) as exc:
            raise TransientVenueError(
                f"Open-Meteo request timed out ({validated_url}): {exc}"
            ) from exc
        except requests.ConnectionError as exc:
            raise TransientVenueError(
                f"Open-Meteo connection error ({validated_url}): {exc}"
            ) from exc
        except requests.RequestException as exc:
            raise OpenMeteoFetchError(
                f"Open-Meteo HTTP request failed ({validated_url}): {exc}"
            ) from exc

        try:
            status = resp.status_code
            if status == HTTP_STATUS_TOO_MANY_REQUESTS:
                retry_after = parse_retry_after_seconds(resp.headers.get(RETRY_AFTER_HEADER))
                raise VenueRateLimitError(
                    f"Open-Meteo returned HTTP 429 ({validated_url})",
                    retry_after_seconds=retry_after,
                    http_status=status,
                )
            if status >= HTTP_STATUS_SERVER_ERROR_MIN:
                snippet = redact_vendor_text(resp.text)[:_ERROR_BODY_CHARS]
                raise TransientVenueError(
                    f"Open-Meteo returned HTTP {status} ({validated_url}): {snippet}",
                    http_status=status,
                )
            if status != _HTTP_OK:
                snippet = redact_vendor_text(resp.text)[:_ERROR_BODY_CHARS]
                raise OpenMeteoFetchError(
                    f"Open-Meteo returned HTTP {status} ({validated_url}): {snippet}",
                    status_code=status,
                )
            return _read_bounded_json_body(
                resp,
                url=validated_url,
                deadline=deadline,
                monotonic=monotonic,
            )
        finally:
            resp.close()

    def _log_retry(attempt: int, error: BaseException, delay: float) -> None:
        logger.warning(
            "open_meteo_forecast_retry",
            extra={
                "attempt": attempt,
                "backoff_seconds": delay,
                "venues": len(batch.locations),
                "start_date": batch.start_date.isoformat(),
                "end_date": batch.end_date.isoformat(),
                "error_type": type(error).__name__,
            },
        )

    return retry_transient(
        _attempt,
        policy=transport.policy,
        transient_errors=(VenueRateLimitError, TransientVenueError),
        on_exhausted=_on_exhausted,
        hooks=RetryHooks(sleep=transport.sleep, on_retry=_log_retry),
    )
