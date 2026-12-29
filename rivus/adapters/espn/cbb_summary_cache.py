"""Sanitized ``espn/cbb/summary/{slug}.json.gz`` write-through cache and polite ESPN CBB fetcher.

Caches strictly ``{"header", "plays"}`` (never ``injuries`` or ``boxscore``) as deterministic
gzipped JSON on the shared artifact store, and fetches uncached CBB summaries through a
single-worker polite client (0.8s min interval, exponential backoff, hard 3-consecutive 403/429
circuit breaker, no redirects, bounded response size).
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import time
import zlib
from collections.abc import Callable, Mapping
from contextlib import closing
from http import HTTPStatus
from types import MappingProxyType
from typing import Final, cast

import requests

from rivus.adapters.espn.constant import (
    ESPN_NFL_FETCH_CHUNK_BYTES,
    ESPN_NFL_MAX_BODY_BYTES,
    ESPN_SUMMARY_URL_TEMPLATE,
)
from rivus.adapters.espn.market_data.constant import (
    ESPN_REQUEST_TIMEOUT_SECONDS,
    ESPN_USER_AGENT,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.nba_pbp_features_job import EspnPoliteFetchConfig
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.polymarket.resolution_stage import (
    DURABLE_CACHE_WRITE_ERRORS,
    is_readonly_storage_denial,
)
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_SPECS, league_spec

logger = logging.getLogger(__name__)

ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE: Final[Mapping[str, str]] = MappingProxyType(
    {spec.code: f"espn/{spec.code}/summary/" for spec in LEAGUE_SPECS}
)
_SUMMARY_CACHE_SUFFIX: Final[str] = ".json.gz"
_ALLOWED_SUMMARY_KEYS: Final[tuple[str, ...]] = ("header", "plays")
_CBB_LEAGUE_CODE: Final[str] = "cbb"
_THROTTLE_STATUSES: frozenset[int] = frozenset({403, 429})
_IDENTITY_ENCODINGS: frozenset[str] = frozenset({"", "identity"})
_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{2,120}$")
_GZIP_WBITS = 16 + zlib.MAX_WBITS


def summary_cache_prefix(league: LeagueSpec | str) -> str:
    """Artifact-store prefix ``espn/{code}/summary/`` for a registered ESPN-joined league."""
    code = league.code if isinstance(league, LeagueSpec) else league
    return ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE[league_spec(code).code]


def summary_cache_key(league: LeagueSpec | str, slug: str) -> str:
    """Artifact-store key ``espn/{code}/summary/{slug}.json.gz`` for one validated game slug."""
    code = league.code if isinstance(league, LeagueSpec) else league
    spec = league_spec(code)
    if _SLUG_PATTERN.fullmatch(slug) is None:
        raise ValueError(f"invalid {spec.code.upper()} slug for summary cache key: {slug!r}")
    return f"{ESPN_SUMMARY_CACHE_PREFIX_BY_LEAGUE[spec.code]}{slug}{_SUMMARY_CACHE_SUFFIX}"


def slug_from_summary_cache_key(league: LeagueSpec | str, key: str) -> str | None:
    """Inverse of :func:`summary_cache_key`; returns None for keys outside the league pattern."""
    prefix = summary_cache_prefix(league)
    if not (key.startswith(prefix) and key.endswith(_SUMMARY_CACHE_SUFFIX)):
        return None
    slug = key[len(prefix) : -len(_SUMMARY_CACHE_SUFFIX)]
    return slug if _SLUG_PATTERN.fullmatch(slug) is not None else None


def cbb_summary_cache_key(slug: str) -> str:
    """Artifact-store key ``espn/cbb/summary/{slug}.json.gz`` for one validated CBB slug."""
    return summary_cache_key(_CBB_LEAGUE_CODE, slug)


def sanitize_cbb_summary(payload: Mapping[str, object]) -> EspnSummary:
    """Keep strictly ``header`` and ``plays`` so ``injuries`` and ``boxscore`` are never stored."""
    cleaned: dict[str, object] = {}
    for key in _ALLOWED_SUMMARY_KEYS:
        if key in payload:
            cleaned[key] = payload[key]
    return cast(EspnSummary, cleaned)


def encode_cbb_summary_gz(payload: Mapping[str, object]) -> bytes:
    """Sanitize ``payload`` to ``{"header", "plays"}`` and return deterministic gzipped JSON."""
    cleaned = sanitize_cbb_summary(payload)
    encoded = json.dumps(cleaned, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return gzip.compress(encoded, mtime=0)


def decode_cbb_summary_gz(raw: bytes) -> EspnSummary:
    """Decompress a cached CBB summary with a hard decompressed-size bound and re-sanitize."""
    decompressor = zlib.decompressobj(_GZIP_WBITS)
    try:
        decompressed = decompressor.decompress(raw, ESPN_NFL_MAX_BODY_BYTES + 1)
    except zlib.error as exc:
        raise ValueError(f"corrupt gzip CBB summary cache payload: {exc}") from exc
    if len(decompressed) > ESPN_NFL_MAX_BODY_BYTES or decompressor.unconsumed_tail:
        raise ValueError(
            f"decompressed CBB summary cache payload exceeds {ESPN_NFL_MAX_BODY_BYTES} bytes"
        )
    if not decompressor.eof or decompressor.unused_data:
        raise ValueError("truncated or trailing-garbage gzip CBB summary cache payload")
    try:
        parsed = json.loads(decompressed)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"corrupt JSON in CBB summary cache payload: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise TypeError("CBB summary cache payload must be a JSON object")
    return sanitize_cbb_summary(parsed)


def load_cached_cbb_summary(slug: str, backend: StorageBackend) -> EspnSummary | None:
    """Load and sanitize ``espn/cbb/summary/{slug}.json.gz`` from ``backend``, or None on miss."""
    key = cbb_summary_cache_key(slug)
    if not backend.exists(key):
        return None
    return decode_cbb_summary_gz(backend.read_bytes(key))


def store_cached_cbb_summary(
    slug: str,
    summary: Mapping[str, object],
    backend: StorageBackend,
    *,
    tolerate_readonly: bool = False,
) -> str:
    """Write sanitized ``{"header", "plays"}`` gzipped JSON to ``espn/cbb/summary/{slug}.json.gz``.

    When ``tolerate_readonly`` is True, a read-only storage denial logs a warning and returns
    without failing (matching read-only batch workers); any other write error propagates.
    """
    key = cbb_summary_cache_key(slug)
    payload = encode_cbb_summary_gz(summary)
    if not tolerate_readonly:
        backend.write_bytes(key, payload)
        return key
    try:
        backend.write_bytes(key, payload)
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "espn_cbb_summary_cache_write_skipped",
            extra={"key": key, "error": stored_class_name(exc)},
        )
    return key


def _read_bounded_identity_body(response: requests.Response, url: str, event_id: str) -> bytes:
    encoding = response.headers.get("Content-Encoding", "").strip().lower()
    if encoding not in _IDENTITY_ENCODINGS:
        raise EspnRequestError(
            url,
            f"unexpected Content-Encoding {encoding[:40]!r} for event={event_id}",
            False,
            response.status_code,
        )
    body = bytearray()
    for chunk in response.iter_content(chunk_size=ESPN_NFL_FETCH_CHUNK_BYTES):
        if not chunk:
            continue
        body.extend(chunk)
        if len(body) > ESPN_NFL_MAX_BODY_BYTES:
            raise EspnRequestError(
                url,
                f"summary body exceeds {ESPN_NFL_MAX_BODY_BYTES} bytes for event={event_id}",
                False,
                response.status_code,
            )
    return bytes(body)


def _decode_summary_object(body: bytes, url: str, event_id: str) -> EspnSummary:
    try:
        raw = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise EspnRequestError(
            url, f"invalid JSON for event={event_id}: {exc}", False, HTTPStatus.OK
        ) from exc
    if not isinstance(raw, Mapping):
        raise EspnRequestError(
            url, f"expected JSON object for event={event_id}", False, HTTPStatus.OK
        )
    return sanitize_cbb_summary(raw)


class PoliteEspnCbbSummaryFetcher:
    """Single-worker paced ESPN summary fetcher with backoff and 3-throttle circuit breaker."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        config: EspnPoliteFetchConfig | None = None,
    ) -> None:
        resolved = config or EspnPoliteFetchConfig()
        self._session = session if session is not None else requests.Session()
        self._session.headers["User-Agent"] = ESPN_USER_AGENT
        self._sleep = sleep
        self._monotonic = monotonic
        self._min_interval_seconds = resolved.min_interval_seconds
        self._max_attempts = resolved.max_attempts
        self._backoff_base_seconds = resolved.backoff_base_seconds
        self._max_consecutive_throttles = resolved.max_consecutive_throttles
        self._last_request_at: float | None = None
        self._consecutive_throttled = 0

    def _pace(self) -> None:
        now = self._monotonic()
        if self._last_request_at is not None:
            wait = self._min_interval_seconds - (now - self._last_request_at)
            if wait > 0.0:
                self._sleep(wait)
        self._last_request_at = self._monotonic()

    def _handle_non_ok_status(self, url: str, event_id: str, status_code: int) -> str:
        detail = f"HTTP {status_code} for event={event_id}"
        if status_code == HTTPStatus.NOT_FOUND:
            raise EspnRequestError(url, detail, False, status_code)
        if status_code in _THROTTLE_STATUSES:
            self._consecutive_throttled += 1
            if self._consecutive_throttled >= self._max_consecutive_throttles:
                raise EspnRequestError(
                    url,
                    f"{detail} x{self._consecutive_throttled}",
                    True,
                    status_code,
                )
        return detail

    def fetch(self, league: LeagueSpec, event_id: str) -> EspnSummary:
        """Fetch one ESPN summary for ``league``/``event_id`` and return sanitized header+plays."""
        if not is_valid_espn_event_id(event_id):
            raise ValueError(f"invalid ESPN event_id {event_id!r}")
        url = ESPN_SUMMARY_URL_TEMPLATE.format(
            sport=league.scoreboard_sport, league=league.scoreboard_league
        )
        detail = "no attempt made"
        for attempt in range(self._max_attempts):
            self._pace()
            try:
                with closing(
                    self._session.get(
                        url,
                        params={"event": event_id},
                        headers={"Accept-Encoding": "identity"},
                        timeout=ESPN_REQUEST_TIMEOUT_SECONDS,
                        allow_redirects=False,
                        stream=True,
                    )
                ) as response:
                    if response.status_code == HTTPStatus.OK:
                        self._consecutive_throttled = 0
                        body = _read_bounded_identity_body(response, url, event_id)
                        return _decode_summary_object(body, url, event_id)
                    detail = self._handle_non_ok_status(url, event_id, response.status_code)
            except requests.RequestException as exc:
                detail = f"{stored_class_name(exc)}: {exc}"
            logger.warning(
                "espn_cbb_summary_fetch_failed",
                extra={"event_id": event_id, "attempt": attempt + 1, "detail": detail},
            )
            if attempt + 1 < self._max_attempts:
                self._sleep(self._backoff_base_seconds * (2**attempt))
        raise EspnRequestError(url, detail, False)
