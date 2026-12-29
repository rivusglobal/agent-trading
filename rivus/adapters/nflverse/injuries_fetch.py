"""Bounded $0 HTTP fetcher for nflverse weekly NFL injury CSV releases."""

from __future__ import annotations

import gzip
import io
import time
import zlib
from urllib.parse import urljoin, urlparse

import requests

from rivus.adapters.nflverse.constant import (
    NFLVERSE_INJURIES_ALLOWED_HOSTS,
    NFLVERSE_INJURIES_CHUNK_BYTES,
    NFLVERSE_INJURIES_HTTP_TIMEOUT_SECONDS,
    NFLVERSE_INJURIES_MAX_BODY_BYTES,
    NFLVERSE_INJURIES_MAX_DECOMPRESSED_BYTES,
    NFLVERSE_INJURIES_RELEASE_URL_TEMPLATE,
    NFLVERSE_MAX_REDIRECTS,
    NFLVERSE_MAX_SEASON,
    NFLVERSE_MIN_SEASON,
)
from rivus.adapters.nflverse.errors import NflverseInjuriesFetchError

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


def _validate_season(season: int) -> int:
    if isinstance(season, bool) or not isinstance(season, int):
        raise NflverseInjuriesFetchError(
            f"Invalid nflverse NFL season {season!r}; expected int in "
            f"[{NFLVERSE_MIN_SEASON}, {NFLVERSE_MAX_SEASON}]"
        )
    if season < NFLVERSE_MIN_SEASON or season > NFLVERSE_MAX_SEASON:
        raise NflverseInjuriesFetchError(
            f"Invalid nflverse NFL season {season}; expected int in "
            f"[{NFLVERSE_MIN_SEASON}, {NFLVERSE_MAX_SEASON}]"
        )
    return season


def _validate_release_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or host not in NFLVERSE_INJURIES_ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise NflverseInjuriesFetchError(f"Disallowed nflverse URL {url!r}")
    return url


def nflverse_injuries_release_url(season: int) -> str:
    """Return the $0 GitHub releases asset URL for ``season``."""
    valid_season = _validate_season(season)
    return NFLVERSE_INJURIES_RELEASE_URL_TEMPLATE.format(season=valid_season)


def _open_validated_response(url: str, *, season: int, deadline: float) -> requests.Response:
    current_url = _validate_release_url(url)
    for _ in range(NFLVERSE_MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise NflverseInjuriesFetchError(
                f"Download deadline exceeded for nflverse injuries {season}"
            )
        try:
            resp = requests.get(
                current_url,
                timeout=remaining,
                stream=True,
                allow_redirects=False,
                headers={"Accept-Encoding": "identity", "User-Agent": "rivus-nflverse-ingest/1.0"},
            )
        except requests.RequestException as exc:
            raise NflverseInjuriesFetchError(
                f"HTTP error fetching nflverse injuries {season}: {exc}"
            ) from exc

        if resp.status_code not in _REDIRECT_STATUS_CODES:
            return resp

        location = resp.headers.get("Location")
        resp.close()
        if not location or not location.strip():
            raise NflverseInjuriesFetchError(
                f"nflverse injuries {season} redirect missing Location header ({current_url})"
            )
        current_url = _validate_release_url(urljoin(current_url, location.strip()))

    raise NflverseInjuriesFetchError(
        f"nflverse injuries {season} exceeded {NFLVERSE_MAX_REDIRECTS} redirects"
    )


def _bounded_gzip_decompress(raw: bytes, *, season: int, max_bytes: int) -> bytes:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            decompressed = gz.read(max_bytes + 1)
    except (OSError, EOFError, zlib.error) as exc:
        raise NflverseInjuriesFetchError(
            f"Corrupt gzip payload for nflverse injuries {season}: {exc}"
        ) from exc
    if len(decompressed) > max_bytes:
        raise NflverseInjuriesFetchError(
            f"nflverse injuries {season} decompressed payload exceeded {max_bytes} bytes"
        )
    return decompressed


def fetch_nflverse_injuries_csv(
    season: int,
    *,
    timeout_s: float = NFLVERSE_INJURIES_HTTP_TIMEOUT_SECONDS,
    max_decompressed_bytes: int = NFLVERSE_INJURIES_MAX_DECOMPRESSED_BYTES,
) -> str:
    """Download and decode ``injuries_<season>.csv.gz`` from GitHub releases with strict bounds."""
    valid_season = _validate_season(season)
    url = nflverse_injuries_release_url(valid_season)
    deadline = time.monotonic() + timeout_s
    resp = _open_validated_response(url, season=valid_season, deadline=deadline)

    try:
        if resp.status_code != 200:
            raise NflverseInjuriesFetchError(
                f"nflverse injuries {valid_season} returned HTTP {resp.status_code} "
                f"({resp.url or url})",
                status_code=resp.status_code,
            )
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=NFLVERSE_INJURIES_CHUNK_BYTES):
            if time.monotonic() > deadline:
                raise NflverseInjuriesFetchError(
                    f"Download deadline exceeded for nflverse injuries {valid_season}"
                )
            if not chunk:
                continue
            total += len(chunk)
            if total > NFLVERSE_INJURIES_MAX_BODY_BYTES:
                raise NflverseInjuriesFetchError(
                    f"nflverse injuries {valid_season} response exceeded "
                    f"{NFLVERSE_INJURIES_MAX_BODY_BYTES} bytes"
                )
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        resp.close()

    if raw[:2] == b"\x1f\x8b":
        raw = _bounded_gzip_decompress(raw, season=valid_season, max_bytes=max_decompressed_bytes)
    elif len(raw) > max_decompressed_bytes:
        raise NflverseInjuriesFetchError(
            f"nflverse injuries {valid_season} payload exceeded {max_decompressed_bytes} bytes"
        )

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NflverseInjuriesFetchError(
            f"Non-UTF8 CSV payload for nflverse injuries {valid_season}: {exc}"
        ) from exc
