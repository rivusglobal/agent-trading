"""One bounded public JSON GET for the game-market layer.

Hardening: an allowlisted https host, no redirects, an identity-encoded body only, a byte cap, a
per-recv deadline, and a HARD wall-clock bound by running the blocking fetch in a daemon thread (a
header or chunk-size drip never returns control to the per-recv check). At most ONE live worker per
request key: while an abandoned one is alive the same request fails immediately instead of piling
up threads.
"""

from __future__ import annotations

import atexit
import http.client
import json
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from urllib.parse import urlencode, urlsplit

import requests
import urllib3.exceptions

from rivus.adapters.local.http import create_stateless_http_session
from rivus.adapters.polymarket.game_markets.constant import FETCH_ALLOWED_HOSTS
from rivus.core.infra.process.state import register_process_cache
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.retry import RETRY_AFTER_HEADER, parse_retry_after_seconds
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.prediction_markets.game_market.constant import (
    FETCH_ALLOW_EXPLICIT_PORT,
    FETCH_ALLOWED_SCHEMES,
    FETCH_CHUNK_BYTES,
    FETCH_DEADLINE_SECONDS,
    FETCH_HTTP_TIMEOUT_SECONDS,
    FETCH_MAX_BODY_BYTES,
    FETCH_MAX_LIVE_WORKERS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.types import FetchFailureKind

_HTTP_OK = 200
_IDENTITY_ENCODINGS = frozenset({"", "identity"})
_IN_FLIGHT: dict[str, threading.Thread] = {}  # request key -> its latest fetch worker
_IN_FLIGHT_LOCK = threading.Lock()
_DEFAULT_REQUESTS_GET = requests.get
_HTTP_SESSION_POOL: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
    factory=create_stateless_http_session,
    close=lambda session: session.close(),
    max_size=FETCH_MAX_LIVE_WORKERS,
    name="bounded_json_get",
)
atexit.register(_HTTP_SESSION_POOL.close)
register_process_cache(
    "rivus.adapters.polymarket.game_markets.bounded_json_get._HTTP_SESSION_POOL",
    _HTTP_SESSION_POOL.drain,
)


@contextmanager
def _pooled_get(
    url: str,
    params: Sequence[tuple[str, str]],
) -> Iterator[requests.Response]:
    param_list = list(params)
    headers = {"Accept-Encoding": "identity"}
    if requests.get is not _DEFAULT_REQUESTS_GET:
        with closing(
            requests.get(
                url,
                params=param_list,
                headers=headers,
                timeout=FETCH_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            )
        ) as response:
            yield response
        return
    with _HTTP_SESSION_POOL.borrow() as session:
        with closing(
            session.get(
                url,
                params=param_list,
                headers=headers,
                timeout=FETCH_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            )
        ) as response:
            yield response


def bounded_json_get(
    url: str,
    params: Mapping[str, str],
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, JsonValue] | list[JsonValue]:
    """GET ``url`` with ``params`` under a hard wall-clock bound; return the decoded JSON.

    Raises ``GameMarketFetchError`` (an ``OSError``) for a refused URL, a status other than 200,
    an encoded, oversized, too slow or undecodable body, a body that is neither an object nor an
    array, or a transport error (kind ``UNAVAILABLE``, only the exception class named). A refused
    URL is a ``CONFIG_ERROR``.
    """
    return bounded_json_get_pairs(url, tuple(sorted(params.items())), monotonic=monotonic)


def bounded_json_get_pairs(
    url: str,
    params: Sequence[tuple[str, str]],
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, JsonValue] | list[JsonValue]:
    """Repeated-key query form of :func:`bounded_json_get` with the same hardening bounds."""
    _refuse_unlisted(url)
    param_pairs = tuple(params)
    key = f"{url}?{urlencode(sorted(param_pairs))}"
    with _IN_FLIGHT_LOCK:
        for dead in [k for k, t in _IN_FLIGHT.items() if not t.is_alive()]:
            del _IN_FLIGHT[dead]
        if len(_IN_FLIGHT) >= FETCH_MAX_LIVE_WORKERS:
            raise GameMarketFetchError(
                f"{url}: {len(_IN_FLIGHT)} fetches still in flight (the cap bounds live workers, "
                f"abandoned or concurrent; callers fetch sequentially)",
                kind=FetchFailureKind.UNAVAILABLE,
            )
        previous = _IN_FLIGHT.get(key)
        if previous is not None and previous.is_alive():
            raise GameMarketFetchError(
                f"{url}: previous fetch still in flight (abandoned worker)",
                kind=FetchFailureKind.UNAVAILABLE,
            )
        outcome: list[dict[str, JsonValue] | list[JsonValue] | BaseException] = []

        def work() -> None:
            try:
                outcome.append(_fetch_blocking(url, param_pairs, key, monotonic))
            except (OSError, urllib3.exceptions.HTTPError) as exc:  # handed over verbatim
                outcome.append(exc)

        thread = threading.Thread(target=work, name="game-market-fetch", daemon=True)
        _IN_FLIGHT[key] = thread
        thread.start()
    thread.join(FETCH_DEADLINE_SECONDS + FETCH_HTTP_TIMEOUT_SECONDS)
    if not outcome:
        raise GameMarketFetchError(
            f"{url}: not complete within {FETCH_DEADLINE_SECONDS + FETCH_HTTP_TIMEOUT_SECONDS} s",
            kind=FetchFailureKind.UNAVAILABLE,
        )
    result = outcome[0]
    if isinstance(result, (requests.RequestException, urllib3.exceptions.HTTPError)):
        # The text of a transport or urllib3 read error can carry the URL: name the class only.
        raise GameMarketFetchError(
            f"transport error {type(result).__name__}",
            status=None,
            kind=FetchFailureKind.UNAVAILABLE,
        ) from None
    if isinstance(result, BaseException):
        raise result
    return result


def _refuse_unlisted(url: str) -> None:
    # urllib3 (behind requests) parses a backslash as an authority terminator where urlsplit does
    # not, so ``https://evil.com\@allowed/`` would pass the host check and connect to evil.com.
    if any(c == "\\" or c.isspace() or not c.isprintable() for c in url):
        raise GameMarketFetchError(
            "refusing to fetch: backslash, space or control char in the URL",
            kind=FetchFailureKind.CONFIG_ERROR,
            check="url_control_char",
        )
    # urlsplit and ``.port`` raise ValueError on a malformed netloc or port; refuse, don't leak it.
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise GameMarketFetchError(
            "refusing to fetch: malformed URL",
            kind=FetchFailureKind.CONFIG_ERROR,
            check="malformed_url",
        ) from exc
    reason = (
        "userinfo"
        if parts.username is not None or parts.password is not None
        else "explicit port"
        if port is not None and not FETCH_ALLOW_EXPLICIT_PORT
        else "query or fragment"
        if "?" in url or "#" in url
        else "scheme or host not allowlisted"
        if parts.scheme not in FETCH_ALLOWED_SCHEMES or parts.hostname not in FETCH_ALLOWED_HOSTS
        else None
    )
    if reason is not None:
        raise GameMarketFetchError(
            f"refusing to fetch {parts.scheme}://{parts.hostname}: {reason}",
            kind=FetchFailureKind.CONFIG_ERROR,
        )


def _fetch_blocking(
    url: str, params: Sequence[tuple[str, str]], key: str, monotonic: Callable[[], float]
) -> dict[str, JsonValue] | list[JsonValue]:
    deadline = monotonic() + FETCH_DEADLINE_SECONDS
    with _pooled_get(url, params) as response:
        if response.status_code != _HTTP_OK:
            raise GameMarketFetchError(
                f"{url}: HTTP {response.status_code}",
                status=response.status_code,
                retry_after_seconds=parse_retry_after_seconds(
                    response.headers.get(RETRY_AFTER_HEADER)
                ),
            )
        encoding = response.headers.get("Content-Encoding", "").strip().lower()
        if encoding not in _IDENTITY_ENCODINGS:
            raise GameMarketFetchError(
                f"{url}: Content-Encoding is not identity", check="content_encoding"
            )
        body = bytearray()
        try:
            stream = response.raw._fp  # http.client response: read1 is ONE blocking recv
            while True:
                chunk = stream.read1(FETCH_CHUNK_BYTES)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > FETCH_MAX_BODY_BYTES:
                    raise GameMarketFetchError(
                        f"{url}: body exceeds {FETCH_MAX_BODY_BYTES} bytes", check="body_size"
                    )
                if monotonic() > deadline:
                    raise GameMarketFetchError(
                        f"{url}: body not complete within {FETCH_DEADLINE_SECONDS} s",
                        kind=FetchFailureKind.UNAVAILABLE,
                    )
        except (http.client.HTTPException, AttributeError, urllib3.exceptions.HTTPError) as exc:
            raise GameMarketFetchError(
                f"body read failed: {stored_class_name(exc)}",
                status=None,
                kind=FetchFailureKind.UNAVAILABLE,
            ) from None
    try:
        payload = json.loads(bytes(body))
    except (ValueError, RecursionError) as exc:
        raise GameMarketFetchError(f"{url}: not decodable JSON", check="json_decode") from exc
    if not isinstance(payload, (dict, list)):
        raise GameMarketFetchError(f"{url}: not a JSON object or array", check="json_shape")
    return payload
