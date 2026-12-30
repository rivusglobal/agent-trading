"""The real HTTP fetch of one ESPN game ``summary`` (any league row); the live client takes it
injected."""

from __future__ import annotations

import atexit
import http.client
import json
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Callable

import requests

from rivus.adapters.espn.constant import (
    ESPN_NFL_FETCH_CHUNK_BYTES,
    ESPN_NFL_FETCH_DEADLINE_SECONDS,
    ESPN_NFL_HTTP_TIMEOUT_SECONDS,
    ESPN_NFL_MAX_BODY_BYTES,
    ESPN_SUMMARY_URL_TEMPLATE,
)
from rivus.adapters.espn.errors import EspnNflFetchError
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.infra.process.state import register_process_cache
from rivus.core.market_data.errors.code import stored_repr
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.prediction_markets.game_market.constant import LIVE_TRADE_FETCH_MAX_WORKERS
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec

_HTTP_OK = 200
_IDENTITY_ENCODINGS = frozenset({"", "identity"})
_IN_FLIGHT: dict[str, threading.Thread] = {}  # summary url + event id -> its latest fetch worker
_IN_FLIGHT_LOCK = threading.Lock()
_DEFAULT_REQUESTS_GET = requests.get
_HTTP_SESSION_POOL: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
    factory=create_stateless_http_session,
    close=lambda session: session.close(),
    max_size=max(8, LIVE_TRADE_FETCH_MAX_WORKERS * 2),
    name="espn_nfl_summary_fetch",
)
atexit.register(_HTTP_SESSION_POOL.close)
register_process_cache(
    "rivus.adapters.espn.nfl_summary_fetch._HTTP_SESSION_POOL",
    _HTTP_SESSION_POOL.drain,
)


@contextmanager
def _pooled_get(url: str, event_id: str) -> Iterator[requests.Response]:
    params = {"event": event_id}
    headers = {"Accept-Encoding": "identity"}
    if requests.get is not _DEFAULT_REQUESTS_GET:
        with closing(
            requests.get(
                url,
                params=params,
                headers=headers,
                timeout=ESPN_NFL_HTTP_TIMEOUT_SECONDS,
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
                params=params,
                headers=headers,
                timeout=ESPN_NFL_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            )
        ) as response:
            yield response


def fetch_espn_nfl_summary(
    league: LeagueSpec, event_id: str, *, monotonic: Callable[[], float] = time.monotonic
) -> EspnSummary:
    """``_fetch_blocking`` of ``league``'s summary endpoint under a HARD wall-clock bound.

    The per-recv deadline cannot see a dripped header or chunk-size line, so the fetch
    runs in a daemon thread and the caller stops waiting at the deadline plus one socket
    timeout. An abandoned worker may live for days holding its socket, so at most ONE
    worker per event: while one is alive the call fails immediately.
    """
    url = ESPN_SUMMARY_URL_TEMPLATE.format(
        sport=league.scoreboard_sport, league=league.scoreboard_league
    )
    key = f"{url}#{event_id}"
    with _IN_FLIGHT_LOCK:
        for dead_key in [k for k, worker in _IN_FLIGHT.items() if not worker.is_alive()]:
            del _IN_FLIGHT[dead_key]
        previous = _IN_FLIGHT.get(key)
        if previous is not None and previous.is_alive():
            raise EspnNflFetchError(
                f"ESPN summary {event_id} previous fetch still in flight (abandoned worker)"
            )
        outcome: list[EspnSummary | BaseException] = []

        def work() -> None:
            try:
                outcome.append(_fetch_blocking(url, event_id, monotonic))
            except OSError as exc:  # EspnNflFetchError and requests errors: handed over verbatim
                outcome.append(exc)
            finally:
                with _IN_FLIGHT_LOCK:
                    if _IN_FLIGHT.get(key) is threading.current_thread():
                        del _IN_FLIGHT[key]

        thread = threading.Thread(target=work, name="espn-nfl-fetch", daemon=True)
        _IN_FLIGHT[key] = thread
        thread.start()
    thread.join(ESPN_NFL_FETCH_DEADLINE_SECONDS + ESPN_NFL_HTTP_TIMEOUT_SECONDS)
    if not outcome:
        raise EspnNflFetchError(
            f"ESPN summary {event_id} not complete within {ESPN_NFL_FETCH_DEADLINE_SECONDS} s"
        )
    result = outcome[0]
    if isinstance(result, BaseException):
        raise result
    return result


def _fetch_blocking(url: str, event_id: str, monotonic: Callable[[], float]) -> EspnSummary:
    """GET the public summary of ESPN event ``event_id``.

    No redirects; the body is capped at ``ESPN_NFL_MAX_BODY_BYTES`` and the fetch at
    ``ESPN_NFL_FETCH_DEADLINE_SECONDS`` (overrun at most one read timeout;
    ``monotonic`` is injected for tests). Any ``Content-Encoding`` is rejected before a
    byte is read: the cap applies to decompressed chunks, so a compressed body could
    expand far past it in memory. Raises ``EspnNflFetchError`` on a non-200, encoded,
    oversized, slow, undecodable (incl. hostile nesting) or non-object body, and
    ``requests.RequestException`` on a transport error (both ``OSError``).
    """
    deadline = monotonic() + ESPN_NFL_FETCH_DEADLINE_SECONDS
    with _pooled_get(url, event_id) as response:
        if response.status_code != _HTTP_OK:
            raise EspnNflFetchError(f"ESPN summary {event_id} returned HTTP {response.status_code}")
        encoding = response.headers.get("Content-Encoding", "").strip().lower()
        if encoding not in _IDENTITY_ENCODINGS:
            raise EspnNflFetchError(
                f"ESPN summary {event_id} has Content-Encoding {encoding[:40]!r}, expected identity"
            )
        body = bytearray()
        try:
            stream = response.raw._fp  # http.client response: read1 is ONE blocking recv
            while True:
                # iter_content/urllib3 read() loop until the chunk is full, so a 1 byte / 9 s
                # drip never returns control: read1 returns after each recv, deadline checked.
                chunk = stream.read1(ESPN_NFL_FETCH_CHUNK_BYTES)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > ESPN_NFL_MAX_BODY_BYTES:
                    raise EspnNflFetchError(
                        f"ESPN summary {event_id} body exceeds {ESPN_NFL_MAX_BODY_BYTES} bytes"
                    )
                if monotonic() > deadline:
                    raise EspnNflFetchError(
                        f"ESPN summary {event_id} body not complete within "
                        f"{ESPN_NFL_FETCH_DEADLINE_SECONDS} s"
                    )
        except (http.client.HTTPException, AttributeError) as exc:
            # Reading raw._fp bypasses urllib3's wrapping: IncompleteRead is an HTTPException,
            # and a urllib3 without ``_fp`` raises AttributeError. Both are a failed poll.
            raise EspnNflFetchError(
                f"ESPN summary {event_id} body read failed: {stored_repr(exc)}"
            ) from exc
    try:
        payload: EspnSummary = json.loads(bytes(body))
    except (ValueError, RecursionError) as exc:
        raise EspnNflFetchError(f"ESPN summary {event_id} is not decodable JSON") from exc
    if not isinstance(payload, dict):
        raise EspnNflFetchError(f"ESPN summary {event_id} is not a JSON object")
    return payload
