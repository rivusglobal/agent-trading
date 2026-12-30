"""Bounded HTTP fetch for one ESPN Core API v2 per-game odds payload (CBB, NFL, NBA & NHL)."""

from __future__ import annotations

import atexit
import http.client
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from typing import cast

import requests
import urllib3.exceptions

from rivus.adapters.espn.constant import (
    ESPN_CORE_ODDS_FETCH_CHUNK_BYTES,
    ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS,
    ESPN_CORE_ODDS_HTTP_TIMEOUT_SECONDS,
    ESPN_CORE_ODDS_MAX_BODY_BYTES,
    ESPN_CORE_ODDS_URL_TEMPLATE,
)
from rivus.adapters.espn.errors import EspnCoreOddsFetchError
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.types import EspnCoreOddsPayload
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.infra.process.state import register_process_cache
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.prediction_markets.game_market.constant import LIVE_TRADE_FETCH_MAX_WORKERS
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec

_HTTP_OK = 200
_IDENTITY_ENCODINGS = frozenset({"", "identity"})
_IN_FLIGHT: dict[str, threading.Thread] = {}
_IN_FLIGHT_LOCK = threading.Lock()
_DEFAULT_REQUESTS_GET = requests.get
_HTTP_SESSION_POOL: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
    factory=create_stateless_http_session,
    close=lambda session: session.close(),
    max_size=max(8, LIVE_TRADE_FETCH_MAX_WORKERS * 2),
    name="espn_core_odds_fetch",
)
atexit.register(_HTTP_SESSION_POOL.close)
register_process_cache(
    "rivus.adapters.espn.core_odds_fetch._HTTP_SESSION_POOL",
    _HTTP_SESSION_POOL.drain,
)


@contextmanager
def _pooled_get(url: str) -> Iterator[requests.Response]:
    headers = {"Accept-Encoding": "identity"}
    if requests.get is not _DEFAULT_REQUESTS_GET:
        with closing(
            requests.get(
                url,
                headers=headers,
                timeout=ESPN_CORE_ODDS_HTTP_TIMEOUT_SECONDS,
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
                headers=headers,
                timeout=ESPN_CORE_ODDS_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            )
        ) as response:
            yield response


def fetch_espn_core_odds(
    league: LeagueSpec,
    event_id: str,
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> EspnCoreOddsPayload:
    """GET ESPN Core API v2 odds for ``(league, event_id)`` under a hard wall-clock bound.

    Hardening mirrors :func:`~rivus.adapters.espn.nfl_summary_fetch.fetch_espn_nfl_summary`:
    validated numeric ``event_id``, ``allow_redirects=False``, ``Accept-Encoding: identity``
    (any non-identity ``Content-Encoding`` is rejected before reading the body), byte cap,
    per-recv deadline check via ``raw._fp.read1``, hard wall-clock daemon thread bound, at most
    one live worker per ``(league, event_id)``, and error messages that never embed URLs or
    secrets.
    """
    if not is_valid_espn_event_id(event_id):
        raise EspnCoreOddsFetchError(f"ESPN core odds {league.code}: invalid event_id format")
    url = ESPN_CORE_ODDS_URL_TEMPLATE.format(
        sport=league.scoreboard_sport,
        league=league.scoreboard_league,
        event_id=event_id,
    )
    key = f"{league.code}#{event_id}"
    with _IN_FLIGHT_LOCK:
        for dead_key in [k for k, worker in _IN_FLIGHT.items() if not worker.is_alive()]:
            del _IN_FLIGHT[dead_key]
        previous = _IN_FLIGHT.get(key)
        if previous is not None and previous.is_alive():
            raise EspnCoreOddsFetchError(
                f"ESPN core odds {league.code} {event_id}: previous fetch still in flight"
            )
        outcome: list[EspnCoreOddsPayload | BaseException] = []

        def work() -> None:
            try:
                outcome.append(_fetch_blocking(url, league.code, event_id, monotonic))
            except (OSError, urllib3.exceptions.HTTPError) as exc:
                outcome.append(exc)
            finally:
                with _IN_FLIGHT_LOCK:
                    if _IN_FLIGHT.get(key) is threading.current_thread():
                        del _IN_FLIGHT[key]

        thread = threading.Thread(target=work, name="espn-core-odds-fetch", daemon=True)
        _IN_FLIGHT[key] = thread
        thread.start()

    thread.join(ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS + ESPN_CORE_ODDS_HTTP_TIMEOUT_SECONDS)
    if not outcome:
        raise EspnCoreOddsFetchError(
            f"ESPN core odds {league.code} {event_id}: not complete within "
            f"{ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS} s"
        )
    result = outcome[0]
    if isinstance(result, EspnCoreOddsFetchError):
        raise result
    if isinstance(result, (requests.RequestException, urllib3.exceptions.HTTPError, OSError)):
        raise EspnCoreOddsFetchError(
            f"ESPN core odds {league.code} {event_id}: transport error {stored_class_name(result)}"
        ) from None
    if isinstance(result, BaseException):
        raise result
    return result


def _fetch_blocking(
    url: str,
    league_code: str,
    event_id: str,
    monotonic: Callable[[], float],
) -> EspnCoreOddsPayload:
    deadline = monotonic() + ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS
    with _pooled_get(url) as response:
        if response.status_code != _HTTP_OK:
            raise EspnCoreOddsFetchError(
                f"ESPN core odds {league_code} {event_id}: HTTP {response.status_code}",
                status_code=response.status_code,
            )
        encoding = response.headers.get("Content-Encoding", "").strip().lower()
        if encoding not in _IDENTITY_ENCODINGS:
            raise EspnCoreOddsFetchError(
                f"ESPN core odds {league_code} {event_id}: Content-Encoding "
                f"{encoding[:40]!r}, expected identity"
            )
        body = bytearray()
        try:
            stream = response.raw._fp
            while True:
                chunk = stream.read1(ESPN_CORE_ODDS_FETCH_CHUNK_BYTES)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > ESPN_CORE_ODDS_MAX_BODY_BYTES:
                    raise EspnCoreOddsFetchError(
                        f"ESPN core odds {league_code} {event_id}: body exceeds "
                        f"{ESPN_CORE_ODDS_MAX_BODY_BYTES} bytes"
                    )
                if monotonic() > deadline:
                    raise EspnCoreOddsFetchError(
                        f"ESPN core odds {league_code} {event_id}: body not complete within "
                        f"{ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS} s"
                    )
        except (http.client.HTTPException, urllib3.exceptions.HTTPError, AttributeError) as exc:
            raise EspnCoreOddsFetchError(
                f"ESPN core odds {league_code} {event_id}: body read failed "
                f"{stored_class_name(exc)}"
            ) from None

    try:
        decoded: object = json.loads(bytes(body))
    except (ValueError, RecursionError) as exc:
        raise EspnCoreOddsFetchError(
            f"ESPN core odds {league_code} {event_id}: undecodable JSON ({stored_class_name(exc)})"
        ) from None
    if not isinstance(decoded, dict):
        raise EspnCoreOddsFetchError(
            f"ESPN core odds {league_code} {event_id}: JSON body is not an object"
        )
    return cast(EspnCoreOddsPayload, decoded)
