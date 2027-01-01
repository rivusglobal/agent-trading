"""Unit and concurrency tests for BoundedClientLeasePool, map_ordered_bounded, and adoption."""

from __future__ import annotations

import asyncio
import http.client
import http.cookiejar
import io
import json
import socket
import ssl
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest
import requests
import urllib3.exceptions

from rivus.adapters.binance.client import BinanceClient
from rivus.adapters.coinbase.client import CoinbaseClient
from rivus.adapters.espn import core_odds_fetch, nfl_summary_fetch
from rivus.adapters.espn.market_data import helpers as espn_helpers
from rivus.adapters.espn.market_data import nba_gamestate_client as nba_gs_mod
from rivus.adapters.espn.market_data.core_odds_live_client import (
    EspnCoreOddsLiveClient,
    EspnCoreOddsLiveSeams,
)
from rivus.adapters.espn.market_data.sports_gamestate_client import (
    EspnSportsGamestateClient,
    SportsGamestateLiveSeams,
)
from rivus.adapters.espn.types import EspnCoreOddsPayload, EspnSummary
from rivus.adapters.kalshi.market_data import client as kalshi_client_mod
from rivus.adapters.kalshi.market_data import sports_odds_live_client as kalshi_live_mod
from rivus.adapters.kalshi.market_data.client import KalshiPublicMarketDataClient
from rivus.adapters.kalshi.market_data.constant import KALSHI_CBB_GAME_SERIES
from rivus.adapters.kalshi.market_data.sports_odds_live_client import (
    KalshiSportsOddsLiveClient,
    KalshiSportsOddsLiveSeams,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiMarketStatus,
    KalshiMarketSummary,
)
from rivus.adapters.local.http import (
    PooledGetRequest,
    create_stateless_http_session,
    is_stale_pooled_connection_error,
    pooled_http_get,
    pooled_http_get_stream,
)
from rivus.adapters.okx.client import OKXClient
from rivus.adapters.polymarket.game_markets import bounded_json_get as bounded_get_mod
from rivus.adapters.polymarket.game_markets import nba_helpers as nba_helpers_mod
from rivus.core.market_data.bars.ensure import vendor_text
from rivus.core.market_data.http_pool import (
    BoundedClientLeasePool,
    PoolClosedError,
    map_ordered_bounded,
    run_coroutine_sync,
)
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE, league_spec
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame

_UTC = timezone.utc


class _FakeRawStream:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read1(self, size: int = -1) -> bytes:
        return self._buf.read(size)


class _FakeStreamResponse:
    def __init__(self, payload: object, *, status_code: int = 200) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        body = json.dumps(payload).encode("utf-8")
        self.raw = SimpleNamespace(_fp=_FakeRawStream(body))
        self.text = body.decode("utf-8")
        self.closed = False

    def json(self) -> object:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")

    def close(self) -> None:
        self.closed = True


class _TrackingSession:
    def __init__(self, response_factory: Callable[..., _FakeStreamResponse]) -> None:
        self._response_factory = response_factory
        self.headers: dict[str, str] = {}
        self.cookies = requests.cookies.RequestsCookieJar()
        self.get_calls = 0
        self.closed = False
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak_in_flight = 0

    def get(self, url: str, **kwargs: object) -> _FakeStreamResponse:
        with self._lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            self.get_calls += 1
        try:
            return self._response_factory(url, **kwargs)
        finally:
            with self._lock:
                self.in_flight -= 1

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# BoundedClientLeasePool & map_ordered_bounded unit/concurrency tests
# ---------------------------------------------------------------------------


def test_lease_pool_exclusive_ownership_cap_reentrant_close_and_error_isolation() -> None:
    created: list[_Client] = []
    closed_labels: list[str] = []

    class _Client:
        def __init__(self, idx: int, *, fail_close: bool = False) -> None:
            self.label = f"c{idx}"
            self.fail_close = fail_close
            self._lock = threading.Lock()
            self.in_flight = 0
            self.peak = 0
            self.closed = False

    def _factory() -> _Client:
        client = _Client(len(created))
        created.append(client)
        return client

    def _close(client: _Client) -> None:
        client.closed = True
        closed_labels.append(client.label)
        if client.fail_close:
            raise OSError(f"{client.label} close failed")

    with pytest.raises(ValueError, match="max_size"):
        BoundedClientLeasePool(factory=_factory, close=_close, max_size=0)

    pool: BoundedClientLeasePool[_Client] = BoundedClientLeasePool(
        factory=_factory,
        close=_close,
        max_size=3,
        name="test_pool",
        initially_open=False,
    )
    with pytest.raises(PoolClosedError, match="not connected"):
        with pool.borrow():
            pass

    pool.open()

    # 1. Exclusive per-thread ownership across 6 concurrent threads.
    barrier = threading.Barrier(6, timeout=3.0)

    def _worker(_idx: int) -> str:
        with pool.borrow() as client:
            with client._lock:
                client.in_flight += 1
                client.peak = max(client.peak, client.in_flight)
            try:
                barrier.wait()
                time.sleep(0.01)
                return client.label
            finally:
                with client._lock:
                    client.in_flight -= 1

    outcomes = map_ordered_bounded(list(range(6)), _worker, max_workers=6)
    assert all(out.ok for _, out in outcomes)
    assert all(client.peak == 1 for client in created)
    # Pool cap is 3: 6 concurrent leases create 6 clients, returning closes 3 excess.
    assert len(created) == 6
    assert pool.idle_count == 3
    assert len(closed_labels) == 3

    # 2. Per-client close error isolation + running event-loop safety.
    pool._idle[0].fail_close = True

    async def _close_from_running_loop() -> None:
        assert run_coroutine_sync(asyncio.sleep(0, result="ok")) == "ok"
        pool.close()

    asyncio.run(_close_from_running_loop())
    assert not pool.is_open
    assert pool.idle_count == 0
    assert len(closed_labels) == 6


def test_lease_pool_reentrant_close_and_drain() -> None:
    # 1. Re-entrant close() inside factory() never deadlocks and never leaks the created client.
    reentrant_log: list[str] = []

    def _reentrant_factory() -> str:
        reentrant_log.append("create")
        reentrant_pool.close()
        return "stale-client"

    def _reentrant_close(client: str) -> None:
        reentrant_log.append(f"close:{client}")

    reentrant_pool: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=_reentrant_factory,
        close=_reentrant_close,
        max_size=2,
        name="reentrant_pool",
    )
    with pytest.raises(PoolClosedError):
        with reentrant_pool.borrow():
            pass
    assert reentrant_log == ["create", "close:stale-client"]
    assert reentrant_pool.idle_count == 0

    # 2. drain() closes idle clients and rotates generation while staying open.
    drained: list[str] = []
    drain_pool: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=lambda: f"d{len(drained)}",
        close=drained.append,
        max_size=2,
        name="drain_pool",
    )
    with drain_pool.borrow() as first:
        assert first == "d0"
    assert drain_pool.idle_count == 1
    drain_pool.drain()
    assert drain_pool.is_open
    assert drain_pool.idle_count == 0
    assert drained == ["d0"]


def test_map_ordered_bounded_preserves_order_isolates_errors_and_caps_workers() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        map_ordered_bounded([1], lambda x: x, max_workers=0)
    assert map_ordered_bounded([], lambda x: x, max_workers=2) == []

    # Preserves input order even when later items finish faster, and isolates errors.
    def _work(item: int) -> int:
        time.sleep((4 - item) * 0.005)
        if item == 2:
            raise ValueError("bad item 2")
        return item * 10

    results = map_ordered_bounded([0, 1, 2, 3, 4], _work, max_workers=3, catch=(ValueError,))
    assert [item for item, _ in results] == [0, 1, 2, 3, 4]
    assert [out.value for _, out in results] == [0, 10, None, 30, 40]
    assert isinstance(results[2][1].error, ValueError)
    assert all(out.ok for idx, (_, out) in enumerate(results) if idx != 2)

    # always_use_pool=True runs a single item off the caller thread.
    caller_tid = threading.get_ident()
    single = map_ordered_bounded(
        [1], lambda _x: threading.get_ident(), max_workers=2, always_use_pool=True
    )
    assert single[0][1].value != caller_tid


# ---------------------------------------------------------------------------
# nfl_summary_fetch, core_odds_fetch, bounded_json_get pooling & _IN_FLIGHT pruning
# ---------------------------------------------------------------------------


def test_nfl_summary_fetch_prunes_in_flight_and_reuses_pooled_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[_TrackingSession] = []

    def _make_session() -> _TrackingSession:
        sess = _TrackingSession(lambda _url, **_kw: _FakeStreamResponse({"header": {}}))
        sessions.append(sess)
        return sess

    pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_make_session,
        close=lambda s: s.close(),
        max_size=2,
        name="test_nfl_summary",
    )
    monkeypatch.setattr(nfl_summary_fetch, "_HTTP_SESSION_POOL", pool)
    monkeypatch.setattr(nfl_summary_fetch, "_IN_FLIGHT", {})

    # Seed a dead thread entry to confirm dead-thread pruning also works on entry.
    dead_thread = threading.Thread(target=lambda: None)
    dead_thread.start()
    dead_thread.join(timeout=2.0)
    nfl_summary_fetch._IN_FLIGHT["stale#000"] = dead_thread

    league = LEAGUE_BY_CODE["nfl"]
    got1 = nfl_summary_fetch.fetch_espn_nfl_summary(league, "401000001")
    got2 = nfl_summary_fetch.fetch_espn_nfl_summary(league, "401000002")

    assert got1 == {"header": {}}
    assert got2 == {"header": {}}
    assert nfl_summary_fetch._IN_FLIGHT == {}
    assert len(sessions) == 1
    assert sessions[0].get_calls == 2
    pool.close()
    assert sessions[0].closed


def test_bounded_json_get_and_core_odds_fetch_reuse_pooled_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_sessions: list[_TrackingSession] = []

    def _make_bounded_session() -> _TrackingSession:
        sess = _TrackingSession(lambda _url, **_kw: _FakeStreamResponse({"ok": True}))
        bounded_sessions.append(sess)
        return sess

    bounded_pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_make_bounded_session,
        close=lambda s: s.close(),
        max_size=2,
        name="test_bounded",
    )
    monkeypatch.setattr(bounded_get_mod, "_HTTP_SESSION_POOL", bounded_pool)
    assert bounded_get_mod.bounded_json_get("https://gamma-api.polymarket.com/events", {}) == {
        "ok": True
    }
    assert bounded_get_mod.bounded_json_get("https://gamma-api.polymarket.com/sports", {}) == {
        "ok": True
    }
    assert len(bounded_sessions) == 1
    assert bounded_sessions[0].get_calls == 2
    bounded_pool.close()
    assert bounded_sessions[0].closed

    odds_sessions: list[_TrackingSession] = []

    def _make_odds_session() -> _TrackingSession:
        sess = _TrackingSession(lambda _url, **_kw: _FakeStreamResponse({"items": []}))
        odds_sessions.append(sess)
        return sess

    odds_pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_make_odds_session,
        close=lambda s: s.close(),
        max_size=2,
        name="test_core_odds",
    )
    monkeypatch.setattr(core_odds_fetch, "_HTTP_SESSION_POOL", odds_pool)
    monkeypatch.setattr(core_odds_fetch, "_IN_FLIGHT", {})
    assert core_odds_fetch.fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "401000001") == {"items": []}
    assert core_odds_fetch.fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "401000002") == {"items": []}
    assert core_odds_fetch._IN_FLIGHT == {}
    assert len(odds_sessions) == 1
    assert odds_sessions[0].get_calls == 2
    odds_pool.close()
    assert odds_sessions[0].closed


# ---------------------------------------------------------------------------
# Concurrent polling in ESPN live clients
# ---------------------------------------------------------------------------


def test_espn_sports_gamestate_and_core_odds_live_clients_poll_concurrently() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(minutes=5)
    cbb = league_spec("cbb")
    games = [
        TrackedLiveGame(
            instrument_id=f"polymarket_sports:cbb-a{i}-h{i}-2026-03-19",
            slug=f"cbb-a{i}-h{i}-2026-03-19",
            league=cbb,
            kickoff_utc=kickoff,
            provider_event_id=f"40100000{i}",
            home_name=f"Home{i}",
            away_name=f"Away{i}",
            provider_state="in",
        )
        for i in range(4)
    ]

    # 1. EspnSportsGamestateClient: barrier of 4 proves all 4 games poll concurrently.
    gs_barrier = threading.Barrier(4, timeout=3.0)

    def _fetch_summary(_league: object, event_id: str) -> EspnSummary:
        gs_barrier.wait()
        if event_id == "401000001":
            raise OSError("transient espn error")
        return cast(
            EspnSummary,
            {
                "header": {
                    "competitions": [{"status": {"type": {"state": "in", "completed": False}}}]
                },
                "plays": [
                    {
                        "sequenceNumber": "1",
                        "wallclock": "2026-03-19T18:01:00Z",
                        "homeScore": 2,
                        "awayScore": 0,
                        "period": {"number": 1},
                        "clock": {"displayValue": "19:20"},
                    }
                ],
            },
        )

    gs_client = EspnSportsGamestateClient(
        tracked_games=lambda: games,
        poll_interval_s=0.0,
        seams=SportsGamestateLiveSeams(
            fetch_summary=_fetch_summary,
            now=lambda: now,
            sleep=lambda _s: None,
        ),
    )
    gs_events = gs_client.poll_once()
    assert [e.instrument_id for e in gs_events] == [
        games[0].instrument_id,
        games[2].instrument_id,
        games[3].instrument_id,
    ]

    # 2. EspnCoreOddsLiveClient: barrier of 4 proves all 4 games poll concurrently.
    odds_barrier = threading.Barrier(4, timeout=3.0)

    def _fetch_odds(_league: object, event_id: str) -> EspnCoreOddsPayload:
        odds_barrier.wait()
        if event_id == "401000002":
            raise OSError("transient core odds error")
        return cast(
            EspnCoreOddsPayload,
            {
                "items": [
                    {
                        "provider": {"id": "100", "name": "Draft Kings", "priority": 1},
                        "open": {"total": {"american": "145.5"}},
                        "homeTeamOdds": {
                            "open": {
                                "pointSpread": {"american": "-4.5"},
                                "moneyLine": {"american": "-200"},
                            }
                        },
                        "awayTeamOdds": {
                            "open": {
                                "pointSpread": {"american": "+4.5"},
                                "moneyLine": {"american": "+170"},
                            }
                        },
                    }
                ]
            },
        )

    odds_client = EspnCoreOddsLiveClient(
        tracked_games=lambda: games,
        poll_interval_s=0.0,
        seams=EspnCoreOddsLiveSeams(
            fetch_odds=_fetch_odds,
            now=lambda: kickoff - timedelta(hours=1),
            sleep=lambda _s: None,
        ),
    )
    odds_events = odds_client.poll_once()
    assert [e.instrument_id for e in odds_events] == [
        games[0].instrument_id,
        games[1].instrument_id,
        games[3].instrument_id,
    ]


def test_espn_nba_gamestate_client_polls_pbp_and_retire_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pbp_barrier = threading.Barrier(4, timeout=3.0)
    retire_barrier = threading.Barrier(4, timeout=3.0)

    def _fake_pbp(espn_id: str) -> pd.DataFrame:
        pbp_barrier.wait()
        if espn_id == "1":
            raise OSError("pbp timeout")
        return pd.DataFrame()

    def _fake_completed(espn_id: str) -> bool:
        retire_barrier.wait()
        return espn_id != "0"

    monkeypatch.setattr(nba_gs_mod, "_fetch_pbp_from_espn", _fake_pbp)
    monkeypatch.setattr(nba_gs_mod, "_fetch_espn_game_completed_by_espn_id", _fake_completed)

    client = nba_gs_mod.EspnNbaGamestateClient(game_types=("regular",), poll_interval_s=1)
    client.connect([])
    monkeypatch.setattr(client, "_discover_games", list)
    for idx in range(4):
        client._games[f"polymarket_nba:{idx}"] = nba_gs_mod._EspnGameState(
            game_id=str(idx),
            home_tricode="BOS",
            away_tricode="MIA",
            game_date="2026-06-01",
            espn_game_id=str(idx),
            initialized=True,
        )

    def _stop(_seconds: float) -> None:
        client.disconnect()

    monkeypatch.setattr(nba_gs_mod.time, "sleep", _stop)
    list(client.stream_events())

    assert client._retired == {"polymarket_nba:1", "polymarket_nba:2", "polymarket_nba:3"}
    assert client._games == {}


def test_espn_nba_helpers_uses_pooled_sessions_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[_TrackingSession] = []
    barrier = threading.Barrier(4, timeout=3.0)

    def _make_session() -> _TrackingSession:
        def _resp(_url: str, **_kw: object) -> _FakeStreamResponse:
            barrier.wait()
            return _FakeStreamResponse(
                {"header": {"competitions": [{"status": {"type": {"completed": True}}}]}}
            )

        sess = _TrackingSession(_resp)
        sessions.append(sess)
        return sess

    pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_make_session,
        close=lambda s: s.close(),
        max_size=4,
        name="test_espn_helpers",
    )
    monkeypatch.setattr(espn_helpers, "_HTTP_SESSION_POOL", pool)

    results = map_ordered_bounded(
        ["10", "11", "12", "13"],
        espn_helpers._fetch_espn_game_completed_by_espn_id,
        max_workers=4,
    )
    assert all(out.value is True for _, out in results)
    assert len(sessions) == 4
    assert all(sess.peak_in_flight == 1 for sess in sessions)
    pool.close()
    assert all(sess.closed for sess in sessions)


# ---------------------------------------------------------------------------
# Kalshi session reuse, close on disconnect, and batched bootstrap
# ---------------------------------------------------------------------------


def test_kalshi_public_client_reuses_session_and_closes_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[_TrackingSession] = []

    def _make_session() -> _TrackingSession:
        sess = _TrackingSession(
            lambda _url, **_kw: _FakeStreamResponse(
                {"market_settled_ts": "2026-01-01T00:00:00Z", "markets": []}
            )
        )
        sessions.append(sess)
        return sess

    monkeypatch.setattr(kalshi_client_mod.requests, "Session", _make_session)

    # 1. Direct KalshiPublicMarketDataClient reuse & close().
    client = KalshiPublicMarketDataClient(min_interval_seconds=0.0, sleep=lambda _s: None)
    client.list_series_markets("KXNBAGAME", include_historical=False, include_live=True)
    client.list_series_markets("KXNFLGAME", include_historical=False, include_live=True)
    assert len(sessions) == 1
    assert sessions[0].get_calls == 2
    assert not sessions[0].closed
    client.close()
    assert sessions[0].closed

    # 2. KalshiSportsOddsLiveClient.disconnect() drains its pool and reconnect + poll succeeds.
    sessions.clear()
    live = KalshiSportsOddsLiveClient(tracked_games=lambda: ())
    live.connect([])
    live._list_open_markets("KXNBAGAME")
    assert len(sessions) == 1
    assert not sessions[0].closed
    live.disconnect()
    assert sessions[0].closed

    # Reconnect and poll again: must open a fresh session without raising PoolClosedError.
    live.connect([])
    assert live._list_open_markets("KXNBAGAME") == ()
    assert live.poll_once() == []
    assert len(sessions) == 2
    assert not sessions[1].closed
    live.disconnect()
    assert sessions[1].closed


def test_stateless_http_session_never_stores_or_replays_set_cookie_across_all_adapters() -> None:
    seen_cookies: list[str | None] = []

    class _CookieHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_cookies.append(self.headers.get("Cookie"))
            self.send_response(200)
            self.send_header("Set-Cookie", "sid=secret-cookie-value; Path=/")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _CookieHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
        factory=create_stateless_http_session,
        close=lambda s: s.close(),
        max_size=1,
        name="stateless_cookie_test",
    )
    try:
        for path in ("/first", "/second", "/third"):
            with pool.borrow() as sess:
                resp = sess.get(f"http://127.0.0.1:{port}{path}", timeout=5.0)
                assert resp.status_code == 200
                assert len(sess.cookies) == 0
    finally:
        pool.close()
        server.shutdown()
        server.server_close()

    assert seen_cookies == [None, None, None]

    # Verify all 9 pooled requests.Session adapters use a stateless cookie-rejecting policy.
    kalshi = KalshiPublicMarketDataClient()
    okx = OKXClient()
    binance = BinanceClient()
    coinbase = CoinbaseClient(api_key="k", api_secret="s")
    assert kalshi._session_pool is not None
    adapter_pools = (
        bounded_get_mod._HTTP_SESSION_POOL,
        nba_helpers_mod._HTTP_SESSION_POOL,
        nfl_summary_fetch._HTTP_SESSION_POOL,
        core_odds_fetch._HTTP_SESSION_POOL,
        espn_helpers._HTTP_SESSION_POOL,
        kalshi._session_pool,
        okx._rest_session_pool,
        binance._rest_session_pool,
        coinbase._rest_session_pool,
    )
    for adapter_pool in adapter_pools:
        with adapter_pool.borrow() as sess:
            policy = sess.cookies.get_policy()
            assert isinstance(policy, http.cookiejar.DefaultCookiePolicy)
            assert policy.allowed_domains() == ()
        adapter_pool.drain()
    kalshi.close()


def test_lease_pool_safe_close_without_compose_local_hooks_and_never_leaks_idle_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate an environment where compose_local() never installed _http_status_reader.
    monkeypatch.setattr(vendor_text, "_http_status_reader", None)

    closed: list[str] = []

    def _close(label: str) -> None:
        closed.append(label)
        if label == "os_err":
            raise OSError("socket close failed")
        if label == "val_err":
            raise ValueError("invalid close state")
        if label == "unexpected_err":
            raise KeyError("unexpected close failure")

    # 1. Handled teardown errors (OSError, ValueError) are isolated and logged hook-free.
    pool: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=lambda: "unused",
        close=_close,
        max_size=4,
        name="no_hooks_pool",
    )
    pool._idle.extend(["os_err", "val_err", "healthy"])
    pool.close()
    assert closed == ["os_err", "val_err", "healthy"]
    assert pool.idle_count == 0

    # 2. Even an unexpected exception from one client still closes every remaining idle client.
    closed.clear()
    pool2: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=lambda: "unused",
        close=_close,
        max_size=4,
        name="unexpected_err_pool",
    )
    pool2._idle.extend(["unexpected_err", "healthy_a", "healthy_b"])
    with pytest.raises(KeyError, match="unexpected close failure"):
        pool2.close()
    assert closed == ["unexpected_err", "healthy_a", "healthy_b"]
    assert pool2.idle_count == 0


def test_lease_pool_borrow_during_drain_race_and_close_reopen_race() -> None:
    # 1. drain() during factory() while pool stays open: borrow succeeds and closes on release.
    drain_closed: list[str] = []
    drain_once = [True]

    def _drain_factory() -> str:
        if drain_once[0]:
            drain_once[0] = False
            drain_pool.drain()
        return "created-during-drain"

    drain_pool: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=_drain_factory,
        close=drain_closed.append,
        max_size=2,
        name="drain_race_pool",
    )
    with drain_pool.borrow() as leased:
        assert leased == "created-during-drain"
        assert drain_closed == []
    assert drain_closed == ["created-during-drain"]
    assert drain_pool.idle_count == 0
    assert drain_pool.is_open

    # 2. close() + open() during factory(): stale pre-close client is closed and rejected.
    reopen_closed: list[str] = []

    def _reopen_factory() -> str:
        reopen_pool.close()
        reopen_pool.open()
        return "stale-pre-close"

    reopen_pool: BoundedClientLeasePool[str] = BoundedClientLeasePool(
        factory=_reopen_factory,
        close=reopen_closed.append,
        max_size=2,
        name="reopen_race_pool",
    )
    with pytest.raises(PoolClosedError):
        with reopen_pool.borrow():
            pass
    assert reopen_closed == ["stale-pre-close"]
    assert reopen_pool.idle_count == 0


def test_kalshi_sports_odds_live_client_batches_same_kickoff_bootstrap() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff - timedelta(minutes=15)
    cbb = league_spec("cbb")
    close_dt = kickoff + timedelta(hours=3)

    markets = (
        KalshiMarketSummary(
            ticker="KXNCAAMBGAME-26MAR19DUKEUCONN-UCONN",
            event_ticker="KXNCAAMBGAME-26MAR19DUKEUCONN",
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=10000.0,
            open_time=kickoff - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="UConn",
            title="UConn wins",
            is_historical=False,
        ),
        KalshiMarketSummary(
            ticker="KXNCAAMBGAME-26MAR19DUKEUCONN-DUKE",
            event_ticker="KXNCAAMBGAME-26MAR19DUKEUCONN",
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=9000.0,
            open_time=kickoff - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="Duke",
            title="Duke wins",
            is_historical=False,
        ),
        KalshiMarketSummary(
            ticker="KXNCAAMBGAME-26MAR19KANUNC-UNC",
            event_ticker="KXNCAAMBGAME-26MAR19KANUNC",
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=10000.0,
            open_time=kickoff - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="North Carolina",
            title="North Carolina wins",
            is_historical=False,
        ),
        KalshiMarketSummary(
            ticker="KXNCAAMBGAME-26MAR19KANUNC-KAN",
            event_ticker="KXNCAAMBGAME-26MAR19KANUNC",
            series_ticker=KALSHI_CBB_GAME_SERIES,
            status=KalshiMarketStatus.ACTIVE,
            volume=9000.0,
            open_time=kickoff - timedelta(days=1),
            close_time=close_dt,
            expected_expiration_time=close_dt,
            settlement_ts=None,
            yes_sub_title="Kansas",
            title="Kansas wins",
            is_historical=False,
        ),
    )
    games = (
        TrackedLiveGame(
            instrument_id="polymarket_sports:cbb-duke-uconn-2026-03-19",
            slug="cbb-duke-uconn-2026-03-19",
            league=cbb,
            kickoff_utc=kickoff,
            provider_event_id="4011",
            home_name="UConn Huskies",
            away_name="Duke Blue Devils",
            home_school="UConn",
            away_school="Duke",
            provider_state="pre",
        ),
        TrackedLiveGame(
            instrument_id="polymarket_sports:cbb-kan-unc-2026-03-19",
            slug="cbb-kan-unc-2026-03-19",
            league=cbb,
            kickoff_utc=kickoff,
            provider_event_id="4012",
            home_name="North Carolina Tar Heels",
            away_name="Kansas Jayhawks",
            home_school="North Carolina",
            away_school="Kansas",
            provider_state="pre",
        ),
    )

    batch_calls: list[list[str]] = []

    def _fetch_batch(
        tickers: object,
        _start_ts: int,
        _end_ts: int,
        _period: int,
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        ticker_list = list(cast(list[str], tickers))
        batch_calls.append(ticker_list)
        candle_times = [kickoff - timedelta(minutes=m) for m in (35, 30, 20)]
        return {
            ticker: tuple(
                KalshiCandlestick(
                    ts,
                    0.58 if ticker.endswith(("UCONN", "UNC")) else 0.38,
                    0.62 if ticker.endswith(("UCONN", "UNC")) else 0.42,
                    1000.0,
                    5000.0,
                )
                for ts in candle_times
            )
            for ticker in ticker_list
        }

    close_calls = [0]
    live = KalshiSportsOddsLiveClient(
        tracked_games=lambda: games,
        seams=KalshiSportsOddsLiveSeams(
            list_open_markets=lambda _series: markets,
            fetch_candlesticks_batch=_fetch_batch,
            now=lambda: now,
            sleep=lambda _s: None,
            close=lambda: close_calls.__setitem__(0, close_calls[0] + 1),
        ),
    )
    events = live.poll_once()
    # Both same-kickoff games bootstrapped in ONE batched call (4 tickers), not 2 serial calls.
    assert len(batch_calls) == 1
    assert len(batch_calls[0]) == 4
    assert {ev.instrument_id for ev in events} == {g.instrument_id for g in games}
    live.disconnect()
    assert close_calls[0] == 1
    assert kalshi_live_mod._noop_close() is None


# ---------------------------------------------------------------------------
# Crypto REST session reuse & drain on disconnect
# ---------------------------------------------------------------------------


def test_crypto_clients_reuse_rest_session_pool_and_drain_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    okx_sessions: list[_TrackingSession] = []
    okx = OKXClient()
    okx._rest_session_pool = BoundedClientLeasePool(
        factory=lambda: _register(
            okx_sessions,
            _TrackingSession(lambda _u, **_kw: _FakeStreamResponse({"code": "0", "data": []})),
        ),
        close=lambda s: s.close(),
        max_size=2,
        name="okx_test",
    )
    okx._rest_get("https://www.okx.com/api/v5/market/history-candles", params={}, timeout=5.0)
    okx._rest_get("https://www.okx.com/api/v5/market/history-candles", params={}, timeout=5.0)
    assert len(okx_sessions) == 1
    assert okx_sessions[0].get_calls == 2
    okx.disconnect()
    assert okx_sessions[0].closed

    binance_sessions: list[_TrackingSession] = []
    binance = BinanceClient()
    binance._rest_session_pool = BoundedClientLeasePool(
        factory=lambda: _register(
            binance_sessions, _TrackingSession(lambda _u, **_kw: _FakeStreamResponse([]))
        ),
        close=lambda s: s.close(),
        max_size=2,
        name="binance_test",
    )
    binance._rest_get("https://api.binance.com/api/v3/klines", params={}, timeout=5.0)
    binance._rest_get("https://api.binance.com/api/v3/klines", params={}, timeout=5.0)
    assert len(binance_sessions) == 1
    assert binance_sessions[0].get_calls == 2
    binance.disconnect()
    assert binance_sessions[0].closed

    coinbase_sessions: list[_TrackingSession] = []
    coinbase = CoinbaseClient(api_key="k", api_secret="s")
    coinbase._rest_session_pool = BoundedClientLeasePool(
        factory=lambda: _register(
            coinbase_sessions,
            _TrackingSession(lambda _u, **_kw: _FakeStreamResponse({"candles": []})),
        ),
        close=lambda s: s.close(),
        max_size=2,
        name="coinbase_test",
    )
    coinbase._rest_get("https://api.coinbase.com/api/v3/brokerage/test", headers={}, timeout=5.0)
    coinbase._rest_get("https://api.coinbase.com/api/v3/brokerage/test", headers={}, timeout=5.0)
    assert len(coinbase_sessions) == 1
    assert coinbase_sessions[0].get_calls == 2
    coinbase.disconnect()
    assert coinbase_sessions[0].closed

    # Pool still usable for post-disconnect historical calls (drain keeps pool open).
    with ExitStack() as stack:
        stack.enter_context(okx._rest_session_pool.borrow())
    assert len(okx_sessions) == 2


def _register(items: list[_TrackingSession], sess: _TrackingSession) -> _TrackingSession:
    items.append(sess)
    return sess


# ---------------------------------------------------------------------------
# Stale pooled connection single-retry recovery (GET only)
# ---------------------------------------------------------------------------


def _proxy_remote_disconnected_error() -> requests.exceptions.ProxyError:
    inner = urllib3.exceptions.ProxyError(
        "Cannot connect to proxy.",
        http.client.RemoteDisconnected("Remote end closed connection without response"),
    )
    max_retry = urllib3.exceptions.MaxRetryError(None, "/markets/0xtest", reason=inner)
    return requests.exceptions.ProxyError(max_retry)


def _protocol_remote_disconnected_error() -> requests.exceptions.ConnectionError:
    proto = urllib3.exceptions.ProtocolError(
        "Connection aborted.",
        http.client.RemoteDisconnected("Remote end closed connection without response"),
    )
    return requests.exceptions.ConnectionError(proto)


def _proxy_wrapped_error(cause: BaseException) -> requests.exceptions.ProxyError:
    inner = urllib3.exceptions.ProxyError("Cannot connect to proxy.", cause)
    max_retry = urllib3.exceptions.MaxRetryError(None, "/markets/0xtest", reason=inner)
    return requests.exceptions.ProxyError(max_retry)


def test_stale_pooled_connection_classifier_is_narrow() -> None:
    assert is_stale_pooled_connection_error(_proxy_remote_disconnected_error())
    assert is_stale_pooled_connection_error(_protocol_remote_disconnected_error())
    assert is_stale_pooled_connection_error(_proxy_wrapped_error(ConnectionResetError("reset")))
    assert is_stale_pooled_connection_error(http.client.RemoteDisconnected("closed"))
    assert is_stale_pooled_connection_error(ConnectionResetError("reset by peer"))
    assert is_stale_pooled_connection_error(BrokenPipeError("broken pipe"))
    assert is_stale_pooled_connection_error(ConnectionAbortedError("aborted"))

    # Blanket ProxyError, proxy denials, DNS/refusal, and generic OSError must NOT retry.
    assert not is_stale_pooled_connection_error(requests.exceptions.ProxyError("proxy dropped"))
    assert not is_stale_pooled_connection_error(
        _proxy_wrapped_error(OSError("Tunnel connection failed: 407 Proxy Authentication Required"))
    )
    assert not is_stale_pooled_connection_error(
        _proxy_wrapped_error(OSError("Tunnel connection failed: 403 Forbidden"))
    )
    assert not is_stale_pooled_connection_error(
        _proxy_wrapped_error(socket.gaierror("nodename nor servname provided"))
    )
    assert not is_stale_pooled_connection_error(
        _proxy_wrapped_error(ConnectionRefusedError("connection refused"))
    )
    assert not is_stale_pooled_connection_error(_proxy_wrapped_error(OSError("generic error")))
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ProxyError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/markets/0xtest",
                reason=urllib3.exceptions.ConnectTimeoutError(None, "host", "timed out"),
            )
        )
    )

    # TLS/SSL failures (direct or wrapped) must NOT retry even if caused by ConnectionResetError.
    assert not is_stale_pooled_connection_error(
        requests.exceptions.SSLError("certificate verify failed")
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.SSLError(ConnectionResetError("reset during tls"))
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.SSLError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/markets/0xtest",
                reason=urllib3.exceptions.SSLError(ConnectionResetError("reset during tls")),
            )
        )
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ProxyError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/markets/0xtest",
                reason=urllib3.exceptions.SSLError(ssl.SSLCertVerificationError("cert failed")),
            )
        )
    )

    # Bare ProtocolError, chunked mid-body truncations, HTTP errors, and timeouts must NOT retry.
    assert not is_stale_pooled_connection_error(
        urllib3.exceptions.ProtocolError("Connection broken")
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ChunkedEncodingError(
            urllib3.exceptions.ProtocolError(
                "Connection broken: IncompleteRead",
                http.client.IncompleteRead(b"partial", 10),
            )
        )
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ConnectionError(
            urllib3.exceptions.ProtocolError(
                "Connection broken",
                http.client.IncompleteRead(b"partial", 10),
            )
        )
    )
    assert not is_stale_pooled_connection_error(requests.exceptions.HTTPError("500 Server Error"))
    assert not is_stale_pooled_connection_error(requests.exceptions.ReadTimeout("read timed out"))
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ConnectTimeout("connect timed out")
    )
    assert not is_stale_pooled_connection_error(
        requests.exceptions.ConnectionError(ConnectionRefusedError("connection refused"))
    )


@pytest.mark.parametrize(
    "stale_exc_factory",
    [
        _proxy_remote_disconnected_error,
        _protocol_remote_disconnected_error,
        lambda: ConnectionResetError("connection reset by peer"),
    ],
    ids=["proxy_remote_disconnected", "protocol_remote_disconnected", "connection_reset"],
)
def test_all_five_pooled_get_helpers_recover_once_on_dropped_connection_and_close_stale_session(
    monkeypatch: pytest.MonkeyPatch,
    stale_exc_factory: Callable[[], Exception],
) -> None:
    def _make_flaky_pool(
        payload: object,
        name: str,
    ) -> tuple[BoundedClientLeasePool[_TrackingSession], list[_TrackingSession]]:
        sessions: list[_TrackingSession] = []

        def _factory() -> _TrackingSession:
            idx = len(sessions)

            def _respond(_url: str, **_kw: object) -> _FakeStreamResponse:
                if idx == 0:
                    raise stale_exc_factory()
                return _FakeStreamResponse(payload)

            sess = _TrackingSession(_respond)
            sessions.append(sess)
            return sess

        pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
            factory=_factory,
            close=lambda s: s.close(),
            max_size=2,
            name=name,
        )
        return pool, sessions

    # 1. nba_helpers._clob_get
    nba_pool, nba_sessions = _make_flaky_pool({"tokens": []}, "test_nba_stale")
    monkeypatch.setattr(nba_helpers_mod, "_HTTP_SESSION_POOL", nba_pool)
    assert nba_helpers_mod._clob_get("/markets/0xabc") == {"tokens": []}
    assert len(nba_sessions) == 2
    assert nba_sessions[0].closed and nba_sessions[0].get_calls == 1
    assert not nba_sessions[1].closed and nba_sessions[1].get_calls == 1
    nba_pool.close()

    # 2. espn.market_data.helpers._espn_get
    espn_pool, espn_sessions = _make_flaky_pool({"events": []}, "test_espn_stale")
    monkeypatch.setattr(espn_helpers, "_HTTP_SESSION_POOL", espn_pool)
    resp = espn_helpers._espn_get("https://site.api.espn.com/apis/site/v2/test")
    assert resp.json() == {"events": []}
    assert len(espn_sessions) == 2
    assert espn_sessions[0].closed and espn_sessions[0].get_calls == 1
    assert not espn_sessions[1].closed and espn_sessions[1].get_calls == 1
    espn_pool.close()

    # 3. bounded_json_get
    bounded_pool, bounded_sessions = _make_flaky_pool({"ok": True}, "test_bounded_stale")
    monkeypatch.setattr(bounded_get_mod, "_HTTP_SESSION_POOL", bounded_pool)
    assert bounded_get_mod.bounded_json_get("https://gamma-api.polymarket.com/events", {}) == {
        "ok": True
    }
    assert len(bounded_sessions) == 2
    assert bounded_sessions[0].closed and bounded_sessions[0].get_calls == 1
    assert not bounded_sessions[1].closed and bounded_sessions[1].get_calls == 1
    bounded_pool.close()

    # 4. core_odds_fetch
    odds_pool, odds_sessions = _make_flaky_pool({"items": []}, "test_odds_stale")
    monkeypatch.setattr(core_odds_fetch, "_HTTP_SESSION_POOL", odds_pool)
    monkeypatch.setattr(core_odds_fetch, "_IN_FLIGHT", {})
    assert core_odds_fetch.fetch_espn_core_odds(LEAGUE_BY_CODE["nba"], "401000001") == {"items": []}
    assert len(odds_sessions) == 2
    assert odds_sessions[0].closed and odds_sessions[0].get_calls == 1
    assert not odds_sessions[1].closed and odds_sessions[1].get_calls == 1
    odds_pool.close()

    # 5. nfl_summary_fetch
    nfl_pool, nfl_sessions = _make_flaky_pool({"header": {}}, "test_nfl_stale")
    monkeypatch.setattr(nfl_summary_fetch, "_HTTP_SESSION_POOL", nfl_pool)
    monkeypatch.setattr(nfl_summary_fetch, "_IN_FLIGHT", {})
    assert nfl_summary_fetch.fetch_espn_nfl_summary(LEAGUE_BY_CODE["nfl"], "401000001") == {
        "header": {}
    }
    assert len(nfl_sessions) == 2
    assert nfl_sessions[0].closed and nfl_sessions[0].get_calls == 1
    assert not nfl_sessions[1].closed and nfl_sessions[1].get_calls == 1
    nfl_pool.close()


def test_pooled_http_get_propagates_persistent_error_after_single_retry_and_skips_http_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Persistent ProxyError fails after exactly 2 attempts (initial + 1 retry).
    persistent_sessions: list[_TrackingSession] = []

    def _always_drop() -> _TrackingSession:
        def _fail(_url: str, **_kw: object) -> _FakeStreamResponse:
            raise _proxy_remote_disconnected_error()

        sess = _TrackingSession(_fail)
        persistent_sessions.append(sess)
        return sess

    persistent_pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_always_drop,
        close=lambda s: s.close(),
        max_size=2,
        name="test_persistent",
    )
    monkeypatch.setattr(nba_helpers_mod, "_HTTP_SESSION_POOL", persistent_pool)
    with pytest.raises(requests.exceptions.ProxyError):
        nba_helpers_mod._clob_get("/markets/0xabc")
    assert len(persistent_sessions) == 2
    assert sum(s.get_calls for s in persistent_sessions) == 2
    assert persistent_sessions[0].closed
    assert persistent_sessions[1].closed
    assert persistent_pool.idle_count == 0
    persistent_pool.close()

    # HTTP 500 and ReadTimeout must NEVER retry (exactly 1 attempt).
    http_err_sessions: list[_TrackingSession] = []
    http_err_pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=lambda: _register(
            http_err_sessions,
            _TrackingSession(lambda _u, **_kw: _FakeStreamResponse({}, status_code=500)),
        ),
        close=lambda s: s.close(),
        max_size=2,
        name="test_http_500",
    )
    monkeypatch.setattr(nba_helpers_mod, "_HTTP_SESSION_POOL", http_err_pool)
    with pytest.raises(OSError, match="HTTP 500"):
        nba_helpers_mod._clob_get("/markets/0xabc")
    assert len(http_err_sessions) == 1
    assert http_err_sessions[0].get_calls == 1
    http_err_pool.close()

    timeout_sessions: list[_TrackingSession] = []

    def _timeout_factory() -> _TrackingSession:
        def _raise_timeout(_u: str, **_kw: object) -> _FakeStreamResponse:
            raise requests.exceptions.ReadTimeout("timed out")

        return _register(timeout_sessions, _TrackingSession(_raise_timeout))

    timeout_pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_timeout_factory,
        close=lambda s: s.close(),
        max_size=2,
        name="test_timeout",
    )
    monkeypatch.setattr(nba_helpers_mod, "_HTTP_SESSION_POOL", timeout_pool)
    with pytest.raises(requests.exceptions.ReadTimeout):
        nba_helpers_mod._clob_get("/markets/0xabc")
    assert len(timeout_sessions) == 1
    assert timeout_sessions[0].get_calls == 1
    timeout_pool.close()


class _DropSecondRequestKeepAliveServer:
    """TCP server that answers request 1 with keep-alive, then drops request 2 on that socket."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port: int = self._sock.getsockname()[1]
        self.seen_requests: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        body = b'{"ok":true}'
        response = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            b"Connection: keep-alive\r\n"
            b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
        )
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(2.0)
                first = conn.recv(4096)
                if not first:
                    continue
                self.seen_requests.append(first.decode("ascii", errors="replace").splitlines()[0])
                conn.sendall(response)
                # Hold socket open until the client reuses it, then drop without replying.
                try:
                    second = conn.recv(4096)
                except OSError:
                    continue
                if second:
                    self.seen_requests.append(
                        second.decode("ascii", errors="replace").splitlines()[0]
                    )

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()


def test_pooled_http_get_recovers_real_closed_keepalive_socket_while_post_is_never_retried() -> (
    None
):
    server = _DropSecondRequestKeepAliveServer()
    pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
        factory=create_stateless_http_session,
        close=lambda s: s.close(),
        max_size=1,
        name="real_keepalive_test",
    )
    try:
        r1 = pooled_http_get(
            pool, PooledGetRequest(url=f"http://127.0.0.1:{server.port}/first", timeout=5.0)
        )
        assert r1.status_code == 200
        assert r1.json() == {"ok": True}

        r2 = pooled_http_get(
            pool, PooledGetRequest(url=f"http://127.0.0.1:{server.port}/second", timeout=5.0)
        )
        assert r2.status_code == 200
        assert r2.json() == {"ok": True}
        assert sum(1 for req in server.seen_requests if req.startswith("GET /second ")) == 2

        with create_stateless_http_session() as write_session:
            warm = write_session.get(f"http://127.0.0.1:{server.port}/warm-write", timeout=5.0)
            assert warm.status_code == 200
            with pytest.raises(requests.exceptions.ConnectionError):
                write_session.post(
                    f"http://127.0.0.1:{server.port}/order", json={"qty": 1}, timeout=5.0
                )
            assert sum(1 for req in server.seen_requests if req.startswith("POST /order ")) == 1
    finally:
        pool.close()
        server.close()


class _SingleResponseRawTcpServer:
    """Local TCP server that sends a fixed raw HTTP response and closes each connection."""

    def __init__(self, raw_response: bytes) -> None:
        self._raw_response = raw_response
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port: int = self._sock.getsockname()[1]
        self.seen_requests: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(2.0)
                data = conn.recv(4096)
                if not data:
                    continue
                self.seen_requests.append(data.decode("ascii", errors="replace").splitlines()[0])
                conn.sendall(self._raw_response)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()


@pytest.mark.parametrize(
    ("status_line", "label"),
    [
        (b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n", "407"),
        (b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n", "403"),
    ],
    ids=["connect_407", "connect_403"],
)
def test_pooled_http_get_never_retries_or_drains_on_proxy_connect_denial(
    status_line: bytes,
    label: str,
) -> None:
    proxy = _SingleResponseRawTcpServer(status_line)
    created: list[requests.Session] = []

    def _make_proxied_session() -> requests.Session:
        sess = create_stateless_http_session()
        sess.proxies = {"https": f"http://127.0.0.1:{proxy.port}"}
        created.append(sess)
        return sess

    pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
        factory=_make_proxied_session,
        close=lambda s: s.close(),
        max_size=2,
        name=f"test_proxy_{label}",
    )
    try:
        with pytest.raises(requests.exceptions.ProxyError):
            pooled_http_get(
                pool, PooledGetRequest(url="https://example.invalid/markets/test", timeout=5.0)
            )
        assert len(proxy.seen_requests) == 1
        assert proxy.seen_requests[0].startswith("CONNECT ")
        assert len(created) == 1
        assert pool.idle_count == 1
    finally:
        pool.close()
        proxy.close()


def test_pooled_http_get_never_retries_or_drains_on_http_500_chunked_mid_body_truncation() -> None:
    truncated_500 = (
        b"HTTP/1.1 500 Internal Server Error\r\nTransfer-Encoding: chunked\r\n\r\na\r\npart"
    )
    server = _SingleResponseRawTcpServer(truncated_500)
    created: list[requests.Session] = []

    def _make_session() -> requests.Session:
        sess = create_stateless_http_session()
        created.append(sess)
        return sess

    pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
        factory=_make_session,
        close=lambda s: s.close(),
        max_size=2,
        name="test_chunked_500",
    )
    try:
        with pytest.raises(requests.exceptions.ChunkedEncodingError):
            pooled_http_get(
                pool, PooledGetRequest(url=f"http://127.0.0.1:{server.port}/truncated", timeout=5.0)
            )
        assert len(server.seen_requests) == 1
        assert len(created) == 1
        assert pool.idle_count == 1
    finally:
        pool.close()
        server.close()


@pytest.mark.parametrize(
    "non_retryable_exc",
    [
        _proxy_wrapped_error(
            OSError("Tunnel connection failed: 407 Proxy Authentication Required")
        ),
        _proxy_wrapped_error(OSError("Tunnel connection failed: 403 Forbidden")),
        requests.exceptions.ProxyError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/markets/0xtest",
                reason=urllib3.exceptions.SSLError(ssl.SSLCertVerificationError("cert failed")),
            )
        ),
        _proxy_wrapped_error(socket.gaierror("dns lookup failed")),
        _proxy_wrapped_error(ConnectionRefusedError("refused")),
        _proxy_wrapped_error(OSError("generic proxy error")),
        requests.exceptions.SSLError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/markets/0xtest",
                reason=urllib3.exceptions.SSLError(ConnectionResetError("reset during tls")),
            )
        ),
    ],
    ids=[
        "proxy_407",
        "proxy_403",
        "proxy_ssl_cert",
        "proxy_gaierror",
        "proxy_conn_refused",
        "proxy_generic_oserror",
        "ssl_conn_reset",
    ],
)
def test_pooled_http_get_never_retries_or_drains_non_stale_proxy_or_ssl_errors(
    non_retryable_exc: Exception,
) -> None:
    sessions: list[_TrackingSession] = []

    def _factory() -> _TrackingSession:
        def _fail(_url: str, **_kw: object) -> _FakeStreamResponse:
            raise non_retryable_exc

        return _register(sessions, _TrackingSession(_fail))

    pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_factory,
        close=lambda s: s.close(),
        max_size=2,
        name="test_non_stale_no_drain",
    )
    try:
        with pytest.raises(type(non_retryable_exc)):
            pooled_http_get(
                cast(BoundedClientLeasePool[requests.Session], pool),
                PooledGetRequest(url="https://clob.polymarket.com/markets/0xabc", timeout=5.0),
            )
        assert len(sessions) == 1
        assert sessions[0].get_calls == 1
        assert not sessions[0].closed
        assert pool.idle_count == 1
    finally:
        pool.close()


def test_pooled_http_get_stream_discards_attempt_two_stale_session_without_third_attempt() -> None:
    sessions: list[_TrackingSession] = []

    def _factory() -> _TrackingSession:
        def _fail(_url: str, **_kw: object) -> _FakeStreamResponse:
            raise _proxy_remote_disconnected_error()

        return _register(sessions, _TrackingSession(_fail))

    pool: BoundedClientLeasePool[_TrackingSession] = BoundedClientLeasePool(
        factory=_factory,
        close=lambda s: s.close(),
        max_size=2,
        name="test_stream_persistent_stale",
    )
    try:
        with pytest.raises(requests.exceptions.ProxyError):
            with pooled_http_get_stream(
                cast(BoundedClientLeasePool[requests.Session], pool),
                PooledGetRequest(url="https://gamma-api.polymarket.com/events", timeout=5.0),
            ):
                pass
        assert len(sessions) == 2
        assert sum(s.get_calls for s in sessions) == 2
        assert sessions[0].closed and sessions[1].closed
        assert pool.idle_count == 0
    finally:
        pool.close()
