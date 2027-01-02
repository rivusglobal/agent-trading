"""Tests for PolymarketGameMarketPriceClient session pooling and batched slate refresh."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial

import pytest

from rivus.adapters.polymarket.game_markets import game_market_trade_tape as tape_mod
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get_pairs
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import GameMarketFeedSeams
from rivus.adapters.polymarket.game_markets.game_market_trade_tape import fetch_game_trades
from rivus.adapters.polymarket.market_data import game_market_price_client as price_mod
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.game_market_price_client import (
    PolymarketGameMarketPriceClient,
    _PendingFutureGame,
)
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.data.constant import TAKER_BUY
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
    LIVE_SLATE_FUTURE_RECHECK_SECONDS,
    LIVE_TRADE_FETCH_MAX_WORKERS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.feed_types import GameMarketFeedState
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.types import LiveGame, MoneylineTokens

_UTC = timezone.utc


def _live_game(idx: int, kickoff: datetime) -> LiveGame:
    slug = f"cbb-away{idx}-home{idx}-2026-03-19"
    token_base = f"{idx + 1}"
    return LiveGame(
        slug=slug,
        instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
        tokens=MoneylineTokens(
            condition_id="0x" + f"{idx + 1:064x}",
            yes_token_id=(token_base * 20)[:20],
            no_token_id=(token_base * 21)[:21],
            home_label=f"Home{idx} Wildcats",
            away_label=f"Away{idx} Eagles",
        ),
        kickoff=kickoff,
        tick_size=Decimal("0.01"),
        neg_risk=False,
        closed=False,
        gamma_market_row={},
    )


def _sample_trade(game: LiveGame, ts: datetime, seq: int) -> PolymarketTrade:
    tx_hash = f"0x{seq:064x}"
    return PolymarketTrade(
        condition_id=game.tokens.condition_id,
        asset_id=game.tokens.yes_token_id,
        timestamp=ts,
        price=Decimal("0.55"),
        size=Decimal("10"),
        side=TAKER_BUY,
        transaction_hash=tx_hash,
        proxy_wallet="0x" + "a" * 40,
        stable_identity=f"{tx_hash}:{game.tokens.yes_token_id}:{seq}",
    )


@dataclass(frozen=True)
class _CbbSpec:
    slug: str
    espn_id: str
    home: str
    away: str
    kickoff: datetime
    digit: str


def _cbb_gamma_event(
    spec: _CbbSpec,
    *,
    kickoff: datetime | None = None,
    closed: bool = False,
) -> dict[str, JsonValue]:
    start = spec.kickoff if kickoff is None else kickoff
    return {
        "id": spec.slug,
        "slug": spec.slug,
        "endDate": (start + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closed": closed,
        "teams": [
            {"name": spec.away, "ordering": "away"},
            {"name": spec.home, "ordering": "home"},
        ],
        "markets": [
            {
                "slug": spec.slug,
                "sportsMarketType": "moneyline",
                "question": spec.slug,
                "outcomes": json.dumps([spec.away, spec.home]),
                "clobTokenIds": json.dumps([spec.digit * 20, spec.digit * 21]),
                "conditionId": "0x" + spec.digit * 64,
                "gameStartTime": start.strftime("%Y-%m-%d %H:%M:%S+00"),
                "closed": closed,
                "negRisk": False,
                "orderPriceMinTickSize": 0.01,
            }
        ],
    }


def _espn_event(
    spec: _CbbSpec,
    *,
    kickoff: datetime | None = None,
    state: str = "pre",
) -> dict[str, JsonValue]:
    start = spec.kickoff if kickoff is None else kickoff
    return {
        "id": spec.espn_id,
        "date": start.strftime("%Y-%m-%dT%H:%MZ"),
        "status": {"type": {"state": state, "completed": state == "post"}},
        "competitions": [
            {
                "date": start.strftime("%Y-%m-%dT%H:%MZ"),
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {
                            "location": spec.home.split()[0],
                            "displayName": spec.home,
                            "shortDisplayName": spec.home.split()[0],
                        },
                    },
                    {
                        "homeAway": "away",
                        "team": {
                            "location": spec.away.split()[0],
                            "displayName": spec.away,
                            "shortDisplayName": spec.away.split()[0],
                        },
                    },
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# fetch_game_trades default 3-argument call & client lifecycle ownership
# ---------------------------------------------------------------------------


def test_fetch_game_trades_closes_only_client_it_creates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    game = _live_game(1, kickoff)
    expected_trade = _sample_trade(game, kickoff, 1)
    created: list[_FakeDataClient] = []

    class _FakeDataClient(PolymarketDataClient):
        def __init__(self) -> None:
            super().__init__()
            self.connects = 0
            self.disconnects = 0
            self.calls = 0
            self.fail = False
            created.append(self)

        async def connect(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.connects += 1

        async def disconnect(self) -> None:
            self.disconnects += 1

        async def get_trades_combined(
            self,
            condition_id: str,
            yes_token_id: str,
            no_token_id: str,
            start_ts: int,
            end_ts: int,
        ) -> list[PolymarketTrade]:
            del condition_id, yes_token_id, no_token_id, start_ts, end_ts
            self.calls += 1
            if self.fail:
                raise OSError("boom")
            return [expected_trade]

    monkeypatch.setattr(tape_mod, "PolymarketDataClient", _FakeDataClient)

    # 1. Default 3-arg call creates, connects, and disconnects its own client.
    trades = fetch_game_trades(game, 100, 200)
    assert trades == [expected_trade]
    assert len(created) == 1
    assert (created[0].connects, created[0].calls, created[0].disconnects) == (1, 1, 1)

    # 2. Caller-supplied client is reused without connect/disconnect on success or error.
    shared = _FakeDataClient()
    created.clear()
    trades_shared = fetch_game_trades(game, 100, 200, client=shared)
    assert trades_shared == [expected_trade]
    assert created == []
    assert (shared.connects, shared.calls, shared.disconnects) == (0, 1, 0)

    shared.fail = True
    with pytest.raises(OSError, match="boom"):
        fetch_game_trades(game, 100, 200, client=shared)
    assert (shared.connects, shared.calls, shared.disconnects) == (0, 2, 0)


def test_fetch_token_trades_and_trade_event_contracts() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    game = _live_game(1, kickoff)
    expected_trade = _sample_trade(game, kickoff, 1)
    created: list[_FactoryClient] = []

    class _FactoryClient(PolymarketDataClient):
        def __init__(self) -> None:
            super().__init__()
            self.lifecycle: list[str] = []
            created.append(self)

        async def connect(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.lifecycle.append("connect")

        async def disconnect(self) -> None:
            self.lifecycle.append("disconnect")

        async def get_trades_combined(
            self,
            condition_id: str,
            yes_token_id: str,
            no_token_id: str,
            start_ts: int,
            end_ts: int,
        ) -> list[PolymarketTrade]:
            assert (condition_id, yes_token_id, no_token_id, start_ts, end_ts) == (
                "cond",
                "yes",
                "no",
                10,
                20,
            )
            self.lifecycle.append("fetch")
            return [expected_trade]

    for invalid_tokens in (
        tape_mod.MarketTokenIds(None, "yes", "no", label="game g1"),
        tape_mod.MarketTokenIds("", "yes", "no", label="game g1"),
        tape_mod.MarketTokenIds("   ", "yes", "no", label="game g1"),
        tape_mod.MarketTokenIds("cond", None, "no", label="game g1"),
        tape_mod.MarketTokenIds("cond", "", "no", label="game g1"),
        tape_mod.MarketTokenIds("cond", "   ", "no", label="game g1"),
        tape_mod.MarketTokenIds("cond", "yes", None, label="game g1"),
        tape_mod.MarketTokenIds("cond", "yes", "", label="game g1"),
        tape_mod.MarketTokenIds("cond", "yes", "   ", label="game g1"),
    ):
        with pytest.raises(ValueError, match="game g1 has no resolved tokens"):
            tape_mod.fetch_token_trades(
                invalid_tokens,
                10,
                20,
                client_factory=_FactoryClient,
            )
    assert created == []

    trades = tape_mod.fetch_token_trades(
        tape_mod.MarketTokenIds("cond", "yes", "no", label="game g1"),
        10,
        20,
        client_factory=_FactoryClient,
    )
    assert trades == [expected_trade]
    assert len(created) == 1
    assert created[0].lifecycle == ["connect", "fetch", "disconnect"]

    default_event = tape_mod.game_trade_event(game, expected_trade, 7)
    custom_event = tape_mod.game_trade_event(
        game, expected_trade, 7, provider="polymarket_nba_price"
    )
    assert default_event.provider == tape_mod.GAME_MARKET_PRICE_PROVIDER
    assert custom_event.provider == "polymarket_nba_price"
    assert custom_event.instrument_id == game.instrument_id
    assert custom_event.payload == default_event.payload
    assert custom_event.event_id == default_event.event_id


# ---------------------------------------------------------------------------
# Pooled PolymarketDataClient reuse + bounded concurrent polling
# ---------------------------------------------------------------------------


def test_stream_events_reuses_bounded_clients_concurrently_and_closes_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    num_games = 2 * LIVE_TRADE_FETCH_MAX_WORKERS
    sweeps_to_run = 3

    class _TrackingDataClient:
        lock = threading.Lock()
        connects = 0
        disconnects = 0
        calls = 0
        global_in_flight = 0
        global_peak = 0
        first_sweep_barrier = threading.Barrier(LIVE_TRADE_FETCH_MAX_WORKERS, timeout=3)
        barrier_enabled = True

        def __init__(self) -> None:
            self._instance_lock = threading.Lock()
            self.in_flight = 0
            self.peak_per_instance = 0

        async def connect(self) -> None:
            with self.lock:
                _TrackingDataClient.connects += 1

        async def disconnect(self) -> None:
            with self.lock:
                _TrackingDataClient.disconnects += 1

        async def get_trades_combined(
            self,
            *,
            condition_id: str,
            yes_token_id: str,
            no_token_id: str,
            start_ts: int,
            end_ts: int,
        ) -> list[PolymarketTrade]:
            del no_token_id, start_ts, end_ts
            with self._instance_lock:
                self.in_flight += 1
                self.peak_per_instance = max(self.peak_per_instance, self.in_flight)
            with self.lock:
                _TrackingDataClient.calls += 1
                _TrackingDataClient.global_in_flight += 1
                _TrackingDataClient.global_peak = max(
                    _TrackingDataClient.global_peak,
                    _TrackingDataClient.global_in_flight,
                )
                use_barrier = _TrackingDataClient.barrier_enabled
            try:
                if use_barrier:
                    try:
                        self.first_sweep_barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                    threading.Event().wait(0.02)
                return [
                    PolymarketTrade(
                        condition_id=condition_id,
                        asset_id=yes_token_id,
                        timestamp=kickoff,
                        price=Decimal("0.60"),
                        size=Decimal("5"),
                        side=TAKER_BUY,
                        transaction_hash=condition_id,
                        proxy_wallet="0x" + "b" * 40,
                        stable_identity=f"{condition_id}:{yes_token_id}",
                    )
                ]
            finally:
                with self.lock:
                    _TrackingDataClient.global_in_flight -= 1
                with self._instance_lock:
                    self.in_flight -= 1

    instances: list[_TrackingDataClient] = []

    def _make_client() -> _TrackingDataClient:
        inst = _TrackingDataClient()
        instances.append(inst)
        return inst

    monkeypatch.setattr(price_mod, "PolymarketDataClient", _make_client)

    sweep_count = [0]

    def fake_sleep(_seconds: float) -> None:
        sweep_count[0] += 1
        _TrackingDataClient.barrier_enabled = False
        if sweep_count[0] >= sweeps_to_run:
            feed.disconnect()

    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=15.0,
        seams=GameMarketFeedSeams(
            now=lambda: kickoff + timedelta(minutes=1),
            sleep=fake_sleep,
        ),
    )
    assert feed._get_json_pairs is bounded_json_get_pairs
    feed.connect([])
    monkeypatch.setattr(feed, "_refresh_slate", lambda: None)

    def _static_reread(target: LiveGame, _get: price_mod.JsonGet) -> LiveGame:
        return target

    for idx in range(num_games):
        game = _live_game(idx, kickoff)
        feed._games[game.instrument_id] = GameMarketFeedState(
            reread=partial(_static_reread, game),
            game=game,
        )

    events = list(feed.stream_events())

    # 1. Every game polled each sweep, deduplicated to one TRADE per game in deterministic order.
    assert _TrackingDataClient.calls == sweeps_to_run * num_games
    assert [e.instrument_id for e in events] == [
        _live_game(idx, kickoff).instrument_id for idx in range(num_games)
    ]

    # 2. Client creation bounded by LIVE_TRADE_FETCH_MAX_WORKERS (never num_games * sweeps).
    assert 1 <= _TrackingDataClient.connects <= LIVE_TRADE_FETCH_MAX_WORKERS
    assert _TrackingDataClient.global_peak == LIVE_TRADE_FETCH_MAX_WORKERS

    # 3. No single PolymarketDataClient / requests.Session is ever shared concurrently.
    assert all(inst.peak_per_instance == 1 for inst in instances)

    # 4. disconnect() closed every pooled client and refuses new leases afterwards.
    assert _TrackingDataClient.disconnects == _TrackingDataClient.connects
    with pytest.raises(RuntimeError, match="not connected"):
        with feed._borrow_data_client():
            pass
    assert _TrackingDataClient.connects == _TrackingDataClient.disconnects


# ---------------------------------------------------------------------------
# _refresh_slate: future-kickoff cache, ESPN early-live bypass, TTL, & closing
# ---------------------------------------------------------------------------


@dataclass
class _CbbRouterState:
    specs: Mapping[str, _CbbSpec]
    closed_slugs: set[str]
    fail_slugs: set[str]
    espn_states: dict[str, str]
    kickoff_overrides: dict[str, datetime]
    slug_fetches: list[str]


def _make_cbb_router(state: _CbbRouterState) -> price_mod.JsonGet:
    def _event_for(slug: str) -> dict[str, JsonValue]:
        spec = state.specs[slug]
        return _cbb_gamma_event(
            spec,
            kickoff=state.kickoff_overrides.get(slug),
            closed=slug in state.closed_slugs,
        )

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "tags": "100", "series": "10470"}]
        if url.endswith("/events"):
            if "slug" in params:
                slug = params["slug"]
                state.slug_fetches.append(slug)
                if slug in state.fail_slugs:
                    raise GameMarketFetchError("transient", check="transient")
                return [_event_for(slug)]
            if int(params.get("offset", "0")) > 0:
                return []
            return [_event_for(slug) for slug in state.specs]
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20260319":
                return {
                    "events": [
                        _espn_event(
                            spec,
                            kickoff=state.kickoff_overrides.get(slug),
                            state=state.espn_states[spec.espn_id],
                        )
                        for slug, spec in state.specs.items()
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected url {url}")

    return get_json


def test_refresh_slate_caches_unchanged_future_kickoffs_and_refreshes_on_window_live_or_ttl() -> (
    None
):
    now_box = [datetime(2026, 3, 19, 12, 0, tzinfo=_UTC)]
    specs = {
        s.slug: s
        for s in (
            _CbbSpec(
                "cbb-act-uconn-2026-03-19",
                "1001",
                "UConn Huskies",
                "Act Eagles",
                datetime(2026, 3, 19, 14, 0, tzinfo=_UTC),
                "1",
            ),
            _CbbSpec(
                "cbb-flive-duke-2026-03-19",
                "1002",
                "Duke Blue Devils",
                "Flive Owls",
                datetime(2026, 3, 19, 20, 0, tzinfo=_UTC),
                "2",
            ),
            _CbbSpec(
                "cbb-fwin-unc-2026-03-19",
                "1003",
                "North Carolina Tar Heels",
                "Fwin Bears",
                datetime(2026, 3, 19, 15, 10, tzinfo=_UTC),
                "3",
            ),
            _CbbSpec(
                "cbb-ffar-kansas-2026-03-19",
                "1004",
                "Kansas Jayhawks",
                "Ffar Lions",
                datetime(2026, 3, 19, 22, 0, tzinfo=_UTC),
                "4",
            ),
        )
    }
    router_state = _CbbRouterState(
        specs=specs,
        closed_slugs=set(),
        fail_slugs=set(),
        espn_states={spec.espn_id: "pre" for spec in specs.values()},
        kickoff_overrides={},
        slug_fetches=[],
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=GameMarketFeedSeams(
            get_json=_make_cbb_router(router_state),
            fetch_tape=lambda *_a, **_k: [],
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )
    feed.connect([])

    # Refresh 1 (12:00): reads all 4 once, admits active, caches 3 future games, skips duplicate
    # reread of just-admitted active game in the same cycle.
    feed._refresh_slate()
    assert sorted(router_state.slug_fetches) == sorted(specs)
    assert [g.slug for g in feed.tracked_games()] == ["cbb-act-uconn-2026-03-19"]

    # Refresh 2 (12:01): unchanged future games are NOT re-fetched; only active game is re-read.
    router_state.slug_fetches.clear()
    now_box[0] = datetime(2026, 3, 19, 12, 1, tzinfo=_UTC)
    feed._refresh_slate()
    assert router_state.slug_fetches == ["cbb-act-uconn-2026-03-19"]

    # Refresh 3 (12:02): ESPN flips future_live to "in" and kickoff moved up -> bypasses cache!
    router_state.slug_fetches.clear()
    router_state.espn_states["1002"] = "in"
    router_state.kickoff_overrides["cbb-flive-duke-2026-03-19"] = datetime(
        2026, 3, 19, 12, 0, tzinfo=_UTC
    )
    now_box[0] = datetime(2026, 3, 19, 12, 2, tzinfo=_UTC)
    feed._refresh_slate()
    assert sorted(router_state.slug_fetches) == [
        "cbb-act-uconn-2026-03-19",
        "cbb-flive-duke-2026-03-19",
    ]
    assert [g.slug for g in feed.tracked_games()] == [
        "cbb-act-uconn-2026-03-19",
        "cbb-flive-duke-2026-03-19",
    ]

    # Refresh 4 (12:10): future_window hits kickoff - 3h -> admitted; future_far still cached.
    router_state.slug_fetches.clear()
    now_box[0] = datetime(2026, 3, 19, 12, 10, tzinfo=_UTC)
    feed._refresh_slate()
    assert "cbb-fwin-unc-2026-03-19" in router_state.slug_fetches
    assert "cbb-ffar-kansas-2026-03-19" not in router_state.slug_fetches
    assert "cbb-fwin-unc-2026-03-19" in [g.slug for g in feed.tracked_games()]

    # Refresh 5 (12:00 + TTL): future_far rechecked on TTL expiry; failing read keeps active game.
    router_state.slug_fetches.clear()
    router_state.fail_slugs.add("cbb-act-uconn-2026-03-19")
    now_box[0] = datetime(2026, 3, 19, 12, 0, tzinfo=_UTC) + timedelta(
        seconds=LIVE_SLATE_FUTURE_RECHECK_SECONDS
    )
    feed._refresh_slate()
    assert "cbb-ffar-kansas-2026-03-19" in router_state.slug_fetches
    assert "cbb-act-uconn-2026-03-19" in [g.slug for g in feed.tracked_games()]

    # Refresh 6: active game closes -> retired cleanly.
    router_state.fail_slugs.clear()
    router_state.closed_slugs.add("cbb-act-uconn-2026-03-19")
    now_box[0] += timedelta(seconds=60)
    feed._refresh_slate()
    assert "cbb-act-uconn-2026-03-19" not in [g.slug for g in feed.tracked_games()]


# ---------------------------------------------------------------------------
# _refresh_slate: batched Gamma /events reads & body_size bisection
# ---------------------------------------------------------------------------


def test_refresh_slate_batches_gamma_events_and_bisects_on_body_size() -> None:
    kickoff = datetime(2026, 3, 19, 14, 0, tzinfo=_UTC)
    now_box = [datetime(2026, 3, 19, 12, 0, tzinfo=_UTC)]
    total_games = GAMMA_EVENTS_SLUG_BATCH_SIZE + 5

    games_spec = [
        _CbbSpec(
            f"cbb-away{i:02d}-home{i:02d}-2026-03-19",
            f"40100{i:04d}",
            f"HomeTeam{i:02d} Wildcats",
            f"AwayTeam{i:02d} Eagles",
            kickoff,
            str((i % 9) + 1),
        )
        for i in range(total_games)
    ]
    events_map = {spec.slug: _cbb_gamma_event(spec) for spec in games_spec}
    single_slug_calls: list[str] = []
    batch_sizes: list[int] = []
    bisect_once = [False]

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "tags": "100", "series": "10470"}]
        if url.endswith("/events"):
            if "slug" in params:
                single_slug_calls.append(params["slug"])
                return [events_map[params["slug"]]]
            if int(params.get("offset", "0")) > 0:
                return []
            return list(events_map.values())
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20260319":
                return {"events": [_espn_event(spec) for spec in games_spec]}
            return {"events": []}
        raise AssertionError(f"unexpected url {url}")

    def get_json_pairs(
        url: str, params: Sequence[tuple[str, str]]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        assert url.endswith("/events")
        slugs = [val for key, val in params if key == "slug"]
        batch_sizes.append(len(slugs))
        if bisect_once[0] and len(slugs) > 10:
            bisect_once[0] = False
            raise GameMarketFetchError("too large", check="body_size")
        return [events_map[s] for s in slugs if s in events_map]

    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=GameMarketFeedSeams(
            get_json=get_json,
            get_json_pairs=get_json_pairs,
            fetch_tape=lambda *_a, **_k: [],
            now=lambda: now_box[0],
            sleep=lambda _s: None,
        ),
    )
    feed.connect([])

    # Refresh 1: 25 new games fetched in 2 batches (20 + 5), 0 single-slug calls.
    feed._refresh_slate()
    assert single_slug_calls == []
    assert batch_sizes == [GAMMA_EVENTS_SLUG_BATCH_SIZE, 5]
    assert len(feed.tracked_games()) == total_games

    # Refresh 2: 25 tracked games re-read in _retire_closed; simulate body_size on the first 20-slug
    # batch and verify it bisects cleanly into 10 + 10 without dropping any game.
    batch_sizes.clear()
    bisect_once[0] = True
    now_box[0] += timedelta(seconds=60)
    feed._refresh_slate()
    assert single_slug_calls == []
    assert batch_sizes == [GAMMA_EVENTS_SLUG_BATCH_SIZE, 10, 10, 5]
    assert len(feed.tracked_games()) == total_games

    # Refresh 3: close one game and omit another from Gamma response -> closed game retires,
    # omitted game is treated as unreadable and stays tracked (never falsely retired).
    closed_spec = games_spec[0]
    missing_slug = games_spec[1].slug
    events_map[closed_spec.slug] = _cbb_gamma_event(closed_spec, closed=True)
    events_map.pop(missing_slug)
    now_box[0] += timedelta(seconds=60)
    feed._refresh_slate()
    tracked_slugs = {g.slug for g in feed.tracked_games()}
    assert closed_spec.slug not in tracked_slugs
    assert missing_slug in tracked_slugs
    assert len(tracked_slugs) == total_games - 1


# ---------------------------------------------------------------------------
# disconnect() running-loop safety, non-deadlocking connect, & pool return cap
# ---------------------------------------------------------------------------


def test_disconnect_succeeds_from_running_event_loop_and_isolates_client_errors() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    disconnected: list[str] = []

    class _PoolClient(PolymarketDataClient):
        def __init__(self, label: str, *, fail_disconnect: bool = False) -> None:
            super().__init__()
            self._label = label
            self._fail_disconnect = fail_disconnect

        async def disconnect(self) -> None:
            disconnected.append(self._label)
            if self._fail_disconnect:
                raise OSError(f"{self._label} close failed")

    feed = PolymarketGameMarketPriceClient(leagues=(league_spec("cbb"),), poll_interval_s=0.0)
    feed.connect([])
    game = _live_game(0, kickoff)
    feed._games[game.instrument_id] = GameMarketFeedState(reread=lambda _g: game, game=game)
    feed._pending_kickoffs["polymarket_sports:cbb-future-2026-03-19"] = _PendingFutureGame(
        kickoff=kickoff + timedelta(hours=6),
        recheck_at=kickoff + timedelta(hours=1),
    )
    feed._idle_data_clients.extend(
        [_PoolClient("failing", fail_disconnect=True), _PoolClient("healthy")]
    )

    async def _invoke_disconnect_while_loop_running() -> None:
        feed.disconnect()

    asyncio.run(_invoke_disconnect_while_loop_running())

    assert disconnected == ["failing", "healthy"]
    assert not feed.is_connected
    assert feed._idle_data_clients == []
    assert feed._games == {}
    assert feed._tracked_meta == {}
    assert feed._pending_kickoffs == {}


def test_borrow_lock_free_connect_single_game_off_main_thread_and_pool_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    events_log: list[str] = []
    fetch_threads: list[int] = []
    trigger_reentrant_disconnect = [True]

    class _LifecycleClient(PolymarketDataClient):
        async def connect(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            events_log.append("connect")
            if trigger_reentrant_disconnect[0]:
                trigger_reentrant_disconnect[0] = False
                # Simulates a signal handler invoking disconnect() on the same thread during
                # connect(); would self-deadlock if _data_clients_lock were held here.
                feed.disconnect()

        async def disconnect(self) -> None:
            events_log.append("disconnect")

        async def get_trades_combined(
            self,
            condition_id: str,
            yes_token_id: str,
            no_token_id: str,
            start_ts: int,
            end_ts: int,
        ) -> list[PolymarketTrade]:
            del condition_id, yes_token_id, no_token_id, start_ts, end_ts
            fetch_threads.append(threading.get_ident())
            return []

    monkeypatch.setattr(price_mod, "PolymarketDataClient", _LifecycleClient)

    feed = PolymarketGameMarketPriceClient(leagues=(league_spec("cbb"),), poll_interval_s=0.0)
    feed.connect([])

    # 1. Re-entrant disconnect() during connect() neither deadlocks nor leaks the stale client.
    with pytest.raises(RuntimeError, match="not connected"):
        with feed._borrow_data_client():
            pass
    assert events_log == ["connect", "disconnect"]
    assert feed._idle_data_clients == []

    # 2. Single-game _fetch_tapes() still executes on a worker thread, not the caller thread.
    events_log.clear()
    feed.connect([])
    game = _live_game(0, kickoff)
    state = GameMarketFeedState(reread=lambda _g: game, game=game)
    outcomes = feed._fetch_tapes([state], kickoff)
    assert len(outcomes) == 1
    assert outcomes[0][1].error is None
    assert fetch_threads and fetch_threads[0] != threading.get_ident()

    # 3. Returning more concurrent leases than LIVE_TRADE_FETCH_MAX_WORKERS caps the idle pool.
    events_log.clear()
    excess = 2
    with ExitStack() as stack:
        for _ in range(LIVE_TRADE_FETCH_MAX_WORKERS + excess):
            stack.enter_context(feed._borrow_data_client())
    assert len(feed._idle_data_clients) == LIVE_TRADE_FETCH_MAX_WORKERS
    assert events_log.count("disconnect") == excess

    feed.disconnect()
    assert feed._idle_data_clients == []
    assert events_log.count("disconnect") == LIVE_TRADE_FETCH_MAX_WORKERS + excess
