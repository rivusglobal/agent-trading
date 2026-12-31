"""Unit and integration tests for league-neutral game_market live execution plumbing."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.descriptor import POLYMARKET_DESCRIPTOR, POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import GameMarketFeedSeams
from rivus.adapters.polymarket.game_markets.open_game_market_spec import open_game_market_spec
from rivus.adapters.polymarket.market_data import live_components as live_components_mod
from rivus.adapters.polymarket.market_data.game_market_price_client import (
    PolymarketGameMarketPriceClient,
)
from rivus.adapters.polymarket.market_data.live_components import _PolymarketLiveHooks
from rivus.adapters.polymarket.run_services import is_held_game, open_game_spec
from rivus.adapters.polymarket.trading import exchange_adapter as adapter_mod
from rivus.adapters.polymarket.trading import funder_lease as funder_lease_mod
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data import paths as market_data_paths
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.feed_types import GameMarketFeedState
from rivus.core.prediction_markets.game_market.league_table import (
    league_spec,
    venue_only_league_spec,
)
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame
from rivus.core.prediction_markets.game_market.types import LiveGame, MoneylineTokens
from rivus.core.prediction_markets.instrument_convention import (
    UnsupportedInstrumentVenueError,
    reject_live_unsupported_instruments,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue import reconciliation as venue_reconciliation
from rivus.core.trading.realtime.instrument_activation import InstrumentActivation
from rivus.core.trading.realtime.live_runner import LiveRunner

_UTC = timezone.utc
_FUNDER = "0x" + "1" * 40


@dataclass(frozen=True)
class _LiveGameCase:
    league_code: str
    venue_only: bool
    slug: str
    digit: str
    frequency: str


def _priceable_gamma_row(
    slug: str,
    condition_id: str,
    outcomes: list[str],
    token_ids: list[str],
    kickoff: datetime,
) -> dict[str, JsonValue]:
    return {
        "slug": slug,
        "sportsMarketType": "moneyline",
        "question": slug,
        "outcomes": json.dumps(outcomes),
        "clobTokenIds": json.dumps(token_ids),
        "conditionId": condition_id,
        "gameStartTime": kickoff.strftime("%Y-%m-%d %H:%M:%S+00"),
        "closed": False,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
        "feesEnabled": True,
        "feeType": "sports_fees_v2",
        "feeSchedule": {
            "rate": 0.05,
            "exponent": 1,
            "takerOnly": True,
            "rebateRate": 0,
        },
    }


def _live_game_record(
    slug: str,
    *,
    kickoff: datetime,
    digit: str,
    closed: bool = False,
) -> LiveGame:
    condition_id = "0x" + digit * 64
    yes_token = digit * 20
    no_token = digit * 21
    home_label = "Home Team"
    away_label = "Away Team"
    row = _priceable_gamma_row(
        slug,
        condition_id,
        [home_label, away_label],
        [yes_token, no_token],
        kickoff,
    )
    row["closed"] = closed
    return LiveGame(
        slug=slug,
        instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
        tokens=MoneylineTokens(
            condition_id=condition_id,
            yes_token_id=yes_token,
            no_token_id=no_token,
            home_label=home_label,
            away_label=away_label,
        ),
        kickoff=kickoff,
        tick_size=Decimal("0.01"),
        neg_risk=False,
        closed=closed,
        gamma_market_row=row,
    )


def _feed_state(game: LiveGame, *, reread_closed: bool = True) -> GameMarketFeedState:
    closed_copy = LiveGame(
        slug=game.slug,
        instrument_id=game.instrument_id,
        tokens=game.tokens,
        kickoff=game.kickoff,
        tick_size=game.tick_size,
        neg_risk=game.neg_risk,
        closed=reread_closed,
        gamma_market_row=game.gamma_market_row,
    )
    return GameMarketFeedState(reread=lambda _get: closed_copy, game=game)


def _tracked_meta(game: LiveGame, league_code: str, *, venue_only: bool = False) -> TrackedLiveGame:
    spec = venue_only_league_spec(league_code) if venue_only else league_spec(league_code)
    return TrackedLiveGame(
        instrument_id=game.instrument_id,
        slug=game.slug,
        league=spec,
        kickoff_utc=game.kickoff,
        provider_event_id=None if venue_only else "401000001",
        home_name=game.tokens.home_label,
        away_name=game.tokens.away_label,
    )


class _StubRunner:
    def __init__(self, data_client: PolymarketGameMarketPriceClient) -> None:
        self._resolved_contract_specs: dict[str, object] = {}
        self._data_client = data_client


class _StubLease:
    def __init__(self, funder: str, owner: str) -> None:
        self.funder = funder
        self.funder_tail = funder[-4:]
        self.owner = owner
        self.released = False

    def acquire(self) -> None:
        return None

    def release(self) -> None:
        self.released = True


class _StubExchangeAdapter:
    def __init__(self, **kwargs: object) -> None:
        self.contract_specs_fn = kwargs["contract_specs"]
        self.fee_rates = kwargs["fee_rates"]
        self.reconciled: list[str] = []
        self.startup_reconciled = False

    def reconcile_at_startup(self, _engine: object) -> None:
        self.startup_reconciled = True

    def reconcile_registered_instrument(self, _engine: object, instrument_id: str) -> bool:
        self.reconciled.append(instrument_id)
        return True

    def poll_holdings_drift(self) -> None:
        return None


def _base_live_game_market_config(
    prediction_universes: list[dict[str, object]],
    *,
    mode: str = "live",
    frequency: str = "1m",
    extra: Mapping[str, object] | None = None,
) -> RivusConfig:
    raw: dict[str, object] = {
        "mode": mode,
        "exchange": "polymarket",
        "instruments": [],
        "prediction_universes": prediction_universes,
        "bar_frequencies": [frequency],
        "primary_frequency": frequency,
        "strategy_name": "test_game_market_strategy",
        "initial_capital": 1000.0,
    }
    if extra:
        raw.update(extra)
    return RivusConfig.from_dict(raw)


def test_game_market_price_client_discovers_matches_only_sports_prefix() -> None:
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"), league_spec("nba")),
        polymarket_only_leagues=(venue_only_league_spec("atp"), venue_only_league_spec("wta")),
        poll_interval_s=0.0,
    )

    assert feed.discovers("polymarket_sports:cbb-away-home-2026-03-19") is True
    assert feed.discovers("polymarket_sports:nba-bos-lal-2026-03-19") is True
    assert feed.discovers("polymarket_sports:atp-sinner-alcaraz-2026-03-19") is True
    assert feed.discovers("polymarket_sports:wta-swiatek-sabalenka-2026-03-19") is True
    assert feed.discovers("polymarket_nba:nba-bos-lal-2026-03-19") is False
    assert feed.discovers("polymarket:event:btc-above-100k") is False
    assert feed.discovers("okx_perp:BTC-USDT-SWAP") is False


def test_retire_listeners_fire_once_on_retire_closed_and_admit_and_survive_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(hours=1)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=seams,
    )

    observed_after_failure: list[tuple[str, bool]] = []

    def _failing_listener(_inst: str) -> None:
        raise RuntimeError("listener boom")

    def _observing_listener(inst: str) -> None:
        # Calling back into client methods must not deadlock (invoked outside _games_lock).
        observed_after_failure.append((inst, feed.discovered_market(inst) is None))

    feed.add_market_retire_listener(_failing_listener)
    feed.add_market_retire_listener(_observing_listener)

    open_game = _live_game_record("cbb-duke-unc-2026-03-19", kickoff=kickoff, digit="a")
    feed._admit(_feed_state(open_game, reread_closed=True), _tracked_meta(open_game, "cbb"), now)
    assert feed.discovered_market(open_game.instrument_id) is not None

    with caplog.at_level(logging.ERROR):
        feed._retire_closed(now)

    assert feed.discovered_market(open_game.instrument_id) is None
    assert observed_after_failure == [(open_game.instrument_id, True)]
    assert any(rec.message == "game_market_retire_listener_failed" for rec in caplog.records)

    # Already-closed game admitted during refresh also fires listeners once, never twice.
    closed_game = _live_game_record(
        "cbb-kan-hou-2026-03-19", kickoff=kickoff, digit="b", closed=True
    )
    feed._admit(_feed_state(closed_game), _tracked_meta(closed_game, "cbb"), now)
    feed._admit(_feed_state(closed_game), _tracked_meta(closed_game, "cbb"), now)
    assert observed_after_failure == [
        (open_game.instrument_id, True),
        (closed_game.instrument_id, True),
    ]


@pytest.mark.parametrize(
    "case",
    [
        _LiveGameCase("cbb", False, "cbb-duke-unc-2026-03-19", "1", "1m"),
        _LiveGameCase("nba", False, "nba-bos-lal-2026-03-19", "2", "15s"),
        _LiveGameCase("atp", True, "atp-sinner-alcaraz-2026-03-19", "3", "1m"),
        _LiveGameCase("wta", True, "wta-swiatek-sabalenka-2026-03-19", "4", "1m"),
    ],
)
def test_polymarket_live_hooks_registers_prices_reconciles_and_retires_game_market(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _LiveGameCase,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(market_data_paths, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(live_components_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(
        live_components_mod,
        "adopted_polymarket_funder_lease",
        lambda funder: _StubLease(funder, "test-owner"),
    )
    monkeypatch.setattr(live_components_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)
    monkeypatch.setattr(funder_lease_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(adapter_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)

    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(minutes=30)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=() if case.venue_only else (league_spec(case.league_code),),
        polymarket_only_leagues=(
            (venue_only_league_spec(case.league_code),) if case.venue_only else ()
        ),
        poll_interval_s=0.0,
        seams=seams,
    )
    cfg = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": case.league_code}],
        frequency=case.frequency,
    )
    runner = _StubRunner(feed)
    hooks = _PolymarketLiveHooks(
        cfg,
        cast(LiveRunner, runner),
        coordination_backend=lambda _pk: None,
    )
    assert hooks._discovers_markets is True

    engine = cast(TradingEngine, object())
    hooks.startup(engine)
    stub_adapter = cast(_StubExchangeAdapter, hooks.adapter)
    assert stub_adapter.startup_reconciled is False

    game = _live_game_record(case.slug, kickoff=kickoff, digit=case.digit)
    inst = game.instrument_id

    # Before the feed admits the game, registration must defer (never pass as a reference feed).
    assert hooks.register(inst) is InstrumentActivation.DEFERRED
    assert stub_adapter.reconciled == []

    # Admit the game into the feed and register it on the live hooks.
    feed._admit(
        _feed_state(game, reread_closed=True),
        _tracked_meta(game, case.league_code, venue_only=case.venue_only),
        now,
    )
    assert hooks.register(inst) is InstrumentActivation.ACTIVATED
    assert stub_adapter.reconciled == [inst]
    assert inst in hooks._fee_protected_instruments

    registered_spec = hooks._contract_specs()[inst]
    assert registered_spec.yes_token_id == game.tokens.yes_token_id
    assert registered_spec.no_token_id == game.tokens.no_token_id
    assert registered_spec.condition_id == game.tokens.condition_id
    assert hooks._fee_rates.schedule_for(inst).rate == Decimal("0.05")
    assert game.tokens.condition_id in VenueFeeScheduleStore(backend).load_latest()

    # Retiring the game notifies the attached _retire_market listener and drops fee protection.
    feed._retire_closed(now)
    assert inst not in hooks._fee_protected_instruments
    hooks.drain(engine)


@pytest.mark.parametrize(
    ("league_code", "frequency"),
    [
        ("cbb", "1m"),
        ("nba", "15s"),
        ("nfl", "1m"),
        ("nhl", "1m"),
        ("atp", "1m"),
        ("wta", "1m"),
    ],
)
def test_rivus_config_accepts_live_game_market_moneyline(league_code: str, frequency: str) -> None:
    cfg = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": league_code}],
        mode="live",
        frequency=frequency,
    )
    cfg.validate()


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_rivus_config_refuses_game_market_mixed_with_static_or_reference_feeds(mode: str) -> None:
    static_mix = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode=mode,
        frequency="15s",
        extra={"instruments": ["polymarket:event:btc-above-100k"]},
    )
    with pytest.raises(ConfigValidationError, match="static instruments"):
        static_mix.validate()

    ref_exchange_and_inst = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode=mode,
        frequency="15s",
        extra={
            "reference_exchange": "okx",
            "reference_instruments": ["okx_perp:BTC-USDT-SWAP"],
        },
    )
    with pytest.raises(ConfigValidationError) as exc_info:
        ref_exchange_and_inst.validate()
    assert "reference_instruments" in str(exc_info.value)
    assert "reference_exchange" in str(exc_info.value)

    ref_inst_only = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode=mode,
        frequency="15s",
        extra={"reference_instruments": ["polymarket:event:btc-above-100k"]},
    )
    with pytest.raises(ConfigValidationError, match="reference_instruments"):
        ref_inst_only.validate()

    ref_exchange_only = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode=mode,
        frequency="15s",
        extra={"reference_exchange": "okx"},
    )
    with pytest.raises(ConfigValidationError, match="reference_exchange"):
        ref_exchange_only.validate()

    wrong_exchange = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode=mode,
        frequency="15s",
        extra={"exchange": "okx"},
    )
    with pytest.raises(ConfigValidationError, match="requires exchange 'polymarket'"):
        wrong_exchange.validate()


def test_rivus_config_refuses_game_market_in_confirm_mode() -> None:
    confirm_cfg = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode="confirm",
        frequency="15s",
    )
    with pytest.raises(ConfigValidationError, match="mode 'confirm'"):
        confirm_cfg.validate()


@pytest.mark.parametrize("mode", ["paper", "live", "backtest"])
@pytest.mark.parametrize(
    ("bad_filter", "expected_pattern"),
    [
        ({"asset_class": "game_market"}, "needs a string 'league'"),
        ({"asset_class": "game_market", "league": ""}, "needs a string 'league'"),
        ({"asset_class": "game_market", "league": "   "}, "needs a string 'league'"),
        ({"asset_class": "game_market", "league": 123}, "needs a string 'league'"),
        ({"asset_class": "game_market", "league": "mls"}, "no league row for 'mls'"),
    ],
)
def test_rivus_config_refuses_missing_or_unknown_game_market_league(
    mode: str,
    bad_filter: dict[str, object],
    expected_pattern: str,
) -> None:
    extra: dict[str, object] = {}
    if mode == "backtest":
        extra = {"backtest_start": "2026-03-01", "backtest_end": "2026-03-10"}
    cfg = _base_live_game_market_config(
        [bad_filter],
        mode=mode,
        extra=extra,
    )
    with pytest.raises(ConfigValidationError, match=expected_pattern):
        cfg.validate()


def test_retire_listener_deduplicates_and_clears_on_disconnect() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(hours=1)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=seams,
    )

    class _Recorder:
        def __init__(self) -> None:
            self.retired: list[str] = []

        def on_retire(self, instrument_id: str) -> None:
            self.retired.append(instrument_id)

    fn_retired: list[str] = []
    recorder = _Recorder()

    def _fn_listener(instrument_id: str) -> None:
        fn_retired.append(instrument_id)

    # Registering the same function or bound method multiple times attaches once.
    feed.add_market_retire_listener(_fn_listener)
    feed.add_market_retire_listener(_fn_listener)
    feed.add_market_retire_listener(recorder.on_retire)
    feed.add_market_retire_listener(recorder.on_retire)

    first_game = _live_game_record("cbb-duke-unc-2026-03-19", kickoff=kickoff, digit="c")
    feed._admit(_feed_state(first_game, reread_closed=True), _tracked_meta(first_game, "cbb"), now)
    feed._retire_closed(now)

    assert fn_retired == [first_game.instrument_id]
    assert recorder.retired == [first_game.instrument_id]

    # disconnect() clears registered listeners so no stale hooks fire afterward.
    feed.disconnect()
    second_game = _live_game_record(
        "cbb-kan-hou-2026-03-19", kickoff=kickoff, digit="d", closed=True
    )
    feed._admit(_feed_state(second_game), _tracked_meta(second_game, "cbb"), now)
    assert fn_retired == [first_game.instrument_id]
    assert recorder.retired == [first_game.instrument_id]


def test_needs_consider_fetch_reads_retired_under_games_lock() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(hours=1)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=seams,
    )
    match = MatchedGame(
        slug="cbb-duke-unc-2026-03-19",
        espn_event_id="401000001",
        home_name="Home Team",
    )
    inst = f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}"

    # Holding _games_lock while adding to _retired must block _needs_consider_fetch
    # until the lock releases, proving it observes _retired under _games_lock.
    started = threading.Event()
    finished = threading.Event()
    results: list[bool] = []

    def _worker() -> None:
        started.set()
        results.append(feed._needs_consider_fetch(match, now, {}))
        finished.set()

    with feed._games_lock:
        thread = threading.Thread(target=_worker)
        thread.start()
        assert started.wait(timeout=2.0)
        assert not finished.wait(timeout=0.05)
        feed._retired.add(inst)

    thread.join(timeout=2.0)
    assert finished.is_set()
    assert results == [False]


def test_polymarket_live_hooks_attaches_retire_listener_once_under_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(market_data_paths, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(live_components_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(
        live_components_mod,
        "adopted_polymarket_funder_lease",
        lambda funder: _StubLease(funder, "test-owner"),
    )
    monkeypatch.setattr(live_components_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)
    monkeypatch.setattr(funder_lease_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(adapter_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)

    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(minutes=30)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=seams,
    )

    retired_seen: list[str] = []
    cfg = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "cbb"}],
        frequency="1m",
    )
    runner = _StubRunner(feed)
    hooks = _PolymarketLiveHooks(
        cfg,
        cast(LiveRunner, runner),
        coordination_backend=lambda _pk: None,
    )
    original_retire = hooks._retire_market

    def _recording_retire(instrument_id: str) -> None:
        retired_seen.append(instrument_id)
        original_retire(instrument_id)

    monkeypatch.setattr(hooks, "_retire_market", _recording_retire)
    engine = cast(TradingEngine, object())
    hooks.startup(engine)

    games = [
        _live_game_record(f"cbb-team{i}-opp{i}-2026-03-19", kickoff=kickoff, digit=str(i + 1))
        for i in range(4)
    ]
    for game in games:
        feed._admit(_feed_state(game, reread_closed=True), _tracked_meta(game, "cbb"), now)

    barrier = threading.Barrier(len(games))

    def _register_one(instrument_id: str) -> InstrumentActivation:
        barrier.wait(timeout=5.0)
        return hooks.register(instrument_id)

    with ThreadPoolExecutor(max_workers=len(games)) as pool:
        futures = [pool.submit(_register_one, game.instrument_id) for game in games]
        activations = [future.result(timeout=5.0) for future in futures]

    assert activations == [InstrumentActivation.ACTIVATED] * len(games)
    assert len(feed._retire_listeners) == 1
    assert all(game.instrument_id in hooks._fee_protected_instruments for game in games)

    feed._retire_closed(now)
    assert sorted(retired_seen) == sorted(game.instrument_id for game in games)
    assert all(game.instrument_id not in hooks._fee_protected_instruments for game in games)
    hooks.drain(engine)


def test_polymarket_live_hooks_reattaches_retire_listener_after_disconnect_and_reconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(market_data_paths, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(live_components_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(
        live_components_mod,
        "adopted_polymarket_funder_lease",
        lambda funder: _StubLease(funder, "test-owner"),
    )
    monkeypatch.setattr(live_components_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)
    monkeypatch.setattr(funder_lease_mod, "configured_polymarket_funder", lambda: _FUNDER)
    monkeypatch.setattr(adapter_mod, "PolymarketExchangeAdapter", _StubExchangeAdapter)

    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    now = kickoff + timedelta(minutes=30)
    seams = GameMarketFeedSeams(
        get_json=lambda _url, _params: [],
        fetch_tape=lambda _g, _s, _e: [],
        now=lambda: now,
        sleep=lambda _s: None,
    )
    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        poll_interval_s=0.0,
        seams=seams,
    )

    cfg = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "cbb"}],
        frequency="1m",
    )
    runner = _StubRunner(feed)
    hooks = _PolymarketLiveHooks(
        cfg,
        cast(LiveRunner, runner),
        coordination_backend=lambda _pk: None,
    )
    retired_seen: list[str] = []
    original_retire = hooks._retire_market

    def _recording_retire(instrument_id: str) -> None:
        retired_seen.append(instrument_id)
        original_retire(instrument_id)

    monkeypatch.setattr(hooks, "_retire_market", _recording_retire)
    engine = cast(TradingEngine, object())
    hooks.startup(engine)

    feed.connect([])
    g1 = _live_game_record("cbb-duke-unc-2026-03-19", kickoff=kickoff, digit="a")
    feed._admit(_feed_state(g1, reread_closed=True), _tracked_meta(g1, "cbb"), now)
    assert hooks.register(g1.instrument_id) is InstrumentActivation.ACTIVATED
    assert g1.instrument_id in hooks._fee_protected_instruments

    feed._retire_closed(now)
    assert g1.instrument_id not in hooks._fee_protected_instruments
    assert retired_seen == [g1.instrument_id]

    # Disconnect clears feed listeners; reconnect + new registration must re-attach cleanly
    # once (no stuck fee-protected instruments and no duplicate listener calls).
    feed.disconnect()
    assert feed._retire_listeners == []

    feed.connect([])
    g2 = _live_game_record("cbb-kan-hou-2026-03-19", kickoff=kickoff, digit="b")
    g3 = _live_game_record("cbb-uconn-gonz-2026-03-19", kickoff=kickoff, digit="c")
    feed._admit(_feed_state(g2, reread_closed=True), _tracked_meta(g2, "cbb"), now)
    feed._admit(_feed_state(g3, reread_closed=True), _tracked_meta(g3, "cbb"), now)
    assert hooks.register(g2.instrument_id) is InstrumentActivation.ACTIVATED
    assert hooks.register(g3.instrument_id) is InstrumentActivation.ACTIVATED
    assert g2.instrument_id in hooks._fee_protected_instruments
    assert g3.instrument_id in hooks._fee_protected_instruments
    assert len(feed._retire_listeners) == 1

    feed._retire_closed(now)
    assert g2.instrument_id not in hooks._fee_protected_instruments
    assert g3.instrument_id not in hooks._fee_protected_instruments
    assert retired_seen == [g1.instrument_id, g2.instrument_id, g3.instrument_id]
    hooks.drain(engine)


def test_rivus_config_still_refuses_mixed_universes_line_markets_and_feed_delays_in_live() -> None:
    mixed_nba = _base_live_game_market_config(
        [
            {"asset_class": "game_market", "league": "cbb"},
            {"asset_class": "nba", "game_types": ["regular"]},
        ],
        mode="live",
    )
    with pytest.raises(ConfigValidationError, match="cannot share one engine"):
        mixed_nba.validate()

    mixed_crypto = _base_live_game_market_config(
        [
            {"asset_class": "game_market", "league": "cbb"},
            {"asset_class": "polymarket_crypto", "underlying": "BTC"},
        ],
        mode="live",
    )
    with pytest.raises(ConfigValidationError, match="cannot share one engine"):
        mixed_crypto.validate()

    for mode in ("paper", "live"):
        for line_type in ("spreads", "totals"):
            line_cfg = _base_live_game_market_config(
                [{"asset_class": "game_market", "league": "nba", "market_types": [line_type]}],
                mode=mode,
                frequency="15s",
            )
            with pytest.raises(ConfigValidationError, match="spreads/totals"):
                line_cfg.validate()

    delayed = _base_live_game_market_config(
        [{"asset_class": "game_market", "league": "nba"}],
        mode="live",
        frequency="15s",
        extra={"feed_delay_seconds": {"espn_nba_pbp": 30}},
    )
    with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
        delayed.validate()


def test_polymarket_descriptor_routes_sports_prefix_while_refusing_static_live_ids() -> None:
    assert "polymarket_sports" in POLYMARKET_DESCRIPTOR.instrument_prefixes
    descriptors = require_venue_descriptors()
    assert descriptors.venue_for_prefix("polymarket_sports") == POLYMARKET_VENUE_ID
    assert (
        venue_reconciliation._what_the_account_holds("polymarket_sports:cbb-duke-unc-2026-03-19")
        == "polymarket_sports:cbb-duke-unc-2026-03-19"
    )

    static_id = "polymarket_sports:cbb-duke-unc-2026-03-19"
    with pytest.raises(UnsupportedInstrumentVenueError, match="backtest-only"):
        reject_live_unsupported_instruments([static_id])

    static_cfg = _base_live_game_market_config(
        [],
        mode="live",
        extra={"instruments": [static_id]},
    )
    with pytest.raises(ConfigValidationError, match="backtest-only"):
        static_cfg.validate()


def test_open_game_market_spec_resolves_espn_and_venue_only_live_games_for_settlement() -> None:
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    cbb_slug = "cbb-duke-unc-2026-03-19"
    cbb_inst = f"{GAME_MARKET_INSTRUMENT_PREFIX}{cbb_slug}"
    cbb_condition = "0x" + "5" * 64
    cbb_event: dict[str, JsonValue] = {
        "id": cbb_slug,
        "slug": cbb_slug,
        "endDate": (kickoff + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closed": False,
        "teams": [
            {"name": "Duke Blue Devils", "ordering": "away"},
            {"name": "North Carolina Tar Heels", "ordering": "home"},
        ],
        "markets": [
            _priceable_gamma_row(
                cbb_slug,
                cbb_condition,
                ["North Carolina Tar Heels", "Duke Blue Devils"],
                ["5" * 20, "6" * 20],
                kickoff,
            )
        ],
    }
    cbb_scoreboard: dict[str, JsonValue] = {
        "events": [
            {
                "id": "401999111",
                "date": kickoff.strftime("%Y-%m-%dT%H:%MZ"),
                "competitions": [
                    {
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"displayName": "North Carolina Tar Heels"},
                            },
                            {
                                "homeAway": "away",
                                "team": {"displayName": "Duke Blue Devils"},
                            },
                        ]
                    }
                ],
            }
        ]
    }

    def _cbb_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470"}]
        if url.endswith("/events"):
            return [cbb_event]
        if url.endswith("/scoreboard"):
            return cbb_scoreboard
        raise AssertionError(f"unexpected request {url} {params}")

    assert is_held_game(cbb_inst) is True
    cbb_spec = open_game_market_spec(cbb_inst, get_json=_cbb_get_json)
    assert cbb_spec.instrument_id == cbb_inst
    assert cbb_spec.venue == POLYMARKET_VENUE_ID
    assert cbb_spec.condition_id == cbb_condition
    assert cbb_spec.yes_token_id == "5" * 20
    assert cbb_spec.no_token_id == "6" * 20
    assert cbb_spec.contract_subtype is PredictionContractSubtype.GAME_MARKET

    atp_slug = "atp-sinner-alcaraz-2026-03-19"
    atp_inst = f"{GAME_MARKET_INSTRUMENT_PREFIX}{atp_slug}"
    atp_condition = "0x" + "7" * 64
    atp_event: dict[str, JsonValue] = {
        "id": atp_slug,
        "slug": atp_slug,
        "endDate": (kickoff + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closed": False,
        "teams": [
            {"name": "Jannik Sinner", "ordering": "home"},
            {"name": "Carlos Alcaraz", "ordering": "away"},
        ],
        "markets": [
            _priceable_gamma_row(
                atp_slug,
                atp_condition,
                ["Jannik Sinner", "Carlos Alcaraz"],
                ["7" * 20, "8" * 20],
                kickoff,
            )
        ],
    }

    def _atp_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/events") and params.get("slug") == atp_slug:
            return [atp_event]
        raise AssertionError(f"unexpected request {url} {params}")

    assert is_held_game(atp_inst) is True
    atp_spec = open_game_market_spec(atp_inst, get_json=_atp_get_json)
    assert atp_spec.instrument_id == atp_inst
    assert atp_spec.venue == POLYMARKET_VENUE_ID
    assert atp_spec.condition_id == atp_condition
    assert atp_spec.yes_token_id == "7" * 20
    assert atp_spec.no_token_id == "8" * 20
    assert atp_spec.contract_subtype is PredictionContractSubtype.GAME_MARKET
    assert open_game_spec is not None
