"""A coarser NBA bar request is built from the trade tape, never resampled from finer bars."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.nba_universe_filter import (
    NbaBarFrequencyUnavailableError,
    NbaResolveWindow,
    resolve_nba_instruments_from_games,
)
from rivus.adapters.polymarket.game_markets import nba_game_tick_bar_producer as producer
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_tape_types import NbaTapeMarket
from rivus.adapters.polymarket.game_markets.nba_trade_tape import write_trade_tape
from rivus.adapters.polymarket.game_markets.nba_trade_volume_loader import NbaTradeVolumeLoader
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data import paths
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.closure.object import (
    declared_object_path,
    nba_object_requirements,
    stage_closure_objects,
)
from rivus.core.market_data.constant import NbaQualityPolicy
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.game_market.nba_bar_file_convention import nba_parquet_bytes
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure

_TAPED = "nba-bos-lal-2025-11-01"
_UNTAPED = "nba-nyk-mia-2025-11-01"
_T0 = datetime(2025, 11, 1, 23, 0, tzinfo=timezone.utc)
_WINDOW = NbaResolveWindow("2025-11-01", "2025-11-03", None, "1m")
_FILTER: dict[str, JsonValue] = {
    "asset_class": "nba",
    "game_types": ["regular"],
    "require_polymarket_prices": False,
}


def _at(seconds: int) -> datetime:
    return _T0 + timedelta(seconds=seconds)


def _game(game_id: str) -> NbaWindowGame:
    away, home = game_id.split("-")[1:3]
    return NbaWindowGame(
        game_id=game_id,
        date="2025-11-01",
        game_type="regular",
        away_team=away.upper(),
        home_team=home.upper(),
        home_score=None,
        away_score=None,
        tipoff_utc="",
        status="final",
    )


def _pbp() -> pd.DataFrame:
    """Plays only in the first 15 seconds of each of two minutes."""
    return pd.DataFrame(
        [
            {
                "event_num": str(n),
                "event_type": 1,
                "team": "home",
                "player1_id": "p1",
                "player2_id": "",
                "period": period,
                "real_time": pd.Timestamp(_at(second)),
                "real_time_source": "espn_historical",
                "game_clock": clock,
                "home_score": score,
                "away_score": 0,
                "event_description": "2PT",
            }
            for n, (second, period, clock, score) in enumerate(
                [(1, 1, "11:00", 2), (61, 4, "00:00", 4)]
            )
        ]
    )


def _tape(root: Path) -> NbaTradeVolumeLoader:
    root.mkdir()
    trades = [
        PolymarketTrade(
            condition_id="0xc",
            asset_id="yes",
            timestamp=_at(second),
            price=Decimal("0.5"),
            size=Decimal(size),
            side="buy",
            transaction_hash=f"0x{second}",
            proxy_wallet="0xw",
            stable_identity=str(second),
        )
        # 20s and 50s fall in 15s windows with no play: 15s bars never hold them
        for second, size in ((5, "1"), (20, "10"), (50, "100"), (65, "2"))
    ]
    market = NbaTapeMarket(
        "0xc", "yes", "no", int(_at(-600).timestamp()), int(_at(7200).timestamp())
    )
    write_trade_tape(root, _TAPED, market, trades)
    return NbaTradeVolumeLoader(root)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStorageBackend:
    backend = LocalStorageBackend(root_dir=tmp_path / "store")
    monkeypatch.setattr(paths, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(producer, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(producer, "load_cached_pbp", lambda game_id: _pbp())
    return backend


def _ensure_step(store: LocalStorageBackend, tapes: NbaTradeVolumeLoader) -> StoredCoverageEnsure:
    prices = PolymarketPriceLoader.from_points(_TAPED, [(_at(0), Decimal("0.5"))])

    def ingest(request):  # the real builder; only the downloads are replaced
        produced = tuple(g for g in request.game_ids if g == _TAPED)
        for game_id in produced:
            producer.produce_bars(
                game_id,
                "2025-11-01",
                frequency_seconds=request.frequency_seconds,
                loaders=producer.NbaBarLoaders(prices, tapes),
                quality_policy=NbaQualityPolicy.REPORT,
            )
        report = SimpleNamespace(produced_game_ids=produced, dropped=())
        return SimpleNamespace(report=report)

    def ensure(backend, game_ids, frequency, start, end) -> Outcomes:
        requests = [
            BarEnsureRequest(CLIENT_VENUE_NBA, f"polymarket_nba:{g}", frequency, start, end)
            for g in game_ids
        ]
        fetcher = NbaBarFetcher(backend, ingest)
        return Outcomes(tuple(fetcher.fetch_and_store(requests, _at(10**6))))

    return StoredCoverageEnsure(ensure, "bar/polymarket_nba_", lambda b: {}, lambda s: _T0.date())


def _resolve(step: StoredCoverageEnsure) -> list[str]:
    games = [_game(_TAPED), _game(_UNTAPED)]
    return resolve_nba_instruments_from_games(_FILTER, games, _WINDOW, skipped=(), ensure_step=step)


def test_one_minute_bars_hold_every_trade_and_an_untaped_game_stays_absent(
    store: LocalStorageBackend, tmp_path: Path
) -> None:
    instrument = f"polymarket_nba:{_TAPED}"
    assert _resolve(_ensure_step(store, _tape(tmp_path / "tapes"))) == [instrument]

    root = tmp_path / "scratch"
    requirements = nba_object_requirements(instrument, "1m")
    config = cast(RivusConfig, SimpleNamespace(instruments=[instrument], feed_delay=lambda feed: 0))
    assert stage_closure_objects(requirements, store, root, config=config) == {}
    staged = declared_object_path(root, requirements[0])
    assert "_1m_" in staged.name
    bars = pd.read_parquet(io.BytesIO(staged.read_bytes()))
    # two live minutes then the settlement bar
    assert [Decimal(v) for v in bars["volume"]] == [Decimal(111), Decimal(2), Decimal(0)]


def test_frequency_the_source_cannot_supply_is_a_typed_error(store: LocalStorageBackend) -> None:
    store.write_bytes(
        f"bar/polymarket_nba_{_TAPED}_15s_20251101_20251101.parquet",
        nba_parquet_bytes(pd.DataFrame({"timestamp": [_T0]})),
    )
    step = StoredCoverageEnsure(
        lambda *args: Outcomes(()), "bar/polymarket_nba_", lambda b: {}, lambda s: _T0.date()
    )
    with pytest.raises(NbaBarFrequencyUnavailableError) as raised:
        _resolve(step)
    assert (raised.value.requested, raised.value.available) == ("1m", ("15s",))
