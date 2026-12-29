from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

import rivus.adapters.polymarket.discovery.universe_resolver as universe_resolver
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.universe_resolver import (
    _accumulate_game_market_filter,
    _ResolveAccumulator,
)
from rivus.adapters.polymarket.game_markets.errors import GameMarketFrequencyError
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import GameMarketResolution
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.closure.object import sports_object_requirements, stored_object_keys
from rivus.core.prediction_markets.discovery.universe_resolve_context import UniverseResolveContext
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter

SLUG = "nba-bos-nyk-2025-11-03"
INSTRUMENT = f"polymarket_sports:{SLUG}"
NBA_FILTER: dict[str, JsonValue] = {
    "asset_class": "game_market",
    "league": "nba",
    "start_date": "2025-10-22",
    "end_date": "2026-01-31",
}
NFL_FILTER: dict[str, JsonValue] = {
    "asset_class": "game_market",
    "league": "nfl",
    "start_date": "2025-09-01",
    "end_date": "2026-01-31",
}
ATP_FILTER: dict[str, JsonValue] = {
    "asset_class": "game_market",
    "league": "atp",
    "start_date": "2026-06-01",
    "end_date": "2026-12-12",
}
WTA_FILTER: dict[str, JsonValue] = {
    "asset_class": "game_market",
    "league": "wta",
    "start_date": "2026-06-01",
    "end_date": "2026-12-12",
}


def _context(bar_frequency: str) -> UniverseResolveContext:
    return UniverseResolveContext(
        backtest_start="2025-11-01",
        backtest_end="2025-11-15",
        backtest_start_dt=datetime(2025, 11, 1, tzinfo=timezone.utc),
        backtest_end_dt=datetime(2025, 11, 15, tzinfo=timezone.utc),
        nba_prices_parquet_path=None,
        bar_frequency=bar_frequency,
        stored_coverage_ensure=MagicMock(),
        scoring_token_budget=MagicMock(),
    )


@pytest.mark.parametrize(
    ("filter_spec", "native_frequency", "expected_instrument"),
    [
        (NBA_FILTER, "15s", INSTRUMENT),
        (NFL_FILTER, "1m", "polymarket_sports:nfl-kc-buf-2025-11-03"),
        (NFL_FILTER, "5m", "polymarket_sports:nfl-kc-buf-2025-11-03"),
        (ATP_FILTER, "1m", "polymarket_sports:atp-rincon-monday-2026-12-12"),
        (WTA_FILTER, "1m", "polymarket_sports:wta-oz-semenis-2026-12-06"),
    ],
)
def test_native_game_market_frequency_resolves_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    filter_spec: dict[str, JsonValue],
    native_frequency: str,
    expected_instrument: str,
) -> None:
    seen_frequencies: list[str] = []

    def fake_resolve(
        filt: GameMarketFilter, *_args: object, **_kwargs: object
    ) -> GameMarketResolution:
        seen_frequencies.append(filt.effective_frequency)
        return GameMarketResolution(
            instrument_ids=(expected_instrument,),
            excluded=(),
            matches=(),
        )

    monkeypatch.setattr(universe_resolver, "resolve_game_market_filter", fake_resolve)
    acc = _ResolveAccumulator()
    ctx = _context(native_frequency)
    if filter_spec in (ATP_FILTER, WTA_FILTER):
        ctx = UniverseResolveContext(
            backtest_start="2026-12-01",
            backtest_end="2026-12-13",
            backtest_start_dt=datetime(2026, 12, 1, tzinfo=timezone.utc),
            backtest_end_dt=datetime(2026, 12, 13, tzinfo=timezone.utc),
            nba_prices_parquet_path=None,
            bar_frequency=native_frequency,
            stored_coverage_ensure=MagicMock(),
            scoring_token_budget=MagicMock(),
        )
    _accumulate_game_market_filter(filter_spec, MagicMock(), ctx, acc)
    assert acc.game_market_ids == [expected_instrument]
    assert acc.empty_game_filters == []
    assert seen_frequencies == [native_frequency]


@pytest.mark.parametrize(
    ("filter_spec", "bad_frequency", "expected_league", "expected_native"),
    [
        (NBA_FILTER, "1m", "nba", "15s"),
        (NFL_FILTER, "15s", "nfl", "1m"),
        (NFL_FILTER, "60s", "nfl", "1m"),
        (NFL_FILTER, "300s", "nfl", "1m"),
        (NBA_FILTER, "15S", "nba", "15s"),
        (NBA_FILTER, "", "nba", "15s"),
        (NBA_FILTER, cast(str, None), "nba", "15s"),
        (ATP_FILTER, "15s", "atp", "1m"),
        (ATP_FILTER, "60s", "atp", "1m"),
        (WTA_FILTER, "15s", "wta", "1m"),
        (WTA_FILTER, "1M", "wta", "1m"),
        (WTA_FILTER, "", "wta", "1m"),
    ],
)
def test_non_native_game_market_frequency_is_refused_naming_native_token(
    filter_spec: dict[str, JsonValue],
    bad_frequency: str,
    expected_league: str,
    expected_native: str,
) -> None:
    with pytest.raises(GameMarketFrequencyError) as exc_info:
        _accumulate_game_market_filter(
            filter_spec, MagicMock(), _context(bad_frequency), _ResolveAccumulator()
        )
    message = str(exc_info.value)
    assert expected_league in message
    assert expected_native in message


def test_stored_nba_game_market_objects_are_found_only_at_the_league_frequency(
    tmp_path: Path,
) -> None:
    backend = LocalStorageBackend(tmp_path)
    for suffix in (".parquet", "_sg_gamestate.parquet"):
        backend.write_bytes(f"bar/polymarket_sports_{SLUG}_15s_20251103_20251104{suffix}", b"x")
    at_15s = sports_object_requirements(INSTRUMENT, "15s")
    at_1m = sports_object_requirements(INSTRUMENT, "1m")
    assert [len(stored_object_keys(backend, req)) for req in at_15s] == [1, 1]
    assert [len(stored_object_keys(backend, req)) for req in at_1m] == [0, 0]


def test_stored_venue_only_game_market_objects_require_bars_only_at_1m(tmp_path: Path) -> None:
    slug = "atp-rincon-monday-2026-12-12"
    instrument = f"polymarket_sports:{slug}"
    backend = LocalStorageBackend(tmp_path)
    backend.write_bytes(f"bar/polymarket_sports_{slug}_1m_20261212_20261212.parquet", b"x")
    at_1m = sports_object_requirements(instrument, "1m")
    at_15s = sports_object_requirements(instrument, "15s")
    assert len(at_1m) == 1
    assert [len(stored_object_keys(backend, req)) for req in at_1m] == [1]
    assert [len(stored_object_keys(backend, req)) for req in at_15s] == [0]
