"""Regression tests for NBA stored-coverage lag clamping (parity gap: BarWindowInLagError)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from types import SimpleNamespace

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets.nba_game_bars import ensure_nba_game_bars
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus
from rivus.core.market_data.bars.ensure.types import NbaGameBarsRequest, Outcomes
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.prediction_markets import stored_coverage_gate as gate
from rivus.core.prediction_markets.stored_coverage_gate import (
    StoredCoverageEnsure,
    nba_games_with_stored_bars,
)

_PREFIX = "bar/polymarket_nba_"
_NOW = datetime(2026, 12, 11, 3, 49, 59, tzinfo=timezone.utc)
_SETTLED_GAME = "nba-bos-nyk-2026-12-09"
_IN_LAG_GAME = "nba-chi-orl-2026-12-10"


def _bar_key(game_id: str, day_token: str) -> str:
    return f"{_PREFIX}{game_id}_1m_{day_token}_{day_token}.parquet"


def _freeze_now(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    def _now(tz: tzinfo | None = None) -> datetime:
        return now if tz is None else now.astimezone(tz)

    monkeypatch.setattr(gate, "datetime", SimpleNamespace(now=_now, combine=datetime.combine))


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStorageBackend:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(market_paths, "get_storage_backend", lambda: backend)
    return backend


def test_nba_coverage_gate_clamps_window_and_defers_in_lag_games(
    store: LocalStorageBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze_now(monkeypatch, _NOW)
    window_start = datetime(2026, 12, 9, tzinfo=timezone.utc)
    window_end = datetime(2026, 12, 12, tzinfo=timezone.utc)
    ensured_calls: list[tuple[tuple[str, ...], datetime, datetime]] = []

    class _LagGuardedNbaFetcher:
        dataset = Dataset(CLIENT_VENUE_NBA, lag_guarded=True, remembers_empty=True)

        def find_stored(self, _request: BarEnsureRequest) -> Outcome | None:
            return None

        def fetch_and_store(
            self, batch: Sequence[BarEnsureRequest], as_of: datetime
        ) -> list[Outcome]:
            for req in batch:
                assert req.window_end <= as_of - BAR_COMPLETENESS_LAG
                slug = req.instrument_id.removeprefix("polymarket_nba:")
                store.write_bytes(_bar_key(slug, "20261209"), b"bars")
            return [Outcome(req, OutcomeStatus.FETCHED, None, as_of, "fetched") for req in batch]

    def ensure_nba(
        backend: StorageBackend,
        game_ids: Sequence[str],
        frequency: str,
        start: datetime,
        end: datetime,
    ) -> Outcomes:
        ensured_calls.append((tuple(game_ids), start, end))
        return ensure_nba_game_bars(
            NbaGameBarsRequest(tuple(game_ids), frequency, start, end),
            {CLIENT_VENUE_NBA: _LagGuardedNbaFetcher()},
            backend,
            _NOW,
        )

    step = StoredCoverageEnsure(ensure_nba, _PREFIX, lambda _b: {}, lambda _s: window_start.date())
    covered = nba_games_with_stored_bars(
        [_SETTLED_GAME, _IN_LAG_GAME], "1m", window_start, window_end, step
    )

    assert ensured_calls == [
        ((_SETTLED_GAME,), window_start, datetime(2026, 12, 10, tzinfo=timezone.utc))
    ]
    assert covered == frozenset({_SETTLED_GAME})


def test_nba_coverage_gate_skips_ensure_when_entire_window_is_in_lag(
    store: LocalStorageBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze_now(monkeypatch, _NOW)
    window_start = datetime(2026, 12, 10, tzinfo=timezone.utc)
    window_end = datetime(2026, 12, 12, tzinfo=timezone.utc)
    pre_stored = "nba-lal-phx-2026-12-10"
    store.write_bytes(_bar_key(pre_stored, "20261210"), b"bars")
    called = False

    def ensure_nba(
        _backend: StorageBackend,
        _game_ids: Sequence[str],
        _frequency: str,
        _start: datetime,
        _end: datetime,
    ) -> Outcomes:
        nonlocal called
        called = True
        return Outcomes(())

    step = StoredCoverageEnsure(ensure_nba, _PREFIX, lambda _b: {}, lambda _s: window_start.date())
    covered = nba_games_with_stored_bars(
        [pre_stored, _IN_LAG_GAME], "1m", window_start, window_end, step
    )

    assert called is False
    assert covered == frozenset({pre_stored})


def test_nba_coverage_gate_preserves_full_window_outside_lag(
    store: LocalStorageBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze_now(monkeypatch, _NOW)
    window_start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    window_end = _NOW - BAR_COMPLETENESS_LAG - timedelta(days=2)
    ensured_windows: list[tuple[datetime, datetime]] = []

    def ensure_nba(
        _backend: StorageBackend,
        _game_ids: Sequence[str],
        _frequency: str,
        start: datetime,
        end: datetime,
    ) -> Outcomes:
        ensured_windows.append((start, end))
        return Outcomes(())

    step = StoredCoverageEnsure(ensure_nba, _PREFIX, lambda _b: {}, lambda _s: window_start.date())
    nba_games_with_stored_bars(["nba-bos-nyk-2026-12-01"], "1m", window_start, window_end, step)

    assert ensured_windows == [(window_start, window_end)]
