"""Jobs that start together on an empty store ingest each NBA game once between them."""

from __future__ import annotations

import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import nba_bar_fetcher
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_game_fee_capture import NbaGameFeeScheduleError
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarDrop, NbaBarIngestRequest
from rivus.core.market_data import backend_hook
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.constant import NbaBarDropReason

_FIRST = date(2025, 11, 3)
_GAMES = tuple(f"nba-bos-lal-{_FIRST + timedelta(days=d):%Y-%m-%d}" for d in range(42))
_BAD = _GAMES[10]
_AS_OF = datetime(2026, 1, 1, tzinfo=timezone.utc)
_REQUESTS = tuple(
    BarEnsureRequest(
        CLIENT_VENUE_NBA,
        f"polymarket_nba:{game}",
        "1m",
        datetime(2025, 11, 1, tzinfo=timezone.utc),
        datetime(2025, 12, 20, tzinfo=timezone.utc),
    )
    for game in _GAMES
)


class _Claims:
    def __init__(self) -> None:
        self._held: dict[str, str] = {}
        self._lock = threading.Lock()

    def try_claim(self, sk: str, *, owner: str, ttl_seconds: int) -> bool:
        with self._lock:
            return self._held.setdefault(sk, owner) == owner

    def release_claim(self, sk: str, *, owner: str) -> None:
        with self._lock:
            del self._held[sk]


@pytest.fixture(autouse=True)
def _claims(monkeypatch: pytest.MonkeyPatch) -> None:
    claims = _Claims()
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: claims)
    monkeypatch.setattr(nba_bar_fetcher, "NBA_INGEST_CLAIM_POLL_SECONDS", 0.01)


def _ingest_into(backend: LocalStorageBackend, asked: Counter[str]):
    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        asked.update(request.game_ids)
        time.sleep(0.02)
        produced = tuple(g for g in request.game_ids if g != _BAD)
        for game in produced:
            day = game[-10:].replace("-", "")
            key = f"bar/polymarket_nba_{game}_60s_{day}_{day}.parquet"
            backend.write_bytes(key, game.encode())
        dropped = tuple(
            NbaBarDrop(g, NbaBarDropReason.DATA_QUALITY, "bad score feed", ())
            for g in request.game_ids
            if g == _BAD
        )
        report = SimpleNamespace(produced_game_ids=produced, dropped=dropped)
        return cast(NbaBarIngestResult, SimpleNamespace(report=report))

    return ingest


def test_concurrent_jobs_split_the_ingest_and_agree(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    asked: Counter[str] = Counter()
    results: dict[int, list] = {}

    def job(n: int) -> None:
        fetcher = NbaBarFetcher(backend, _ingest_into(backend, asked))
        results[n] = list(fetcher.fetch_and_store(_REQUESTS, _AS_OF))

    jobs = [threading.Thread(target=job, args=(n,)) for n in range(4)]
    for thread in jobs:
        thread.start()
    for thread in jobs:
        thread.join(timeout=60)

    assert asked == Counter(_GAMES)
    versions = [[(o.request, o.version_id) for o in results[n]] for n in range(4)]
    assert versions[0] == versions[1] == versions[2] == versions[3]
    for outcomes in results.values():
        empty = [o for o in outcomes if o.status is OutcomeStatus.EMPTY]
        assert [o.request.instrument_id for o in empty] == [f"polymarket_nba:{_BAD}"]
        assert "bad score feed" in empty[0].detail


def test_a_game_without_a_fee_schedule_fails_alone(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    produce = _ingest_into(backend, Counter())

    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        if len(request.game_ids) > 1:
            raise LookupError("nothing scheduled")
        if request.game_ids == (_GAMES[1],):
            raise NbaGameFeeScheduleError("no usable fee schedule")
        return produce(request)

    outcomes = NbaBarFetcher(backend, ingest).fetch_and_store(_REQUESTS[:3], _AS_OF)
    failed = [o.request for o in outcomes if o.status is OutcomeStatus.FAILED]
    assert failed == [_REQUESTS[1]]
    assert all(o.version_id for o in outcomes if o.request != _REQUESTS[1])

    # The rerun asks only for the failed game; its week's stored games stay stored.
    again = NbaBarFetcher(backend, ingest).fetch_and_store(_REQUESTS[:3], _AS_OF)
    assert [o.version_id for o in again] == [o.version_id for o in outcomes]
    assert [o.status is OutcomeStatus.FAILED for o in again] == [False, True, False]
