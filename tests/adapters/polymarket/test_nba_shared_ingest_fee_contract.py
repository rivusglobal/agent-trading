"""Tests for fee-schedule compare-and-swap and fee-missing handling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_game_fee_capture import NbaGameFeeScheduleError
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarIngestRequest
from rivus.core.infra.storage.base import StorageWriteConflictError
from rivus.core.market_data import backend_hook
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_AS_OF = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Two games in one ISO week, one in the next.
_GAMES = ("nba-bos-lal-2025-11-03", "nba-bos-lal-2025-11-04", "nba-bos-lal-2025-11-11")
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


def _schedule(condition_id: str, rate: str = "0.05", at: datetime = _T0) -> VenueFeeSchedule:
    return VenueFeeSchedule(
        condition_id=condition_id,
        captured_at=at,
        source_host="gamma-api.polymarket.com",
        fee_type="sports_fees_v2",
        fees_enabled=True,
        rate=Decimal(rate),
        exponent=1,
        taker_only=True,
        rebate_rate=Decimal("0.25"),
    )


class _AlwaysConflicts(LocalStorageBackend):
    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        raise StorageWriteConflictError(key)


def test_an_append_that_never_wins_fails_loudly(tmp_path: Path) -> None:
    store = VenueFeeScheduleStore(_AlwaysConflicts(root_dir=tmp_path))
    with pytest.raises(StorageWriteConflictError):
        store.append([_schedule("mine")])


class _PeerCreatesTheFile(LocalStorageBackend):
    peer: VenueFeeSchedule | None = None

    def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
        try:
            return super().read_bytes_with_version(key)
        finally:
            peer, self.peer = self.peer, None
            if peer is not None:
                VenueFeeScheduleStore(self).append([peer])


def test_two_first_ever_appends_keep_both_rows(tmp_path: Path) -> None:
    backend = _PeerCreatesTheFile(root_dir=tmp_path)
    backend.peer = _schedule("peer")
    VenueFeeScheduleStore(backend).append([_schedule("mine")])
    assert sorted(VenueFeeScheduleStore(backend).load_latest()) == ["mine", "peer"]


def test_append_counts_only_changed_terms_and_latest_follows_capture_time(tmp_path: Path) -> None:
    store = VenueFeeScheduleStore(LocalStorageBackend(root_dir=tmp_path))
    later = _T0 + timedelta(days=1)
    assert store.append([_schedule("a", "0.05", later), _schedule("a", "0.05", later)]) == 1
    assert store.append([_schedule("a", "0.05", later + timedelta(days=1))]) == 0
    # A backfilled older capture does not replace the newer rate.
    assert store.append([_schedule("a", "0.01", _T0)]) == 1
    assert store.load_latest()["a"].rate == Decimal("0.05")
    assert len(store.load_all()) == 2


@pytest.fixture(autouse=True)
def _no_claim_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)


def _ingest(backend: LocalStorageBackend, fee_less: set[str]):
    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        if set(request.game_ids) <= fee_less:
            raise NbaGameFeeScheduleError("no usable fee schedule")
        for game in request.game_ids:
            day = game[-10:].replace("-", "")
            backend.write_bytes(f"bar/polymarket_nba_{game}_60s_{day}_{day}.parquet", b"x")
        report = SimpleNamespace(produced_game_ids=request.game_ids, dropped=())
        return cast(NbaBarIngestResult, SimpleNamespace(report=report))

    return ingest


def test_a_fee_less_week_fails_only_its_unstored_games(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    NbaBarFetcher(backend, _ingest(backend, set())).fetch_and_store(_REQUESTS[:1], _AS_OF)
    fetcher = NbaBarFetcher(backend, _ingest(backend, {_GAMES[1]}))
    for _ in range(2):  # a failure is never remembered as "no data"
        outcomes = list(fetcher.fetch_and_store(_REQUESTS, _AS_OF))
        assert [o.status is OutcomeStatus.FAILED for o in outcomes] == [False, True, False]
        assert outcomes[0].version_id and outcomes[2].version_id


def test_a_batch_with_no_fee_schedule_at_all_raises(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    with pytest.raises(NbaGameFeeScheduleError):
        NbaBarFetcher(backend, _ingest(backend, set(_GAMES))).fetch_and_store(_REQUESTS, _AS_OF)


def test_a_fee_less_game_asked_alone_is_failed_not_empty(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    produce = _ingest(backend, {_GAMES[1]})

    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        if len(request.game_ids) > 1:
            raise LookupError("nothing scheduled")
        return produce(request)

    fetcher = NbaBarFetcher(backend, ingest)
    for _ in range(2):
        outcomes = list(fetcher.fetch_and_store(_REQUESTS[:2], _AS_OF))
        assert [o.status is OutcomeStatus.FAILED for o in outcomes] == [False, True]
