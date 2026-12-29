"""The fetchers' own sentinel versions: the sports gamestate is retried after a fix."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import sports_fetchers
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarDrop, NbaBarIngestRequest
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarIngestResult,
    SportsBarPlan,
)
from rivus.adapters.polymarket.game_markets.sports_fetchers import production_sports_fetchers
from rivus.core.market_data import backend_hook
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    sentinel_key,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_NBA,
    CLIENT_VENUE_SPORTS,
    CLIENT_VENUE_SPORTS_BARS,
    SPORTS_GAMESTATE_EMPTY_VERSION,
)
from rivus.core.market_data.bars.ensure.ensure import ensure
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.constant import NbaBarDropReason

_AS_OF = datetime(2026, 1, 1, tzinfo=timezone.utc)
_REQUEST = BarEnsureRequest(
    CLIENT_VENUE_NBA,
    "polymarket_nba:nba-bos-lal-2025-11-03",
    "1m",
    datetime(2025, 11, 1, tzinfo=timezone.utc),
    datetime(2025, 11, 10, tzinfo=timezone.utc),
)


@pytest.fixture(autouse=True)
def _no_claim_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)


def test_only_the_sports_gamestate_is_retried_after_a_version_bump(tmp_path: Path) -> None:
    bars, gamestate = production_sports_fetchers(LocalStorageBackend(tmp_path))

    assert (bars.dataset.client, bars.dataset.empty_version) == (CLIENT_VENUE_SPORTS_BARS, 0)
    assert (gamestate.dataset.client, gamestate.dataset.empty_version) == (CLIENT_VENUE_SPORTS, 2)
    assert NbaBarFetcher.dataset.empty_version == 0


def test_stale_v1_unsupported_league_sentinel_is_ignored_and_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(tmp_path)
    request = BarEnsureRequest(
        CLIENT_VENUE_SPORTS,
        "polymarket_sports:nba-atl-sac-2025-11-12",
        "15s",
        datetime(2025, 11, 12, tzinfo=timezone.utc),
        datetime(2025, 11, 13, tzinfo=timezone.utc),
    )
    write_empty_sentinel(backend, request, _AS_OF, "unsupported_league: nba", 1)
    assert read_honoured_sentinel(backend, request, _AS_OF, 1) is not None

    retried: list[str] = []

    def fake_ingest(plans: Sequence[SportsBarPlan], **_kwargs: object) -> SportsBarIngestResult:
        retried.extend(plan.slug for plan in plans)
        drop = SportsBarDrop(plans[0].slug, SportsBarDropReason.NO_ESPN_EVENT, "not listed")
        return SportsBarIngestResult((), 0, (drop,))

    monkeypatch.setattr(sports_fetchers, "run_sports_gamestate_ingest", fake_ingest)
    _, gamestate = production_sports_fetchers(backend)
    assert read_honoured_sentinel(backend, request, _AS_OF, gamestate.dataset.empty_version) is None

    (first,) = ensure([request], {CLIENT_VENUE_SPORTS: gamestate}, backend, _AS_OF).results
    (second,) = ensure([request], {CLIENT_VENUE_SPORTS: gamestate}, backend, _AS_OF).results

    assert retried == ["nba-atl-sac-2025-11-12"]
    assert first.status is OutcomeStatus.EMPTY
    assert second.status is OutcomeStatus.EMPTY
    stored = json.loads(backend.read_bytes(sentinel_key(request)))
    assert stored["version"] == SPORTS_GAMESTATE_EMPTY_VERSION


def test_an_nba_empty_outcome_is_stored_at_and_honoured_by_its_own_version(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    asked: list[tuple[str, ...]] = []

    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        asked.append(request.game_ids)
        drop = NbaBarDrop(request.game_ids[0], NbaBarDropReason.DATA_QUALITY, "bad score feed", ())
        report = SimpleNamespace(produced_game_ids=(), dropped=(drop,))
        return cast(NbaBarIngestResult, SimpleNamespace(report=report))

    fetcher = NbaBarFetcher(backend, ingest)
    for _ in range(2):
        (outcome,) = fetcher.fetch_and_store([_REQUEST], _AS_OF)
        assert outcome.status is OutcomeStatus.EMPTY

    assert len(asked) == 1
    stored = json.loads(backend.read_bytes(sentinel_key(_REQUEST)))
    assert stored["version"] == NbaBarFetcher.dataset.empty_version
    assert stored["stamp"]["source"] == CLIENT_VENUE_NBA
