"""Stored NBA bars are never replaced, and a game that keeps them is never reported empty."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import nba_game_tick_bar_producer as producer
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaBarDrop,
    NbaBarIngestRequest,
    NbaBarProductionReport,
)
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.core.market_data import paths
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.constant import NbaBarDropReason

_GAME = "nba-bos-lal-2025-11-01"
_BAR = f"bar/polymarket_nba_{_GAME}_60s_20251104_20251104.parquet"
_SIDECAR = f"bar/polymarket_nba_{_GAME}_60s_20251104_20251104_gamestate.parquet"
_START = datetime(2025, 11, 1, tzinfo=timezone.utc)
_END = datetime(2025, 11, 3, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStorageBackend:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(paths, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(producer, "get_storage_backend", lambda: backend)
    return backend


def _create() -> bool:
    return producer._create_bar_files((_SIDECAR, b"new side"), (_BAR, b"new bar"))


def _held(store: LocalStorageBackend) -> dict[str, bytes]:
    return {k: store.read_bytes(k) for k in (_BAR, _SIDECAR) if store.exists(k)}


@pytest.mark.parametrize(
    ("before", "created", "after"),
    [
        ({}, True, {_BAR: b"new bar", _SIDECAR: b"new side"}),
        ({_SIDECAR: b"new side"}, True, {_BAR: b"new bar", _SIDECAR: b"new side"}),
        ({_SIDECAR: b"other"}, False, {_SIDECAR: b"other"}),
        ({_BAR: b"old"}, False, {_BAR: b"old"}),
    ],
)
def test_bar_files_are_only_ever_created(
    store: LocalStorageBackend,
    before: dict[str, bytes],
    created: bool,
    after: dict[str, bytes],
) -> None:
    for key, data in before.items():
        store.write_bytes(key, data)

    assert _create() is created
    assert _held(store) == after


def test_a_bar_stored_after_the_existence_check_is_not_replaced(
    store: LocalStorageBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.write_bytes(_BAR, b"peer")
    monkeypatch.setattr(store, "exists", lambda _key: False)

    assert _create() is False
    assert store.read_bytes(_BAR) == b"peer"


def test_a_game_is_marked_by_its_own_rows_only(tmp_path: Path) -> None:
    path = tmp_path / "prices.parquet"
    pd.DataFrame(
        {
            "game_id": ["trade", "trade", "plain", "mixed", "mixed", "two", "two"],
            "timestamp": pd.date_range(_START, periods=7, freq="s"),
            "yes_price": [0.5] * 7,
            "price_source": ["t", "t", None, "t", None, "t", "u"],
        }
    ).to_parquet(path, index=False)

    loader = PolymarketPriceLoader(str(path))

    marks = [loader.source_version(g) for g in ("trade", "plain", "mixed", "two")]

    assert marks == ["t", None, None, None]


@pytest.mark.parametrize(
    ("bar_is_stored", "status"), [(True, OutcomeStatus.PRESENT), (False, OutcomeStatus.FAILED)]
)
def test_an_already_stored_drop_is_never_an_empty_source(
    store: LocalStorageBackend, bar_is_stored: bool, status: OutcomeStatus
) -> None:
    # The stored date span is outside the request window, so the ensure step asks the ingest.
    store.write_bytes(_BAR if bar_is_stored else _SIDECAR, b"x")

    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        drop = NbaBarDrop(_GAME, NbaBarDropReason.ALREADY_STORED, "kept", ())
        report = NbaBarProductionReport(1, 0, (), 0, (drop,), (), (), False)
        return NbaBarIngestResult(request, report, (), (), ())

    before = store.list_keys("")
    request = BarEnsureRequest(CLIENT_VENUE_NBA, f"polymarket_nba:{_GAME}", "1m", _START, _END)
    (outcome,) = NbaBarFetcher(store, ingest).fetch_and_store([request], _END)

    assert outcome.status is status
    assert store.list_keys("") == before  # no empty-source sentinel
