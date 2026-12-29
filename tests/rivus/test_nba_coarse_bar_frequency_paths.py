"""Every NBA bar path keeps one frequency apart from another, in either spelling."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import nba_bar_ingest
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaBarIngestRequest,
    NbaGameType,
)
from rivus.core.market_data import paths
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.closure import object as closure_object
from rivus.core.market_data.closure.object import stored_object_keys
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    nba_game_spans,
    nba_stored_frequencies,
)
from rivus.core.prediction_markets.stored_coverage_gate import (
    StoredCoverageEnsure,
    nba_games_with_stored_bars,
    nba_other_stored_frequencies,
)

_GAME = "nba-bos-lal-2025-11-01"
_OTHER = "nba-nyk-mia-2025-11-01"
_PREFIX = "bar/polymarket_nba_"
_START = datetime(2025, 11, 1, tzinfo=timezone.utc)
_END = datetime(2025, 11, 3, tzinfo=timezone.utc)


def _key(game: str, frequency: str) -> str:
    return f"{_PREFIX}{game}_{frequency}_20251101_20251101.parquet"


def _request(game: str, frequency: str) -> BarEnsureRequest:
    return BarEnsureRequest(CLIENT_VENUE_NBA, f"polymarket_nba:{game}", frequency, _START, _END)


def _step(asked: list[str]) -> StoredCoverageEnsure:
    def ensure(
        _backend: object,
        _games: Sequence[str],
        frequency: str,
        _start: datetime,
        _end: datetime,
    ) -> Outcomes:
        asked.append(frequency)
        return Outcomes(())

    return StoredCoverageEnsure(ensure, _PREFIX, lambda _b: {}, lambda _s: _START.date())


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStorageBackend:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(paths, "get_storage_backend", lambda: backend)
    return backend


def test_each_ingest_call_carries_one_frequency_and_its_games(
    store: LocalStorageBackend,
) -> None:
    calls: list[tuple[int, tuple[str, ...]]] = []

    def ingest(request: NbaBarIngestRequest) -> NbaBarIngestResult:
        calls.append((request.frequency_seconds, request.game_ids))
        raise LookupError("nothing")

    batch = [_request(_GAME, "1m"), _request(_OTHER, "15s")]
    list(NbaBarFetcher(store, ingest).fetch_and_store(batch, _END))

    assert calls == [(60, (_GAME,)), (15, (_OTHER,))]


def test_bars_of_another_frequency_are_not_this_request_already_stored(
    store: LocalStorageBackend,
) -> None:
    store.write_bytes(_key(_GAME, "15s"), b"x")

    def ingest(_request: NbaBarIngestRequest) -> NbaBarIngestResult:
        raise AssertionError("find_stored never ingests")

    assert NbaBarFetcher(store, ingest).find_stored(_request(_GAME, "1m")) is None


class _Reached(BaseException):
    def __init__(self, frequency_seconds: int) -> None:
        super().__init__(frequency_seconds)
        self.frequency_seconds = frequency_seconds


def test_the_ingest_produces_at_the_requested_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest = nba_bar_ingest
    game = {"game_id": _GAME}
    monkeypatch.setattr(
        ingest.nba_data_client,
        "games_for_window",
        lambda *_a, **_k: [{"game_type": "regular"}],
    )
    monkeypatch.setattr(ingest, "discover_games_and_events", lambda *_a: ([game], {}))
    frame = pd.DataFrame({"game_id": [_GAME]})
    monkeypatch.setattr(ingest, "tape_prices", lambda *_a: frame)
    monkeypatch.setattr(ingest, "capture_game_fee_schedules", lambda *_a, **_k: ({}, ()))
    monkeypatch.setattr(ingest, "get_storage_backend", lambda: None)
    monkeypatch.setattr(ingest, "load_system_denylist", lambda: ())

    async def tapes(*_args: object) -> dict[str, str]:
        return {}

    def produce(production: SimpleNamespace) -> None:
        raise _Reached(production.frequency_seconds)

    monkeypatch.setattr(ingest, "fetch_trade_tapes_with_reasons", tapes)
    monkeypatch.setattr(ingest, "run_produce", produce)
    day = date(2025, 11, 1)

    with pytest.raises(_Reached) as reached:
        ingest.run_nba_bar_ingest(
            NbaBarIngestRequest(day, day, (NbaGameType.REGULAR,), (_GAME,), 60)
        )

    assert reached.value.frequency_seconds == 60


@pytest.mark.parametrize(
    ("kind", "found"),
    [(ClosureObjectKind.NBA_GAME_BARS, True), (ClosureObjectKind.SPORTS_GAME_BARS, False)],
)
def test_only_an_nba_object_may_be_spelled_in_seconds(
    store: LocalStorageBackend, kind: ClosureObjectKind, found: bool
) -> None:
    requirement = ClosureObjectRequirement(kind, f"polymarket_nba:{_GAME}", "1m")
    seconds = ClosureObjectRequirement(kind, requirement.instrument_id, "60s")
    key = (
        f"{closure_object.source_prefix(seconds)}20251101_20251101{closure_object._suffix(seconds)}"
    )
    store.write_bytes(key, b"x")

    assert stored_object_keys(store, requirement) == ([key] if found else [])


def test_the_spelling_that_was_asked_for_wins(store: LocalStorageBackend) -> None:
    requirement = ClosureObjectRequirement(
        ClosureObjectKind.NBA_GAME_BARS, f"polymarket_nba:{_GAME}", "1m"
    )
    for frequency in ("1m", "60s"):
        store.write_bytes(_key(_GAME, frequency), b"x")

    assert stored_object_keys(store, requirement) == [_key(_GAME, "1m")]


@pytest.mark.parametrize("stored", ["1m", "60s"])
def test_a_staged_or_produced_name_is_read_at_one_minute(stored: str) -> None:
    assert set(nba_game_spans([_key(_GAME, stored)], "1m")) == {_GAME}


def test_bare_digits_mean_seconds(store: LocalStorageBackend) -> None:
    store.write_bytes(_key(_GAME, "15s"), b"x")
    asked: list[str] = []

    covered = nba_games_with_stored_bars([_GAME], "15", _START, _END, _step(asked))

    assert (covered, asked) == (frozenset({_GAME}), [])


def test_no_other_frequency_is_reported_when_the_asked_one_is_stored(
    store: LocalStorageBackend,
) -> None:
    for frequency in ("15s", "60s"):
        store.write_bytes(_key(_GAME, frequency), b"x")

    assert nba_other_stored_frequencies([_GAME], "1m", _step([])) == ()


def test_stored_frequencies_count_only_the_candidate_games() -> None:
    keys = [_key(_GAME, "15s"), _key(_OTHER, "60s")]

    assert nba_stored_frequencies(keys, [_GAME]) == ("15s",)
