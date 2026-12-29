"""A negative sentinel from an older fetcher version is not trusted, so a parser fix retries."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    sentinel_key,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.ensure import ensure
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus

START = datetime(2025, 9, 7, tzinfo=timezone.utc)
AS_OF = START + timedelta(days=3)
REQUEST = BarEnsureRequest(
    client="polymarket_sports",
    instrument_id="NFL:nfl-buf-bal-2025-09-07",
    frequency="1s",
    window_start=START,
    window_end=START + timedelta(days=1),
)


def test_sentinel_is_honoured_only_at_or_above_the_required_version(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    write_empty_sentinel(backend, REQUEST, AS_OF, "malformed_summary", 1)

    assert read_honoured_sentinel(backend, REQUEST, AS_OF, 1) is not None
    assert read_honoured_sentinel(backend, REQUEST, AS_OF, 0) is not None
    assert read_honoured_sentinel(backend, REQUEST, AS_OF, 2) is None


def test_sentinel_stored_before_versioning_counts_as_version_zero(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    write_empty_sentinel(backend, REQUEST, AS_OF, "malformed_summary", 5)
    raw = json.loads(backend.read_bytes(sentinel_key(REQUEST)))
    del raw["version"]
    backend.write_bytes(sentinel_key(REQUEST), json.dumps(raw).encode())

    assert read_honoured_sentinel(backend, REQUEST, AS_OF, 0) is not None
    assert read_honoured_sentinel(backend, REQUEST, AS_OF, 1) is None


class _EmptyFetcher:
    def __init__(self, empty_version: int) -> None:
        self.dataset = Dataset("polymarket_sports", True, True, empty_version=empty_version)
        self.fetches = 0

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        return None

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        self.fetches += len(batch)
        return (Outcome(r, OutcomeStatus.EMPTY, None, as_of, "malformed_summary") for r in batch)


def test_a_version_bump_makes_ensure_retry_what_it_remembered_empty(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    old = _EmptyFetcher(0)
    ensure([REQUEST], {REQUEST.client: old}, backend, AS_OF)
    ensure([REQUEST], {REQUEST.client: old}, backend, AS_OF)
    assert old.fetches == 1

    fixed = _EmptyFetcher(1)
    ensure([REQUEST], {REQUEST.client: fixed}, backend, AS_OF)
    ensure([REQUEST], {REQUEST.client: fixed}, backend, AS_OF)
    assert fixed.fetches == 1
