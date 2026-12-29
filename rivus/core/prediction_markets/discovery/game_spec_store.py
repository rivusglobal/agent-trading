"""GameSpecStore: append-only persistent Parquet store of resolved per-game
``PredictionContractSpec`` rows, keyed by ``instrument_id`` and kept separate from
``spec_catalog.parquet`` so crypto and described-events universe filters never scan
historical sports games.
"""

from __future__ import annotations

import io
import random
import time
from collections.abc import Callable, Collection, Sequence
from typing import Final

import pandas as pd

from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.has_empty_contract_life import has_empty_contract_life
from rivus.core.prediction_markets.discovery.historical_spec_catalog import require_cas_backend
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    row_to_spec,
    spec_to_row,
)

GAME_SPECS_KEY: Final[str] = "prediction_markets/game_specs.parquet"
# Concurrent cold-start backtest batches (e.g. 16 jobs) can race on the first write; overlapping
# runs converge on retry 1 once the winner lands, and disjoint batches need enough headroom.
GAME_SPEC_MERGE_MAX_ATTEMPTS: Final[int] = 24
GAME_SPEC_CAS_BACKOFF_BASE_SECONDS: Final[float] = 0.02
GAME_SPEC_CAS_BACKOFF_MAX_SECONDS: Final[float] = 0.5


def _specs_from_parquet(data: bytes) -> list[PredictionContractSpec]:
    frame = pd.read_parquet(io.BytesIO(data), engine="pyarrow")
    return [row_to_spec(row) for row in frame.to_dict(orient="records")]


class GameSpecStore:
    """Append-only CAS Parquet store of immutable resolved per-game contract specs."""

    def __init__(
        self,
        storage_backend: StorageBackend,
        *,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._storage = storage_backend
        self._key = GAME_SPECS_KEY
        self._sleep = sleep
        self._jitter = jitter

    @property
    def storage(self) -> StorageBackend:
        return self._storage

    def load_by_ids(self, instrument_ids: Collection[str]) -> dict[str, PredictionContractSpec]:
        """Return stored specs for the requested ``instrument_ids`` (one storage read)."""
        if not instrument_ids or not self._storage.exists(self._key):
            return {}
        wanted = set(instrument_ids)
        return {
            spec.instrument_id: spec
            for spec in _specs_from_parquet(self._storage.read_bytes(self._key))
            if spec.instrument_id in wanted
        }

    def insert_new(self, specs: Sequence[PredictionContractSpec]) -> int:
        """Persist ``specs`` whose ``instrument_id`` is absent; never overwrite an existing row."""
        if not specs:
            return 0
        empty_life = [s.instrument_id for s in specs if has_empty_contract_life(s)]
        if empty_life:
            raise ValueError(
                f"inconsistent_contract_life: expiry is not after market_start for {empty_life}; "
                "such a contract has no tradeable life and is never persisted."
            )
        cas = require_cas_backend(self._storage, "the game spec store")
        for attempt in range(GAME_SPEC_MERGE_MAX_ATTEMPTS):
            try:
                data, version = cas.read_bytes_with_version(self._key)
                existing = _specs_from_parquet(data)
            except FileNotFoundError:
                existing, version = [], ABSENT_VERSION
            existing_ids = {s.instrument_id for s in existing}
            incoming = [s for s in specs if s.instrument_id not in existing_ids]
            if not incoming:
                return 0
            added_count = len({s.instrument_id for s in incoming})
            rows = [spec_to_row(s) for s in existing] + [spec_to_row(s) for s in incoming]
            frame = pd.DataFrame(rows)
            frame = frame.drop_duplicates(subset=["instrument_id"], keep="last").reset_index(
                drop=True
            )
            buf = io.BytesIO()
            frame.to_parquet(buf, engine="pyarrow", index=False)
            try:
                cas.write_bytes_if_match(self._key, buf.getvalue(), version)
            except StorageWriteConflictError:
                if attempt == GAME_SPEC_MERGE_MAX_ATTEMPTS - 1:
                    raise
                cap = min(
                    GAME_SPEC_CAS_BACKOFF_MAX_SECONDS,
                    GAME_SPEC_CAS_BACKOFF_BASE_SECONDS * (2**attempt),
                )
                self._sleep(self._jitter(cap * 0.25, cap))
                continue
            return added_count
        raise AssertionError("unreachable: the last attempt returns or raises")
