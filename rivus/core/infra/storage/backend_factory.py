"""How a run reaches durable storage, handed in by its launcher.

The framework never constructs a concrete artifact store: the entry point builds a
:class:`StorageBackendFactory` and passes it in ``RunWiring.storage``; a backtest not
given one raises when it first reaches the store.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rivus.core.backtesting.reproducibility.stamp import ReproducibilityStamp
    from rivus.core.backtesting.reproducibility.types import UnstampedMarker
    from rivus.core.infra.storage.backtest_result_store import BacktestResultStore
    from rivus.core.infra.storage.base import StorageBackend


class ResultStatsWriter(Protocol):
    """Where a finished run writes its result stats: the owner's result store, or the sandbox
    child's manifest the trusted parent uploads."""

    def put(self, summary: dict[str, object]) -> None: ...

    def put_stamped(
        self,
        summary: dict[str, object],
        stamp_or_marker: ReproducibilityStamp | UnstampedMarker,
    ) -> None: ...


@runtime_checkable
class StagedCache(Protocol):
    """A filesystem cache the trusted parent staged: a miss is a staging-contract error."""

    def staged_miss(self, key: str) -> Exception: ...


@dataclass(frozen=True)
class StorageBackendFactory:
    """``artifact_backend``: the byte store for this process. ``backtest_result_store``: the
    result-stats store of one owning user id (readable). ``result_stats_writer``: where that
    owner's run writes its stats. ``local_backend``: a filesystem byte store rooted at a
    directory. ``staged_cache_backend``: a filesystem byte store over a parent-staged directory
    whose read misses raise the given error (it is a :class:`StagedCache`)."""

    artifact_backend: Callable[[], StorageBackend]
    backtest_result_store: Callable[[str], BacktestResultStore]
    result_stats_writer: Callable[[str], ResultStatsWriter]
    local_backend: Callable[[Path], StorageBackend]
    staged_cache_backend: Callable[[Path, Callable[[str], Exception]], StorageBackend]


def require_storage(
    storage: Optional[StorageBackendFactory], needed_by: str
) -> StorageBackendFactory:
    """``storage``, or a refusal naming what needed it."""
    if storage is None:
        raise RuntimeError(f"{needed_by} needs the launcher to wire storage (RunWiring.storage)")
    return storage
