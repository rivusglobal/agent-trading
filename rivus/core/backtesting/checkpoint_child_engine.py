"""Structural type of the engine surface a checkpoint child drives."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rivus.core.backtesting.continuation_checkpoint import (
        BacktestCheckpoint,
        BacktestCheckpointIdentity,
    )
    from rivus.core.trading.engine.result import EngineResult


class CheckpointChildEngine(Protocol):
    """The replay/suspend/finalize methods of ``UnifiedBacktestEngine`` used by a child."""

    def restore(self, checkpoint: BacktestCheckpoint) -> None: ...

    def replay(self, *, is_final_segment: bool) -> None: ...

    def finalize(self) -> EngineResult: ...

    def suspend(self, identity: BacktestCheckpointIdentity) -> BacktestCheckpoint: ...

    def window_end_equity(self) -> Decimal: ...
