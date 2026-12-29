"""What a realtime engine records of a paper or live run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rivus.core.contracts.portfolio import Trade
    from rivus.core.contracts.signal import Signal
    from rivus.core.market_data.bars.bar_builder import Bar
    from rivus.core.trading.engine.strategy.evaluation import StrategyEvaluationDetail
    from rivus.core.trading.engine.structured_logger import StrategyExecutionState


@dataclass(frozen=True)
class BarRecovery:
    """Where a gap-filling bar came from and the gap it filled."""

    source: str
    method: str
    data_quality: str
    gap_start: datetime
    gap_end: datetime
    epoch: int
    anchor_close: float


class LiveRecorder(Protocol):
    def record_bar(self, bar: Bar, recovery: BarRecovery | None = None) -> None: ...

    def record_trade(self, trade: Trade) -> None: ...

    def record_strategy_evaluation(
        self,
        bar: Bar,
        signals: Sequence[Signal],
        execution_state: StrategyExecutionState,
        evaluation: StrategyEvaluationDetail | None = None,
    ) -> None: ...

    def record_strategy_evaluation_skipped(self, bar: Bar, reason: str) -> None: ...

    def close(self) -> None: ...
