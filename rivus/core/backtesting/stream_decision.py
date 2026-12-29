"""The typed result of ``BacktestExecutor._should_stream``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class StreamDecisionField(StrEnum):
    """The single config field that decided a run's replay path."""

    EVALUATE_ALPHA_ONLY = "evaluate_alpha_only"
    BACKTEST_CHECKPOINT_IDENTITY = "backtest_checkpoint_identity"
    STREAMING = "streaming"
    AUTO_HEURISTIC = "auto_heuristic"


@dataclass(frozen=True)
class StreamDecision:
    """Whether a run streams, and which field decided it."""

    streaming: bool
    deciding_field: StreamDecisionField
