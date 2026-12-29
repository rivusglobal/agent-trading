"""``EvaluationDiagnosticsDeclaring``: the pipeline-``Strategy`` diagnostics return channel
("which gate produced this outcome?"), kept off the one-method ``Strategy`` contract.

Instance-level ``isinstance``, read only by
:func:`rivus.core.strategies.capabilities.strategy_consume_evaluation_diagnostics`.

Consume-and-clear: an implementer must return the pending value AND clear it, or bar T's
value leaks into T+1. Not implemented means ``None``.

``StrategyBase`` structurally satisfies this too, so ``isinstance`` alone does not mean
"pipeline strategy"; the reader checks ``StrategyBase`` first.

``StrategyEvaluationDiagnostics`` is imported only under ``TYPE_CHECKING``: the pipeline
package must not import ``rivus/core/backtesting/`` at runtime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rivus.core.backtesting.strategy_evaluation_diagnostics import StrategyEvaluationDiagnostics


@runtime_checkable
class EvaluationDiagnosticsDeclaring(Protocol):
    """Declares that a strategy can report why one evaluation produced its outcome."""

    def consume_evaluation_diagnostics(self) -> StrategyEvaluationDiagnostics | None:
        """Return AND clear the diagnostics pending from the current evaluation.

        ``None`` means "this evaluation has nothing to report", which is a
        legitimate answer on most bars. The clear half is mandatory: the caller
        invokes this twice per bar (pre-clear, then consume), and an
        implementation that returns a value without clearing it republishes bar
        T's reason on bar T+1.
        """
        ...
