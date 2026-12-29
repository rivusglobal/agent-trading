"""Strategy Base Contract"""

from abc import ABC, abstractmethod
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, ClassVar, Dict, List, Mapping, Tuple

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_evaluation_diagnostics import (
    JSONValue,
    StrategyEvaluationDiagnostics,
)
from rivus.core.contracts.signal import Signal

if TYPE_CHECKING:
    import pandas as pd


class StrategyBase(ABC):
    """Abstract base class for all trading strategies.

    ``set_evaluation_diagnostics`` exists only on this legacy contract; pipeline
    ``Strategy`` implementations do not emit that payload.
    """

    independent_windowing_enabled: ClassVar[bool] = True
    """Whether isolated backtest windows are valid for this strategy class.

    Strategies with cross-window state, such as overnight positions or capital
    compounding, must override this to ``False``.
    """

    @classmethod
    def supports_backtest_continuation(cls) -> bool:
        """Declare support for explicit JSON-safe continuation state.

        Stateful job batching never introspects ``__dict__`` and never pickles a
        strategy. A strategy that can resume exactly must override this method
        and both state methods below as one explicit capability contract.
        """
        return False

    @classmethod
    def supports_independent_windowing(cls) -> bool:
        """Eligibility for independent (parallel) backtest windows: standalone, same
        ``initial_capital``, no checkpoint chain.

        Default on; strategies with overnight positions or compounding must set
        :attr:`independent_windowing_enabled` to ``False``.
        """
        return cls.independent_windowing_enabled

    def export_backtest_state(self) -> Mapping[str, object]:
        """Return JSON-safe mutable strategy state for a continuation checkpoint."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support stateful backtest continuation"
        )

    def restore_backtest_state(self, state: Mapping[str, object]) -> None:
        """Restore state returned earlier by :meth:`export_backtest_state`."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support stateful backtest continuation"
        )

    # Class-level defaults: a subclass need not call ``super().__init__()``.
    _evaluation_diagnostics: StrategyEvaluationDiagnostics | None = None
    _signal_recording_enabled: bool = True
    _initial_portfolio_equity: Decimal | None = None
    _signal_cache_buffer: List[Tuple[datetime, Dict[str, float]]] | None = None

    def set_evaluation_diagnostics(self, message: str, fields: Mapping[str, JSONValue]) -> None:
        """Attach bounded custom diagnostics to the current signal evaluation.

        The engine consumes and clears the value after every legacy ``generate_signals`` return.
        """
        self._evaluation_diagnostics = StrategyEvaluationDiagnostics(message, fields)

    def consume_evaluation_diagnostics(self) -> StrategyEvaluationDiagnostics | None:
        """Return and clear diagnostics produced during the current evaluation."""
        diagnostics = self._evaluation_diagnostics
        self._evaluation_diagnostics = None
        return diagnostics

    def initial_portfolio_equity(self, context: MarketContext) -> Decimal:
        """Return the first portfolio equity observed by this strategy instance."""
        if context.initial_capital is not None:
            return context.initial_capital
        if self._initial_portfolio_equity is None:
            self._initial_portfolio_equity = context.portfolio.total_equity
        return self._initial_portfolio_equity

    def rounded_initial_capital_notional(
        self,
        context: MarketContext,
        fraction: Decimal,
        *,
        direction: int,
        rounding_increment: Decimal = Decimal("1"),
    ) -> Decimal:
        """Convert an initial-capital fraction to signed rounded notional."""
        if fraction <= 0:
            raise ValueError("fraction must be positive")
        if rounding_increment <= 0:
            raise ValueError("rounding_increment must be positive")
        if direction == 0:
            raise ValueError("direction must be non-zero")

        unsigned = self.initial_portfolio_equity(context) * fraction
        rounded = (unsigned / rounding_increment).to_integral_value(
            rounding=ROUND_HALF_UP
        ) * rounding_increment
        return rounded if direction > 0 else -rounded

    @classmethod
    def required_params(cls) -> set:
        """
        Return set of param names that MUST be in strategy_params config.
        Override in subclasses to declare critical params.
        Default: empty set (no required params).
        """
        return set()

    @classmethod
    def required_warmup_bars(cls) -> Dict[str, int]:
        """Minimum bars of history per frequency before signals are meaningful.

        ``0`` means no history needed; an absent frequency raises
        ``UndeclaredWarmupError``. Prewarm, streaming retention and paper/live fetch read it,
        so it must cover EVERY configured frequency, reference instruments' included.
        """
        return {}

    @classmethod
    def declared_basket_etfs(cls) -> List[str]:
        """ETF ids whose basket constituents this strategy needs from ``BasketClient``.

        Declared explicitly (never probed) so every run mode verifies coverage and fails
        loud before the run starts.
        """
        return []

    @abstractmethod
    def generate_signals(self, context: MarketContext) -> List[Signal]:
        """Generate trading signals based on current market context.

        Guarantees:
        - No lookahead: context contains only data from past
        - Deterministic: same context -> same signals
        """
        pass

    def _get_signal_cache_buffer(self) -> List[Tuple[datetime, Dict[str, float]]]:
        """Lazy-initialize the internal signal cache buffer."""
        if self._signal_cache_buffer is None:
            self._signal_cache_buffer = []
        return self._signal_cache_buffer

    def record_signals(self, bar_time: datetime, signals: Dict[str, float]) -> None:
        """Append a per-bar {instrument: score} snapshot to an internal buffer."""
        if self._signal_recording_enabled is False:
            return
        buf = self._get_signal_cache_buffer()
        buf.append((bar_time, dict(signals)))

    def signal_cache_frame(self) -> "pd.DataFrame | None":
        """Return the buffered signal cache as a DataFrame, or ``None`` when the buffer is empty.

        Columns: ``timestamp`` then instrument names sorted, one row per bar.
        """
        buf = self._get_signal_cache_buffer()
        if not buf:
            return None

        import pandas as pd

        all_instruments: set[str] = set()
        for _, scores in buf:
            all_instruments.update(scores.keys())
        sorted_instruments = sorted(all_instruments)

        rows = []
        for ts, scores in buf:
            row: Dict[str, datetime | float | None] = {"timestamp": ts}
            for inst in sorted_instruments:
                row[inst] = scores.get(inst)
            rows.append(row)

        return pd.DataFrame(rows, columns=["timestamp"] + sorted_instruments)
