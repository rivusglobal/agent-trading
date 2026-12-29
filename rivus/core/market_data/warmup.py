"""The ONE source of "how much history does this strategy need?".

No default, floor or fallback: an undeclared frequency raises
:class:`UndeclaredWarmupError`. ``max_historical_bars`` is a separate memory ceiling,
so :func:`resolve_effective_read_cap_by_frequency` is the ONE place that raises the
read cap to cover the declaration (backtest and paper/live both call it).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from numbers import Integral
from typing import Dict, Iterable

from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.strategies.capabilities import strategy_required_warmup_bars


class UndeclaredWarmupError(RuntimeError):
    """A strategy did not declare its warmup requirement for a frequency in use."""

    def __init__(self, strategy_name: str, frequency: str, declared: Dict[str, int]) -> None:
        self.strategy_name = strategy_name
        self.frequency = frequency
        self.declared = dict(declared)
        super().__init__(
            f"Strategy {strategy_name!r} declares no warmup requirement for frequency "
            f"{frequency!r}. Declared frequencies: {sorted(declared) or '<none>'}. "
            f"Add {frequency!r} to this strategy's required_warmup_bars() — warmup is "
            "never defaulted: the backtest fetch, the streaming retention "
            "window, and the paper/live history fetch all read this declaration."
        )


def resolve_warmup_bars_by_frequency(
    strategy: object,
    frequencies: Iterable[str],
    strategy_name: str,
) -> Dict[str, int]:
    """Resolve the per-frequency warmup bar count for ``frequencies``.

    Args:
        strategy: An INSTANCE of the strategy that will run. Read off the
            instance, never the class: a declaration may legitimately depend on
            constructor params (``h_mfs_wick_pressure`` returns
            ``{self.frequency: self.wick_lookback + 5}``, ``ensemble_strategy``
            merges its sub-strategies), so a class-level read cannot answer the
            question for every strategy in the catalog.
        frequencies: Every bar frequency the run configures for this strategy.
        strategy_name: Catalog id used in the error message.
    """
    declared = strategy_required_warmup_bars(strategy)
    resolved: Dict[str, int] = {}
    for frequency in frequencies:
        if frequency in resolved:
            continue
        if frequency not in declared:
            raise UndeclaredWarmupError(strategy_name, frequency, declared)
        bars = declared[frequency]
        if not issubclass(type(bars), Integral):
            raise CandidateContractTypeError(
                f"Strategy {strategy_name!r} declares {bars!r} warmup bars for frequency "
                f"{frequency!r}; warmup bar counts must be whole numbers."
            )
        if bars < 0:
            raise CandidateContractViolationError(
                f"Strategy {strategy_name!r} declares {bars} warmup bars for frequency "
                f"{frequency!r}; warmup bar counts must be non-negative."
            )
        resolved[frequency] = bars
    return resolved


def warmup_seed_window(
    end: datetime, bar_delta: timedelta, warmup_bars: int
) -> tuple[datetime, datetime] | None:
    """The ``(start, end)`` history window that seeds ``warmup_bars`` bars, or ``None``."""
    if warmup_bars < 0:
        raise ValueError(f"warmup bar counts must be non-negative, got {warmup_bars}")
    if warmup_bars == 0:
        return None
    return end - bar_delta * warmup_bars, end


def resolve_effective_read_cap_by_frequency(
    strategy: object,
    frequencies: Iterable[str],
    max_historical_bars: int,
) -> Dict[str, int]:
    """Resolve the per-frequency effective READ cap: ``max(declared_warmup, max_historical_bars)``.

    ``max_historical_bars`` is a per-job memory ceiling not derived from
    ``required_warmup_bars()``, so it must never silently cut a strategy below its declaration.
    It never LOWERS a declaration; an undeclared frequency keeps the ceiling (declaring is
    mandatory only for fetch/seed, :func:`resolve_warmup_bars_by_frequency`).

    This is the ONE place the formula is computed (``TradingEngine`` and
    ``RealtimeRunner._resolve_max_historical_bars``).

    Args:
        strategy: an INSTANCE of the strategy that will run, never the class.
        frequencies: every frequency the cap must cover; each gets an entry.
        max_historical_bars: the job's configured memory ceiling.
    """
    declared = strategy_required_warmup_bars(strategy)
    return {
        frequency: max(declared.get(frequency, 0), max_historical_bars) for frequency in frequencies
    }
