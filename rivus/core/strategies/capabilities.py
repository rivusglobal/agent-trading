"""Guarded accessors for per-contract strategy capability surfaces.

A strategy is exactly one of two contracts: legacy ``StrategyBase.generate_signals`` or
pipeline ``Strategy.target_intents``. ``StrategyBase`` declares capabilities on the base
class; the pipeline contract keeps one engine-facing method, so each capability is a separate
declared Protocol under ``rivus/core/strategies/pipeline/``. An undeclared capability is
answered fail-closed, never with a substituted default.

This is the ONE home of that dispatch (``isinstance``/``issubclass`` on declared types, never
``hasattr`` or try/else).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Dict, List, Set, TypeAlias, Union

from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.backtesting.strategy_evaluation_diagnostics import StrategyEvaluationDiagnostics
from rivus.core.contracts.errors import CandidateContractTypeError
from rivus.core.strategies.pipeline.evaluation_diagnostics import EvaluationDiagnosticsDeclaring
from rivus.core.strategies.pipeline.field_declaration import FieldsDeclaring
from rivus.core.strategies.pipeline.independent_windowing import IndependentWindowingDeclaring
from rivus.core.strategies.pipeline.warmup.declaration import WarmupDeclaring

if TYPE_CHECKING:
    from rivus.core.strategies.pipeline.strategy import Strategy

#: A constructed strategy instance: exactly one of the two engine contracts.
EngineStrategy: TypeAlias = Union[StrategyBase, "Strategy"]


def strategy_required_params(strategy: object) -> Set[str]:
    """Return the params a strategy requires in ``config.strategy_params``."""
    if isinstance(strategy, StrategyBase):
        return strategy.required_params()
    return set()


def _warmup_mapping(declared: Mapping[str, int]) -> Dict[str, int]:
    if not issubclass(type(declared), Mapping):
        raise CandidateContractTypeError(
            "required_warmup_bars must return a mapping of frequency to bar count, got "
            f"{type(declared).__name__}"
        )
    return dict(declared)


def strategy_required_warmup_bars(strategy: object) -> Dict[str, int]:
    """Return the per-frequency warmup bar counts a strategy declares.

    ``StrategyBase.required_warmup_bars()`` is read on the instance (some override it as an
    instance method); a pipeline strategy declares via ``WarmupDeclaring``. An empty mapping
    means UNDECLARED: ``resolve_warmup_bars_by_frequency`` raises for every needed frequency.

    The ``WarmupDeclaring`` import is function-local to break an import cycle through
    ``rivus.core.strategies.pipeline`` back into the adapters at package init.
    """
    if isinstance(strategy, StrategyBase):
        return _warmup_mapping(strategy.required_warmup_bars())

    if isinstance(strategy, WarmupDeclaring):
        return _warmup_mapping(strategy.required_warmup_bars())
    return {}


def strategy_required_fields(strategy: object) -> List[str]:
    """Return the external field names a strategy instance declares: only a pipeline
    ``Strategy`` implementing ``FieldsDeclaring`` declares any; every other strategy
    (``StrategyBase`` is frozen) reads bars only, spelled as the empty list.
    """

    if isinstance(strategy, FieldsDeclaring):
        declared = strategy.required_fields()
        if issubclass(type(declared), (str, bytes)) or not issubclass(type(declared), Iterable):
            raise CandidateContractTypeError(
                f"required_fields must return a list of field names, got {type(declared).__name__}"
            )
        return list(declared)
    return []


def strategy_declared_basket_etfs(strategy: object) -> List[str]:
    """Return the ETF ids whose basket definitions a strategy instance needs."""
    if isinstance(strategy, StrategyBase):
        return strategy.declared_basket_etfs()
    return []


def strategy_class_supports_backtest_continuation(strategy_cls: type) -> bool:
    """Whether a strategy class declares stateful backtest continuation
    (``supports_backtest_continuation`` plus the paired export/restore state methods).
    Pipeline ``Strategy`` classes have neither; ``TradingEngine`` refuses to checkpoint
    them.
    """
    if issubclass(strategy_cls, StrategyBase):
        return strategy_cls.supports_backtest_continuation()
    return False


def strategy_class_supports_independent_windowing(strategy_cls: type) -> bool:
    """Return whether a strategy class is eligible for independent batch windowing.

    ``StrategyBase`` is eligible by default (opt-out ``independent_windowing_enabled``). A
    pipeline class must implement ``IndependentWindowingDeclaring``, else ``False``: eligibility
    is claimed, never inherited. The import is function-local to avoid the same cycle as
    :func:`strategy_required_warmup_bars`.
    """
    if issubclass(strategy_cls, StrategyBase):
        return strategy_cls.supports_independent_windowing()

    if issubclass(strategy_cls, IndependentWindowingDeclaring):
        return strategy_cls.supports_independent_windowing()
    return False


def strategy_consume_evaluation_diagnostics(
    strategy: object,
) -> StrategyEvaluationDiagnostics | None:
    """Return AND CLEAR the diagnostics a strategy produced for this evaluation.

    Consume-and-clear is part of the contract: the caller invokes this twice per bar (pre-clear,
    then consume). ``StrategyBase`` is checked FIRST (it also structurally satisfies the
    protocol); a pipeline strategy not implementing ``EvaluationDiagnosticsDeclaring`` gets
    ``None``. The import is function-local to avoid the same cycle as
    :func:`strategy_required_warmup_bars`.
    """
    if isinstance(strategy, StrategyBase):
        return strategy.consume_evaluation_diagnostics()

    if isinstance(strategy, EvaluationDiagnosticsDeclaring):
        return strategy.consume_evaluation_diagnostics()
    return None


def strategy_participates_in_protective_exit(strategy: object) -> bool:
    """Return whether a strategy can ever arm an engine-side protective exit.

    ``ProtectiveExitEvaluator`` is driven only by ``SignalOrderType.TRAIL``, which only a
    ``StrategyBase`` subclass can emit: ``_intents_to_signals`` maps pipeline intents to
    MARKET/LIMIT/STOP only. For a pipeline strategy a stop could never gain params or
    fire, so this is resolved once at engine construction, not per fill.
    """
    return isinstance(strategy, StrategyBase)
