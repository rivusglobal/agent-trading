"""``IndependentWindowingDeclaring``: may this pipeline strategy be split into standalone
backtest windows sharing no state?

Class-level ``issubclass`` (the reader gets a class), read only by
:func:`rivus.core.strategies.capabilities.strategy_class_supports_independent_windowing`.

Not implemented means ``False``. Polarity is opposite to ``StrategyBase``, where eligibility
is the default. ``StrategyBase`` structurally satisfies this too, so callers check
``issubclass(cls, StrategyBase)`` first.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class IndependentWindowingDeclaring(Protocol):
    """Declares whether a strategy class is eligible for independent batch windowing."""

    @classmethod
    def supports_independent_windowing(cls) -> bool:
        """Return whether isolated backtest windows are valid for this strategy class."""
        ...
