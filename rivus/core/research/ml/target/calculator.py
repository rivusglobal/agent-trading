"""The protocol of a target (label) calculator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.research.ml.target.result import TargetResult
    from rivus.core.research.ml.target.spec import TargetSpec


class TargetCalculator(Protocol):
    """Protocol for target/label calculators."""

    def calculate(
        self,
        close_prices: dict[str, pd.Series],
        volumes: dict[str, pd.Series],
        instruments: list,
        spec: TargetSpec,
    ) -> dict[str, TargetResult]: ...
