"""A ``SpecLoader`` over specs already in hand."""

from __future__ import annotations

from collections.abc import Sequence

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec


class FixedSpecLoader:
    """Returns exactly the specs it was built with."""

    def __init__(self, specs: Sequence[PredictionContractSpec]) -> None:
        self._specs = list(specs)

    def load(self) -> list[PredictionContractSpec]:
        return list(self._specs)
