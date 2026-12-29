"""One definition of an empty contract life, shared by spec discovery and the spec catalog."""

from __future__ import annotations

from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
)


def has_empty_contract_life(spec: PredictionContractSpec) -> bool:
    """True when the life end is not after ``market_start``: the contract has no tradeable life."""
    return contract_life_end(spec) <= spec.market_start
