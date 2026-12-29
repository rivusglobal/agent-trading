"""SpecLoader — Protocol implemented by venue-specific spec discovery classes."""

from typing import List, Protocol, runtime_checkable

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec


@runtime_checkable
class SpecLoader(Protocol):
    """A loader that returns a snapshot of currently active contract specs."""

    def load(self) -> List[PredictionContractSpec]:
        """Return active specs (any filtering — expiry, volume — applied)."""
        ...
