"""Alpha-candidate protocol for Rivus local authoring."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.research.features.alpha.family import AlphaDefinition
from rivus_sdk.market_data_context import MarketDataContext
from rivus_sdk.result import AlphaResult


@runtime_checkable
class AlphaCandidate(Protocol):
    @property
    def family_name(self) -> str: ...

    @property
    def feature_definitions(self) -> tuple[AlphaDefinition, ...]: ...

    def compute(self, context: MarketDataContext) -> AlphaResult: ...
