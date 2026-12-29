"""AlphaFamily protocol and AlphaDefinition frozen dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Protocol, Sequence, Tuple, runtime_checkable

if TYPE_CHECKING:
    from rivus.core.research.features.alpha.context import AlphaContext


@dataclass(frozen=True)
class AlphaDefinition:
    """Immutable descriptor for a single feature."""

    name: str
    family: str
    description: str
    lookback_bars: int


@runtime_checkable
class AlphaFamily(Protocol):
    """Protocol for composable feature families."""

    @property
    def family_name(self) -> str: ...

    @property
    def feature_definitions(self) -> Tuple[AlphaDefinition, ...]: ...

    def compute(self, context: "AlphaContext") -> Dict[str, Dict[str, float]]:
        """Return ``{instrument_id: {feature_name: value}}`` for the current bar."""
        ...


@runtime_checkable
class DeclaresFeatureDefinitions(Protocol):
    """A family that declares its features; field and formula families may not."""

    @property
    def feature_definitions(self) -> Sequence[AlphaDefinition]: ...


@runtime_checkable
class _Named(Protocol):
    @property
    def family_name(self) -> str: ...


def family_label(family: object) -> str:
    """``family_name`` for a log or message; the class name of a family that declares none."""
    return family.family_name if isinstance(family, _Named) else type(family).__name__
