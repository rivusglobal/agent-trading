"""What ``AlphaFamilyEvaluator`` (and ``evaluate_alpha_family``) is constructed over."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Protocol

if TYPE_CHECKING:
    from rivus.core.market_data.bars.provider import BarProvider
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.catalog.index_membership import MembershipSchedule
    from rivus.core.market_data.fields.data_context import DataContext
    from rivus.core.research.features.alpha.family import AlphaFamily


class FieldFamily(Protocol):
    """Structural protocol for a DataContext-typed family: ``family_name`` and
    ``compute(ctx) -> {inst: {feature: value}}``, as :class:`FieldFormulaAlphaFamily`
    and other DataContext-backed families implement."""

    @property
    def family_name(self) -> str: ...

    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]: ...


@dataclass(frozen=True, kw_only=True)
class AlphaEvalSetup:
    """The family, data source and universe split of one context-kind-routed evaluator.

    ``membership`` (an index universe) restricts each day's scoring to that day's members.
    """

    family: AlphaFamily | FieldFamily
    provider: BarProvider
    instruments: list[str]
    frequency: str
    basket_root: Path | None
    score_instruments: list[str] | None
    reference_frequencies: Mapping[str, str] = field(default_factory=dict)
    external_field_definitions: Mapping[str, FieldDefinition]
    fields_root: Path | None = None
    membership: MembershipSchedule | None = None
