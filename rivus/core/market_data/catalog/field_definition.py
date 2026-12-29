"""FieldDefinition — the one-per-field catalog entity."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator

from rivus.core.market_data.catalog.schema import AccessScope
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy, Carry


class FieldDefinition(BaseModel):
    """Immutable definition of one field (name, cadence, alignment, carry, description).

    ``alignment_policy`` and ``carry`` are the single place a field's grid semantics are
    defined; callers of ``DataContext.get_field`` never choose them.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    cadence: FieldCadence
    alignment_policy: AlignmentPolicy
    carry: Carry
    description: str
    access_scope: AccessScope = AccessScope.PUBLIC

    @model_validator(mode="after")
    def _bounded_carry_needs_ffill(self) -> FieldDefinition:
        if self.carry.is_bounded and self.alignment_policy is not AlignmentPolicy.FFILL:
            raise ValueError(
                f"field {self.name!r}: a bounded carry applies only to FFILL alignment, "
                f"got {self.alignment_policy.value}"
            )
        return self
