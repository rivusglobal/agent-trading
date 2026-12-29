"""FamilyContextKind — the explicit routing marker for alpha families."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable


class FamilyContextKind(StrEnum):
    """The context world an alpha family's ``compute`` is typed against."""

    ALPHA_CONTEXT = "alpha_context"  # Legacy SimpleBarContext / MarketContext path.
    DATA_CONTEXT = "data_context"  # Unified field-platform DataContext path.


# The class attribute a family sets to declare its context kind. Owned here so the
# name is a single constant, not a free-typed string at each routing call site.
FAMILY_CONTEXT_KIND_ATTR = "context_kind"


@runtime_checkable
class _DeclaresContextKind(Protocol):
    context_kind: object  # FAMILY_CONTEXT_KIND_ATTR


def family_context_kind(family: object) -> FamilyContextKind:
    """Return the :class:`FamilyContextKind` a family declares.

    No marker means ``ALPHA_CONTEXT``. Never route by signature probing.
    """
    declared = family.context_kind if isinstance(family, _DeclaresContextKind) else None
    if declared is None:
        return FamilyContextKind.ALPHA_CONTEXT
    if not isinstance(declared, FamilyContextKind):
        raise TypeError(
            f"{type(family).__name__}.{FAMILY_CONTEXT_KIND_ATTR} must be a "
            f"FamilyContextKind, got {declared!r}"
        )
    return declared
