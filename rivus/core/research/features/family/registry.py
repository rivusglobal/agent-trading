"""The one registry of alpha family identity: stable id <-> module + class.

Families are persisted and hashed by stable id, never module path, so renames never
rewrite data or invalidate idempotency claims. Label ``<id>``, or
``<id>:<ClassName>`` for generated ones; a bare ``<name>_cs`` is the legacy slug form.
Stored fields hold the id (:func:`family_module_for_storage`).
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from dataclasses import dataclass
from types import MappingProxyType

# Sibling of this registry package (``features.families``, plural), not ``<__package__>.families``.
FAMILIES_PACKAGE = f"{__package__.rsplit('.', 1)[0]}.families"
# Pre-id dotted spelling: stored values and hash inputs minted before ids use it.
LEGACY_DOTTED_PREFIX = "rivus_core.features.families."


def _load_registered_family_classes() -> MappingProxyType[str, str]:
    if importlib.util.find_spec("rivus.core.research.features.family.private_families") is None:
        return MappingProxyType({})
    module = importlib.import_module("rivus.core.research.features.family.private_families")
    families: MappingProxyType[str, str] = module.PRIVATE_FAMILY_CLASSES
    return families


# Registered families: id -> class name, each defined in ``<FAMILIES_PACKAGE>.<id>``.
REGISTERED_FAMILY_CLASSES: MappingProxyType[str, str] = _load_registered_family_classes()

LEGACY_SLUG_SUFFIX = "_cs"
_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


class UnknownFamilyError(ValueError):
    """A family label that names no registered family and is not a generated ``<id>:<Class>``."""


@dataclass(frozen=True)
class FamilyRef:
    family_id: str
    class_name: str
    # A bare ``<name>_cs`` id: the legacy slug convention, whose family file is written outside
    # this repository and whose class is derived from the id.
    convention: bool = False

    @property
    def module(self) -> str:
        return f"{FAMILIES_PACKAGE}.{self.family_id}"

    @property
    def label(self) -> str:
        """The persisted spelling: the id alone for a registered or legacy-slug family."""
        if self.convention or REGISTERED_FAMILY_CLASSES.get(self.family_id) == self.class_name:
            return self.family_id
        return f"{self.family_id}:{self.class_name}"


def _resolve(label: str) -> tuple[FamilyRef | None, str | None]:
    """``(family, None)``, or ``(None, why the label names no family)``."""
    head, _, class_name = label.partition(":")
    # Strip whichever dotted prefix the label carries: the live package or the frozen
    # pre-id spelling (they differ, and both must resolve).
    family_id = head
    for prefix in (LEGACY_DOTTED_PREFIX, f"{FAMILIES_PACKAGE}."):
        family_id = family_id.removeprefix(prefix)
    if not _IDENTIFIER_RE.fullmatch(family_id):
        return None, f"alpha_family {label!r} is not a family id or <id>:<ClassName>"
    registered = REGISTERED_FAMILY_CLASSES.get(family_id)
    if registered is not None:
        if class_name and class_name != registered:
            return None, f"family {family_id!r} has class {registered}, not {class_name}"
        return FamilyRef(family_id, registered), None
    if not class_name and family_id.endswith(LEGACY_SLUG_SUFFIX):
        convention_class = "".join(part.capitalize() for part in family_id.split("_")) + "Family"
        return FamilyRef(family_id, convention_class, convention=True), None
    if not _IDENTIFIER_RE.fullmatch(class_name):
        return None, (
            f"alpha_family {label!r} names no registered family; a generated family is "
            "<id>:<ClassName>"
        )
    return FamilyRef(family_id, class_name), None


def family_error(label: str) -> str | None:
    """Why ``label`` names no family, or ``None`` when it does."""
    return _resolve(label)[1]


def resolve_family(label: str) -> FamilyRef:
    """The family a label names: an id, ``<id>:<Class>``, or the legacy dotted form of either."""
    ref, error = _resolve(label)
    if ref is None:
        raise UnknownFamilyError(error)
    return ref


def family_label(label: str) -> str:
    """The persisted spelling of a label (what every stored field and hash input holds)."""
    return resolve_family(label).label


def family_id_of_module(module: str) -> str:
    """The family id a loaded family module names: its last component."""
    family_id = module.rsplit(".", 1)[-1]
    if not _IDENTIFIER_RE.fullmatch(family_id):
        raise UnknownFamilyError(f"family module {module!r} does not end in a family id")
    return family_id


def family_module_for_storage(module: str) -> str:
    """The stored spelling of a family module: the id for a framework family module."""
    for prefix in (LEGACY_DOTTED_PREFIX, f"{FAMILIES_PACKAGE}."):
        if module.startswith(prefix):
            return family_id_of_module(module)
    return module


def framework_family_id(module: str) -> str | None:
    """The id of a framework family module or of a stored family id; ``None`` for any other
    module (a tenant or ``agent_generated.`` module)."""
    if _IDENTIFIER_RE.fullmatch(module):
        return module
    stored = family_module_for_storage(module)
    return stored if stored != module else None


def legacy_family_module(family_id: str) -> str:
    """The frozen pre-id spelling of a family's module, for hash inputs minted before ids existed
    (so their keys survive a package move)."""
    return LEGACY_DOTTED_PREFIX + family_id
