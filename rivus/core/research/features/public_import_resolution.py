"""Which ``from <public root> import <name>`` statements bind a framework object, for the
static checks on submitted code (which imports ``rivus_sdk``). A name resolves when
the public package exports that object; the allowed roots live here once.
"""

from __future__ import annotations

import ast
import importlib
from types import MappingProxyType
from typing import Final, Mapping

SDK_ROOT: Final[str] = "rivus_sdk"
PUBLIC_IMPORT_ROOTS: Final[frozenset[str]] = frozenset({SDK_ROOT})
# Roots no artifact of any type may be saved importing: ``rivus`` is the platform's own package,
# the other three are its retired names. Submitted source names ``rivus_sdk``.
REFUSED_IMPORT_ROOTS: Final[frozenset[str]] = frozenset(
    {"flow_framework", "rivus", "rivus_alpha", "rivus_core"}
)


_PUBLIC_PACKAGE_NAMES: Final[Mapping[str, str]] = MappingProxyType({SDK_ROOT: SDK_ROOT})


class UnknownPublicRootError(ValueError):
    """A root that is not one of the public packages was asked for its exports."""


def public_exports(root: str) -> dict[str, object]:
    """The names a public package exports. The one dynamic import of the static checks: the
    package name comes from ``_PUBLIC_PACKAGE_NAMES``, never from submitted source (a root not in
    the table raises :class:`UnknownPublicRootError`)."""
    package = _PUBLIC_PACKAGE_NAMES.get(root)
    if package is None:
        raise UnknownPublicRootError(f"{root!r} is not a public import root")
    return vars(importlib.import_module(package))


def public_import_binds(module: str | None, name: str, target: object) -> bool:
    """True when ``from <module> import <name>`` binds exactly ``target``."""
    if module not in PUBLIC_IMPORT_ROOTS:
        return False
    exported = public_exports(module)
    return name in exported and exported[name] is target


def _imported_modules(node: ast.AST) -> tuple[str, ...]:
    if type(node) is ast.Import:
        return tuple(alias.name for alias in node.names)
    if type(node) is ast.ImportFrom and type(node.module) is str and node.level == 0:
        return (node.module,)
    return ()


def refused_import_error(tree: ast.Module) -> str | None:
    """Why ``tree`` may not be saved (it imports a refused root), or ``None``."""
    for node in ast.walk(tree):
        for module in _imported_modules(node):
            if module.split(".")[0] in REFUSED_IMPORT_ROOTS:
                return (
                    f"import of '{module}' is not allowed in saved code; framework names "
                    f"are imported with `from {SDK_ROOT} import <name>`"
                )
    return None
