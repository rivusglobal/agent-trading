"""Static ``FamilyContextKind`` of a stored alpha-family source: an ADVISORY second opinion.

The authority is the runtime ``family_context_kind(instance)``, run on the hash-verified
source in the sandbox (``family_kind_probe.py``); static analysis cannot equal it. A
definite kind that DIFFERS refuses the alpha; ``None`` never blocks. AGREE is not proof (a
family can detect the probe through indirection not listed here), so a human reads the source
(``--show-source``) before apply.

A definite kind is answered only when:

- the class is defined exactly once at module level, undecorated, no keywords;
- bases are none, ``object``, ``AlphaFamily`` or ``FieldFormulaAlphaFamily``, each name bound
  ONCE by an unaliased import from the real rivus.core module (or ``rivus_sdk``);
- the class name is never rebound; module level holds only imports, assignments, defs,
  classes, a docstring and ``pass``; the class only assignments, defs, docstring, ``pass``;
- ``context_kind`` appears only as one class-level ``context_kind =
  FamilyContextKind.<MEMBER>`` (never a string);
- no reflection or frame/module machinery (``setattr``, ``getattr``, ``vars``, ``type``,
  dunder access, ``sys``, ``inspect``, ``gc``, ``types``, ``ctypes``, ``importlib``,
  ``builtins``, ...), no attribute store on anything but ``self``/``cls``, no match, walrus,
  type alias or type parameter.
"""

from __future__ import annotations

import ast
from typing import Final

from rivus.core.research.features.alpha.family import AlphaFamily
from rivus.core.research.features.family.context_kind import (
    FAMILY_CONTEXT_KIND_ATTR,
    FamilyContextKind,
)
from rivus.core.research.features.field.formula_alpha_family import FieldFormulaAlphaFamily
from rivus.core.research.features.public_import_resolution import SDK_ROOT, public_import_binds

_FORMULA_BASE: Final[str] = "FieldFormulaAlphaFamily"
_ALPHA_FAMILY_BASE: Final[str] = "AlphaFamily"
_BASE_OBJECTS: Final[dict[str, object]] = {
    _ALPHA_FAMILY_BASE: AlphaFamily,
    _FORMULA_BASE: FieldFormulaAlphaFamily,
    "FamilyContextKind": FamilyContextKind,
}
_DYNAMIC_NAMES: Final[frozenset[str]] = frozenset(
    {
        "setattr", "delattr", "exec", "eval", "compile", "globals", "locals", "__import__",
        "__dict__", "__setattr__", "__bases__", "__init_subclass__", "__set_name__",
        "__build_class__", "getattr", "vars", "type", "__getattribute__", "__getattr__",
        "__globals__",
        "_getframe", "currentframe", "f_globals", "f_locals", "f_back", "gc",
    }
)  # fmt: skip

#: Constructs refused anywhere in the source: each can rebind or shadow a name in a way the
#: binding count does not model (match captures, walrus, type aliases and type parameters).
_REFUSED_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.Match,
    ast.NamedExpr,
    ast.TypeAlias,
    ast.TypeVar,
    ast.ParamSpec,
    ast.TypeVarTuple,
)
_TYPE_PARAM_NODES: Final = (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)
#: Module-object and import-machinery names: they can swap what a base name resolves to.
_MODULE_MACHINERY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "importlib",
        "builtins",
        "__builtins__",
        "ModuleType",
        "sys",
        "inspect",
        "gc",
        "types",
        "ctypes",
    }
)
_MODULE_MACHINERY_ATTRS: Final[frozenset[str]] = frozenset({"modules", "sys"})
_SELF_NAMES: Final[frozenset[str]] = frozenset({"self", "cls"})
#: Statements accepted at module level and in the target class body (anything else -> None).
#: Module level is imports, assignments, defs, classes, a docstring and ``pass``; a class body
#: is assignments, defs, a docstring and ``pass``.
_MODULE_STATEMENTS: Final[tuple[type[ast.stmt], ...]] = (
    ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef,
    ast.AsyncFunctionDef, ast.ClassDef, ast.Pass,
)  # fmt: skip
_CLASS_STATEMENTS: Final[tuple[type[ast.stmt], ...]] = (
    ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.AsyncFunctionDef, ast.Pass,
)  # fmt: skip


def _base_name(base: ast.expr) -> str | None:
    return base.id if isinstance(base, ast.Name) else None


def _pattern_and_handler_names(node: ast.AST) -> tuple[str | None, ...]:
    """Names bound by a match capture, an ``except ... as`` clause or a type parameter."""
    if isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)):
        return (node.name,)
    if isinstance(node, ast.MatchMapping):
        return (node.rest,)
    if isinstance(node, _TYPE_PARAM_NODES):
        return (node.name,)
    return ()


def _mentions_of_context_kind(tree: ast.AST) -> int:
    count = 0
    for node in ast.walk(tree):
        names: tuple[str | None, ...] = _pattern_and_handler_names(node)
        if names:
            pass
        elif isinstance(node, ast.Name):
            names = (node.id,)
        elif isinstance(node, ast.Attribute):
            names = (node.attr,)
        elif isinstance(node, ast.Constant):
            names = (node.value,) if isinstance(node.value, str) else ()
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = (node.name,)
        elif isinstance(node, ast.alias):
            names = (node.name, node.asname)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = tuple(node.names)
        elif isinstance(node, (ast.arg, ast.keyword)):
            names = (node.arg,)
        count += sum(1 for name in names if name == FAMILY_CONTEXT_KIND_ATTR)
    return count


def _uses_dynamic_machinery(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_NAMES:
            return True
        if isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_NAMES:
            return True
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in _DYNAMIC_NAMES
        ):
            return True
    return False


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _refused_surface(tree: ast.Module, cls: ast.ClassDef) -> bool:
    """True when the source uses a construct the classifier does not model (fail closed)."""
    if any(not (isinstance(s, _MODULE_STATEMENTS) or _is_docstring(s)) for s in tree.body):
        return True
    if any(not (isinstance(s, _CLASS_STATEMENTS) or _is_docstring(s)) for s in cls.body):
        return True
    for node in ast.walk(tree):
        if _REFUSED_NODES and isinstance(node, _REFUSED_NODES):
            return True
        if isinstance(node, ast.Attribute):
            if node.attr in _MODULE_MACHINERY_ATTRS:
                return True
            if isinstance(node.value, ast.Name) and node.value.id == "object":
                return True  # object.__setattr__ and friends bypass every instance override
            stored = isinstance(node.ctx, (ast.Store, ast.Del))
            if stored and not (isinstance(node.value, ast.Name) and node.value.id in _SELF_NAMES):
                return True  # module-object / class mutation: m.AlphaFamily = X
        elif isinstance(node, ast.Name) and node.id in _MODULE_MACHINERY_NAMES:
            return True
        elif isinstance(node, ast.alias) and node.name.split(".")[0] in _MODULE_MACHINERY_NAMES:
            return True
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in _MODULE_MACHINERY_NAMES
        ):
            return True
        elif isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == SDK_ROOT for a in node.names
        ):
            return True  # only ``from <real module> import Name`` is accepted
    return False


def _bindings(tree: ast.AST, name: str) -> list[ast.AST]:
    """Every node that binds ``name`` (store/del, def, class, import, global/nonlocal, arg)."""
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load):
            found.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                found.append(node)
        elif isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == name:
            found.append(node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            found.append(node)
        elif isinstance(node, ast.arg) and node.arg == name:
            found.append(node)
        elif name in _pattern_and_handler_names(node):
            found.append(node)
    return found


def _is_genuine_import(tree: ast.Module, name: str) -> bool:
    """``name`` has exactly one binding and it is THIS un-aliased alias of a top-level
    ``from <real module> import`` (a sibling alias must not vouch for it).
    """
    bound = _bindings(tree, name)
    if len(bound) != 1 or not isinstance(bound[0], ast.alias):
        return False
    alias = bound[0]
    if alias.name != name or alias.asname is not None:
        return False
    return any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.level == 0
        and public_import_binds(stmt.module, name, _BASE_OBJECTS[name])
        and any(candidate is alias for candidate in stmt.names)
        for stmt in tree.body
    )


def _declared_kind(value: ast.expr, tree: ast.Module) -> FamilyContextKind | None:
    if (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and value.value.id == "FamilyContextKind"
        and _is_genuine_import(tree, "FamilyContextKind")
    ):
        return {m.name: m for m in FamilyContextKind}.get(value.attr)
    return None


def family_context_kind_from_source(code: str, class_name: str) -> FamilyContextKind | None:
    """The kind ``class_name`` declares in ``code``, or ``None`` when not statically certain."""
    tree = ast.parse(code)
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name]
    if len(classes) != 1:
        return None
    cls = classes[0]
    if cls not in tree.body or cls.keywords or cls.decorator_list:
        return None
    if _refused_surface(tree, cls):
        return None
    if len(_bindings(tree, class_name)) != 1 or _uses_dynamic_machinery(tree):
        return None  # rebound or reflectively mutated
    bases = [_base_name(base) for base in cls.bases]
    allowed = {"object", _ALPHA_FAMILY_BASE, _FORMULA_BASE}
    if any(base is None or base not in allowed for base in bases):
        return None
    if any(base != "object" and not _is_genuine_import(tree, str(base)) for base in bases):
        return None
    if "object" in bases and _bindings(tree, "object"):
        return None

    mentions = _mentions_of_context_kind(tree)
    declarations = [
        stmt
        for stmt in cls.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == FAMILY_CONTEXT_KIND_ATTR
    ]
    if declarations:
        if len(declarations) != 1 or mentions != 1:
            return None
        return _declared_kind(declarations[0].value, tree)
    if mentions:
        return None
    if _FORMULA_BASE in bases:
        return FamilyContextKind.DATA_CONTEXT
    return FamilyContextKind.ALPHA_CONTEXT
