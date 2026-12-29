"""AST scan for module-level mutable caches, shared by the process-cache guard test and
inventory runs so there is one definition of a cache.

Pure syntax: it never imports what it scans (module side effects).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ModuleCache",
    "scan_module_caches",
    "scan_paths",
    "scan_registrations",
]

# Names matching these shapes hold mutable per-process state. Deliberately
# conservative: a false positive costs one allowlist line with a reason, while a
# false negative is a leak that reddens someone else's unrelated test months
# later — the failure mode this whole redesign exists to end.
_CACHE_NAME_SUFFIXES = (
    "_CACHE",
    "_CACHES",
    "_PACERS",
    "_JOBS",
    "_STORES",
    "_OVERLAY",
    "_INFLIGHT",
    "_ENGINES",
)
_CACHE_NAME_INFIXES = ("_CACHE_",)
_LRU_DECORATORS = {"lru_cache", "cache"}


@dataclass(frozen=True)
class ModuleCache:
    """A module-level mutable cache binding found by the scan."""

    qualified_name: str
    path: Path
    lineno: int
    kind: str  # "binding" | "lru_cache" | "singleton"


@dataclass(frozen=True)
class _ImmutableImportBindings:
    mapping_proxy_names: frozenset[str] = frozenset()
    types_modules: frozenset[str] = frozenset()
    pyarrow_modules: frozenset[str] = frozenset()
    pyarrow_schema_names: frozenset[str] = frozenset()
    shadowed: frozenset[str] = frozenset()


def _module_name(path: Path, repo_root: Path) -> str:
    rel = path.relative_to(repo_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


# Locks, string keys/prefixes, and compiled regexes share cache-shaped infixes
# (`_admin_check_cache_lock`, `_ALPHA_POOL_ALL_CACHE_KEY`) but are not
# the mutable maps this guard exists to reset.
_NOT_A_CACHE_SUFFIXES = (
    "_LOCK",
    "_LOCKS_META",
    "_KEY",
    "_KEYS",
    "_PREFIX",
    "_RE",
    "_TTL",
    "_MAX_SIZE",
    "_SECONDS",
    "_INVALIDATOR",
    "_BYTES",
    "_ROOT",
)


def _is_cache_name(name: str) -> bool:
    upper = name.upper()
    if any(upper.endswith(suffix) for suffix in _NOT_A_CACHE_SUFFIXES):
        return False
    return upper.endswith(_CACHE_NAME_SUFFIXES) or any(
        infix in upper for infix in _CACHE_NAME_INFIXES
    )


_MUTABLE_CONTAINERS = (
    ast.Dict,
    ast.List,
    ast.Set,
    ast.DictComp,
    ast.ListComp,
    ast.SetComp,
)
_IMMUTABLE_SEQUENCE_FACTORIES = frozenset({"frozenset", "tuple"})
_STAR_IMPORT_SHADOWED = frozenset({"dict", "frozenset", "tuple"})


def _collect_top_import(
    stmt: ast.Import,
    types_modules: set[str],
    pyarrow_modules: set[str],
    shadowed: set[str],
) -> None:
    for alias in stmt.names:
        bound = alias.asname or alias.name.split(".", 1)[0]
        if alias.name == "types":
            types_modules.add(bound)
        elif alias.name == "pyarrow" or (
            alias.asname is None and alias.name.startswith("pyarrow.")
        ):
            pyarrow_modules.add(bound)
        else:
            shadowed.add(bound)


def _collect_top_import_from(
    stmt: ast.ImportFrom,
    proxy_names: set[str],
    pyarrow_schema_names: set[str],
    shadowed: set[str],
) -> bool:
    has_star = False
    for alias in stmt.names:
        if alias.name == "*":
            has_star = True
            continue
        bound = alias.asname or alias.name
        if stmt.level == 0 and stmt.module == "types" and alias.name == "MappingProxyType":
            proxy_names.add(bound)
        elif stmt.level == 0 and stmt.module == "pyarrow" and alias.name == "schema":
            pyarrow_schema_names.add(bound)
        else:
            shadowed.add(bound)
    return has_star


def _record_nested_import(node: ast.Import | ast.ImportFrom, shadowed: set[str]) -> bool:
    if isinstance(node, ast.Import):
        for alias in node.names:
            shadowed.add(alias.asname or alias.name.split(".", 1)[0])
        return False
    has_star = False
    for alias in node.names:
        if alias.name == "*":
            has_star = True
        else:
            shadowed.add(alias.asname or alias.name)
    return has_star


def _record_target_shadow(node: ast.AST, shadowed: set[str]) -> None:
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        shadowed.add(node.id)
    elif (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and isinstance(node.ctx, (ast.Store, ast.Del))
    ):
        shadowed.add(node.value.id)
    elif isinstance(node, ast.ExceptHandler) and node.name is not None:
        shadowed.add(node.name)


def _collect_nested_shadows(node: ast.AST, shadowed: set[str]) -> bool:
    """Record module-scope bindings/mutations under ``node``; return True on wildcard import."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        shadowed.add(node.name)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Global):
                shadowed.update(inner.names)
        return False
    if isinstance(node, ast.Lambda):
        return False
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _record_nested_import(node, shadowed)
    _record_target_shadow(node, shadowed)
    has_star = False
    for child in ast.iter_child_nodes(node):
        if _collect_nested_shadows(child, shadowed):
            has_star = True
    return has_star


def _collect_immutable_bindings(tree: ast.Module) -> _ImmutableImportBindings:
    proxy_names: set[str] = set()
    types_modules: set[str] = set()
    pyarrow_modules: set[str] = set()
    pyarrow_schema_names: set[str] = set()
    shadowed: set[str] = set()
    has_star = False

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            _collect_top_import(stmt, types_modules, pyarrow_modules, shadowed)
        elif isinstance(stmt, ast.ImportFrom):
            if _collect_top_import_from(stmt, proxy_names, pyarrow_schema_names, shadowed):
                has_star = True
        elif _collect_nested_shadows(stmt, shadowed):
            has_star = True

    if has_star:
        return _ImmutableImportBindings(shadowed=_STAR_IMPORT_SHADOWED)

    groups = (proxy_names, types_modules, pyarrow_modules, pyarrow_schema_names)
    for idx, left in enumerate(groups):
        for right in groups[idx + 1 :]:
            shadowed.update(left & right)

    return _ImmutableImportBindings(
        mapping_proxy_names=frozenset(proxy_names - shadowed),
        types_modules=frozenset(types_modules - shadowed),
        pyarrow_modules=frozenset(pyarrow_modules - shadowed),
        pyarrow_schema_names=frozenset(pyarrow_schema_names - shadowed),
        shadowed=frozenset(shadowed),
    )


def _is_mapping_proxy_call(node: ast.Call, bindings: _ImmutableImportBindings) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in bindings.mapping_proxy_names
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in bindings.types_modules
        and func.attr == "MappingProxyType"
    )


def _is_pyarrow_schema_call(node: ast.Call, bindings: _ImmutableImportBindings) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in bindings.pyarrow_schema_names
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in bindings.pyarrow_modules
        and func.attr == "schema"
    )


def _is_immutable_sequence_call(node: ast.Call, bindings: _ImmutableImportBindings) -> bool:
    func = node.func
    if not (
        isinstance(func, ast.Name)
        and func.id in _IMMUTABLE_SEQUENCE_FACTORIES
        and func.id not in bindings.shadowed
    ):
        return False
    if node.keywords or len(node.args) > 1:
        return False
    if not node.args:
        return True
    arg = node.args[0]
    return isinstance(arg, (ast.List, ast.Set, ast.Tuple)) and all(
        not isinstance(elt, ast.Starred) and _is_provably_immutable_expr(elt, bindings)
        for elt in arg.elts
    )


def _is_provably_immutable_expr(node: ast.expr, bindings: _ImmutableImportBindings) -> bool:
    if isinstance(node, (ast.Constant, ast.JoinedStr)):
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_provably_immutable_expr(node.operand, bindings)
    if isinstance(node, ast.Tuple):
        return all(
            not isinstance(elt, ast.Starred) and _is_provably_immutable_expr(elt, bindings)
            for elt in node.elts
        )
    if isinstance(node, ast.IfExp):
        return _is_provably_immutable_expr(node.body, bindings) and _is_provably_immutable_expr(
            node.orelse, bindings
        )
    if isinstance(node, ast.Call):
        return _is_immutable_sequence_call(node, bindings) or _is_immutable_mapping_proxy(
            node, bindings
        )
    return False


def _is_immutable_dict_literal(node: ast.Dict, bindings: _ImmutableImportBindings) -> bool:
    return all(key is not None for key in node.keys) and all(
        _is_provably_immutable_expr(val, bindings) for val in node.values
    )


def _is_immutable_pair_seq(node: ast.List | ast.Tuple, bindings: _ImmutableImportBindings) -> bool:
    for elt in node.elts:
        if not (isinstance(elt, (ast.List, ast.Tuple)) and len(elt.elts) == 2):
            return False
        if isinstance(elt.elts[0], ast.Starred) or isinstance(elt.elts[1], ast.Starred):
            return False
        if not _is_provably_immutable_expr(elt.elts[1], bindings):
            return False
    return True


def _is_immutable_dict_call(node: ast.Call, bindings: _ImmutableImportBindings) -> bool:
    if not (
        isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and "dict" not in bindings.shadowed
    ):
        return False
    if len(node.args) > 1:
        return False
    if any(
        kw.arg is None or not _is_provably_immutable_expr(kw.value, bindings)
        for kw in node.keywords
    ):
        return False
    if not node.args:
        return True
    arg = node.args[0]
    if isinstance(arg, ast.Dict):
        return _is_immutable_dict_literal(arg, bindings)
    if isinstance(arg, ast.DictComp):
        return _is_provably_immutable_expr(arg.value, bindings)
    if isinstance(arg, (ast.List, ast.Tuple)):
        return _is_immutable_pair_seq(arg, bindings)
    return False


def _is_immutable_mapping_proxy(node: ast.Call, bindings: _ImmutableImportBindings) -> bool:
    if not _is_mapping_proxy_call(node, bindings) or len(node.args) != 1 or node.keywords:
        return False
    backing = node.args[0]
    if isinstance(backing, ast.Dict):
        return _is_immutable_dict_literal(backing, bindings)
    if isinstance(backing, ast.DictComp):
        return _is_provably_immutable_expr(backing.value, bindings)
    if isinstance(backing, ast.Call):
        return _is_immutable_dict_call(backing, bindings) or _is_immutable_mapping_proxy(
            backing, bindings
        )
    return False


def _is_mutable_literal_or_factory(
    node: ast.expr | None, bindings: _ImmutableImportBindings
) -> bool:
    if node is None:
        return False
    if isinstance(node, _MUTABLE_CONTAINERS):
        return True
    if isinstance(node, ast.Call):
        if _is_immutable_mapping_proxy(node, bindings) or _is_pyarrow_schema_call(node, bindings):
            return False
        # Any other constructor assigned to a cache-shaped name is process state
        # (dict/list/set factories, BoundedLruCache, _PersistingDict, ...).
        return True
    # Alias of another module's cache (``_user_stores = _ctx.user_stores``).
    return isinstance(node, (ast.Name, ast.Attribute))


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _is_none_constant(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def scan_module_caches(path: Path, repo_root: Path) -> list[ModuleCache]:
    """Return every module-level mutable cache binding declared in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))

    module = _module_name(path, repo_root)
    bindings = _collect_immutable_bindings(tree)
    # A second name for a function of this module holds no state.
    functions = {
        n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    found: list[ModuleCache] = []

    # Only module level: a cache inside a function or class is per-call or
    # per-instance state, not process-global, and resetting it makes no sense.
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Name) and node.value.id in functions:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and _is_cache_name(target.id):
                    if _is_mutable_literal_or_factory(node.value, bindings):
                        found.append(
                            ModuleCache(f"{module}.{target.id}", path, node.lineno, "binding")
                        )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            # Optional singletons (`_job_store: X | None = None`) are injected
            # by test fakes, not cleared. Only a cache-shaped name is in
            # scope — otherwise this scan would demand an allowlist line for
            # every lazy handle in the process.
            if _is_none_constant(node.value) and _is_cache_name(name):
                found.append(ModuleCache(f"{module}.{name}", path, node.lineno, "singleton"))
            elif _is_cache_name(name) and _is_mutable_literal_or_factory(node.value, bindings):
                found.append(ModuleCache(f"{module}.{name}", path, node.lineno, "binding"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _decorator_names(node) & _LRU_DECORATORS:
                found.append(ModuleCache(f"{module}.{node.name}", path, node.lineno, "lru_cache"))

    return found


def scan_paths(roots: list[Path], repo_root: Path) -> list[ModuleCache]:
    """Scan every ``.py`` file under ``roots``, sorted for stable output."""
    found: list[ModuleCache] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            resolved = path.resolve()
            if "__pycache__" in path.parts or resolved in seen:
                continue
            seen.add(resolved)
            found.extend(scan_module_caches(path, repo_root))
    return sorted(found, key=lambda c: (c.qualified_name, c.lineno))


REGISTRATION_CALLS = frozenset({"register_process_cache", "ProcessCache"})


def scan_registrations(path: Path) -> set[str]:
    """Names registered via ``register_process_cache("name", ...)`` or ``ProcessCache("name")``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_register = (isinstance(func, ast.Name) and func.id in REGISTRATION_CALLS) or (
            isinstance(func, ast.Attribute) and func.attr in REGISTRATION_CALLS
        )
        if not is_register or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            names.add(first.value)
    return names
