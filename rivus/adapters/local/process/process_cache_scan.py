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


def _is_mutable_literal_or_factory(node: ast.expr | None) -> bool:
    if node is None:
        return False
    if isinstance(node, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call):
        # Any constructor assigned to a cache-shaped name is process state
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
                    if _is_mutable_literal_or_factory(node.value):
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
            elif _is_cache_name(name) and _is_mutable_literal_or_factory(node.value):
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
