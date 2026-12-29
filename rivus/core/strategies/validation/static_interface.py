"""The strategy interface contract, checked before AND after the submission runs; accept
requires both.

- :func:`static_interface_error` runs BEFORE any submitted line and cannot be influenced by
  it: rejects module-valued names leaking a process module, rebuilds the class from its AST
  as stub classes and checks those. Classes built otherwise (factory, conditional) are
  rejected. Decorators and class keywords are not applied.
- :func:`runtime_interface_error` runs AFTER execution on the object really bound.

This check is not a security boundary: run untrusted strategies only inside your own
operating-system isolation. The leak check resolves only simple ``name = <chain>`` assignments
(flow-insensitive, last writer wins), so loop targets, comprehensions, ``with``, parameters,
unpacking, augmented assignment, ternaries, call results, class attributes, branch rebinding
and second-hop dict lookups can still reach ``os``. The submit-path gate
(:mod:`strategy_module_reach`) refuses those carrying a module value.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import types
from types import ModuleType
from typing import Generic, Optional

from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.strategies.pipeline.strategy import Strategy as PipelineStrategy
from rivus.core.strategies.pipeline.warmup.declaration import WarmupDeclaring
from rivus.core.strategies.validation.module_reach import (
    ALLOWED_IMPORT_ROOTS,
    FILE_ACCESS_MODULES,
)


def interface_error_for_class(cls: type, class_name: str) -> Optional[str]:
    """The interface contract on a resolved class:

    The class is NOT instantiated: the contract is structural (subclass + method presence).
    """
    if issubclass(cls, StrategyBase):
        if cls is StrategyBase:
            return f"'{class_name}' is StrategyBase itself, not a concrete strategy"
        return (
            f"class '{class_name}' subclasses StrategyBase, which is frozen for new strategy "
            "submissions as of 2026-07-27 — this is a policy freeze, not a "
            f"defect in the submitted code. Rewrite '{class_name}' to implement the pipeline "
            "Strategy protocol instead: `from rivus_sdk import Strategy` "
            "(target_intents(self, ctx, portfolio) -> list[TradingIntent])."
        )
    if not issubclass(cls, PipelineStrategy):
        return (
            f"class '{class_name}' must implement the pipeline Strategy protocol: "
            "`from rivus_sdk import Strategy` "
            "(target_intents(self, ctx, portfolio) -> list[TradingIntent]). "
            "StrategyBase is frozen for new strategy submissions and is "
            "not a valid alternative."
        )
    if cls is PipelineStrategy:
        return f"'{class_name}' is the Strategy protocol itself, not a concrete strategy"
    # Warmup declaration: warmup has one source of truth -- this class -- and no
    # default. A strategy that declares nothing raises UndeclaredWarmupError at data-prewarm
    # time, long after submission; catching it HERE makes it a submission-time rejection.
    if not issubclass(cls, WarmupDeclaring):
        return (
            f"class '{class_name}' does not declare its warmup requirement. Add "
            "'def required_warmup_bars(self) -> dict[str, int]' returning "
            "{frequency: bars} for EVERY bar frequency the strategy reads. "
            "Warmup is never defaulted: the backtest fetch, the streaming retention "
            "window, and the paper/live history fetch all read this declaration, and "
            "an undeclared frequency fails the run rather than silently truncating "
            "history."
        )
    return None


_RUNTIME_METHODS: tuple[str, ...] = ("target_intents", "required_warmup_bars")


def runtime_interface_error(namespace: dict[str, object], class_name: str) -> Optional[str]:
    """The contract on the object the executed module bound to ``class_name``."""
    cls = namespace.get(class_name)
    if cls is None:
        return f"class '{class_name}' is not defined by the code"
    if not isinstance(cls, type):
        return f"'{class_name}' is not a class"
    error = interface_error_for_class(cls, class_name)
    if error is not None:
        return error
    for method in _RUNTIME_METHODS:
        try:
            member = getattr(cls, method)
        except AttributeError:
            return f"class '{class_name}' must define a callable '{method}'"
        if not callable(member):
            return f"class '{class_name}' must define a callable '{method}'"
    return None


def _foreign_module(obj: object) -> Optional[str]:
    """Name of ``obj`` when it is a module outside the allowed import roots, else ``None``."""
    if not isinstance(obj, ModuleType):
        return None
    if (
        obj.__name__.split(".")[0] not in ALLOWED_IMPORT_ROOTS
        or obj.__name__ in FILE_ACCESS_MODULES
    ):
        return obj.__name__
    return None


_UNRESOLVED: object = object()


def _resolve_import_chain(expr: ast.expr, env: dict[str, object]) -> object:
    """The real object ``expr`` names when it is an imported/aliased name, an attribute chain on
    one, or a constant-key lookup in a real mapping; ``None`` or ``_UNRESOLVED`` otherwise."""
    if isinstance(expr, ast.Name):
        return env.get(expr.id)
    if isinstance(expr, ast.Attribute):
        base = _resolve_import_chain(expr.value, env)
        if base is None or base is _UNRESOLVED:
            return _UNRESOLVED
        try:
            return getattr(base, expr.attr)
        except AttributeError:
            return _UNRESOLVED
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
        base = _resolve_import_chain(expr.value, env)
        return base.get(expr.slice.value) if isinstance(base, dict) else None
    return None


def _assignments(tree: ast.Module) -> list[tuple[str, ast.expr]]:
    """Every ``name = expr`` binding in the module, in any scope (flow-insensitive)."""
    pairs: list[tuple[str, ast.expr]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, node.value))
                elif (
                    isinstance(target, ast.Tuple)
                    and isinstance(node.value, ast.Tuple)
                    and len(target.elts) == len(node.value.elts)
                ):
                    pairs += [
                        (t.id, v)
                        for t, v in zip(target.elts, node.value.elts, strict=True)
                        if isinstance(t, ast.Name)
                    ]
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            if isinstance(node.target, ast.Name):
                pairs.append((node.target.id, node.value))
    return pairs


def _with_aliases(tree: ast.Module, env: dict[str, object]) -> dict[str, object]:
    """``env`` extended with every simple alias (``c = collections``, ``M = c._sys.modules``,
    ``b = M["builtins"]``) whose value resolves to a real object. Flow-insensitive and
    repeated to a fixed point, so an alias hides nothing a direct reference would not."""
    aliased = dict(env)
    pairs = _assignments(tree)
    for _ in range(len(pairs) + 1):
        grew = False
        for name, value in pairs:
            resolved = _resolve_import_chain(value, aliased)
            if (
                resolved is not None
                and resolved is not _UNRESOLVED
                and aliased.get(name) is not resolved
            ):
                aliased[name] = resolved
                grew = True
        if not grew:
            break
    return aliased


def _leaked_module_error(tree: ast.Module, env: dict[str, object]) -> Optional[str]:
    """Reject any module outside the allowed roots reached THROUGH an allowed one: a
    ``from collections import _sys`` binding, an attribute of an imported or aliased object
    (``collections._sys``, ``logging.threading``, ``statistics.random``), a constant-key lookup
    that yields one (``sys.modules["os"]``), or a name an alias resolves to one. Computed from
    the real objects, so a re-exported stdlib module is caught under whatever name it hides.
    """
    aliased = _with_aliases(tree, env)
    direct = {
        (alias.asname or alias.name.split(".")[0])
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name.split(".")[0] not in ALLOWED_IMPORT_ROOTS
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                leaked = _foreign_module(env.get(alias.asname or alias.name))
                if leaked is not None:
                    return _leak_message(alias.name, leaked)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in direct:
                leaked = _foreign_module(aliased.get(node.id))
                if leaked is not None:
                    return _leak_message(node.id, leaked)
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            root: ast.expr = node
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name) and root.id in direct:
                continue
            leaked = _foreign_module(_resolve_import_chain(node, aliased))
            if leaked is not None:
                name = node.attr if isinstance(node, ast.Attribute) else "[...]"
                return _leak_message(name, leaked)
    return None


def _unresolved_import_message(error: ImportError) -> str:
    return f"unresolved import: {stored_class_name(error)}: {error}"


def _leak_message(name: str, module: str) -> str:
    return f"'{name}' is the module '{module}', which is not allowed in strategy code"


def _import_bindings(tree: ast.Module) -> dict[str, object]:
    """Name -> real object for the module's top-level imports (roots are gated beforehand)."""
    env: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = importlib.import_module(alias.name)
                env[alias.asname or alias.name.split(".")[0]] = (
                    module if alias.asname else importlib.import_module(alias.name.split(".")[0])
                )
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    bound: object = getattr(module, alias.name)
                except AttributeError:
                    bound = importlib.import_module(f"{node.module}.{alias.name}")
                env[alias.asname or alias.name] = bound
    return env


def _module_bindings(statement: ast.stmt) -> set[str]:
    """Names a top-level statement may bind in the module, its nested blocks included."""
    names: set[str] = set()
    pending: list[ast.AST] = [statement]
    while pending:
        node = pending.pop()
        if (
            type(node) is ast.FunctionDef
            or type(node) is ast.AsyncFunctionDef
            or type(node) is ast.ClassDef
        ):
            names.add(node.name)
            continue
        if type(node) is ast.alias:
            names.add(node.asname or node.name.split(".")[0])
        elif type(node) is ast.Name and type(node.ctx) is ast.Store:
            names.add(node.id)
        elif type(node) is ast.MatchMapping:
            if type(node.rest) is str:
                names.add(node.rest)
        elif (
            type(node) is ast.MatchAs
            or type(node) is ast.MatchStar
            or type(node) is ast.ExceptHandler
        ):
            if type(node.name) is str:
                names.add(node.name)
        pending += ast.iter_child_nodes(node)
    return names


def _resolve(expr: ast.expr, env: dict[str, object], rebound: set[str]) -> object:
    """``env`` (imports and earlier classes) wins over a builtin of the same name. A builtin
    name the module binds any other way is refused: the AST cannot say what it then holds."""
    if isinstance(expr, ast.Name):
        if expr.id in env:
            return env[expr.id]
        builtin = vars(builtins).get(expr.id)
        if inspect.isclass(builtin) and expr.id not in rebound:
            return builtin
        raise LookupError(f"'{expr.id}' is not an import, an earlier top-level class or a builtin")
    if isinstance(expr, ast.Attribute):
        return getattr(_resolve(expr.value, env, rebound), expr.attr)
    if isinstance(expr, ast.Subscript):
        return _resolve(expr.value, env, rebound)
    raise LookupError(f"base class expression '{ast.unparse(expr)}' cannot be checked statically")


def _bound_names(cls_node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        for target in ast.walk(stmt) if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else ():
            if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store):
                names.add(target.id)
    return names


def leaked_module_error(code: str) -> Optional[str]:
    """A module-valued name that would hand a submission ``os``/``sys``/``builtins`` (see
    :func:`_leaked_module_error`) or an import that does not resolve, else ``None``. A hit means
    the submission must NOT be run."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # reported by static_interface_error; nothing runs
    try:
        env = _import_bindings(tree)
    except ImportError as e:
        return _unresolved_import_message(e)
    return _leaked_module_error(tree, env)


def static_interface_error(code: str, class_name: str) -> Optional[str]:
    """``None`` when ``class_name`` satisfies the interface contract, else the rejection text."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: line {e.lineno}: {e.msg}"
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if class_name not in classes:
        return f"class '{class_name}' is not defined by the code"
    try:
        env = _import_bindings(tree)
    except ImportError as e:
        return _unresolved_import_message(e)
    rebound: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            rebound |= _module_bindings(node)
            continue
        try:
            resolved = (_resolve(b, env, rebound) for b in node.bases)
            # The stub drops the type argument, and bare Generic cannot be inherited.
            bases = tuple(base for base in resolved if base is not Generic)
            stub = _stub_class(node, bases)
        except (LookupError, AttributeError, TypeError, ImportError) as e:
            return f"class '{node.name}' cannot be checked: {stored_class_name(e)}: {e}"
        env[node.name] = stub
    cls = env[class_name]
    assert isinstance(cls, type)
    return interface_error_for_class(cls, class_name)


def _stub_class(node: ast.ClassDef, bases: tuple[object, ...]) -> type:
    placeholders: dict[str, object] = {name: _stub for name in _bound_names(node)}
    # NamedTupleMeta (and similar metaclasses) read ns["__module__"].
    placeholders["__module__"] = __name__
    return types.new_class(node.name, bases, {}, lambda ns: ns.update(placeholders))


def _stub(*_args: object, **_kwargs: object) -> None:
    """Placeholder bound to every name a submitted class body defines."""
