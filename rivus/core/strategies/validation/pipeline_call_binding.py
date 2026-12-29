"""Submission-time binding check of pipeline Strategy constructor calls.

User strategy source runs after submission; a construction call that does
not bind to the class signature (a missing ``constructor``, an extra positional) or passes a
numeric literal to a Decimal-only parameter (``target_weight=0.5``) only
fails there, minutes after submission. This walks the authored AST (nothing authored is
evaluated), finds calls to the user-callable pipeline Strategy classes in
:data:`_CHECKED_CLASSES`, and binds the call's positional/keyword shape to the REAL
signature (``inspect.signature``, never a copied argument list).
Runs only at submission: stored sources are never re-checked at load time.
"""

from __future__ import annotations

import ast
import inspect
from typing import Optional

from rivus.core.research.features.public_import_resolution import public_import_binds
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy
from rivus.core.strategies.pipeline.cross_sectional_strategy import CrossSectionalStrategy
from rivus.core.strategies.pipeline.portfolio_constructor import TopNConstructor
from rivus.core.strategies.pipeline.trading_intent import TradingIntent

_CHECKED_CLASSES: tuple[type, ...] = (
    CrossSectionalStrategy,
    ConstructedBookStrategy,
    TradingIntent,
    TopNConstructor,
)
# Parameters each class rejects at construction unless the value is a Decimal.
_DECIMAL_ONLY_PARAMS: dict[type, tuple[str, ...]] = {
    ConstructedBookStrategy: ("gross_exposure",),
    TradingIntent: ("target_weight",),
    TopNConstructor: ("gross_exposure", "net_exposure", "max_weight", "turnover_cap"),
}
_MAX_ECHOED_NAME_CHARS = 200
_POSITIONAL_KINDS = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _unambiguous_names(tree: ast.AST, cls: type) -> frozenset[str]:
    """Local names that are certainly ``cls``: imported from the public ``rivus_sdk`` (the same
    object), bound once."""
    imported: set[str] = set()
    other_bindings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if node.level == 0 and public_import_binds(node.module, alias.name, cls):
                    imported.add(local)
                else:
                    other_bindings.add(local)
        elif isinstance(node, ast.Import):
            other_bindings.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            other_bindings.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            other_bindings.add(node.id)
        elif isinstance(node, ast.arg):
            other_bindings.add(node.arg)
    return frozenset(imported - other_bindings)


def _binding_problem(call: ast.Call, signature: inspect.Signature) -> str | None:
    """What stops ``call``'s arguments binding to ``signature``, else ``None``."""
    params = signature.parameters
    positional = [p for p in params.values() if p.kind in _POSITIONAL_KINDS]
    has_var_positional = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values())
    has_var_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    keywords = [kw.arg for kw in call.keywords if kw.arg is not None]

    if len(call.args) > len(positional) and not has_var_positional:
        return f"too many positional arguments ({len(call.args)} given, at most {len(positional)})"
    by_position = {p.name for p in positional[: len(call.args)]}
    for name in keywords:
        if name in by_position:
            return f"multiple values for argument '{name[:_MAX_ECHOED_NAME_CHARS]}'"
        if name not in params and not has_var_keyword:
            return f"unexpected keyword argument '{name[:_MAX_ECHOED_NAME_CHARS]}'"
    supplied = by_position | set(keywords)
    missing = [
        p.name
        for p in params.values()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and p.name not in supplied
    ]
    if missing:
        return "missing required argument(s) " + ", ".join(f"'{name}'" for name in missing)
    return None


def _is_numeric_literal(node: ast.expr) -> bool:
    """A bare ``int`` / ``float`` constant, optionally signed (``0.5``, ``-1``)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float))


def _numeric_literal_problem(call: ast.Call, cls: type, signature: inspect.Signature) -> str | None:
    """The first Decimal-only parameter that ``call`` passes a numeric literal, else ``None``."""
    positional = [p.name for p in signature.parameters.values() if p.kind in _POSITIONAL_KINDS]
    by_name = {kw.arg: kw.value for kw in call.keywords}
    by_name.update(zip(positional, call.args, strict=False))
    for name in _DECIMAL_ONLY_PARAMS.get(cls, ()):
        value = by_name.get(name)
        if value is not None and _is_numeric_literal(value):
            return (
                f"'{name}' is a numeric literal but must be a Decimal "
                f"(write Decimal('0.1'), never 0.1 or 1)"
            )
    return None


def preflight_pipeline_call_binding(code: str) -> Optional[str]:
    """An agent-actionable rejection for the first non-binding construction call, else ``None``."""
    tree = ast.parse(code)
    problems: list[tuple[int, int, str]] = []
    for cls in _CHECKED_CLASSES:
        names = _unambiguous_names(tree, cls)
        signature = inspect.signature(cls)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in names
            ):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                continue
            problem = _binding_problem(node, signature) or _numeric_literal_problem(
                node, cls, signature
            )
            if problem is not None:
                message = (
                    f"{cls.__name__}(...) at line {node.lineno} does not match its signature: "
                    f"{problem}; positional arguments bind in signature order; "
                    f"expected {cls.__name__}{signature}"
                )
                problems.append((node.lineno, node.col_offset, message))
    return min(problems)[2] if problems else None
