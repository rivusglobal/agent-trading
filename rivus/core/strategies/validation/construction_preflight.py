"""Static pre-flight of ``ConstructedBookStrategy(...)`` calls in authored source.

The worker rejects an invalid construction in the constructor, after a Batch queue.
This walks the authored AST (strictly static: nothing authored is evaluated), resolves
the LITERAL keyword arguments of each ``ConstructedBookStrategy(...)`` call, and runs
the shared :func:`check_construction_options` (or, when only the selection/mode/
weighting/neutrality resolve, :func:`check_selection_required_options`). An argument
that is not a literal stays unresolved, and a call that cannot be checked is skipped:
the worker stays the authority.
"""

from __future__ import annotations

import ast
import inspect
import re
from dataclasses import fields
from decimal import Decimal
from typing import Any, Optional, TypeGuard, TypeVar

from rivus.core.strategies.pipeline.books.exceptional_book import check_selection_required_options
from rivus.core.strategies.pipeline.constraint_resolver import ConstraintError, ModeStructureInput
from rivus.core.strategies.pipeline.construction import (
    ConstructedBookStrategy,
    check_construction_options,
    check_lookback_bars,
)
from rivus.core.strategies.pipeline.optimizer_options_input import OptimizerOptionsInput
from rivus.core.strategies.pipeline.selection_options_input import SelectionOptionsInput

# (name, literal) pairs as asked for; authored literals are untyped until a check reads them.
ResolvedLiterals = tuple[tuple[str, Any], ...]
_InputT = TypeVar("_InputT", ModeStructureInput, OptimizerOptionsInput, SelectionOptionsInput)
_CALLEE = "ConstructedBookStrategy"
_DECIMAL_LITERAL = re.compile(r"-?\d+(\.\d+)?")
_UNRESOLVED = object()
_CONSTRUCTOR_PARAMS = inspect.signature(ConstructedBookStrategy.__init__).parameters
_FULL_CHECK_INPUTS = (ModeStructureInput, OptimizerOptionsInput, SelectionOptionsInput)
_FULL_CHECK_ARGS = tuple(dict.fromkeys(f.name for cls in _FULL_CHECK_INPUTS for f in fields(cls)))
_TABLE_CHECK_ARGS = ("selection", "mode", "weighting", "neutrality")


def _literal(node: ast.expr) -> object:
    """The value of a str/number/None literal, ``Decimal('x')`` or a negated number."""
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Decimal"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and _DECIMAL_LITERAL.fullmatch(node.args[0].value)
    ):
        return Decimal(node.args[0].value)
    return _UNRESOLVED


def _resolve(call: ast.Call, names: tuple[str, ...]) -> ResolvedLiterals | None:
    """``names`` resolved from the call's literal keywords, else the constructor default."""
    given = {k.arg: _literal(k.value) for k in call.keywords if k.arg is not None}
    resolved: list[tuple[str, Any]] = []
    for name in names:
        if name in given:
            value = given[name]
        else:
            value = _CONSTRUCTOR_PARAMS[name].default
            if value is inspect.Parameter.empty:
                return None
        if value is _UNRESOLVED:
            return None
        resolved.append((name, value))
    return tuple(resolved)


def _pick(cls: type[_InputT], resolved: ResolvedLiterals) -> _InputT:
    values = dict(resolved)
    return cls(**{f.name: values[f.name] for f in fields(cls)})


def _check_full(resolved: ResolvedLiterals) -> None:
    """``check_construction_options`` over the three inputs built from resolved literals."""
    check_construction_options(
        _pick(ModeStructureInput, resolved),
        _pick(OptimizerOptionsInput, resolved),
        _pick(SelectionOptionsInput, resolved),
    )


def _check_table(resolved: ResolvedLiterals) -> None:
    check_selection_required_options(**dict(resolved))


def _check_lookbacks(resolved: ResolvedLiterals) -> None:
    check_lookback_bars(**dict(resolved))


def _callee_names(tree: ast.AST) -> frozenset[str]:
    """``ConstructedBookStrategy`` plus its static aliases (``import ... as K``, ``K = ...``)."""
    names = {_CALLEE}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(a.asname for a in node.names if a.name == _CALLEE and a.asname)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            if node.value.id == _CALLEE:
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return frozenset(names)


def _is_construction_call(node: ast.AST, names: frozenset[str]) -> TypeGuard[ast.Call]:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Name) and func.id in names) or (
        isinstance(func, ast.Attribute) and func.attr in names
    )


def preflight_construction_options(code: str) -> Optional[str]:
    """An agent-actionable rejection for the first invalid literal construction, else ``None``."""
    tree = ast.parse(code)
    names = _callee_names(tree)
    for node in ast.walk(tree):
        if not _is_construction_call(node, names):
            continue
        lookbacks = _resolve(node, ("vol_lookback_bars", "beta_lookback_bars"))
        if lookbacks is not None:
            try:
                _check_lookbacks(lookbacks)
            except (ValueError, TypeError) as exc:
                return f"{_CALLEE} options rejected before dispatch: {exc}"
        attempts = (
            (_check_full, _resolve(node, _FULL_CHECK_ARGS)),
            (_check_table, _resolve(node, _TABLE_CHECK_ARGS)),
        )
        for check, resolved in attempts:
            if resolved is None:
                continue
            try:
                check(resolved)
            except ConstraintError as exc:
                return f"{_CALLEE} options rejected before dispatch: {exc.detail()}"
            except ValueError as exc:
                return f"{_CALLEE} options rejected before dispatch: {exc}"
            except TypeError:
                # A literal of the wrong type (e.g. n_long='5'): try the narrower check;
                # whatever stays unchecked, the worker is the authority.
                continue
            break
    return None
