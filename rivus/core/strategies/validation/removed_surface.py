"""The user-code surface the framework removed: one AST detector for the submission refusal,
the stored-source census and the stored-source migration.

Matching is by name, since a static check cannot type a receiver. ``removed_surface_uses`` lists
every spelling. A use is an ``own_name`` when it can only be, or may well be, the source's own
thing (a member of ``self``/``cls``, a binding that reads nothing, a keyword of the source's own
callable): listed for a person, never refused. ``refused_uses`` is the rest, and a binding of the
same name elsewhere in the source never exempts one. A hook counts as a member the source binds,
because the engine would silently never call it.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from types import MappingProxyType
from typing import Final, Mapping

from rivus.core.prediction_markets.contracts.event_url_rename import (
    NEW_FIELD,
    OLD_FIELD,
    Refusal,
    callee_name,
    defines_old_name,
    scan_source,
)

_READ_WALLET: Final = (
    "read the wallet with ctx.get_wallet_positions(wallet) and declare it in `positions_wallets`"
)
_NO_SKIP_CALL: Final = (
    "delete the call, a DataContext read records its own skip; for a read you skip yourself, "
    "call ctx.record_partial_field_coverage_skip(field_name=..., instrument_id=...)"
)
DATA_CONTEXT_REPLACEMENTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "activation": (
            "ctx.get_wallet_positions(wallet) already returns only what changed since the "
            "run's activation"
        ),
        "inherited_holding": (
            "ctx.get_wallet_positions(wallet, include_pre_activation=True) shows the full "
            "holdings (informational only)"
        ),
        "is_engine_produced": f"no engine produces a field series; {_READ_WALLET}",
        "missing_series_is_zero_flow": f"no engine produces a field series; {_READ_WALLET}",
        "record_field_coverage_error": _NO_SKIP_CALL,
        "record_field_coverage_skip": _NO_SKIP_CALL,
    }
)
STRATEGY_HOOK_REPLACEMENTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "set_own_fill_view": (
            "the engine never calls it and no view of its fills replaces it; read holdings from "
            "the `portfolio` target_intents receives, and orders still in flight through "
            "set_pending_order_view"
        ),
        "wallet_flow_field": f"the engine never reads it; {_READ_WALLET}",
    }
)
WALLET_FLOW_FIELD_PREFIX: Final = "polymarket_wallet_net_yes_size_"
WEIGHT_BASIS_KEYWORD: Final = "weight_basis"
WEIGHT_BASIS_NAME: Final = "WeightBasis"
WEIGHT_BASIS_REPLACEMENT: Final = (
    "delete it; a SHORT on a 0/1 binary contract always commits |target_weight| * equity at "
    "1 - price per share, like buying the other outcome"
)
_NAME_LITERAL_CALLEES: Final[frozenset[str]] = frozenset({"getattr", "hasattr"})
_OWN_RECEIVERS: Final[frozenset[str]] = frozenset({"self", "cls"})


class Surface(StrEnum):
    DATA_CONTEXT_METHOD = "data_context_method"
    STRATEGY_HOOK = "strategy_hook"
    SPEC_FIELD = "spec_field"
    WALLET_FLOW_FIELD = "wallet_flow_field"
    TRADING_INTENT_FIELD = "trading_intent_field"


@dataclass(frozen=True)
class RemovedUse:
    """One use of removed surface: what it names, its 1-based line, what to write instead."""

    surface: Surface
    name: str
    line: int
    replacement: str
    own_name: bool = False

    def message(self) -> str:
        return f"line {self.line} uses `{self.name}`, which was removed: {self.replacement}"

    def label(self) -> str:
        """The one-line listing the census and the migration report."""
        return f"{self.surface.value} {self.name} line {self.line}"


def _is_own_receiver(receiver: ast.expr) -> bool:
    return isinstance(receiver, ast.Name) and receiver.id in _OWN_RECEIVERS


def _literal_name_arg(call: ast.Call) -> tuple[ast.expr, str] | None:
    """``(receiver, name)`` of a call whose second positional argument is a string literal."""
    if len(call.args) >= 2:
        literal = call.args[1]
        if type(literal) is ast.Constant and isinstance(literal.value, str):
            return call.args[0], literal.value
    return None


def _member_uses(tree: ast.Module) -> Iterator[tuple[str, int, bool]]:
    """``(name, line, own_name)`` of every attribute and ``getattr``/``hasattr`` literal. Only a
    read on something other than ``self``/``cls`` can be the framework's."""
    for node in ast.walk(tree):
        if type(node) is ast.Attribute:
            own = _is_own_receiver(node.value) or type(node.ctx) is not ast.Load
            yield node.attr, node.end_lineno or node.lineno, own
        elif (
            type(node) is ast.Call
            and type(node.func) is ast.Name
            and node.func.id in _NAME_LITERAL_CALLEES
        ):
            literal = _literal_name_arg(node)
            if literal is not None:
                yield literal[1], node.lineno, _is_own_receiver(literal[0])


def _class_members(body: list[ast.stmt]) -> Iterator[tuple[str, int]]:
    """Names a class body binds, including under ``if``/``try``, not inside its functions."""
    for statement in body:
        if type(statement) is ast.FunctionDef or type(statement) is ast.AsyncFunctionDef:
            yield statement.name, statement.lineno
        elif type(statement) is not ast.ClassDef:
            for node in ast.walk(statement):
                if type(node) is ast.Name and type(node.ctx) is ast.Store:
                    yield node.id, node.lineno
                elif type(node) is ast.FunctionDef or type(node) is ast.AsyncFunctionDef:
                    yield node.name, node.lineno


def _bound_members(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Names the source binds as an object's member: class body, ``x.name =``, ``setattr``."""
    for node in ast.walk(tree):
        if type(node) is ast.ClassDef:
            yield from _class_members(node.body)
        elif type(node) is ast.Attribute and type(node.ctx) is ast.Store:
            yield node.attr, node.lineno
        elif type(node) is ast.Call and type(node.func) is ast.Name and node.func.id == "setattr":
            literal = _literal_name_arg(node)
            if literal is not None:
                yield literal[1], node.lineno


def _data_context_uses(tree: ast.Module) -> Iterator[RemovedUse]:
    for name, line, own in _member_uses(tree):
        if name in DATA_CONTEXT_REPLACEMENTS:
            replacement = DATA_CONTEXT_REPLACEMENTS[name]
            yield RemovedUse(Surface.DATA_CONTEXT_METHOD, name, line, replacement, own)


def _hook_uses(tree: ast.Module) -> Iterator[RemovedUse]:
    for name, line in _bound_members(tree):
        if name in STRATEGY_HOOK_REPLACEMENTS:
            yield RemovedUse(Surface.STRATEGY_HOOK, name, line, STRATEGY_HOOK_REPLACEMENTS[name])
    # A module-level function or a local of that name is no member until something binds it.
    for node in ast.walk(tree):
        if type(node) is ast.FunctionDef or type(node) is ast.AsyncFunctionDef:
            name = node.name
        elif type(node) is ast.Name and type(node.ctx) is ast.Store:
            name = node.id
        else:
            continue
        if name in STRATEGY_HOOK_REPLACEMENTS:
            replacement = STRATEGY_HOOK_REPLACEMENTS[name]
            yield RemovedUse(Surface.STRATEGY_HOOK, name, node.lineno, replacement, True)


def _wallet_field_uses(tree: ast.Module) -> Iterator[RemovedUse]:
    """Every string (f-string parts included) naming a wallet-flow field, docstrings aside."""
    prose = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    for node in ast.walk(tree):
        if (
            type(node) is ast.Constant
            and isinstance(node.value, str)
            and WALLET_FLOW_FIELD_PREFIX in node.value
            and id(node) not in prose
        ):
            yield RemovedUse(
                Surface.WALLET_FLOW_FIELD,
                f"{WALLET_FLOW_FIELD_PREFIX}<wallet>",
                node.lineno,
                f"no run writes that field; {_READ_WALLET}",
            )


def _takes_old_field(node: ast.AST) -> str | None:
    """The name of a function or class of the source that itself declares the old field."""
    if type(node) is ast.FunctionDef or type(node) is ast.AsyncFunctionDef:
        args = node.args
        declared = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        return node.name if any(arg.arg == OLD_FIELD for arg in declared) else None
    if type(node) is ast.ClassDef:
        fields = any(member == OLD_FIELD for member, _ in _class_members(node.body))
        init = any(
            _takes_old_field(item) == "__init__"
            for item in node.body
            if type(item) is ast.FunctionDef
        )
        return node.name if fields or init else None
    return None


def _spec_field_uses(tree: ast.Module) -> Iterator[RemovedUse]:
    replacement = f"write PredictionContractSpec.{NEW_FIELD}"
    use = partial(RemovedUse, Surface.SPEC_FIELD, OLD_FIELD, replacement=replacement)
    for name, line, own in _member_uses(tree):
        if name == OLD_FIELD:
            yield use(line=line, own_name=own)
    own_callables = {_takes_old_field(node) for node in ast.walk(tree)}
    for node in ast.walk(tree):
        if defines_old_name(node) and isinstance(node, (ast.expr, ast.stmt, ast.arg, ast.alias)):
            yield use(line=node.lineno, own_name=True)
        if isinstance(node, ast.Call):
            callee = callee_name(node)
            own = callee is not None and callee in own_callables
            for keyword in node.keywords:
                if keyword.arg == OLD_FIELD:
                    yield use(line=keyword.lineno, own_name=own)


def _loaded_name(node: ast.AST) -> str | None:
    """The name a read of ``node`` spells: a bare name or an attribute, else ``None``."""
    if type(node) is ast.Name and type(node.ctx) is ast.Load:
        return node.id
    if type(node) is ast.Attribute and type(node.ctx) is ast.Load:
        return node.attr
    return None


def _weight_basis_uses(tree: ast.Module) -> Iterator[RemovedUse]:
    use = partial(RemovedUse, Surface.TRADING_INTENT_FIELD, replacement=WEIGHT_BASIS_REPLACEMENT)
    own_callables: set[str] = set()
    stored_names: set[str] = set()
    for node in ast.walk(tree):
        if (
            type(node) is ast.FunctionDef
            or type(node) is ast.AsyncFunctionDef
            or type(node) is ast.ClassDef
        ):
            own_callables.add(node.name)
        elif type(node) is ast.Name and type(node.ctx) is ast.Store:
            stored_names.add(node.id)
    defines_name = WEIGHT_BASIS_NAME in own_callables | stored_names
    for node in ast.walk(tree):
        if type(node) is ast.Call:
            own = callee_name(node) in own_callables
            for keyword in node.keywords:
                if keyword.arg == WEIGHT_BASIS_KEYWORD:
                    yield use(name=WEIGHT_BASIS_KEYWORD, line=keyword.lineno, own_name=own)
        elif type(node) is ast.alias:
            if node.name == WEIGHT_BASIS_NAME:
                yield use(name=WEIGHT_BASIS_NAME, line=node.lineno)
        elif type(node) is ast.Name or type(node) is ast.Attribute:
            if _loaded_name(node) == WEIGHT_BASIS_NAME:
                yield use(name=WEIGHT_BASIS_NAME, line=node.lineno, own_name=defines_name)


def removed_surface_uses(source: str) -> tuple[RemovedUse, ...]:
    """Every spelling of removed surface in ``source``, by line; one per surface, name and line,
    a refused one before an own name. A source that does not parse cannot run and has none; its
    type's own check reports it."""
    if Refusal.UNPARSEABLE in scan_source(source).refusals:
        return ()
    tree = ast.parse(source)
    uses = [
        *_data_context_uses(tree),
        *_hook_uses(tree),
        *_wallet_field_uses(tree),
        *_spec_field_uses(tree),
        *_weight_basis_uses(tree),
    ]
    by_place = {
        (use.surface, use.name, use.line): use
        for use in sorted(uses, key=lambda use: use.own_name, reverse=True)
    }
    return tuple(sorted(by_place.values(), key=lambda use: (use.line, use.name)))


def refused_uses(source: str) -> tuple[RemovedUse, ...]:
    """The uses that make ``source`` unfit to save or run."""
    return tuple(use for use in removed_surface_uses(source) if not use.own_name)


def removed_surface_error(source: str) -> str | None:
    """Why ``source`` may not be saved (it uses removed surface), or ``None``."""
    return "; ".join(use.message() for use in refused_uses(source)) or None


def defines_removed_hook(source: str) -> bool:
    """Whether an engine built from ``source`` would refuse it, judged without executing it."""
    return any(use.surface is Surface.STRATEGY_HOOK for use in refused_uses(source))


def refuse_removed_hooks(strategy: object) -> None:
    """Raise for a strategy instance carrying a removed hook: stored source is not re-checked at
    load, and the engine would run it as if the hook were absent."""
    present = sorted(STRATEGY_HOOK_REPLACEMENTS.keys() & set(dir(strategy)))
    if present:
        raise RemovedStrategyHookError(
            f"{type(strategy).__name__} defines removed hooks: "
            + "; ".join(f"`{name}`: {STRATEGY_HOOK_REPLACEMENTS[name]}" for name in present)
        )


class RemovedStrategyHookError(ValueError):
    """A strategy defines a hook the engine no longer calls."""
