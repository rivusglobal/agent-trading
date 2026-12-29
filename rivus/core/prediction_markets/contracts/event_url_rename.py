"""``PredictionContractSpec.polymarket_url`` became ``event_url``: find and rewrite it in
user code (source migration, census script and, through ``removed_surface``, submission).

AST only; strings and dict keys are never touched. Only ``x.polymarket_url``, the
``PredictionContractSpec``/``replace`` keyword and ``getattr``/``hasattr`` literals
count. A source defining its own ``polymarket_url`` (or the keyword on another
callee) is refused by the rewrite.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

OLD_FIELD: Final = "polymarket_url"
NEW_FIELD: Final = "event_url"
_KEYWORD_CALLEES: Final[frozenset[str]] = frozenset({"PredictionContractSpec", "replace"})
_LITERAL_NAME_CALLEES: Final[frozenset[str]] = frozenset({"getattr", "hasattr"})
# Hostile nesting overflows the parser (RecursionError, MemoryError); a NUL byte is a ValueError.
_PARSE_ERRORS: Final[tuple[type[Exception], ...]] = (
    SyntaxError,
    ValueError,
    RecursionError,
    MemoryError,
)


class UseKind(StrEnum):
    ATTRIBUTE = "attribute"
    KEYWORD = "keyword"
    LITERAL_NAME = "literal_name"


class Refusal(StrEnum):
    UNPARSEABLE = "unparseable"
    OWN_DEFINITION = "own_definition"
    UNKNOWN_CALLEE = "unknown_callee"
    UNSUPPORTED_SPELLING = "unsupported_spelling"


@dataclass(frozen=True)
class FieldUse:
    """One spelling of the old name: 1-based ``line``, byte ``column`` of its first character."""

    kind: UseKind
    line: int
    column: int


@dataclass(frozen=True)
class Scan:
    uses: tuple[FieldUse, ...]
    refusals: tuple[Refusal, ...]


@dataclass(frozen=True)
class RewriteResult:
    """``source`` is ``None`` exactly when there are refusals."""

    source: str | None
    uses: int
    refusals: tuple[Refusal, ...]


def callee_name(call: ast.Call) -> str | None:
    func = call.func
    if type(func) is ast.Name:
        return func.id
    if type(func) is ast.Attribute:
        return func.attr
    return None


def defines_old_name(node: ast.AST) -> bool:
    if type(node) is ast.Name and (type(node.ctx) is ast.Store or type(node.ctx) is ast.Del):
        return node.id == OLD_FIELD
    if type(node) is ast.arg:
        return node.arg == OLD_FIELD
    if type(node) is ast.Attribute and (type(node.ctx) is ast.Store or type(node.ctx) is ast.Del):
        return node.attr == OLD_FIELD
    if (
        type(node) is ast.FunctionDef
        or type(node) is ast.AsyncFunctionDef
        or type(node) is ast.ClassDef
    ):
        return node.name == OLD_FIELD
    if type(node) is ast.alias:
        return OLD_FIELD in (node.name, node.asname)
    return False


def _call_uses(call: ast.Call) -> tuple[list[FieldUse], set[Refusal]]:
    uses: list[FieldUse] = []
    refusals: set[Refusal] = set()
    callee = callee_name(call)
    for keyword in call.keywords:
        if keyword.arg != OLD_FIELD:
            continue
        if callee in _KEYWORD_CALLEES:
            uses.append(FieldUse(UseKind.KEYWORD, keyword.lineno, keyword.col_offset))
        else:
            refusals.add(Refusal.UNKNOWN_CALLEE)
    args = call.args
    if (
        len(args) >= 2
        and type(args[1]) is ast.Constant
        and type(args[1].value) is str
        and callee in _LITERAL_NAME_CALLEES
        and args[1].value == OLD_FIELD
    ):
        name = args[1]
        uses.append(FieldUse(UseKind.LITERAL_NAME, name.lineno, name.col_offset + 1))
    return uses, refusals


def scan_source(source: str) -> Scan:
    try:
        tree = ast.parse(source)
    except _PARSE_ERRORS:
        return Scan((), (Refusal.UNPARSEABLE,))
    uses: list[FieldUse] = []
    refusals: set[Refusal] = set()
    for node in ast.walk(tree):
        if defines_old_name(node):
            refusals.add(Refusal.OWN_DEFINITION)
        elif isinstance(node, ast.Attribute) and node.attr == OLD_FIELD:
            end_line = node.end_lineno or node.lineno
            column = (node.end_col_offset or 0) - len(OLD_FIELD)
            uses.append(FieldUse(UseKind.ATTRIBUTE, end_line, column))
        elif isinstance(node, ast.Call):
            call_uses, call_refusals = _call_uses(node)
            uses.extend(call_uses)
            refusals |= call_refusals
    return Scan(
        tuple(sorted(uses, key=lambda use: (use.line, use.column))), tuple(sorted(refusals))
    )


def rewrite_source(source: str) -> RewriteResult:
    """``source`` with every old spelling renamed; nothing else about it changes."""
    scan = scan_source(source)
    if scan.refusals:
        return RewriteResult(None, len(scan.uses), scan.refusals)
    lines = source.encode("utf-8").splitlines(keepends=True)
    old = OLD_FIELD.encode()
    for use in reversed(scan.uses):
        line = lines[use.line - 1]
        if line[use.column : use.column + len(old)] != old:
            return RewriteResult(None, len(scan.uses), (Refusal.UNSUPPORTED_SPELLING,))
        lines[use.line - 1] = (
            line[: use.column] + NEW_FIELD.encode() + line[use.column + len(old) :]
        )
    rewritten = b"".join(lines).decode("utf-8")
    if scan_source(rewritten).uses:
        return RewriteResult(None, len(scan.uses), (Refusal.UNSUPPORTED_SPELLING,))
    return RewriteResult(rewritten, len(scan.uses), ())
