"""Formula engine that evaluates ``field("name")`` formula strings using numpy operators."""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import itertools
import numbers
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Optional, cast

import numpy as np
from numpy.typing import ArrayLike

from rivus.core.research.features.formula.panel_hook import (
    CompiledPanel,
    PanelEvaluationInput,
    Window,
    count_operations,
    numpy_function,
    panel_compiler,
    step_result,
)
from rivus.core.research.features.ops import GLOBAL_OPS, LEGACY_OPERATOR_ALIASES


class FormulaDisallowedNodeError(ValueError):
    """The agent-authored formula contains an import statement
    or a node type outside the allowlist.
    """


class FormulaLiteralSubscriptError(ValueError):
    pass


# A field reference is the call ``field("name")``: valid Python, so it needs no
# rewrite before ast.parse/unparse. Evaluation turns it into a data_dict lookup.
_FIELD_RE = re.compile(r"""field\(\s*["']([a-zA-Z_][a-zA-Z0-9_]*)["']\s*\)""")
# Pre-rename syntax, still accepted and rewritten by ``normalize_formula``.
_LEGACY_FIELD_RE = re.compile(r"\$([a-zA-Z_][a-zA-Z0-9_]*)")
_LEGACY_OPERATOR_RE = re.compile(
    r"(?<![\w.])("
    + "|".join(sorted(LEGACY_OPERATOR_ALIASES, key=len, reverse=True))
    + r")(?=\s*\()"
)
_FORMULA_HASH_BYTES = 8  # 16 hex chars — collision-safe for dedup, short for names
# numpy's broadcast error between a 2D (n_inst, n_time) window and a 1D
# (n_inst,) reduction, in either operand order.
_WINDOW_VS_REDUCED_RE = re.compile(
    r"could not be broadcast together with shapes (?:\(\d+,\d+\) \(\d+,\)|\(\d+,\) \(\d+,\d+\))"
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Subscript,
    ast.Compare,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Index,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.keyword,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.IfExp,
    ast.Attribute,
)


# Explicit allowlist of pure, no-I/O numpy functions callable as ``np.<fn>`` in
# a formula. This is a CLOSED set — a blanket ``np.*`` allowance is a sandbox
# escape because numpy exposes file I/O (np.save, np.load, np.genfromtxt,
# np.fromfile, np.memmap, ...) that lets a formula read/write arbitrary files
# and exfiltrate secrets. Every entry below is a pure elementwise/reduction
# math function with no filesystem, network, exec, or object-introspection
# capability. Do NOT add anything I/O- or exec-capable here.
ALLOWED_NP_FUNCS: frozenset[str] = frozenset(
    {
        "abs",
        "absolute",
        "sqrt",
        "square",
        "cbrt",
        "sign",
        "exp",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "power",
        "reciprocal",
        "clip",
        "where",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "tanh",
        "sinh",
        "cosh",
        "arctan",
        "sin",
        "cos",
        "tan",
        "floor",
        "ceil",
        "round",
        "rint",
        "trunc",
        "nan_to_num",
        "isnan",
        "isfinite",
        "isinf",
    }
)

_NUMPY_NAMESPACE = "np"
# Often mistaken for "the largest (smallest) of any number of arrays".
_TWO_INPUT_EXTREMA: frozenset[str] = frozenset({"maximum", "minimum", "fmax", "fmin"})

# Keyword arguments that can alias a formula-supplied array as the write target
# of a numpy call, mutating the shared ``data_dict`` in place. ``np.clip($close,
# 0, 1, out=$close)`` writes into the caller's close array even though evaluate()
# later raises on the ndim check — and evaluate_batch runs formulas sequentially
# against the SAME data_dict, so an early formula could silently corrupt what
# later formulas read. ``where=`` only masks writes when paired with ``out=`` but
# is rejected alongside it to close the whole output-aliasing family. Rejected on
# EVERY call (operators and numpy) — no formula legitimately needs these.
_FORBIDDEN_CALL_KWARGS: frozenset[str] = frozenset({"out", "where"})


@functools.singledispatch
def _exceeds(window: object, bars: int) -> bool:
    return False


@_exceeds.register(numbers.Real)
def _number_exceeds(window: object, bars: int) -> bool:
    return bool(operator.gt(cast(float, window), bars))


def operator_signatures(ops: Optional[dict] = None) -> dict[str, str]:
    """Map each registered operator name to its signature, from the callables (no hand
    written arity table). Annotations are stripped (prompt budget; also no rendered
    signature contains ``:``, which the ``kind:value`` catalog relies on).
    """
    operator_ns = ops if ops is not None else GLOBAL_OPS
    signatures: dict[str, str] = {}
    for name, fn in sorted(operator_ns.items()):
        sig = inspect.signature(fn)
        params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
        clean = sig.replace(parameters=params, return_annotation=inspect.Signature.empty)
        signatures[name] = str(clean)
    return signatures


def _describe_operand(value: ArrayLike) -> str:
    """An operand as an error message shows it: arrays by shape, scalars by value."""
    return f"array{np.shape(value)}" if np.ndim(value) else repr(value)


def _name_failing_operator(name: str, fn: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """``fn`` with failures re-raised (chained) as a ``ValueError`` naming the operator and
    its operands, so an LLM author can see which call to fix.
    """
    parameters = list(inspect.signature(fn).parameters)
    windowed = "window" in parameters
    # looked up once: ``Signature.bind`` on every call is measurably slow
    window_at = parameters.index("window") if windowed else 0

    @functools.wraps(fn)
    def call(*args: ArrayLike, **kwargs: ArrayLike) -> np.ndarray:
        if windowed:
            window: Any = args[window_at] if len(args) > window_at else kwargs.get("window")
            shape = np.shape(args[0] if args else kwargs[parameters[0]])
            if len(shape) == 2 and _exceeds(window, shape[1]):
                raise ValueError(
                    f"operator {name} has window={window} but the data holds only {shape[1]} "
                    f"bars, so every value would be NaN. Use window <= {shape[1]} or load a "
                    "longer lookback"
                )
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError, IndexError) as exc:
            operands = [_describe_operand(a) for a in args]
            operands += [f"{k}={_describe_operand(v)}" for k, v in kwargs.items()]
            call_text = f"operator {name}({', '.join(operands)}) failed"
            if windowed and any(np.ndim(a) == 1 for a in args):
                # The 1D operand is the whole cause, so numpy's text (kept as __cause__)
                # would only add noise such as 'tuple index out of range'.
                raise ValueError(
                    f"{call_text}: a 1D operand is already reduced over time and a windowed "
                    "operator needs the 2D (n_instruments, bars) window, so pass rolling=True "
                    "to the inner time-series operator"
                ) from exc
            raise ValueError(f"{call_text}: {exc}") from exc

    return call


_MAX_POW_EXPONENT = 64
# Longest legitimate formula is a WQ101 entry at 605 chars; ~13x margin.
_MAX_FORMULA_CHARS = 8192
# The largest shipped formula has 83.
_MAX_OPERATIONS = 500
# Largest legitimate integer literal is 250; floats are unaffected.
_MAX_INT_LITERAL = 10**18
# Non-call ``np.<name>`` values a formula may read; every other attribute read
# (``$close.shape`` is a repeatable tuple) is rejected.
_ALLOWED_NP_CONSTANTS = frozenset({"pi", "e", "inf", "nan"})


def _validate_pow(formula: str, node: ast.BinOp) -> None:
    """Bound ``**``: a literal-only exponent must be within the limit (data exponents are
    float64), and no ``**`` may sit inside either operand (chained powers).
    """
    exponent = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
    reads_data = any(
        isinstance(n, (ast.Name, ast.Call, ast.Subscript)) for n in ast.walk(node.right)
    )
    # Evaluation additionally rewrites every ``**`` into float64 ``np.power``
    # (``_float_pow``), so this bound is defence in depth, not the only guard.
    if not reads_data and not (
        isinstance(exponent, ast.Constant)
        and (type(exponent.value) is int or type(exponent.value) is float)
        and abs(exponent.value) <= _MAX_POW_EXPONENT
    ):
        raise ValueError(
            f"Formula '{formula}' has a ** exponent that is not a literal number within "
            f"{_MAX_POW_EXPONENT}"
        )
    for operand in (node.left, node.right):
        if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) for n in ast.walk(operand)):
            raise ValueError(f"Formula '{formula}' nests ** which is not allowed")


def _validate_literals(formula: str, tree: ast.AST) -> None:
    """Reject sequence values, attribute reads and oversized integer literals: sequences can
    be repeated into unbounded allocation and big literals cost quadratic CPU. Tuples
    only as subscript slices, strings only as the ``__data__['field']`` key.
    """
    slices = {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
    field_keys = {
        id(n.slice)
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and n.value.id == "__data__"
    }
    call_targets = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and not (
            isinstance(node.value, ast.Name)
            and node.value.id == _NUMPY_NAMESPACE
            and (id(node) in call_targets or node.attr in _ALLOWED_NP_CONSTANTS)
        ):
            raise ValueError(f"Formula '{formula}' has an attribute access, which is not allowed")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "where"
            and (len(node.args) != 3 or node.keywords)
        ):
            raise ValueError(
                f"Formula '{formula}' calls np.where without exactly three positional arguments; "
                "the one-argument form returns a tuple"
            )
        if isinstance(node, ast.List) or (isinstance(node, ast.Tuple) and id(node) not in slices):
            raise ValueError(
                f"Formula '{formula}' contains a list/tuple value, which is not allowed"
            )
        if not isinstance(node, ast.Constant):
            continue
        if isinstance(node.value, (str, bytes)) and id(node) not in field_keys:
            raise ValueError(f"Formula '{formula}' contains a string literal, which is not allowed")
        if type(node.value) is int and abs(node.value) > _MAX_INT_LITERAL:
            raise ValueError(f"Formula '{formula}' has an integer literal above {_MAX_INT_LITERAL}")


def _validate_length(formula: str) -> None:
    if len(formula) > _MAX_FORMULA_CHARS:
        raise ValueError(f"Formula is {len(formula)} characters; the limit is {_MAX_FORMULA_CHARS}")


def _float_pow(base: ArrayLike, exponent: ArrayLike) -> np.ndarray:
    """``base ** exponent`` in float64, so no operand can build a Python bignum."""
    return np.power(np.asarray(base, dtype=np.float64), np.asarray(exponent, dtype=np.float64))


def _validate_operations(formula: str, tree: ast.AST) -> None:
    """Every operation keeps its result until the formula ends."""
    count = count_operations(tree)
    if count > _MAX_OPERATIONS:
        raise ValueError(
            f"Formula '{formula[:80]}...' has {count} operations; the limit is {_MAX_OPERATIONS}"
        )


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _validate_ast(formula: str, code: str, ops: dict) -> None:
    """Allow only whitelisted AST nodes: no dunder access or imports; calls only to
    registered operators or ``np.<fn>`` in ``ALLOWED_NP_FUNCS``;
    ``__data__['field']`` (rewritten ``$field``) allowed.
    """
    tree = ast.parse(code, mode="eval")
    nodes = list(ast.walk(tree))
    # First pass: imports and dunder attribute access — the most specific and
    # security-critical rejections, checked before the call-allowlist so their
    # error messages take precedence regardless of ast.walk traversal order.
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise FormulaDisallowedNodeError(
                f"Formula '{formula}' contains disallowed import statement"
            )
        if type(node) is ast.Name and _is_dunder(node.id) and node.id != "__data__":
            raise ValueError(f"Formula '{formula}' names the disallowed dunder '{node.id}'")
        if isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                raise ValueError(
                    f"Formula '{formula}' accesses disallowed dunder attribute '{node.attr}'"
                )
    # Second pass: call-target allowlist, output-aliasing kwargs, node types.
    for node in nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            _validate_pow(formula, node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.List, ast.Tuple)):
            raise FormulaLiteralSubscriptError(
                f"Formula '{formula}' subscripts a list/tuple literal, which is not allowed"
            )
        if isinstance(node, ast.Call):
            _validate_call_kwargs(formula, node)
            _validate_call_target(formula, node, ops)
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise FormulaDisallowedNodeError(
                f"Formula '{formula}' contains disallowed AST node type: {type(node).__name__}"
            )
    _validate_literals(formula, tree)
    _validate_operations(formula, tree)


def _validate_call_kwargs(formula: str, call: ast.Call) -> None:
    """Reject output-aliasing keyword args on any call.

    A ``**kwargs`` splat (``ast.keyword`` with ``arg is None``) is also rejected
    because its contents cannot be statically inspected and could smuggle an
    ``out=`` binding past this gate.
    """
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError(
                f"Formula '{formula}' uses **kwargs unpacking in a call; "
                "keyword-argument unpacking is not allowed"
            )
        if kw.arg in _FORBIDDEN_CALL_KWARGS:
            raise ValueError(
                f"Formula '{formula}' passes forbidden keyword argument "
                f"{kw.arg!r}. Remove it, output-aliasing kwargs "
                f"({sorted(_FORBIDDEN_CALL_KWARGS)}) can mutate the shared input "
                "data in place and are rejected"
            )


def _validate_call_arity(formula: str, name: str, fn: Callable[..., Any], call: ast.Call) -> None:
    """Reject an operator call whose arguments do not fit its signature (``bind``)."""
    signature = inspect.signature(fn)
    # ``arg is None`` (a ``**kwargs`` splat) is already rejected by
    # _validate_call_kwargs, which runs on this same node first.
    keywords = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    try:
        signature.bind(*call.args, **keywords)
    except TypeError as exc:
        supplied = [f"{len(call.args)} positional"]
        if keywords:
            supplied.append(f"keyword {sorted(keywords)}")
        raise ValueError(
            f"Formula '{formula}' calls operator {name!r} with "
            f"{', '.join(supplied)} argument(s), which does not match its "
            f"signature {name}{signature}: {exc}"
        ) from exc


def _validate_call_target(formula: str, call: ast.Call, ops: dict) -> None:
    """Reject any call whose target is not an allowlisted operator or np.<fn>."""
    func = call.func
    # Bare name call, e.g. tsmean(...) — must be a registered operator.
    if isinstance(func, ast.Name):
        if func.id not in ops:
            raise ValueError(
                f"Formula '{formula}' calls disallowed function {func.id!r}. "
                f"Use one of these instead: {sorted(ops)} or np.<fn> for "
                f"{sorted(ALLOWED_NP_FUNCS)}"
            )
        _validate_call_arity(formula, func.id, ops[func.id], call)
        return
    # Attribute call — only np.<fn> with <fn> in the pure-function allowlist.
    # The base MUST be the bare name ``np`` (an ast.Name), which rejects deeper
    # chains like np.random.normal (base is an ast.Attribute, not a Name).
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if func.value.id != _NUMPY_NAMESPACE:
            raise ValueError(
                f"Formula '{formula}' calls a method on disallowed object "
                f"{func.value.id!r}, write it as np.<fn>(x) or an operator call"
            )
        if func.attr not in ALLOWED_NP_FUNCS:
            raise ValueError(
                f"Formula '{formula}' calls disallowed numpy function "
                f"np.{func.attr}. Allowed numpy functions: {sorted(ALLOWED_NP_FUNCS)}"
            )
        if func.attr in _TWO_INPUT_EXTREMA and len(call.args) > 2:
            raise ValueError(
                f"Formula '{formula}' passes {len(call.args)} arrays to np.{func.attr}, which "
                "compares only two: NumPy takes the third as the output buffer, not as another "
                f"value. Nest the calls instead: np.{func.attr}(np.{func.attr}(a, b), c)"
            )
        return
    # Anything else (subscript.method(), call().method(), deeper chains) is rejected.
    raise ValueError(
        f"Formula '{formula}' contains a call with a non-name target; "
        "only registered operators and allowlisted np.<fn> calls are allowed"
    )


def normalize_formula(formula: str, ops: Optional[dict] = None) -> str:
    """Rewrite legacy ``$field`` and pre-rename operator names to the current syntax."""
    formula = _LEGACY_FIELD_RE.sub(r'field("\1")', formula)
    return _LEGACY_OPERATOR_RE.sub(
        lambda m: (
            m.group(1)
            if ops is not None and m.group(1) in ops
            else LEGACY_OPERATOR_ALIASES[m.group(1)]
        ),
        formula,
    )


def formula_field_names(formula: str) -> tuple[str, ...]:
    """Distinct field names ``formula`` references, in first-seen order."""
    return tuple(dict.fromkeys(_FIELD_RE.findall(normalize_formula(formula))))


def substitute_fields(formula: str, template: str) -> str:
    """Replace every ``field("name")`` with ``template`` (``\\1`` is the name)."""
    return _FIELD_RE.sub(template, normalize_formula(formula))


def canonicalize_formula(formula: str, ops: Optional[dict] = None) -> str:
    """Return a canonical string form of ``formula``.

    The same AST safety validation used by :meth:`FormulaEngine.evaluate`
    runs here, so canonicalizing an unsafe expression raises ``ValueError``.
    """
    _validate_length(formula)
    operator_ns = ops if ops is not None else GLOBAL_OPS
    normalized = normalize_formula(formula, operator_ns)
    canonical = ast.unparse(ast.parse(normalized, mode="eval"))
    # Validate the raw text exactly as evaluation does: unparse folds implicit string
    # concatenation (``field("a" "b")``), which would hide it from the field-call match.
    validation_code = _FIELD_RE.sub(r"__data__['\1']", normalized)
    _validate_ast(formula, validation_code, operator_ns)
    return canonical


# formula_hash is the persisted dedup key, so it keeps hashing the pre-rename spelling
# (``$field``, old operator names): renaming syntax must not change stored hashes.
_HASH_FORM_OPERATORS: dict[str, str] = {}
for _old, _new in LEGACY_OPERATOR_ALIASES.items():
    _HASH_FORM_OPERATORS.setdefault(_new, _old)
_HASH_FORM_OPERATOR_RE = re.compile(
    r"(?<![\w.])(" + "|".join(sorted(_HASH_FORM_OPERATORS, key=len, reverse=True)) + r")(?=\s*\()"
)


def _hash_form(canonical: str) -> str:
    text = _FIELD_RE.sub(r"$\1", canonical)
    return _HASH_FORM_OPERATOR_RE.sub(lambda m: _HASH_FORM_OPERATORS[m.group(1)], text)


def stable_formula_text(formula: str) -> str:
    """``formula`` in its pre-rename spelling: the text persisted identities are built from."""
    return _hash_form(normalize_formula(formula))


def formula_hash(formula: str, ops: Optional[dict] = None) -> str:
    """Return a stable hex hash of the canonical form of ``formula``."""
    canonical = canonicalize_formula(formula, ops)
    digest = hashlib.blake2b(_hash_form(canonical).encode("utf-8"), digest_size=_FORMULA_HASH_BYTES)
    return digest.hexdigest()


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _float_pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


@functools.singledispatch
def _takes_one_axis(item: object) -> bool:
    """Whether ``item`` indexes one axis (None: adds one). ``...`` and a single True do not."""
    return item is None


@_takes_one_axis.register(bool)
def _takes_one_axis_bool(_item: bool) -> bool:
    return False


@_takes_one_axis.register(int)
@_takes_one_axis.register(np.integer)
@_takes_one_axis.register(slice)
def _takes_one_axis_scalar_or_slice(_item: object) -> bool:
    return True


@_takes_one_axis.register(np.ndarray)
def _takes_one_axis_array(item: np.ndarray) -> bool:
    return item.ndim == 1 or (item.ndim == 0 and item.dtype != np.bool_)


@functools.singledispatch
def _as_index_tuple(index: object) -> tuple[Any, ...]:
    return (index,)


@_as_index_tuple.register(tuple)
def _as_index_tuple_passthrough(index: tuple[Any, ...]) -> tuple[Any, ...]:
    return index


@functools.singledispatch
def _position_array(item: object) -> Optional[np.ndarray]:
    return None


@_position_array.register(np.ndarray)
def _position_array_from_ndarray(item: np.ndarray) -> Optional[np.ndarray]:
    return None if item.dtype == np.bool_ else item


def _part(x: np.ndarray, index: object) -> np.ndarray:
    """``x[index]``, refused before it runs where the positions would make it larger than ``x``."""
    items = _as_index_tuple(index)
    has_positions = any(_position_array(i) is not None for i in items)
    if has_positions and not all(_takes_one_axis(item) for item in items):
        raise ValueError(
            "positions go only with slices, whole numbers and 1D arrays: "
            "anything else can add an axis to the window"
        )
    for axis, item in enumerate(item for item in items if item is not None):
        arr = _position_array(item)
        if arr is None:
            continue
        if np.ndim(x) == 2 and arr.size > x.shape[min(axis, 1)]:
            raise ValueError(
                f"{arr.size} positions index an axis with {x.shape[min(axis, 1)]} entries"
            )
    return x[items]


def _make_tuple(*items: object) -> tuple[object, ...]:
    return items


_Values = dict[int, object]


@dataclass(frozen=True)
class _Const:
    value: object

    def resolve(self, values: _Values) -> object:
        return self.value

    def key(self) -> object:
        # repr keeps 1, 1.0, True and nan apart; nan != nan would otherwise defeat the lookup
        return ("const", repr(self.value))


@dataclass(frozen=True)
class _Slot:
    """The value one step stored."""

    index: int

    def resolve(self, values: _Values) -> object:
        return values[self.index]

    def key(self) -> object:
        return self.index


_Ref = _Const | _Slot


class _Branching(StrEnum):
    IF = "if"
    AND = "and"
    OR = "or"


@dataclass(frozen=True)
class _Data:
    fields: Mapping[str, np.ndarray]
    window: Window

    @classmethod
    def of(cls, fields: Mapping[str, np.ndarray], operations: int) -> _Data:
        shapes = [(*np.shape(field), 1, 1) for field in fields.values()]
        instruments, bars = (max((s[axis] for s in shapes), default=0) for axis in (0, 1))
        return cls(fields, Window(instruments, bars, operations))


@dataclass(frozen=True)
class _FieldStep:
    out: int
    name: str

    def run(self, values: _Values, data: _Data) -> None:
        values[self.out] = step_result(np.asanyarray(data.fields[self.name]), data.window)


@dataclass(frozen=True)
class _CallStep:
    out: int
    fn: Callable[..., Any]
    args: tuple[_Ref, ...]
    kwargs: tuple[tuple[str, _Ref], ...]

    def run(self, values: _Values, data: _Data) -> None:
        raw = self.fn(
            *[a.resolve(values) for a in self.args],
            **{k: v.resolve(values) for k, v in self.kwargs},
        )
        values[self.out] = step_result(raw, data.window)


@dataclass(frozen=True)
class _BranchStep:
    """Runs only the branch Python would reach (``x if c else y``, ``a and b``), so a skipped
    operand is never evaluated and never merged with a step outside the branch.
    """

    out: int
    kind: _Branching
    head: _Ref
    branches: tuple[_Block, ...]

    def run(self, values: _Values, data: _Data) -> None:
        result = self.head.resolve(values)
        if self.kind is _Branching.IF:
            taken = self.branches[0] if result else self.branches[1]
            values[self.out] = taken.run(values, data)
            return
        for branch in self.branches:
            if (self.kind is _Branching.AND) != bool(result):
                break
            result = branch.run(values, data)
        values[self.out] = result


_Step = _FieldStep | _CallStep | _BranchStep


@dataclass(frozen=True)
class _Block:
    steps: tuple[_Step, ...]
    root: _Ref

    def run(self, values: _Values, data: _Data) -> object:
        for step in self.steps:
            if step.out not in values:
                step.run(values, data)
        return self.root.resolve(values)


@dataclass(frozen=True)
class _Program:
    block: _Block
    operations: int


class _Interner:
    """Gives every structurally equal call one id, shared by all formulas of an engine."""

    def __init__(self) -> None:
        self._ids: dict[tuple[object, ...], int] = {}
        self._counter = itertools.count()

    def intern(self, key: tuple[object, ...]) -> _Slot:
        return _Slot(self._ids.setdefault(key, next(self._counter)))

    def fresh(self) -> _Slot:
        return _Slot(next(self._counter))


class _Lowering:
    """Lowers one validated formula tree to a flat step list: a call per step, operators as
    calls, repeated subexpressions merged. Only the node types ``_validate_ast`` allows reach it.
    """

    def __init__(self, ops: dict[str, Callable[..., Any]], interner: _Interner) -> None:
        self._ops = ops
        self._interner = interner
        self._emitted: set[int] = set()

    def lower(self, tree: ast.Expression) -> _Block:
        steps: list[_Step] = []
        root = self._node(tree.body, steps)
        return _Block(tuple(steps), root)

    def _node(self, node: ast.expr, steps: list[_Step]) -> _Ref:
        handler = _LOWERING.get(type(node))
        if handler is None:
            raise ValueError(f"formula node {type(node).__name__} cannot be evaluated")
        return handler(self, node, steps)

    def _emit(self, slot: _Slot, step: _Step, steps: list[_Step]) -> _Slot:
        if slot.index not in self._emitted:
            self._emitted.add(slot.index)
            steps.append(step)
        return slot

    def _call(
        self,
        name: str,
        fn: Callable[..., Any],
        args: list[_Ref],
        steps: list[_Step],
        kwargs: list[tuple[str, _Ref]] | None = None,
    ) -> _Slot:
        kwargs = kwargs or []
        key = (name, fn, tuple(a.key() for a in args), tuple((k, v.key()) for k, v in kwargs))
        slot = self._interner.intern(key)
        return self._emit(slot, _CallStep(slot.index, fn, tuple(args), tuple(kwargs)), steps)

    def _block(self, node: ast.expr) -> _Block:
        emitted = self._emitted
        self._emitted = set(emitted)
        steps: list[_Step] = []
        root = self._node(node, steps)
        self._emitted = emitted
        return _Block(tuple(steps), root)

    def _lazy(
        self, kind: _Branching, head: _Ref, branches: list[ast.expr], steps: list[_Step]
    ) -> _Slot:
        slot = self._interner.fresh()
        steps.append(_BranchStep(slot.index, kind, head, tuple(self._block(b) for b in branches)))
        return slot

    def constant(self, node: ast.Constant, steps: list[_Step]) -> _Ref:
        return _Const(node.value)

    def attribute(self, node: ast.Attribute, steps: list[_Step]) -> _Ref:
        return _Const(getattr(np, node.attr))

    def name(self, node: ast.Name, steps: list[_Step]) -> _Ref:
        if node.id not in self._ops:
            raise ValueError(
                f"Formula uses the unknown name {node.id!r}: write data as field('{node.id}') "
                f"and call only these operators: {sorted(self._ops)}"
            )
        return _Const(self._ops[node.id])

    def subscript(self, node: ast.Subscript, steps: list[_Step]) -> _Ref:
        if type(node.value) is ast.Name and node.value.id == "__data__":
            name = str(ast.literal_eval(node.slice))
            slot = self._interner.intern(("field", name))
            return self._emit(slot, _FieldStep(slot.index, name), steps)
        operands = [self._node(node.value, steps), self._node(node.slice, steps)]
        return self._call("getitem", _part, operands, steps)

    def call(self, node: ast.Call, steps: list[_Step]) -> _Ref:
        args = [self._node(a, steps) for a in node.args]
        kwargs = [(str(k.arg), self._node(k.value, steps)) for k in node.keywords]
        if type(node.func) is ast.Name:
            return self._call(node.func.id, self._ops[node.func.id], args, steps, kwargs)
        name = cast(ast.Attribute, node.func).attr
        return self._call("np." + name, numpy_function(name), args, steps, kwargs)

    def binop(self, node: ast.BinOp, steps: list[_Step]) -> _Ref:
        operands = [self._node(node.left, steps), self._node(node.right, steps)]
        return self._call(type(node.op).__name__, _BINARY[type(node.op)], operands, steps)

    def unaryop(self, node: ast.UnaryOp, steps: list[_Step]) -> _Ref:
        operand = [self._node(node.operand, steps)]
        return self._call(type(node.op).__name__, _UNARY[type(node.op)], operand, steps)

    def compare(self, node: ast.Compare, steps: list[_Step]) -> _Ref:
        """``a < b < c`` is ``(a < b) and (b < c)``: ``b`` is evaluated once and ``c`` only when
        the first link is truthy, as in Python.
        """
        left = self._node(node.left, steps)
        right = self._node(node.comparators[0], steps)
        first = self._call(
            type(node.ops[0]).__name__, _COMPARE[type(node.ops[0])], [left, right], steps
        )
        if len(node.ops) == 1:
            return first
        slot = self._interner.fresh()
        links: list[_Block] = []
        for op, comparator in zip(node.ops[1:], node.comparators[1:], strict=True):
            emitted = self._emitted
            self._emitted = set(emitted)
            block_steps: list[_Step] = []
            nxt = self._node(comparator, block_steps)
            root = self._call(type(op).__name__, _COMPARE[type(op)], [right, nxt], block_steps)
            self._emitted = emitted
            links.append(_Block(tuple(block_steps), root))
            right = nxt
        steps.append(_BranchStep(slot.index, _Branching.AND, first, tuple(links)))
        return slot

    def slice(self, node: ast.Slice, steps: list[_Step]) -> _Ref:
        bounds = [
            _Const(None) if b is None else self._node(b, steps)
            for b in (node.lower, node.upper, node.step)
        ]
        return self._call("slice", slice, bounds, steps)

    def tuple(self, node: ast.Tuple, steps: list[_Step]) -> _Ref:
        items = [self._node(e, steps) for e in node.elts]
        return self._call("tuple", _make_tuple, items, steps)

    def ifexp(self, node: ast.IfExp, steps: list[_Step]) -> _Ref:
        test = self._node(node.test, steps)
        return self._lazy(_Branching.IF, test, [node.body, node.orelse], steps)

    def boolop(self, node: ast.BoolOp, steps: list[_Step]) -> _Ref:
        kind = _Branching.AND if type(node.op) is ast.And else _Branching.OR
        head = self._node(node.values[0], steps)
        return self._lazy(kind, head, node.values[1:], steps)


_LOWERING: dict[type[ast.expr], Callable[..., _Ref]] = {
    ast.Constant: _Lowering.constant,
    ast.Attribute: _Lowering.attribute,
    ast.Name: _Lowering.name,
    ast.Subscript: _Lowering.subscript,
    ast.Call: _Lowering.call,
    ast.BinOp: _Lowering.binop,
    ast.UnaryOp: _Lowering.unaryop,
    ast.Compare: _Lowering.compare,
    ast.Slice: _Lowering.slice,
    ast.Tuple: _Lowering.tuple,
    ast.IfExp: _Lowering.ifexp,
    ast.BoolOp: _Lowering.boolop,
}


def _evaluation_error(formula: str, exc: Exception) -> ValueError:
    """A failure inside numpy or an operator as the ``ValueError`` an author can act on."""
    if "read-only" in str(exc):
        return ValueError(
            f"Formula '{formula}' tries to write into an input array. Remove the extra positional "
            f"(output) argument from the numpy call (numpy: {exc})"
        )
    return ValueError(
        f"Formula '{formula}' failed with {type(exc).__name__}: {exc}. Check each subscript is "
        "inside the array, each divisor is not a constant zero and each call gets only its input "
        "arguments, with no extra output argument"
    )


class FormulaEngine:
    """Evaluates formula strings containing ``field("name")`` references against a data dict.

    A validated formula is lowered once to a flat list of ``tmp = operator(args)`` steps and run
    by an interpreter: no ``eval``, builtins or namespace. Equal subexpressions run once per call
    (``evaluate_batch`` shares them across the whole batch).
    """

    def __init__(self, ops: Optional[dict] = None) -> None:
        self._is_default_ops = ops is None
        source = ops if ops is not None else GLOBAL_OPS
        self._ops = {name: _name_failing_operator(name, fn) for name, fn in source.items()}
        self._interner = _Interner()
        self._compiled: dict[str, _Program] = {}
        self._panel_plans: dict[tuple[str, int], Optional[CompiledPanel]] = {}

    def _lower(self, formula: str, data_dict: dict) -> tuple[str, _Program]:
        _validate_length(formula)
        formula = normalize_formula(formula, self._ops)
        fields = _FIELD_RE.findall(formula)
        missing = [f for f in fields if f not in data_dict]
        if missing:
            raise ValueError(
                f"Formula references missing fields: {missing}. Available: {list(data_dict.keys())}"
            )
        program = self._compiled.get(formula)
        if program is None:
            code = _FIELD_RE.sub(r"__data__['\1']", formula)
            _validate_ast(formula, code, self._ops)
            tree = ast.parse(code, mode="eval")
            block = _Lowering(self._ops, self._interner).lower(tree)
            program = _Program(block, count_operations(tree))
            self._compiled[formula] = program
        return formula, program

    def _run(self, formula: str, program: _Program, data_dict: dict, values: _Values) -> np.ndarray:
        try:
            # numpy floating-point warnings are silenced for the whole run: an unguarded
            # ``field("x") / field("volume")`` over a zero-volume bar yields inf for that
            # instrument (zscore_s treats it as missing, the authoring preview rejects it)
            # instead of warning. The ops themselves already compute under errstate.
            with np.errstate(all="ignore"):
                result = program.block.run(values, _Data.of(data_dict, program.operations))
        except (ArithmeticError, IndexError, TypeError) as exc:
            raise _evaluation_error(formula, exc) from exc
        except ValueError as exc:
            if "read-only" in str(exc):
                raise _evaluation_error(formula, exc) from exc
            # A bare field(...) is the 2D lookback window, but ts operators reduce to
            # the last bar unless rolling=True; mixing the two is the commonest
            # authoring mistake and numpy's own message does not name the fix.
            if not _WINDOW_VS_REDUCED_RE.search(str(exc)):
                raise
            raise ValueError(
                f"Formula '{formula}' mixes a 2D lookback window (a bare field(...), "
                "shape (n_instruments, lookback)) with a reduced 1D term: time-series "
                "operators (lag, time_series_*, ...) return only the last bar unless "
                "rolling=True; pass rolling=True to keep a series, e.g. "
                f"lag(field('close'), 1, rolling=True) (numpy: {exc})"
            ) from exc
        scores = np.array(result, dtype=np.float64)
        if scores.ndim != 1:
            raise ValueError(
                f"Formula '{formula}' returned array with shape {scores.shape!r}; "
                f"expected 1D (n_instruments,). A bare field(...) or a rolling=True term is a "
                "2D window, so reduce it with a time-series operator as the outermost "
                "step, e.g. time_series_mean(x, n)"
            )
        return scores

    def evaluate(self, formula: str, data_dict: dict) -> np.ndarray:
        """Evaluate a single formula string."""
        text, program = self._lower(formula, data_dict)
        return self._run(text, program, data_dict, {})

    def evaluate_panel(
        self, formula: str, panel_input: PanelEvaluationInput
    ) -> Optional[np.ndarray]:
        """Evaluate ``formula`` once over a 2D ``(n_instruments, n_bars)`` panel.

        Returns ``(n_instruments, n_active_timestamps)`` float64 scores, or ``None`` if the
        engine uses custom ops, no panel compiler is installed or the formula is outside what
        it compiles (caller falls back to per-timestamp :meth:`evaluate`).
        """
        compiler = panel_compiler()
        if compiler is None or not self._is_default_ops:
            return None
        _validate_length(formula)
        normalized = normalize_formula(formula, self._ops)
        key = (normalized, panel_input.lookback)
        if key not in self._panel_plans:
            code = _FIELD_RE.sub(r"__data__['\1']", normalized)
            _validate_ast(normalized, code, self._ops)
            self._panel_plans[key] = compiler(
                code, panel_input.lookback, ALLOWED_NP_FUNCS, _ALLOWED_NP_CONSTANTS
            )
        plan = self._panel_plans[key]
        if plan is None:
            return None
        missing = [f for f in plan.required_fields if f not in panel_input.field_arrays]
        if missing:
            raise ValueError(
                f"Formula references missing fields: {missing}. "
                f"Available: {list(panel_input.field_arrays.keys())}"
            )
        try:
            return plan.execute(panel_input)
        except (ArithmeticError, IndexError, TypeError, ValueError) as exc:
            raise _evaluation_error(formula, exc) from exc

    def evaluate_batch(self, formulas: list[str], data_dict: dict) -> list[np.ndarray]:
        """Evaluate multiple formulas against the same data dict, computing each repeated
        subexpression once across the batch.
        """
        values: _Values = {}
        scores = []
        for formula in formulas:
            text, program = self._lower(formula, data_dict)
            scores.append(self._run(text, program, data_dict, values))
        return scores
