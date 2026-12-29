"""Formula values as steps see them, and the optional batch panel compiler.

Without a compiler every formula is evaluated per timestamp. A module of this package named
``plugin_*`` may install one from its ``register_plugin``.
"""

from __future__ import annotations

import ast
import functools
import importlib
import logging
import operator
import pkgutil
from dataclasses import dataclass
from typing import Callable, Final, Mapping, Optional, Protocol, cast

import numpy as np

from rivus.core.infra.process.state import RunOnce
from rivus.core.research.features import formula as _package

_PLUGIN_PREFIX = "plugin_"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PanelEvaluationInput:
    """Inputs for batch 2D panel formula evaluation."""

    field_arrays: Mapping[str, np.ndarray]
    eval_positions: np.ndarray
    live_eligible: np.ndarray
    lookback: int


class CompiledPanel(Protocol):
    @property
    def required_fields(self) -> tuple[str, ...]: ...

    def execute(self, panel_input: PanelEvaluationInput) -> np.ndarray: ...


class PanelCompiler(Protocol):
    def __call__(
        self,
        code: str,
        lookback: int,
        allowed_np_funcs: frozenset[str],
        allowed_np_constants: frozenset[str],
    ) -> Optional[CompiledPanel]: ...


_compiler: PanelCompiler | None = None


def set_panel_compiler(compiler: PanelCompiler | None) -> None:
    global _compiler
    _compiler = compiler


def _load_plugins() -> None:
    for info in pkgutil.iter_modules(_package.__path__):
        if info.name.startswith(_PLUGIN_PREFIX):
            importlib.import_module(f"{_package.__name__}.{info.name}").register_plugin()


_no_compiler_reported = RunOnce()


def _report_no_compiler() -> None:
    if _no_compiler_reported.first():
        logger.debug("formula_panel_compiler_not_registered")


def panel_compiler() -> PanelCompiler | None:
    # Looked for again until one registers: a folder listing that failed once yields nothing
    # without an error.
    if _compiler is None:
        _load_plugins()
        if _compiler is None:
            _report_no_compiler()
    return _compiler


@functools.singledispatch
def sealed(value: object) -> object:
    """``value`` as a formula step may see it: an array becomes a read-only view, so no call
    (positional ``out``, ``copy=False``, any future one) can write into an input or a shared
    intermediate. More than two dimensions is refused: each added axis multiplies memory.
    """
    return value


@sealed.register(np.ndarray)
def _sealed_array(value: np.ndarray) -> np.ndarray:
    if value.ndim > 2:
        raise ValueError(
            f"Formula builds a {value.ndim}-dimensional array; at most 2 "
            "(n_instruments, bars) are allowed. Remove the None from the subscript"
        )
    view = value.view()
    view.flags.writeable = False
    return view


# The largest shipped formula has 83. The values of such a step take several times the memory.
_MAX_OPERATIONS_WITH_OBJECTS: Final = 150
_OPERATIONS: Final = (ast.Call, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Subscript)
_MAX_DECIMALS: Final = 400  # over float64's range on both sides: more decimals change no result


def _round(a: np.ndarray, decimals: int = 0) -> np.ndarray:
    """``np.round`` with the decimals kept in the range where they change a result."""
    return np.round(a, max(-_MAX_DECIMALS, min(operator.index(decimals), _MAX_DECIMALS)))


def _nan_to_num(
    x: np.ndarray,
    copy: object = True,
    nan: float = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
) -> np.ndarray:
    """``np.nan_to_num`` that never writes into ``x``, whatever ``copy`` says."""
    return np.nan_to_num(x, copy=True, nan=nan, posinf=posinf, neginf=neginf)


_OWN_VERSIONS: Final[Mapping[str, Callable[..., np.ndarray]]] = {
    "round": _round,
    "nan_to_num": _nan_to_num,
}
#: How many inputs the numpy functions take that are no ufuncs. numpy takes one more argument by
#: position as the array to write the result into.
_MOST_INPUTS: Final[Mapping[str, int]] = {"clip": 3, "nan_to_num": 5, "round": 2, "where": 3}
_NESTED: Final[frozenset[str]] = frozenset({"maximum", "minimum", "fmax", "fmin"})


def numpy_function(name: str) -> Callable[..., np.ndarray]:
    """What ``np.<name>(...)`` in a formula calls: it reads its arguments and writes into none."""
    fn = _OWN_VERSIONS[name] if name in _OWN_VERSIONS else getattr(np, name)
    most = _MOST_INPUTS[name] if name in _MOST_INPUTS else cast(np.ufunc, fn).nin
    hint = f": write np.{name}(np.{name}(a, b), c)" if name in _NESTED else ""

    @functools.wraps(fn)
    def call(*args: object, **kwargs: object) -> np.ndarray:
        if any(extra is not None for extra in args[most:]):
            raise ValueError(f"np.{name} takes at most {most} input(s), not {len(args)}{hint}")
        return fn(*args[:most], **kwargs)

    return call


@functools.singledispatch
def _operation_weight(node: ast.AST) -> int:
    return 0


for _op_type in _OPERATIONS:
    _operation_weight.register(_op_type, lambda _node: 1)


def count_operations(tree: ast.AST) -> int:
    return sum(_operation_weight(node) for node in ast.walk(tree))


@dataclass(frozen=True)
class Window:
    """The size of the fields a formula reads, and how many operations keep a result of it."""

    instruments: int
    bars: int
    operations: int

    def holds(self, array: np.ndarray) -> bool:
        if array.ndim > 2:
            return False
        if array.ndim == 2:
            return array.shape[0] <= self.instruments and array.shape[1] <= self.bars
        return array.size <= max(self.instruments, self.bars)


@functools.singledispatch
def _float_if_whole(value: object) -> object:
    return value


@_float_if_whole.register(bool)
def _float_if_bool(value: bool) -> object:
    return value


@_float_if_whole.register(int)
def _float_if_int(value: int) -> object:
    return float(value)


_floats_for_whole_numbers = np.frompyfunc(_float_if_whole, 1, 1)


@functools.singledispatch
def step_result(value: object, window: Window) -> object:
    """What the next steps see of a field or of a result: numbers of a fixed size, in an array that
    fits in the window and that nobody can write into. Formulas of one batch share them.
    """
    return value


@step_result.register(bool)
def _step_result_bool(value: bool, window: Window) -> object:
    return value


@step_result.register(int)
def _step_result_int(value: int, window: Window) -> object:
    return float(value) if value.bit_length() > 63 else value


@step_result.register(np.ndarray)
def _step_result_array(value: np.ndarray, window: Window) -> object:
    if not window.holds(value):
        raise ValueError(
            f"a step returned an array with shape {value.shape!r}, which does not fit in the "
            f"window of {window.instruments} instruments and {window.bars} bars"
        )
    if (
        value.dtype == np.object_ or np.issubdtype(value.dtype, np.complexfloating)
    ) and window.operations > _MAX_OPERATIONS_WITH_OBJECTS:
        raise ValueError(
            f"a formula with None or complex numbers can have at most "
            f"{_MAX_OPERATIONS_WITH_OBJECTS} operations; this one has {window.operations}. "
            "For a missing value write np.nan in place of None"
        )
    numbers = np.asarray(_floats_for_whole_numbers(value)) if value.dtype == np.object_ else value
    view = numbers.view()
    view.flags.writeable = False
    return view
