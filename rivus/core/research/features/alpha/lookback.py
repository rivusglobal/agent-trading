"""The single source of AlphaFamily eval-time lookback sizing, from
``feature_definitions[*].lookback_bars``, so the smoke test, admission check and
replay trail cannot disagree.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from functools import singledispatch
from typing import Final, Iterator, Optional, Protocol, Sequence, runtime_checkable

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.research.analysis.signal_coverage import resolve_declared_window_end
from rivus.core.research.features.alpha.errors import AlphaConfigInvalidError
from rivus.core.research.features.alpha.family import DeclaresFeatureDefinitions
from rivus.core.research.features.types import AdmissionWindow

# Cross-sectional IC gates. Defined here (not in the runner) so the dispatch
# admission check can reason about them without importing the runner.
MIN_INSTRUMENTS: Final[int] = 3
MIN_TIMESTAMPS: Final[int] = 30  # minimum bars per instrument for a stable Spearman IC

# A universe of exactly ONE instrument has no cross-section, but its IC is still
# well-defined as a TIME-SERIES Spearman correlation — the same split the
# backtest engine already makes in
# ``rivus.core.research.analysis.alpha.evaluator`` via ``_is_single_instrument``.
# The instrument count is the discriminator; there is no mode flag anywhere.
# ``MIN_INSTRUMENTS`` keeps its value: this is a routing branch, not a relaxed
# floor, so every genuinely cross-sectional consumer is untouched.
SINGLE_INSTRUMENT_UNIVERSE: Final[int] = 1

# Minimum paired (signal, forward-return) observations for a time-series IC —
# a correlation over fewer than two points is undefined. This >=2 gate matches
# ``alpha_evaluator._evaluate_timeseries``; note the correlation STATISTIC does
# not (this path is Spearman, that one is raw-value Pearson) — see
# ``alpha_ic_runner._time_series_ic``.
MIN_TIMESERIES_OBSERVATIONS: Final[int] = 2

# The ONLY fallback bar count in the eval path. Used if and only if a family
# declares no ``feature_definitions`` at all, or none of its definitions carry a
# ``lookback_bars``. It is never a floor and never a ceiling: an explicit
# declaration always wins, whether it is larger or smaller than this number.
UNDECLARED_LOOKBACK_FALLBACK_BARS: Final[int] = 200

# A declaration above this is rejected, never clamped: an agent-authored
# ``lookback_bars=1_000_000`` would otherwise make the smoke-test subprocess
# allocate millions of synthetic bars and time out.
MAX_DECLARED_LOOKBACK_BARS: Final[int] = 5_000

# Bar frequencies AlphaIcRunner replays. FREQUENCY_DELTAS (bar_builder) stays the
# single source of interval DURATION; this is the single source of runner SUPPORT.
SUPPORTED_IC_RUNNER_FREQUENCIES: Final[frozenset[Frequency]] = frozenset(
    {Frequency.H_1, Frequency.H_4, Frequency.D_1}
)


class LookbackSource(StrEnum):
    """Where an effective lookback came from."""

    DECLARED = "declared"
    FALLBACK_UNDECLARED = "fallback_undeclared"


@dataclass(frozen=True)
class ResolvedLookback:
    """The effective lookback for a family, plus how it was determined."""

    bars: int
    source: LookbackSource


@runtime_checkable
class _DeclaresLookback(Protocol):
    @property
    def lookback_bars(self) -> object: ...


@runtime_checkable
class _NamedDefinition(Protocol):
    @property
    def name(self) -> object: ...


def _definition_label(definition: object) -> object:
    return definition.name if isinstance(definition, _NamedDefinition) else definition


def resolve_lookback(family: object) -> ResolvedLookback:
    """The family's declared lookback, or the undeclared fallback (``feature_definitions``
    and ``lookback_bars`` are optional on this protocol).

    Raises
    ------
    ValueError
        A declared value is not a positive int or exceeds
        :data:`MAX_DECLARED_LOOKBACK_BARS`; never clamped.
    """
    definitions: Sequence[object] = ()
    if isinstance(family, DeclaresFeatureDefinitions):
        definitions = family.feature_definitions or ()
    declared: list[int] = []
    for definition in definitions:
        value = definition.lookback_bars if isinstance(definition, _DeclaresLookback) else None
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool):
            raise AlphaConfigInvalidError(
                f"lookback_bars must be an int, got {type(value).__name__} ({value!r}) "
                f"on feature definition {_definition_label(definition)!r}"
            )
        if value <= 0:
            raise ValueError(
                f"lookback_bars must be >= 1, got {value} on feature definition "
                f"{_definition_label(definition)!r}"
            )
        if value > MAX_DECLARED_LOOKBACK_BARS:
            raise ValueError(
                f"lookback_bars {value} exceeds the maximum {MAX_DECLARED_LOOKBACK_BARS} "
                f"on feature definition {_definition_label(definition)!r}; "
                "reduce the declared lookback — it is rejected, not capped"
            )
        declared.append(value)

    if declared:
        return ResolvedLookback(bars=max(declared), source=LookbackSource.DECLARED)
    return ResolvedLookback(
        bars=UNDECLARED_LOOKBACK_FALLBACK_BARS,
        source=LookbackSource.FALLBACK_UNDECLARED,
    )


def bars_in_window(start: datetime, end: datetime, frequency: str) -> int:
    """Whole ``frequency`` bars spanned by ``[start, end]``; an unknown token raises (use
    :func:`window_admission_error` for caller strings).
    """
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    return int((end - start).total_seconds() // delta.total_seconds())


def fetch_window_bars(start: datetime, end: datetime, frequency: str, lookback_bars: int) -> int:
    """Bars a runner must fetch to evaluate ``[start, end]`` with a full trail."""
    return bars_in_window(start, end, frequency) + lookback_bars


# One dense instrument's Bar list is ~376 bytes/bar (tracemalloc), so this is ~0.75 GB of the
# 4 GiB compute_ic container before the panel union, scores and parquet copies. A denser window died
# with MemoryError after hours (1s bars over ~200 days = 17M bars). Per instrument, an exact upper
# bound: the instrument count is often unknown at dispatch and sparse markets hold far fewer bars
# than the window spans, so instruments are not multiplied in.
MAX_BARS_PER_INSTRUMENT: Final[int] = 2_000_000


# Bars a whole panel may hold at once (all instruments, after trimming to the evaluation window):
# ~6M Bars is ~2.2 GB at ~376 bytes/bar, leaving room in the 4 GiB container for the panel union,
# scores and parquet copies. Counted from the bars actually loaded, not span x instruments, because
# sparse markets (prediction-market contracts) hold far fewer bars than their window spans.
MAX_PANEL_BARS: Final[int] = 6_000_000


class AlphaPanelTooLargeError(RuntimeError):
    """The loaded panel exceeds what the eval container can hold; refused with the counts."""

    def __init__(
        self, *, instruments_loaded: int, instruments_total: int, bars: int, limit: int
    ) -> None:
        super().__init__(
            f"panel too large for the eval container: {bars} bars after loading "
            f"{instruments_loaded} of {instruments_total} instruments, above the "
            f"{limit} limit; use a coarser bar_frequency, a shorter window or fewer "
            f"instruments"
        )


# Bytes the batch replay panel's arrays may allocate. They are dense (instrument x timestamp), so a
# sparse market (each contract alive for a sliver of the grid) costs instruments x grid points, not
# bars, which MAX_PANEL_BARS cannot bound. A dense panel at MAX_PANEL_BARS needs under half of this
# (74 B per bar), so only sparse or badly skewed panels reach it. Bars and scores grow with the bar
# count and are already bounded by MAX_PANEL_BARS.
MAX_REPLAY_PANEL_BYTES: Final[int] = 1024**3


class AlphaReplayPanelTooLargeError(RuntimeError):
    """The dense replay panel would exceed the eval container; refused with the estimate."""

    def __init__(
        self, *, instruments: int, timestamps: int, estimate_bytes: int, limit: int
    ) -> None:
        super().__init__(
            f"replay panel too large for the eval container: {instruments} instruments x "
            f"{timestamps} timestamps needs an estimated {estimate_bytes} bytes, above the "
            f"{limit} limit; shrink_window (a shorter window), shrink_instruments (fewer "
            f"instruments) or use a coarser bar_frequency"
        )


def window_size_error(*, window: AdmissionWindow) -> str | None:
    """Why an evaluation window is too bar-dense to fit the eval container, else ``None``."""
    available = bars_in_window(window.start, window.end, window.frequency)
    if available <= MAX_BARS_PER_INSTRUMENT:
        return None
    max_days = (
        MAX_BARS_PER_INSTRUMENT
        * FREQUENCY_DELTAS[Frequency(window.frequency)].total_seconds()
        / 86400
    )
    return (
        f"window {window.start.isoformat()}..{window.end.isoformat()} at {window.frequency} spans "
        f"{available} bars per instrument, above the {MAX_BARS_PER_INSTRUMENT} the eval container "
        f"can hold in memory. Use a coarser bar_frequency or a window of at most "
        f"{max_days:.1f} days at {window.frequency}"
    )


def declared_windows_size_error(
    *, bar_frequency: str, windows: tuple[tuple[str | None, str | None], ...]
) -> str | None:
    """:func:`window_size_error` of the first too-dense declared ISO window, else ``None``."""

    for start, end in windows:
        if not start or not end:
            continue
        error = window_size_error(
            window=AdmissionWindow(
                start=datetime.fromisoformat(start).replace(tzinfo=timezone.utc),
                end=resolve_declared_window_end(end, frequency=bar_frequency).to_pydatetime(),
                frequency=bar_frequency,
            )
        )
        if error is not None:
            return error
    return None


def window_admission_error(
    *,
    family_label: str,
    lookback_bars: int | None,
    window: AdmissionWindow,
    n_instruments: int | None,
) -> str | None:
    """``None`` when the request can plausibly produce an IC, else why not; checked before
    job creation (``MIN_INSTRUMENTS``, ``MIN_TIMESTAMPS``, lookback).

    ``lookback_bars``/``n_instruments`` are ``None`` only where genuinely unknowable
    (Batch dispatch cannot import the family or resolve prediction universes).
    """
    if window.frequency not in {member.value for member in Frequency}:
        return (
            f"bar_frequency {window.frequency!r} is not a known bar frequency. "
            f"Supported: {sorted(member.value for member in Frequency)}"
        )

    if (
        n_instruments is not None
        and n_instruments != SINGLE_INSTRUMENT_UNIVERSE
        and n_instruments < MIN_INSTRUMENTS
    ):
        return (
            f"universe has {n_instruments} distinct instrument(s), which is neither a "
            f"single-instrument universe (evaluated by time-series IC) nor wide enough "
            f"for cross-sectional IC, which needs at least {MIN_INSTRUMENTS}; use exactly "
            f"{SINGLE_INSTRUMENT_UNIVERSE} instrument or add more to reach {MIN_INSTRUMENTS}"
        )

    available = bars_in_window(window.start, window.end, window.frequency)
    if available < MIN_TIMESTAMPS:
        return (
            f"window {window.start.isoformat()}..{window.end.isoformat()} at "
            f"{window.frequency} supplies "
            f"{available} bars but cross-sectional IC needs at least {MIN_TIMESTAMPS} "
            f"evaluation bars; widen the window or use a finer bar_frequency"
        )

    if lookback_bars is not None:
        required = lookback_bars + MIN_TIMESTAMPS
        if available < required:
            delta = FREQUENCY_DELTAS[Frequency(window.frequency)]
            earliest_start = window.end - delta * required
            return (
                f"family {family_label} declares a lookback of {lookback_bars} bars but the "
                f"window {window.start.isoformat()}..{window.end.isoformat()} at "
                f"{window.frequency} supplies only "
                f"{available} bars, below the {required} required "
                f"(lookback + {MIN_TIMESTAMPS} evaluation bars). Either shorten the declared "
                f"lookback to at most {available - MIN_TIMESTAMPS} bars, or move is_start back "
                f"to {earliest_start.isoformat()} or earlier"
            )

    return None


def declared_lookback_bars_from_source(code: str) -> int | None:
    """Deepest literal ``lookback_bars`` across ``AlphaDefinition`` calls, or ``None`` when
    nothing is statically readable ("cannot verify", never a default).
    """
    tree = _parse_or_none(code)
    if tree is None:
        return None
    module_env = _module_int_constants(tree, _untrackable_names(tree))
    declared: list[int] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "AlphaDefinition"
        ):
            continue
        values = [kw.value for kw in node.keywords if kw.arg == "lookback_bars"]
        if len(node.args) >= 4:
            values.append(node.args[3])
        declared.extend(v for v in (_fold_int(e, module_env) for e in values) if v is not None)
    return max(declared) if declared else None


@dataclass(frozen=True)
class RequestedLookbacks:
    """What ``compute()`` asks ``get_bars`` for, split by what could be read.

    ``unresolved`` depths mean the check could not run, never that the family is correct:
    ``get_bars`` under-supplies silently, so an unverifiable over-request could clear
    gates with a plausible IC over the wrong window.
    """

    folded: tuple[int, ...]
    unresolved: tuple[str, ...]

    @property
    def deepest(self) -> int | None:
        """The deepest depth that could be read, or ``None`` if none could."""
        return max(self.folded) if self.folded else None


def get_bars_lookback_depths_from_source(code: str) -> RequestedLookbacks:
    """Read every ``get_bars(..., lookback=...)`` depth declared in ``code``.

    Function parameters, ``self.<attr>`` from ``__init__`` and call results are deliberately not
    folded; they go to ``unresolved`` for the caller to fail closed on.

    Partial by construction. Not seen at all: calls in a lambda, class body or module scope (only
    function defs are walked); a depth rebound between fold and call site (last binding wins);
    ``exec``/``eval`` built code. Module constants are not folded when the file names
    ``globals``, ``vars``, ``setattr``, ``exec``, ``eval`` or ``sys.modules``. Everything else
    unmodelled is fail-closed: :func:`_fold_locals` unbinds every name it cannot read.

    The permanent fix is single ownership of the window (as ``FormulaAlphaFamily`` does), not a
    better scanner. ``alpha_ic_runner._no_scores_message`` shares these blind spots (benign).
    """
    tree = _parse_or_none(code)
    if tree is None:
        return RequestedLookbacks(folded=(), unresolved=())

    # A name declared global/nonlocal ANYWHERE can be rewritten from a scope
    # this folder does not follow -- ``ast.walk`` visits each function with a
    # fresh env, so an inner ``def`` rebinding an outer window is invisible and
    # the outer read would resolve to a confident wrong number. Failing OPEN on
    # a name we cannot track is the one thing this module must never do, so such
    # names are never bound and every depth built from one lands in unresolved.
    untrackable = _untrackable_names(tree)
    module_env = _module_int_constants(tree, untrackable)

    folded: list[int] = []
    unresolved: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        env = dict(module_env)
        _fold_locals(node.body, env, untrackable)
        # A get_bars inside a comprehension or lambda reads that scope's own binding.
        for inner in ast.walk(node):
            if (
                type(inner) is ast.ListComp
                or type(inner) is ast.SetComp
                or type(inner) is ast.DictComp
                or type(inner) is ast.GeneratorExp
                or type(inner) is ast.Lambda
            ):
                _unbind_stores(env, inner)
        for inner in ast.walk(node):
            if not (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "get_bars"
            ):
                continue
            # ``get_bars(self, instrument_id, lookback, frequency="1h")``: the
            # depth is the second positional argument on a bound call, or the
            # ``lookback`` keyword. Both forms are legal and both are read --
            # checking only the keyword form would let
            # ``context.get_bars(inst, 22)`` walk straight through the gate.
            requested = [kw.value for kw in inner.keywords if kw.arg == "lookback"]
            if len(inner.args) >= 2:
                requested.append(inner.args[1])
            for expr in requested:
                depth = _fold_int(expr, env)
                if depth is None:
                    unresolved.append(ast.unparse(expr))
                else:
                    folded.append(depth)
    return RequestedLookbacks(folded=tuple(folded), unresolved=tuple(unresolved))


def _untrackable_names(tree: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if type(node) is ast.Global or type(node) is ast.Nonlocal:
            names.update(node.names)
    return frozenset(names)


_DYNAMIC_GLOBAL_WRITERS: Final[frozenset[str]] = frozenset(
    {
        "globals",
        "vars",
        "setattr",
        "exec",
        "eval",
        "modules",
        "__dict__",
        "__globals__",
        "f_globals",
        "__builtins__",
        "builtins",
        "__import__",
        "import_module",
        "_getframe",
    }
)


def _binding_names(node: ast.AST) -> Iterator[str]:
    """Every name ``node`` itself binds, in any binding form Python has."""
    if type(node) is ast.Name and (type(node.ctx) is ast.Store or type(node.ctx) is ast.Del):
        yield node.id
    elif type(node) is ast.arg:
        yield node.arg
    elif (
        type(node) is ast.FunctionDef
        or type(node) is ast.AsyncFunctionDef
        or type(node) is ast.ClassDef
    ):
        yield node.name
    elif type(node) is ast.alias:
        yield "*" if node.name == "*" else node.asname or node.name.split(".")[0]
    elif (
        type(node) is ast.ExceptHandler or type(node) is ast.MatchAs or type(node) is ast.MatchStar
    ):
        if type(node.name) is str:
            yield node.name
    elif type(node) is ast.MatchMapping:
        if type(node.rest) is str:
            yield node.rest
    elif type(node) is ast.Global or type(node) is ast.Nonlocal:
        yield from node.names


def _names_dynamic_global_writer(node: ast.AST) -> bool:
    if type(node) is ast.Name:
        name = node.id
    elif type(node) is ast.Attribute:
        name = node.attr
    elif type(node) is ast.alias:
        name = node.name
    else:
        return False
    return name.split(".")[-1] in _DYNAMIC_GLOBAL_WRITERS


def _top_level_int_assignment(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    if type(stmt) is ast.Assign and len(stmt.targets) == 1:
        target = stmt.targets[0]
        if type(target) is ast.Name:
            return target.id, stmt.value
    if type(stmt) is ast.AnnAssign and type(stmt.target) is ast.Name:
        if stmt.value is not None:
            return stmt.target.id, stmt.value
    return None


def _module_int_constants(tree: ast.Module, untrackable: frozenset[str]) -> dict[str, int]:
    """Single-assignment module int constants a function reads as a bare global.

    Only a name the whole file binds exactly once by a top-level ``NAME = <int>`` is
    folded; any other binding leaves it unresolved, and a file naming runtime global
    writes folds nothing (a tripwire, not a sandbox).
    """
    nodes = list(ast.walk(tree))
    if any(_names_dynamic_global_writer(node) for node in nodes):
        return {}
    counts = Counter(name for node in nodes for name in _binding_names(node))
    if counts["*"]:
        return {}
    env: dict[str, int] = {}
    for stmt in tree.body:
        assignment = _top_level_int_assignment(stmt)
        if assignment is None:
            continue
        name, value = assignment
        folded = _fold_int(value, env)
        if folded is not None and counts[name] == 1 and name not in untrackable:
            env[name] = folded
    return env


def _is_get_bars_getattr(node: ast.AST) -> bool:
    """A ``getattr`` that may resolve to ``get_bars`` (or cannot be read)."""
    if not (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
    ):
        return False
    if len(node.args) < 2:
        return True
    name = node.args[1]
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value == "get_bars"
    return True


def unverifiable_call_shapes_from_source(code: str) -> list[str]:
    """Call shapes that could reach ``get_bars`` while hiding it from this reader.

    Scoped to plausible ``get_bars`` calls, since refusing ordinary numpy code is its own
    failure: non-literal ``getattr`` names, calling a ``getattr`` result, ``**`` splats on
    ``get_bars`` (or an alias), and calling ``context.get_bars`` through a local name.
    """
    tree = _parse_or_none(code)
    if tree is None:
        return []

    findings: list[str] = []
    # Names bound from a `.get_bars` attribute access specifically -- aliasing
    # `np.mean` is not this module's business.
    get_bars_aliases: set[str] = set()
    called_names: set[str] = set()

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "get_bars"
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    get_bars_aliases.add(target.id)
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            called_names.add(node.func.id)
        if _is_get_bars_getattr(node):
            findings.append(f"getattr may resolve to get_bars: {ast.unparse(node)}")
        if _is_get_bars_getattr(node.func):
            findings.append(f"call of a getattr result: {ast.unparse(node)}")
        reaches_get_bars = (
            isinstance(node.func, ast.Attribute) and node.func.attr == "get_bars"
        ) or (isinstance(node.func, ast.Name) and node.func.id in get_bars_aliases)
        if reaches_get_bars and any(kw.arg is None for kw in node.keywords):
            findings.append(f"get_bars called with a ** keyword splat: {ast.unparse(node)}")

    for name in sorted(get_bars_aliases & called_names):
        findings.append(f"get_bars called through the alias {name!r}")
    return findings


def get_bars_frequencies_from_source(code: str) -> list[str]:
    """Literal ``get_bars(frequency=...)`` strings in ``code``: a mismatched frequency reads
    ``[]`` silently, so the failure can name it.
    """
    tree = _parse_or_none(code)
    if tree is None:
        return []
    frequencies: list[str] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_bars"
        ):
            continue
        # ``get_bars(self, instrument_id, lookback, frequency="1h")`` -- third
        # positional on a bound call, or the keyword.
        candidates = [kw.value for kw in node.keywords if kw.arg == "frequency"]
        if len(node.args) >= 3:
            candidates.append(node.args[2])
        for expr in candidates:
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                frequencies.append(expr.value)
    return frequencies


def _enclosing_scope_expressions(node: ast.AST) -> Iterator[ast.AST]:
    """Yield nodes that evaluate in the ENCLOSING function's scope: comprehension walruses,
    decorators and defaults yes; lambda bodies and nested ``def``/``class`` bodies no.
    """
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        yield current
        for _field, value in ast.iter_fields(current):
            children = value if isinstance(value, list) else [value]
            for child in children:
                if not isinstance(child, ast.AST):
                    continue
                if isinstance(child, ast.Lambda):
                    stack.extend(child.args.defaults)
                    stack.extend(d for d in child.args.kw_defaults if d is not None)
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    stack.extend(child.decorator_list)
                    if not isinstance(child, ast.ClassDef):
                        stack.extend(child.args.defaults)
                        stack.extend(d for d in child.args.kw_defaults if d is not None)
                    continue
                stack.append(child)


def _bind_local(
    env: dict[str, int], untrackable: frozenset[str], name: str, value: Optional[int]
) -> None:
    if value is None or name in untrackable:
        env.pop(name, None)
    else:
        env[name] = value


def _unbind_stores(env: dict[str, int], node: ast.AST) -> None:
    """Unbind every name ``node`` binds or deletes, at any nesting depth."""
    for inner in ast.walk(node):
        for name in _binding_names(inner):
            env.pop(name, None)


def _fold_walruses(stmt: ast.stmt, env: dict[str, int], untrackable: frozenset[str]) -> None:
    """Unbind every walrus target in ``stmt``: walruses can run conditionally, so their value
    is never folded.
    """
    for inner in _enclosing_scope_expressions(stmt):
        if type(inner) is ast.NamedExpr and type(inner.target) is ast.Name:
            env.pop(inner.target.id, None)


@singledispatch
def _fold_stmt(stmt: ast.stmt, env: dict[str, int], untrackable: frozenset[str]) -> None:
    # Any construct this folder does not model -- del, a nested
    # def or class, match, and whatever Python adds next. Unbinding what
    # it stores to is the floor that keeps the rule above true without
    # needing to enumerate the forms.
    _unbind_stores(env, stmt)


@_fold_stmt.register(ast.Import)
@_fold_stmt.register(ast.ImportFrom)
def _fold_import(
    stmt: ast.Import | ast.ImportFrom, env: dict[str, int], untrackable: frozenset[str]
) -> None:
    # An import binds alias names, not Name nodes, so the generic fallback misses it.
    for alias in stmt.names:
        if alias.name == "*":
            env.clear()
            return
        env.pop(alias.asname or alias.name.split(".")[0], None)


@_fold_stmt.register(ast.Assign)
def _fold_assign(stmt: ast.Assign, env: dict[str, int], untrackable: frozenset[str]) -> None:
    folded = _fold_int(stmt.value, env)
    for target in stmt.targets:
        if isinstance(target, ast.Name):
            _bind_local(env, untrackable, target.id, folded)
        else:
            # Tuple/list/starred/attribute/subscript target: the value
            # this folder read (if any) does not belong to any one name.
            _unbind_stores(env, target)


@_fold_stmt.register(ast.AnnAssign)
def _fold_ann_assign(stmt: ast.AnnAssign, env: dict[str, int], untrackable: frozenset[str]) -> None:
    value = _fold_int(stmt.value, env) if stmt.value is not None else None
    if isinstance(stmt.target, ast.Name):
        _bind_local(env, untrackable, stmt.target.id, value)
    else:
        _unbind_stores(env, stmt.target)


@_fold_stmt.register(ast.AugAssign)
def _fold_aug_assign(stmt: ast.AugAssign, env: dict[str, int], untrackable: frozenset[str]) -> None:
    if not isinstance(stmt.target, ast.Name):
        _unbind_stores(env, stmt.target)
        return
    name = stmt.target.id
    current = env.get(name)
    operand = _fold_int(stmt.value, env)
    if current is None or operand is None:
        _bind_local(env, untrackable, name, None)
    else:
        _bind_local(
            env,
            untrackable,
            name,
            _fold_int(
                ast.BinOp(left=ast.Constant(current), op=stmt.op, right=ast.Constant(operand)),
                env,
            ),
        )


def _merge_paths(
    env: dict[str, int], paths: list[dict[str, int]], untrackable: frozenset[str]
) -> None:
    """Replace ``env`` by each name bound to the SAME value on EVERY path; all others unbound."""
    names = set().union(*paths)
    env.clear()
    for name in names:
        live = [path[name] for path in paths if name in path]
        same = len(live) == len(paths) and len(set(live)) == 1
        _bind_local(env, untrackable, name, live[0] if same else None)


def _fold_skippable(
    body: list[ast.stmt], env: dict[str, int], untrackable: frozenset[str]
) -> list[dict[str, int]]:
    """Fold ``body`` and return the state after each prefix: where an exception may stop it."""
    states = [dict(env)]
    nested: set[str] = set()
    for stmt in body:
        if not (
            type(stmt) is ast.Assign
            or type(stmt) is ast.AnnAssign
            or type(stmt) is ast.AugAssign
            or type(stmt) is ast.Expr
        ):
            nested.update(name for inner in ast.walk(stmt) for name in _binding_names(inner))
        _fold_locals([stmt], env, untrackable)
        states.append(dict(env))
    for state in states:
        for name in nested:
            state.pop(name, None)
    env.clear()
    env.update(states[-1])
    return states


@_fold_stmt.register(ast.If)
def _fold_if(stmt: ast.If, env: dict[str, int], untrackable: frozenset[str]) -> None:
    arms = [dict(env), dict(env)]
    _fold_locals(stmt.body, arms[0], untrackable)
    _fold_locals(stmt.orelse, arms[1], untrackable)
    # Unbound in either arm means it may be unreadable at the call
    # site; the other arm's value must not stand in for it.
    _merge_paths(env, arms, untrackable)


@_fold_stmt.register(ast.Try)
def _fold_try(stmt: ast.Try, env: dict[str, int], untrackable: frozenset[str]) -> None:
    # A try body can stop after any statement, and `else` runs only when it
    # did not, so the live paths are: every prefix state through a handler
    # (whose own stores are unreliable), and the completed body plus `else`.
    completed = dict(env)
    states = _fold_skippable(stmt.body, completed, untrackable)
    paths = []
    if stmt.handlers:
        caught: dict[str, int] = {}
        _merge_paths(caught, states, untrackable)
        for handler in stmt.handlers:
            _unbind_stores(caught, handler)
        paths.append(caught)
    _fold_locals(stmt.orelse, completed, untrackable)
    paths.append(completed)
    _merge_paths(env, paths, untrackable)
    _fold_locals(stmt.finalbody, env, untrackable)


@_fold_stmt.register(ast.For)
@_fold_stmt.register(ast.AsyncFor)
def _fold_for(
    stmt: ast.For | ast.AsyncFor, env: dict[str, int], untrackable: frozenset[str]
) -> None:
    # The loop variable is rebound per iteration to something this
    # folder cannot read; a prior integer binding must not survive.
    _unbind_stores(env, stmt.target)
    _fold_loop(stmt, env, untrackable)


@_fold_stmt.register(ast.While)
def _fold_while(stmt: ast.While, env: dict[str, int], untrackable: frozenset[str]) -> None:
    _unbind_stores(env, stmt.test)
    _fold_loop(stmt, env, untrackable)


def _fold_loop(
    stmt: ast.For | ast.AsyncFor | ast.While, env: dict[str, int], untrackable: frozenset[str]
) -> None:
    # A loop body runs zero or many times, so a name it rebinds has no single value.
    for inner in stmt.body:
        _unbind_stores(env, inner)
    if not _breaks_out(stmt.body):
        _fold_locals(stmt.orelse, env, untrackable)
        return
    # `else` is skipped when the body breaks, so it is one path beside the one that does not run it.
    broke = dict(env)
    _fold_locals(stmt.orelse, env, untrackable)
    _merge_paths(env, [broke, dict(env)], untrackable)


def _breaks_out(body: list[ast.stmt]) -> bool:
    """Whether a ``break`` in ``body`` targets the enclosing loop (nested loops own theirs)."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if type(node) is ast.Break:
            return True
        if type(node) is ast.For or type(node) is ast.AsyncFor or type(node) is ast.While:
            stack.extend(node.orelse)
        elif not (
            type(node) is ast.FunctionDef
            or type(node) is ast.AsyncFunctionDef
            or type(node) is ast.ClassDef
        ):
            stack.extend(ast.iter_child_nodes(node))
    return False


@_fold_stmt.register(ast.With)
@_fold_stmt.register(ast.AsyncWith)
def _fold_with(
    stmt: ast.With | ast.AsyncWith, env: dict[str, int], untrackable: frozenset[str]
) -> None:
    for item in stmt.items:
        if item.optional_vars is not None:
            _unbind_stores(env, item.optional_vars)
    # A context manager may swallow an exception, skipping the rest of the body.
    _merge_paths(env, _fold_skippable(stmt.body, env, untrackable), untrackable)


def _fold_locals(
    stmts: list[ast.stmt], env: dict[str, int], untrackable: frozenset[str] = frozenset()
) -> None:
    """Track every integer local binding in ``stmts``, in source order.

    Rule for every construct: a name whose new value cannot be read is UNBOUND, never left stale
    (a stale value would admit a family that asks for more). The fallback unbinds every stored
    name of an unmodelled statement. ``global``/``nonlocal`` names are never bound.

    ``if`` arms merge by equality (never "deepest wins": it under-reads ``6000 - k``). Every
    prefix of a ``try``/``with`` body is a path; loop and ``try`` ``else`` are one more path; a
    name bound on only some paths is unbound; ``except`` stores are unbound. Walrus targets are
    unbound wherever they appear, before any arm runs.
    """
    for stmt in stmts:
        _fold_walruses(stmt, env, untrackable)
        _fold_stmt(stmt, env, untrackable)


def _parse_or_none(code: str) -> ast.Module | None:
    """Parse ``code``, or ``None`` when invalid; callers treat ``None`` as "check does not
    apply" (the validator reports syntax errors itself).
    """
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _fold_int(node: ast.AST, env: dict[str, int]) -> int | None:
    """Evaluate ``node`` to an int using ``env`` for names, or ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
    ):
        left = _fold_int(node.left, env)
        right = _fold_int(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            return None
        return left // right
    return None
