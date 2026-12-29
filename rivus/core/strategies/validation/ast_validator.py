"""Static AST validation for user-submitted StrategyBase code.

* Alpha ``compute()`` is a bare function body that needs no imports, so the
  alpha validator bans ALL imports. A ``StrategyBase`` subclass legitimately
  needs a small set of stdlib, numpy, pandas and SDK imports: only the roots in
  :data:`~rivus.core.strategies.validation.module_reach.ALLOWED_IMPORT_ROOTS` are
  allowed. ``rivus_sdk`` is the only first-party root, and only
  ``from rivus_sdk import <name>`` binds from it.
* Dangerous builtins (``eval``, ``exec``, ``open``, ``__import__``,
  ``compile``, ``breakpoint``, ``getattr``/``setattr``/``delattr`` on arbitrary
  names, etc.) are banned exactly as in the alpha validator.
* Dunder attribute access (``obj.__globals__``, ``obj.__subclasses__``, ...) is
  banned — the classic sandbox-escape vector.
This check is not a security boundary: run untrusted strategies only inside your own
operating-system isolation.

Runs at submit time BEFORE the interface validator ever ``exec``s the source.
"""

from __future__ import annotations

import ast
import functools
import symtable
from typing import Final

from rivus.core.research.features.public_import_resolution import SDK_ROOT
from rivus.core.strategies.validation.module_reach import (
    ALLOWED_IMPORT_ROOTS,
    FILE_ACCESS_MODULES,
    module_reach_error,
    refused_attribute_error,
)

# Framework-internal IC evaluation modules. Their classes take parameter objects that
# change shape with the framework (a call shape user source may use needs a
# submission-side check), and a strategy never measures IC itself: they are denied by
# module name, as a second line behind the first-party import rule. Matched on every import path
# segment, every ``from X import name`` and every attribute reference, so aliasing the import
# (``import rivus.core.research.features as f; f.alpha_ic_runner``) cannot evade it.
_INTERNAL_IC_MODULES: frozenset[str] = frozenset(
    {
        "alpha_ic_runner",
        "alpha_eval_routing",
        "field_ic_evaluator",
        "alpha_eval_inputs",
        "alpha_eval_plan",
        "alpha_eval_roots",
        "alpha_ic_horizon_summary",
        "alpha_ic_loaded_bars",
        "alpha_ic_replay_outcome",
        "alpha_ic_run_facts",
        "field_ic_frame",
        "field_ic_measurement",
    }
)

# Builtins that give arbitrary code execution, filesystem access, or attribute
# reflection. Mirrors ``rivus.application.infra.sandbox.ast_validator._BANNED_CALLS`` with the
# strategy-relevant additions (``input``, ``globals``, ``locals``).
_BANNED_CALLS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "__import__",
        "compile",
        "breakpoint",
        "input",
        "memoryview",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "dir",
    }
)

# File / URL / connection I/O reachable through the allowlisted ``pandas`` /
# ``numpy`` imports — deserialization-RCE (unpickling attacker bytes runs
# arbitrary ``__reduce__`` code), network egress (``read_csv``/``read_json``/
# ``read_html`` with a URL), or SSRF (``read_sql*`` with an arbitrary connection
# string) vectors. These are attribute CALLS, not bare builtins, so the builtin
# ban misses them.
#
# Denylisting pandas' ~19 ``read_*`` / ``to_*`` I/O methods one at a time is
# structurally whack-a-mole. Instead we ban by SHAPE, so the guarantee does not
# depend on hand-enumerating pandas' full I/O surface every release:
#
# * ANY ``read_*`` call — every pandas ``read_*`` is an I/O reader; there is no
#   legitimate non-I/O ``read_*`` method a strategy needs. Matched by prefix.
# * The I/O-SERIALIZING ``to_*`` calls (:data:`_BANNED_IO_TO_METHODS`) — a curated
#   set because ``to_*`` also covers PURE conversions (``to_numpy``, ``to_dict``,
#   ``to_list``, ``to_frame``, ``to_records``) that a strategy legitimately uses
#   and must not be blocked. Only the file/URL/DB serializers are banned.
# * A fixed set of other I/O attribute names (:data:`_BANNED_IO_ATTRS`) that do
#   not carry the ``read_``/``to_`` prefix — numpy ``load``/``save``/``fromfile``/
#   ``tofile`` and pandas ``HDFStore``/``ExcelWriter``.
#
# All three are matched by attribute name regardless of receiver: a StrategyBase
# subclass gets its market data from the framework DataManager, never by loading
# files/URLs/DBs itself, and matching by name (not by ``pd.``/``np.`` receiver)
# cannot be evaded by aliasing the import.
_READ_IO_PREFIX: str = "read_"

_BANNED_IO_TO_METHODS: frozenset[str] = frozenset(
    {
        "to_pickle",
        "to_csv",
        "to_hdf",
        "to_parquet",
        "to_feather",
        "to_excel",
        "to_json",
        "to_sql",
        "to_stata",
        "to_orc",
        "to_xml",
        "to_html",
        "to_latex",
        "to_markdown",
        "to_string",
        "to_gbq",
        "to_clipboard",
    }
)

# Non-prefixed file/URL I/O attribute names — pandas ``HDFStore``/``ExcelWriter``
# plus numpy's file/URL primitives. numpy's readers/writers do NOT follow the
# ``read_*``/``to_*`` naming, so they are enumerated here: ``load``/``save``/
# ``savez``/``savez_compressed``/``savetxt``/``fromfile``/``tofile`` (file I/O),
# ``memmap``/``open_memmap`` (arbitrary local-file mapping), ``dump`` (pickles an array to
# a path), and ``genfromtxt``/``loadtxt``/
# ``fromregex`` (accept a URL — network egress). The structural guard test
# ``test_numpy_file_url_surface_covered`` enumerates numpy's actual file/URL
# surface so a future numpy release cannot reopen this the same way.
_BANNED_IO_ATTRS: frozenset[str] = frozenset(
    {
        # pandas
        "HDFStore",
        "ExcelWriter",
        "ExcelFile",
        # matplotlib through pandas: any figure it returns can ``savefig`` to a path
        "plot",
        "hist",
        "boxplot",
        "savefig",
        # numpy file I/O
        "load",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "fromfile",
        "tofile",
        "dump",
        # numpy arbitrary-file mapping
        "memmap",
        "open_memmap",
        # numpy URL-accepting text readers
        "genfromtxt",
        "loadtxt",
        "fromregex",
    }
)


# pandas ``apply``/``agg``/``transform`` call the method a string names. A file writer's name is
# refused wherever it is written; a name assembled at run time is not seen.
_BANNED_STRINGS: frozenset[str] = _BANNED_IO_TO_METHODS | {"__getattr__", "__getattribute__"}
# Also ordinary column names, so refused only where one of those methods reads a function. The
# numpy names are what pandas runs when the object has no such method.
_BANNED_EVALUATORS: frozenset[str] = frozenset({"eval", "query"})
# Plotting names a strategy may also give its own method, field or attribute (``self.hist``).
_OWNABLE_NAMES: frozenset[str] = frozenset({"plot", "hist", "boxplot"})
# A bare ``dump(x)`` can be the source's own function. ``self.dump`` cannot be trusted the same
# way: an inherited array or figure method writes a file there.
_OWNABLE_BARE_NAMES: frozenset[str] = _OWNABLE_NAMES | {"dump", "savefig"}
_BANNED_DISPATCH_STRINGS: frozenset[str] = _BANNED_EVALUATORS | {
    *_OWNABLE_NAMES,
    "load",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "memmap",
    "fromregex",
}
# Defining the first turns any object into a file path for numpy; the second lets numpy's loader
# run what a file-like object holds.
_BANNED_WORDS: tuple[str, ...] = ("__fspath__", "allow_pickle")
_DISPATCH_METHODS: frozenset[str] = frozenset({"apply", "agg", "aggregate", "transform"})
_NAMED_AGG_METHODS: frozenset[str] = frozenset({"agg", "aggregate"})


@functools.singledispatch
def _literal_items(value: ast.expr) -> list[ast.expr]:
    """The elements of a list, tuple or set display, or the values of a dict one."""
    return []


@_literal_items.register(ast.List)
@_literal_items.register(ast.Tuple)
@_literal_items.register(ast.Set)
def _sequence_items(value: ast.List | ast.Tuple | ast.Set) -> list[ast.expr]:
    return value.elts


@_literal_items.register(ast.Dict)
def _dict_items(value: ast.Dict) -> list[ast.expr]:
    return value.values


@functools.singledispatch
def _named_aggregation(value: ast.expr) -> ast.expr:
    """The function of ``out=("column", func)`` / ``out=NamedAgg("column", func)``."""
    return value


@_named_aggregation.register(ast.Call)
def _call_aggregation(value: ast.Call) -> ast.expr:
    named = [kw.value for kw in value.keywords if kw.arg == "aggfunc"]
    if named:
        return named[0]
    return value.args[1] if len(value.args) == 2 else value


@_named_aggregation.register(ast.Tuple)
def _tuple_aggregation(value: ast.Tuple) -> ast.expr:
    return value.elts[1] if len(value.elts) == 2 else value


def _function_arguments(call: ast.Call, method: str) -> list[ast.expr]:
    """The expressions a dispatching pandas method reads as the function to run."""
    found = list(call.args[:1])
    for keyword in call.keywords:
        if keyword.arg in ("func", "arg"):
            found.append(keyword.value)
        elif method in _NAMED_AGG_METHODS:
            found.append(_named_aggregation(keyword.value))
    return found


@functools.singledispatch
def _name_of(node: ast.AST) -> str | None:
    return None


@_name_of.register(ast.Name)
def _name_id(node: ast.Name) -> str:
    return node.id


@functools.singledispatch
def _attribute_name(node: ast.AST) -> str | None:
    return None


@_attribute_name.register(ast.Attribute)
def _attribute_attr(node: ast.Attribute) -> str:
    return node.attr


@functools.singledispatch
def _constant_value(node: ast.AST) -> object:
    return None


@_constant_value.register(ast.Constant)
def _literal_value(node: ast.Constant) -> object:
    return node.value


@functools.singledispatch
def _self_attribute(node: ast.AST) -> str | None:
    """``name`` of a ``self.name`` / ``cls.name`` node."""
    return None


@_self_attribute.register(ast.Attribute)
def _attribute_of_self(node: ast.Attribute) -> str | None:
    return node.attr if _name_of(node.value) in _STORE_ROOTS else None


@functools.singledispatch
def _is_store(context: ast.expr_context) -> bool:
    return False


@_is_store.register(ast.Store)
def _store_context(context: ast.Store) -> bool:
    return True


@functools.singledispatch
def _method_name(statement: ast.AST) -> list[str]:
    return []


@_method_name.register(ast.FunctionDef)
@_method_name.register(ast.AsyncFunctionDef)
def _function_name(statement: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [statement.name]


@functools.singledispatch
def _field_names(statement: ast.AST) -> list[str | None]:
    """The plain names a class body statement assigns or annotates."""
    return []


@_field_names.register(ast.AnnAssign)
def _annotated_field(statement: ast.AnnAssign) -> list[str | None]:
    return [_name_of(statement.target)]


@_field_names.register(ast.Assign)
def _assigned_fields(statement: ast.Assign) -> list[str | None]:
    return [_name_of(target) for target in statement.targets]


class _StrategyNames(ast.NodeVisitor):
    """What the source calls and which names it defines. Fed every node from ``ast.walk``
    instead of recursing, so deeply nested source cannot overflow the stack.
    """

    def __init__(self, tree: ast.AST, method_attributes: frozenset[int]) -> None:
        self._method_attributes = method_attributes
        self._calls: list[ast.Call] = []
        # ids of ``self.transform``-style nodes naming a method the enclosing class defines
        self._own_methods: set[int] = set()
        self._owned: set[str | None] = set()
        self._local: set[str] = set()
        self._bare_reads: list[ast.Name] = []
        self._self_reads: list[ast.Attribute] = []
        for node in ast.walk(tree):
            self.visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        pass

    def visit_Call(self, node: ast.Call) -> None:
        self._calls.append(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        methods: set[str | None] = {n for s in node.body for n in _method_name(s)}
        self._owned |= methods
        self._owned.update(n for s in node.body for n in _field_names(s))
        self._own_methods.update(id(n) for n in ast.walk(node) if _self_attribute(n) in methods)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._local.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._local.add(node.name)

    def visit_arg(self, node: ast.arg) -> None:
        self._local.add(node.arg)

    def visit_Name(self, node: ast.Name) -> None:
        if _is_store(node.ctx):
            self._local.add(node.id)
        elif node.id in _OWNABLE_BARE_NAMES:
            self._bare_reads.append(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        direct = _name_of(node.value) is not None  # ``self.hist``, not ``self.frame.hist``
        if direct and id(node) in self._method_attributes and node.attr in _OWNABLE_NAMES:
            self._self_reads.append(node)
            if _is_store(node.ctx):
                self._owned.add(node.attr)

    def own_name_reads(self) -> frozenset[int]:
        """Ids of the nodes reading a name the strategy defines itself: ``self.hist`` when a
        class body has ``hist`` or the source stores ``self.hist``, and a bare ``hist`` when the
        source defines a function, variable or parameter of that name.
        """
        return frozenset(
            {id(node) for node in self._self_reads if node.attr in self._owned}
            | {id(node) for node in self._bare_reads if node.id in self._local}
        )

    def dispatch_string_error(self) -> str | None:
        """A banned method name written directly as the function of ``apply``/``agg``/
        ``transform``, in their ``args=``, or as ``aggfunc``, also inside literal lists and
        dicts. A name held in a variable is not followed.
        """
        pending: list[ast.expr] = []
        for call in self._calls:
            pending += [kw.value for kw in call.keywords if kw.arg == "aggfunc"]
            method = _attribute_name(call.func)
            if method in _DISPATCH_METHODS and id(call.func) not in self._own_methods:
                pending += _function_arguments(call, method)
                pending += [kw.value for kw in call.keywords if kw.arg == "args"]
        while pending:
            value = pending.pop()
            pending += _literal_items(value)
            word = _constant_value(value)
            if word in _BANNED_DISPATCH_STRINGS:
                return (
                    f"the string '{word}' is not allowed as the function of "
                    "apply/agg/transform (pandas runs what it names); pass a lambda"
                )
        return None


def _restricted_word_error(node: ast.AST) -> str | None:
    """A file writer's name as a string, or any use of a banned word."""
    word = _constant_value(node)
    if word in _BANNED_STRINGS:
        return f"the string '{word}' is not allowed in strategy code (file access by name)"
    for _, value in ast.iter_fields(node):
        if value in _BANNED_WORDS:
            return f"'{value}' is not allowed in strategy code (opens a route to file access)"
    return None


def _is_banned_io_name(name: str | None) -> bool:
    """Return True if ``name`` is a banned file/URL/DB I/O method/attribute name."""
    if name is None:
        return False
    return (
        name.startswith(_READ_IO_PREFIX)
        or name in _BANNED_IO_TO_METHODS
        or name in _BANNED_IO_ATTRS
    )


def _io_call_error(name: str | None) -> str | None:
    """Return an error if ``name`` is a banned I/O method shape, else None.

    Any reference is banned, not only a call, so aliasing cannot evade it.
    """
    if not _is_banned_io_name(name):
        return None
    return (
        f"'{name}' is not allowed in strategy code "
        "(file/URL/DB I/O or deserialization gadget — a strategy gets its data "
        "from the framework DataManager, not by loading files, URLs, or databases)"
    )


# Statement nodes that are never valid in a submitted strategy body.
_BANNED_STMT_NODES = (ast.Global, ast.Nonlocal)

# ``operator`` helpers that read or call an attribute chosen by a runtime string
# (``attrgetter('__di' + 'ct__')(module)``), reaching any attribute without writing one in source.
# ``itemgetter`` stays allowed: it only indexes.
_BANNED_REFLECTION_NAMES: frozenset[str] = frozenset({"attrgetter", "methodcaller"})


def _reflection_message(name: str) -> str:
    return f"'{name}' is not allowed in strategy code (attribute lookup by runtime string)"


# Names through which an allowed module hands back a process-level escape: re-exported stdlib
# modules (``logging.os``, ``typing.sys``, ``from <framework module> import os``), frame and
# traceback introspection, raw file objects, library loaders. Banned as an attribute and as an
# imported name. ``logging.config`` and ``logging.handlers`` are refused outright as imports.
# This check is not a security boundary: run untrusted strategies only inside your own
# operating-system isolation. The allowlisted libraries are too large to enumerate.
_BANNED_ESCAPE_NAMES: frozenset[str] = frozenset(
    {
        "os", "sys", "subprocess", "io", "builtins", "importlib", "ctypes", "ctypeslib", "posix",
        "nt", "shutil", "socket", "pickle", "multiprocessing", "pathlib", "gc", "inspect",
        "FileIO", "f_locals", "f_globals", "f_builtins", "f_back", "f_code", "_getframe",
        "currentframe", "tb_frame", "tb_next", "gi_frame", "gi_code", "cr_frame", "ag_frame",
        "FileHandler", "WatchedFileHandler", "RotatingFileHandler", "TimedRotatingFileHandler",
        "SocketHandler", "DatagramHandler", "SysLogHandler", "HTTPHandler", "SMTPHandler",
        "basicConfig", "BaseRotatingHandler", "StreamHandler", "MemoryHandler", "QueueListener",
        "QueueHandler", "BufferingHandler", "NullHandler", "dictConfig", "fileConfig", "listen",
    }
)  # fmt: skip


def _escape_message(name: str) -> str:
    return f"'{name}' is not allowed in strategy code (process, frame or file-object access)"


# Upper bound on submitted source size. A full StrategyBase subclass is larger
# than an alpha compute() body (which the alpha validator caps at 8_000 bytes),
# so this ceiling is generous while still bounding the AST-walk cost.
_MAX_CODE_BYTES: int = 200_000


# What the generic import errors list, and where they send a refused framework import.
_STATED_ROOTS = sorted(ALLOWED_IMPORT_ROOTS)
_SDK_HINT: Final[str] = f"framework names are imported with `from {SDK_ROOT} import <name>`"


# The names ``rivus_sdk`` exports, written out: it is ring ``entry``, so reading its
# ``__all__`` by name hid an application-to-entry edge that cannot be written as a real import.
# Drift from the package's ``__all__`` is a red test.
SDK_NAMES: Final[frozenset[str]] = frozenset(
    {
        "AlphaCandidate",
        "AlphaContext",
        "AlphaDefinition",
        "AlphaFamily",
        "AlphaResult",
        "AlphaScores",
        "AlphaScoring",
        "AlphaSignalMap",
        "Bar",
        "CombinationMethod",
        "CombinedAlphaFamily",
        "ConstructedBookStrategy",
        "ContractTerms",
        "CrossSectionalStrategy",
        "DataContext",
        "FIELD_CLOSE",
        "FIELD_HIGH",
        "FIELD_LOW",
        "FIELD_OPEN",
        "FIELD_VOLUME",
        "FREQUENCY_DELTAS",
        "FamilyContextKind",
        "FieldCoverageError",
        "FieldFormulaAlphaFamily",
        "FormulaAlphaFamily",
        "Frequency",
        "IdentityForecaster",
        "InstrumentMeta",
        "ML_SCORE_FEATURE_NAME",
        "MLModelAlphaFamily",
        "MLScoreBookStrategy",
        "MarketContext",
        "MarketDataContext",
        "OptimizationResult",
        "OptimizationStatus",
        "OptimizedBookProblem",
        "OrderType",
        "OwnerSegment",
        "PendingOrderInfo",
        "PendingOrderView",
        "Portfolio",
        "Position",
        "PredictionContractSpec",
        "RebalanceCadence",
        "ScoreSign",
        "Side",
        "Signal",
        "SignalOrderType",
        "SignalType",
        "StalePriceExitTracker",
        "Strategy",
        "StrategyBase",
        "StrategyEvaluationDiagnostics",
        "TargetResult",
        "TopNConstructor",
        "TradingIntent",
        "UnknownFieldError",
        "VALID_FREQUENCIES",
        "WalletPositionSnapshotRow",
        "bars_to_arrays",
        "direction_window_start",
        "notional_to_target_weight",
        "score_z",
        "solve_optimized_book",
    }
)

# The first-party modules submitted code may import from; the module-reach check imports
# no other first-party module.
_REACH_FIRST_PARTY_MODULES: Final[frozenset[str]] = frozenset({SDK_ROOT})


def _first_party_import_error(node: ast.Import | ast.ImportFrom) -> str | None:
    """Reject any ``rivus_sdk`` import other than ``from rivus_sdk import <name>`` for a name it
    exports. A package or module can never be bound, so no attribute walk reaches an unlisted
    framework module."""
    if type(node) is not ast.ImportFrom:
        for alias in node.names:
            if alias.name.split(".")[0] == SDK_ROOT:
                return (
                    f"import of '{alias.name}' is not allowed in strategy code; "
                    f"use `from {SDK_ROOT} import <name>`"
                )
        return None
    module = node.module or ""
    if module.split(".")[0] != SDK_ROOT:
        return None
    allowed = SDK_NAMES if module == SDK_ROOT else frozenset()
    refused = [alias.name for alias in node.names if alias.name not in allowed]
    if not refused:
        return None
    exported = [name for name in refused if name in SDK_NAMES]
    if len(exported) == len(refused):
        hint = f"use `from {SDK_ROOT} import {', '.join(exported)}`"
    else:
        hint = f"{SDK_ROOT} does not export {', '.join(n for n in refused if n not in SDK_NAMES)}"
    return f"import of {', '.join(refused)} from '{module}' is not allowed in strategy code; {hint}"


def _import_root_error(node: ast.Import | ast.ImportFrom) -> str | None:
    """Return an error if ``node`` imports a root outside the allowlist, else None."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name in FILE_ACCESS_MODULES:
                return _escape_message(alias.name)
            root = alias.name.split(".")[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                return (
                    f"import of '{alias.name}' is not allowed in strategy code "
                    f"(only {_STATED_ROOTS} may be imported; {_SDK_HINT})"
                )
        return _first_party_import_error(node)
    # ImportFrom: ``from X import ...``. A relative import (level > 0) has no
    # module root under the allowlist and is rejected outright.
    if node.level and node.level > 0:
        return "relative imports are not allowed in strategy code"
    module = node.module or ""
    if module in FILE_ACCESS_MODULES:
        return _escape_message(module)
    if module == "logging":
        for alias in node.names:
            if f"logging.{alias.name}" in FILE_ACCESS_MODULES:
                return _escape_message(f"logging.{alias.name}")
    root = module.split(".")[0]
    if root not in ALLOWED_IMPORT_ROOTS:
        return (
            f"import from '{module}' is not allowed in strategy code "
            f"(only {_STATED_ROOTS} may be imported; {_SDK_HINT})"
        )
    return _first_party_import_error(node)


def import_allowlist_error(tree: ast.AST) -> str | None:
    """The first import anywhere in ``tree`` outside the user-code allowlist, else None."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            error = _import_root_error(node)
            if error is not None:
                return error
    return None


def _internal_ic_module_error(node: ast.AST) -> str | None:
    """Return an error if ``node`` names a framework-internal IC module (see
    :data:`_INTERNAL_IC_MODULES`) via import, attribute or bare name, else None."""
    if type(node) is ast.Name:
        names = [node.id]
    elif type(node) is ast.Attribute:
        names = [node.attr]
    elif type(node) is ast.Import:
        names = [part for alias in node.names for part in alias.name.split(".")]
    elif type(node) is ast.ImportFrom:
        names = (node.module or "").split(".") + [alias.name for alias in node.names]
    else:
        return None
    for name in names:
        if name in _INTERNAL_IC_MODULES:
            return f"'{name}' is framework-internal and not allowed in strategy code"
    return None


_COMBINED_FAMILY_CLASS = "CombinedAlphaFamily"
# ``CombinedAlphaFamily(alpha_ids, owner, ...)``: ``owner`` is the second positional field.
_COMBINED_FAMILY_OWNER_POSITION = 2


def combined_family_calls_missing_owner(tree: ast.AST) -> list[ast.Call]:
    """Return ``CombinedAlphaFamily(...)`` calls that omit the required ``owner``.

    Matches the bare name, any ``from ... import CombinedAlphaFamily as X`` alias, and
    ``module.CombinedAlphaFamily`` attribute calls. A call that splats ``*args`` /
    ``**kwargs`` is not flagged (the argument list is not statically knowable). Sorted by
    source position.
    """
    names = {_COMBINED_FAMILY_CLASS}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == _COMBINED_FAMILY_CLASS
            )
    missing: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            matched = func.id in names
        else:
            matched = isinstance(func, ast.Attribute) and func.attr == _COMBINED_FAMILY_CLASS
        if not matched:
            continue
        splat = any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        )
        has_owner = len(node.args) >= _COMBINED_FAMILY_OWNER_POSITION or any(
            kw.arg == "owner" for kw in node.keywords
        )
        if not (splat or has_owner):
            missing.append(node)
    return sorted(missing, key=lambda c: (c.lineno, c.col_offset))


# Roots whose attributes a strategy may assign: the instance or class under construction.
_STORE_ROOTS: frozenset[str] = frozenset({"self", "cls"})
_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _attribute_root(node: ast.expr) -> ast.expr:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node


def _method_self_attributes(tree: ast.AST) -> frozenset[int]:
    """Ids of the ``Attribute`` nodes rooted in the first parameter (``self``/``cls``) of a
    method defined directly in a class body, excluding nested functions, lambdas and classes
    (their own ``self`` is a different binding)."""
    allowed: set[int] = set()
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for fn in cls.body:
            if not (isinstance(fn, _FUNCTION_NODES) and fn.args.args):
                continue
            receiver = fn.args.args[0].arg
            if receiver not in _STORE_ROOTS:
                continue
            stack: list[ast.AST] = list(fn.body)
            while stack:
                node = stack.pop()
                if isinstance(node, (*_FUNCTION_NODES, ast.Lambda, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Attribute):
                    root = _attribute_root(node)
                    if isinstance(root, ast.Name) and root.id == receiver:
                        allowed.add(id(node))
                stack.extend(ast.iter_child_nodes(node))
    return frozenset(allowed)


def _stores_outside_self(node: ast.Attribute, method_attributes: frozenset[int]) -> bool:
    """True for a store/delete (``x.a = v``, ``x.a += v``, ``del x.a``, ``for x.a in ...``) that
    is not on the receiver of the enclosing method. A name-based check on imported modules is
    defeated by aliasing (``m = mod``), parameters and loop/with/tuple targets, so the rule is
    closed instead: only the object under construction is writable, which keeps a framework module
    attribute (platform ceiling, engine admission) from being rebound by name."""
    return isinstance(node.ctx, (ast.Store, ast.Del)) and id(node) not in method_attributes


def _unbound_banned_builtin(code: str) -> str | None:
    """The first banned builtin name that is REFERENCED without a local binding, else None.

    The call-site check misses ``f = setattr; f(m, 'X', 1)``, ``map(setattr, ...)`` and
    ``functools.partial(setattr, ...)``, where the builtin is a value. A name bound in the
    enclosing function or class (a bar's ``open`` price, a parameter) is that binding, not the
    builtin, and the symbol table says which is which. A module-level binding does not count:
    module globals fall through to builtins until the assignment runs."""
    try:
        stack = [symtable.symtable(code, "<strategy>", "exec")]
    except SyntaxError as exc:
        return f"invalid scoping at line {exc.lineno or 1}: {exc.msg}"
    while stack:
        table = stack.pop()
        stack.extend(table.get_children())
        for symbol in table.get_symbols():
            name = symbol.get_name()
            if name not in _BANNED_CALLS or not symbol.is_referenced():
                continue
            if table.get_type() != "module" and (symbol.is_local() or symbol.is_free()):
                continue
            return name
    return None


def _import_node_error(node: ast.Import | ast.ImportFrom) -> str | None:
    error = _import_root_error(node)
    if error is not None:
        return error
    if isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name in _BANNED_REFLECTION_NAMES:
                return _reflection_message(alias.name)
            if alias.name in _BANNED_ESCAPE_NAMES:
                return _escape_message(alias.name)
            io_error = _io_call_error(alias.name)
            if io_error is not None:
                return io_error
    return None


def _name_node_error(node: ast.Name) -> str | None:
    if node.id in _BANNED_REFLECTION_NAMES:
        return _reflection_message(node.id)
    if isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in _STORE_ROOTS:
        return f"'{node.id}' may not be reassigned in strategy code"
    return None


def _attribute_node_error(node: ast.Attribute, method_attributes: frozenset[int]) -> str | None:
    if _stores_outside_self(node, method_attributes):
        return (
            f"assigning to attribute '{node.attr}' of an object other than self/cls is not "
            "allowed in strategy code (framework modules and classes are read-only)"
        )
    if node.attr in _BANNED_REFLECTION_NAMES:
        return _reflection_message(node.attr)
    if node.attr in _BANNED_ESCAPE_NAMES:
        return _escape_message(node.attr)
    if node.attr.startswith("__"):
        return f"dunder attribute access ('{node.attr}') is not allowed in strategy code"
    # Ban banned-I/O attribute ACCESS, not just calls: ``reader =
    # pd.read_csv`` then ``reader(...)`` would otherwise slip past a
    # Call-only check (the alias is a bare Name at the call site). Every
    # ``pd.read_csv`` / ``np.load`` reference is caught here regardless of
    # whether it is immediately called.
    return _io_call_error(node.attr)


@functools.singledispatch
def _match_class_error(node: ast.AST) -> str | None:
    return None


@_match_class_error.register(ast.MatchClass)
def _class_pattern_error(node: ast.MatchClass) -> str | None:
    # A positional sub-pattern reads whatever ``__match_args__`` names, and a dataclass,
    # ``namedtuple`` or ``type()`` call writes that without it appearing in the source.
    if node.patterns:
        return (
            "positional class patterns are not allowed in strategy code; match by keyword, "
            "for example 'case Point(x=0)' or 'case str() as name'"
        )
    for attr in node.kwd_attrs:
        if attr.startswith("_"):
            return f"match pattern may not read the private or dunder attribute '{attr}'"
        if attr in _BANNED_REFLECTION_NAMES:
            return _reflection_message(attr)
        if attr in _BANNED_ESCAPE_NAMES:
            return _escape_message(attr)
        error = _io_call_error(attr) or refused_attribute_error(attr)
        if error is not None:
            return error
    return None


def _call_node_error(node: ast.Call) -> str | None:
    func = node.func
    name = None
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    if name in _BANNED_CALLS:
        return f"call to '{name}' is not allowed in strategy code"
    # Defense in depth: also catch a banned I/O name invoked as a bare
    # Name (``read_csv(...)`` after a — separately banned — direct import).
    return _io_call_error(name)


def _node_error(
    node: ast.AST, method_attributes: frozenset[int], own_reads: frozenset[int]
) -> str | None:
    """First rejection reason for one AST node, or ``None`` when the node is allowed."""
    internal_error = _internal_ic_module_error(node) or _restricted_word_error(node)
    if internal_error is not None:
        return internal_error
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _import_node_error(node)
    if isinstance(node, ast.Name):
        return _name_node_error(node)
    if isinstance(node, _BANNED_STMT_NODES):
        keyword = "global" if isinstance(node, ast.Global) else "nonlocal"
        return f"'{keyword}' statements are not allowed in strategy code"
    if isinstance(node, ast.Attribute):
        if id(node) in own_reads:
            return None
        return _attribute_node_error(node, method_attributes)
    if isinstance(node, ast.Call) and id(node.func) not in own_reads:
        return _call_node_error(node)
    return _match_class_error(node)


def validate_strategy_ast(code: str) -> str | None:
    """Statically validate user-submitted strategy source.

    Rejects: over-size source; syntax errors; imports of any root outside
    :data:`ALLOWED_IMPORT_ROOTS`; relative imports; ``global``/``nonlocal``
    statements; calls to dangerous builtins (:data:`_BANNED_CALLS`); file / URL /
    DB I/O and deserialization reachable through allowlisted libraries — every
    ``read_*``, the I/O-serializing ``to_*`` set, and the fixed I/O attribute set
    (see :func:`_is_banned_io_name`, e.g. ``pandas.read_csv``, ``numpy.load``,
    ``numpy.memmap``), banned on ANY reference (call OR bare attribute access, so
    ``reader = pd.read_csv`` aliasing cannot evade it), also as an imported name, a
    ``match`` pattern keyword or a method-name string written as the function of
    apply/agg/transform; positional
    class patterns; dunder
    attribute
    access (``obj.__globals__`` and friends); attribute assignment/deletion on anything but
    the ``self``/``cls`` receiver of the enclosing method; a module outside the allowed set, a
    private module attribute or a module used as a value (:mod:`strategy_module_reach`); and ANY
    unshadowed reference to a banned builtin, not just a call.
    Parses only, so it is safe on untrusted input.
    """
    if len(code.encode(errors="surrogatepass")) > _MAX_CODE_BYTES:
        return f"strategy code too long (max {_MAX_CODE_BYTES} bytes)"

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"syntax error at line {exc.lineno or 1}: {exc.msg}"
    except (MemoryError, RecursionError, ValueError):
        # CPython's parser overflows its stack (or rejects NUL bytes) on hostile nesting.
        return "strategy code is too deeply nested (or malformed) to parse"

    method_attributes = _method_self_attributes(tree)
    names = _StrategyNames(tree, method_attributes)
    own_reads = names.own_name_reads()
    for node in ast.walk(tree):
        node_error = _node_error(node, method_attributes, own_reads)
        if node_error is not None:
            return node_error
    dispatch_error = names.dispatch_string_error()
    if dispatch_error is not None:
        return dispatch_error
    reach_error = module_reach_error(tree, _REACH_FIRST_PARTY_MODULES)
    if reach_error is not None:
        return reach_error
    banned = _unbound_banned_builtin(code)
    if banned is not None:
        return f"'{banned}' is not allowed in strategy code (banned builtin referenced as a value)"
    ownerless = combined_family_calls_missing_owner(tree)
    if ownerless:
        return (
            f"CombinedAlphaFamily(...) at line {ownerless[0].lineno} is missing required "
            "'owner'; add owner=OwnerSegment.from_user_id(<your user id>) and "
            "'from rivus_sdk import OwnerSegment'"
        )
    return None
