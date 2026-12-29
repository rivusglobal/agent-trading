"""Which module objects submitted strategy code may reach, and how (static, before any exec).

1. every module named by an import or attribute chain is in :data:`ALLOWED_MODULES`;
2. no single-underscore attribute is read from a module (the gate refuses dunders);
3. a module-valued expression may only receive a further attribute access: never bound,
   passed, returned or stored (so 1 and 2 see every access);
4. :data:`_MODULE_GADGETS` functions are refused, and :data:`_CODE_EVAL_NAMES` /
   :data:`_TEMPLATE_NAMES` are refused on any receiver and as imports;
5. ``self._x`` / ``cls._x`` is the only single-underscore read, and they are never rebound;
6. ``.format`` / ``.format_map`` only on a string literal; no literal holds a replacement
   field reading an attribute or item.

This check is not a security boundary: run untrusted strategies only inside your own
operating-system isolation. Not covered: public attributes of run-time objects,
``Class.method(obj)``, strings built at run time that a library helper formats or runs
as a method name.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
import string
from collections.abc import Iterator
from types import ModuleType

from rivus.core.research.features.public_import_resolution import SDK_ROOT

# The modules a strategy may name. Anything else, including a submodule of an allowed root,
# is refused when an import or attribute chain reaches it.
ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "abc",
        "collections",
        "collections.abc",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "functools",
        "itertools",
        "logging",
        "math",
        "operator",
        "statistics",
        "typing",
        "numpy",
        "numpy.dtypes",
        "numpy.exceptions",
        "numpy.fft",
        "numpy.lib",
        "numpy.lib.mixins",
        "numpy.lib.scimath",
        "numpy.lib.stride_tricks",
        "numpy.linalg",
        "numpy.ma",
        "numpy.polynomial",
        "numpy.polynomial.chebyshev",
        "numpy.polynomial.hermite",
        "numpy.polynomial.hermite_e",
        "numpy.polynomial.laguerre",
        "numpy.polynomial.legendre",
        "numpy.polynomial.polynomial",
        "numpy.random",
        "numpy.typing",
        "pandas",
        "pandas.api",
        "pandas.api.extensions",
        "pandas.api.indexers",
        "pandas.api.types",
        "pandas.arrays",
        "pandas.errors",
        "pandas.tseries",
        "pandas.tseries.frequencies",
        "pandas.tseries.offsets",
        "pandas.util",
    }
)
# The roots an import statement may name: those of ALLOWED_MODULES plus the SDK. No filesystem,
# process or network module: a strategy needs none at author time.
ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {name.partition(".")[0] for name in ALLOWED_MODULES} | {SDK_ROOT}
)
# Submodules of an allowed root that read, write or dial out by configuration
# (``logging.config`` reads files and evals handler specs; ``logging.handlers`` opens files
# and sockets).
FILE_ACCESS_MODULES: frozenset[str] = frozenset({"logging.config", "logging.handlers"})

# Module-level functions of allowed modules that run code: string annotations are evaluated
# by ``get_type_hints`` (also reached through ``ForwardRef`` and ``singledispatch``
# registration), ``add_newdoc`` imports any module by name, ``test`` runs pytest with
# arbitrary arguments, ``show_versions`` writes a file.
_MODULE_GADGETS: frozenset[str] = frozenset(
    {
        "add_newdoc",
        "show_versions",
        "singledispatch",
        "singledispatchmethod",
        "test",
    }
)

# Names that evaluate a string as code, refused on any receiver and as an imported name: the
# pandas expression evaluators (``@name`` reaches the caller's names and walks attributes and
# calls) and the forward-reference evaluators (a ``ForwardRef`` comes out of any string type
# argument, ``List["..."]``, and ``get_args`` hands it back).
_CODE_EVAL_NAMES: frozenset[str] = frozenset(
    {
        "ForwardRef",
        "eval",
        "evaluate_forward_ref",
        "get_args",
        "get_type_hints",
        "query",
    }
)
_CODE_EVAL_MESSAGE = (
    "'{name}' is not allowed in strategy code (it evaluates a string as code); write the "
    "expression in Python, for example a boolean mask: df[df['a'] > 0]"
)

# Names that hand a string to a template or format engine which walks attributes and items of
# the objects it is given: ``DataFrame.style`` (a Styler, whose jinja2 environment compiles and
# runs templates) and the ``{``-style logging formatters. Refused on any receiver and as
# imported names.
_TEMPLATE_NAMES: frozenset[str] = frozenset(
    {"BufferingFormatter", "Formatter", "StrFormatStyle", "style"}
)
_TEMPLATE_MESSAGE = (
    "'{name}' is not allowed in strategy code (it runs a template or format string over "
    "objects); format values in Python, for example f'{{value:.2f}}', and log with "
    "logger.info('x=%s', value)"
)

# ``str.format`` / ``str.format_map``: allowed only on a string literal, whose replacement
# fields may not read attributes or items (``'{0.__globals__}'``, ``'{m[key]}'``).
_FORMAT_METHODS: frozenset[str] = frozenset({"format", "format_map"})
_FIELD_WALK = re.compile(r"[.\[]")

# The receiver of the enclosing method, the only object whose private attributes may be read.
_RECEIVERS: frozenset[str] = frozenset({"self", "cls"})


def _binds_receiver(scope: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> bool:
    arguments = scope.args
    params = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    params += [arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None]
    return any(param.arg in _RECEIVERS for param in params)


def _receiver_reads_in(statements: list[ast.stmt], receiver: str) -> Iterator[int]:
    """Ids of ``<receiver>.x`` nodes under ``statements`` not shadowed by a nested scope."""
    stack: list[ast.AST] = list(statements)
    while stack:
        current = stack.pop()
        if type(current) is ast.ClassDef:
            continue
        if (
            type(current) is ast.FunctionDef
            or type(current) is ast.AsyncFunctionDef
            or type(current) is ast.Lambda
        ) and (_binds_receiver(current)):
            continue
        if (
            type(current) is ast.Attribute
            and type(current.value) is ast.Name
            and current.value.id == receiver
        ):
            yield id(current)
        stack.extend(ast.iter_child_nodes(current))


def _receiver_private_reads(tree: ast.Module) -> frozenset[int]:
    """Ids of ``self._x`` / ``cls._x`` nodes whose receiver is the first parameter of a method
    defined in a class body, including uses inside nested lambdas, functions and
    comprehensions that do not bind the name again."""
    allowed: set[int] = set()
    for node in ast.walk(tree):
        if type(node) is not ast.ClassDef:
            continue
        for method in node.body:
            if not (type(method) is ast.FunctionDef or type(method) is ast.AsyncFunctionDef):
                continue
            if not method.args.args or method.args.args[0].arg not in _RECEIVERS:
                continue
            allowed.update(_receiver_reads_in(method.body, method.args.args[0].arg))
    return frozenset(allowed)


def _private_or_rebinding_error(tree: ast.Module) -> str | None:
    """Rule 5: a single-underscore attribute is read only from the method receiver, and the
    receiver names are never bound by ``except ... as``, ``match`` captures or imports."""
    allowed = _receiver_private_reads(tree)
    for node in ast.walk(tree):
        if type(node) is ast.Attribute:
            attr = node.attr
            if attr.startswith("_") and not attr.startswith("__") and id(node) not in allowed:
                return (
                    f"private attribute '{attr}' of '{ast.unparse(node.value)}' is not allowed "
                    "in strategy code; private attributes may be read only on self/cls in a "
                    "method (use the object's public API; for a namedtuple, build a new tuple "
                    "instead of _replace/_asdict, or use a dataclass with dataclasses.replace)"
                )
        elif (
            type(node) is ast.ExceptHandler
            or type(node) is ast.MatchAs
            or type(node) is ast.MatchStar
        ):
            if type(node.name) is str and node.name in _RECEIVERS:
                return f"'{node.name}' may not be rebound in strategy code"
        elif type(node) is ast.alias:
            if (node.asname or node.name) in _RECEIVERS:
                return f"'{node.asname or node.name}' may not be rebound in strategy code"
    return None


def _refused_name_message(name: str) -> str | None:
    """Rule 4: the message for a name refused on any receiver, else ``None``."""
    if name in _CODE_EVAL_NAMES:
        return _CODE_EVAL_MESSAGE.format(name=name)
    if name in _TEMPLATE_NAMES:
        return _TEMPLATE_MESSAGE.format(name=name)
    return None


def refused_attribute_error(name: str) -> str | None:
    """The refusal for an attribute read that has no ``ast.Attribute`` node (``match`` keyword
    patterns): rules 4 and 6."""
    if name in _FORMAT_METHODS:
        return f"'{name}' may not be read through a match pattern; use an f-string"
    return _refused_name_message(name)


def _walking_field(text: str) -> str | None:
    """The first replacement field of format string ``text`` (nested specs included) that reads
    an attribute or item, else ``None``. Fields before a malformed part are checked too:
    ``str.format`` evaluates them before it fails."""
    try:
        for _literal, field, spec, _conversion in string.Formatter().parse(text):
            if field is None:
                continue
            if _FIELD_WALK.search(field):
                return field
            nested = _walking_field(spec or "")
            if nested is not None:
                return nested
    except ValueError:
        return None
    return None


def _format_string_error(tree: ast.Module) -> str | None:
    """Rule 6: ``.format`` / ``.format_map`` only on a string literal, and no string literal
    (docstrings aside) holds a replacement field that reads an attribute or item."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if type(node) is ast.Expr and type(node.value) is ast.Constant:
            docstrings.add(id(node.value))
    for node in ast.walk(tree):
        if type(node) is ast.Attribute and node.attr in _FORMAT_METHODS:
            if type(node.value) is ast.Constant and type(node.value.value) is str:
                continue
            return (
                f"'{ast.unparse(node.value)}.{node.attr}' is not allowed in strategy code: "
                f"'.{node.attr}' is allowed only on a string literal; write an f-string, for "
                "example f'{value:.2f}', or 'literal {:.2f}'.format(value)"
            )
        if type(node) is ast.Constant and type(node.value) is str and id(node) not in docstrings:
            field = _walking_field(node.value)
            if field is not None:
                return (
                    f"format field '{{{field}}}' reads an attribute or item inside a string, "
                    "which is not allowed in strategy code; read it in Python and pass the "
                    "value, for example f'{obj.price:.2f}' or '{:.2f}'.format(obj.price)"
                )
    return None


class _RefusedError(Exception):
    """The reason a reference is refused (internal to this module)."""


def _check_module_name(name: str) -> None:
    if name not in ALLOWED_MODULES:
        raise _RefusedError(
            f"module '{name}' is not allowed in strategy code; import only the modules a "
            f"strategy needs ({', '.join(sorted(ALLOWED_MODULES))})"
        )


def _refuse_unlisted_submodule(owner: ModuleType, name: str) -> None:
    """Refuse ``owner.name`` when it is a submodule outside ALLOWED_MODULES, BEFORE ``getattr``:
    a package's module ``__getattr__`` (numpy) imports the submodule it is asked for. ``find_spec``
    imports only the parent, which is already an allowed module."""
    if not name.isidentifier():
        raise _RefusedError(f"'{name}' is not a valid attribute name in strategy code")
    spec = owner.__spec__
    if spec is None:
        raise _RefusedError(f"module '{owner.__name__}' has no import spec; it cannot be checked")
    dotted = f"{owner.__name__}.{name}"
    if dotted in ALLOWED_MODULES or spec.submodule_search_locations is None:
        return
    if importlib.util.find_spec(dotted) is not None:
        _check_module_name(dotted)


def _lookup(owner: object, name: str) -> object:
    """``owner.name`` checked by rules 1, 2 and 4; raises :class:`_RefusedError`."""
    refused = _refused_name_message(name)
    if refused is not None:
        raise _RefusedError(refused)
    if inspect.ismodule(owner):
        module_name = owner.__name__
        if name.startswith("_"):
            raise _RefusedError(
                f"private attribute '{name}' of module '{module_name}' is not allowed in "
                "strategy code; use the module's public API"
            )
        if name in _MODULE_GADGETS:
            raise _RefusedError(
                f"'{module_name}.{name}' is not allowed in strategy code (it evaluates "
                "strings as code or imports and runs code by name)"
            )
        _refuse_unlisted_submodule(owner, name)
        try:
            value = getattr(owner, name)
        except AttributeError as exc:
            raise _RefusedError(f"module '{module_name}' has no attribute '{name}'") from exc
    else:
        value = getattr(owner, name)
    if inspect.ismodule(value):
        _check_module_name(value.__name__)
    return value


def _import_module(name: str) -> ModuleType:
    _check_module_name(name)
    return importlib.import_module(name)


def _import_bindings(tree: ast.Module, first_party_modules: frozenset[str]) -> dict[str, object]:
    """Name -> real object for every import in the source (any scope). A name two imports bind
    to different objects is refused: the checks below resolve each name to one object."""
    env: dict[str, object] = {}
    for name, value in _import_pairs(tree, first_party_modules):
        if name in env and env[name] is not value:
            raise _RefusedError(f"'{name}' is imported twice as different objects; use two names")
        env[name] = value
    return env


def _import_pairs(
    tree: ast.Module, first_party_modules: frozenset[str]
) -> list[tuple[str, object]]:
    pairs: list[tuple[str, object]] = []
    for node in ast.walk(tree):
        if type(node) is ast.Import:
            for alias in node.names:
                parts = alias.name.split(".")
                modules = [
                    _import_module(".".join(parts[:depth])) for depth in range(1, len(parts) + 1)
                ]
                bound = modules[-1] if alias.asname else modules[0]
                pairs.append((alias.asname or parts[0], bound))
        elif type(node) is ast.ImportFrom and type(node.module) is str:
            module_name = node.module
            if module_name in first_party_modules:
                # Only the modules the import gate accepts names from (the caller passes
                # that closed set); any other first-party name falls to _import_module,
                # which refuses it because it is not in ALLOWED_MODULES.
                source = importlib.import_module(module_name)
            else:
                source = _import_module(module_name)
            pairs += [(a.asname or a.name, _lookup(source, a.name)) for a in node.names]
    return pairs


def _resolve(node: ast.expr, env: dict[str, object], modules: set[int]) -> object | None:
    """The real object a Name/Attribute chain rooted at an import names, else ``None``. Records
    in ``modules`` the id of every node whose value is a module."""
    if type(node) is ast.Name and type(node.ctx) is ast.Load and node.id in env:
        value = env[node.id]
    elif type(node) is ast.Attribute:
        owner = _resolve(node.value, env, modules)
        if owner is None:
            return None
        try:
            value = _lookup(owner, node.attr)
        except AttributeError:
            # Not a module attribute (those raise _RefusedError): resolved at run time.
            return None
    else:
        return None
    if inspect.ismodule(value):
        modules.add(id(node))
    return value


def module_reach_error(tree: ast.Module, first_party_modules: frozenset[str]) -> str | None:
    """The first violation of the module-reach rule (see the module docstring), else ``None``.
    ``first_party_modules`` is the closed set of first-party modules a strategy may import from;
    no first-party module outside it is ever imported here."""
    modules: set[int] = set()
    try:
        env = _import_bindings(tree, first_party_modules)
        for node in ast.walk(tree):
            if type(node) is ast.Attribute and _refused_name_message(node.attr) is not None:
                return _refused_name_message(node.attr)
            if type(node) is ast.Name or type(node) is ast.Attribute:
                _resolve(node, env, modules)
    except _RefusedError as exc:
        return str(exc)
    statement_error = _private_or_rebinding_error(tree) or _format_string_error(tree)
    if statement_error is not None:
        return statement_error
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            if id(child) not in modules:
                continue
            if type(parent) is ast.Attribute and parent.value is child:
                continue
            return (
                f"'{ast.unparse(child)}' is a module; strategy code may only access attributes "
                f"of it ('{ast.unparse(child)}.<name>'), never bind, pass or return it"
            )
    return None
