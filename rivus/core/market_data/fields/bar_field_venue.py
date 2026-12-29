"""Per-venue availability of built-in bar fields (``BAR_FIELD_PARITY_VENUE_PREFIXES``)."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

from rivus.core.market_data.fields.bar_field_unavailable_for_venue_error import (
    BarFieldUnavailableForVenueError,
)
from rivus.core.market_data.fields.constant import (
    _BAR_FIELD_PARITY_VENUE_REGISTRY,
    BAR_FIELD_PARITY_VENUE_PREFIXES,
)


def register_bar_field_parity_venues(
    field_name: str, venue_prefixes: tuple[str, ...] | frozenset[str]
) -> None:
    """Register additional venue prefixes whose persisted bars carry ``field_name`` natively."""
    if field_name not in BAR_FIELD_PARITY_VENUE_PREFIXES:
        raise ValueError(f"Unknown venue-restricted bar field: {field_name!r}")
    _BAR_FIELD_PARITY_VENUE_REGISTRY.register(field_name, venue_prefixes)


def unregister_bar_field_parity_venues(
    field_name: str, venue_prefixes: tuple[str, ...] | frozenset[str]
) -> None:
    """Remove previously registered extension venue prefixes for ``field_name``."""
    _BAR_FIELD_PARITY_VENUE_REGISTRY.unregister(field_name, venue_prefixes)


def bar_field_available_on_instrument(field_name: str, instrument_id: str) -> bool:
    """True when ``field_name`` is unrestricted or ``instrument_id`` is on a parity venue.

    A restricted field with no parity venue at all is available nowhere.
    """
    prefixes = BAR_FIELD_PARITY_VENUE_PREFIXES.get(field_name)
    if prefixes is None:
        return True
    prefix, separator, _ = instrument_id.partition(":")
    return bool(separator) and prefix in prefixes


def require_bar_field_available(field_name: str, instrument_ids: Iterable[str]) -> None:
    """Raise ``BarFieldUnavailableForVenueError`` naming every instrument that cannot serve it.

    A restricted field with no parity venue raises whatever ``instrument_ids`` holds, an empty
    universe included: there is no universe-dependent exemption.
    """
    blocked = tuple(
        i for i in instrument_ids if not bar_field_available_on_instrument(field_name, i)
    )
    no_parity_venue = (
        field_name in BAR_FIELD_PARITY_VENUE_PREFIXES
        and not (BAR_FIELD_PARITY_VENUE_PREFIXES[field_name])
    )
    if blocked or no_parity_venue:
        raise BarFieldUnavailableForVenueError(field_name, blocked)


# Calls whose string argument names a field (``ctx.get_field(i, "trade_count")``, ``getattr``).
_FIELD_ACCESS_CALLS = frozenset(
    {
        "get_field",
        "get_raw_field",
        "get_raw_bar_field",
        "get_raw_bar_field_or_empty",
        "read_aligned",
        "read_raw_bars",
        "field",
        "getattr",
    }
)
# Receivers whose attributes are the author's own state, not a bar.
_OWN_STATE_RECEIVERS = frozenset({"self", "cls"})


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _field_tokens(name: str) -> re.Pattern[str]:
    return re.compile(rf"\${name}\b|\bfield\(\s*['\"]{name}['\"]\s*\)")


def _restricted_name(value: object, restricted: list[str]) -> tuple[str, ...]:
    """``value`` as a restricted field name (an optional ``$`` prefix allowed), else ``()``."""
    if isinstance(value, str) and value.strip().removeprefix("$") in restricted:
        return (value.strip().removeprefix("$"),)
    return ()


def _restricted_constants(nodes: list[ast.expr], restricted: list[str]) -> tuple[str, ...]:
    return tuple(
        name
        for node in nodes
        if isinstance(node, ast.Constant)
        for name in _restricted_name(node.value, restricted)
    )


def _restricted_names_read_by(node: ast.AST, restricted: list[str]) -> tuple[str, ...]:
    """The restricted field names ``node`` itself reads (children are visited by the caller)."""
    if isinstance(node, ast.Attribute) and node.attr in restricted:
        own = isinstance(node.value, ast.Name) and node.value.id in _OWN_STATE_RECEIVERS
        return () if own else (node.attr,)
    if isinstance(node, ast.Call) and _call_name(node) in _FIELD_ACCESS_CALLS:
        return _restricted_constants([*node.args, *(kw.value for kw in node.keywords)], restricted)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return _restricted_name(node.slice.value, restricted)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return _restricted_constants(node.elts, restricted)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return tuple(n for n in restricted if _field_tokens(n).search(node.value))
    return ()


def venue_restricted_fields_in_source(source_code: str) -> tuple[str, ...]:
    """Venue-restricted built-in fields READ by user-authored Python source or a formula.

    Counted: an attribute read or write of the field on a receiver other than ``self``/``cls``
    (``bar.trade_count``); a string constant naming it as an argument of a field-access call
    (``ctx.get_field(i, "trade_count")``, ``getattr(bar, "trade_count")``), as a subscript
    index (``bar.__dict__["trade_count"]``, ``row["trade_count"]``), as an element of a
    list/tuple/set display, or as the value of a module-level assignment (a field-name
    constant); and a formula token (``$trade_count`` / ``field('trade_count')``) inside any
    string, which is how a generated formula wrapper carries its expression. Not counted:
    comments, docstring prose, a local variable or dict key sharing the name, a
    ``self.trade_count`` counter, or a string passed to a non-field call. A computed name
    (``getattr(bar, "trade_" + "count")``) is left to the runtime guard in ``FieldStore``.
    Text that is not Python (``tsmean($trade_count, 6)``) is matched on its ``$name`` tokens.
    """
    restricted = sorted(BAR_FIELD_PARITY_VENUE_PREFIXES)
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return tuple(n for n in restricted if _field_tokens(n).search(source_code))
    read: set[str] = set()
    for node in ast.walk(tree):
        read.update(_restricted_names_read_by(node, restricted))
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(
            statement.value, ast.Constant
        ):
            read.update(_restricted_name(statement.value.value, restricted))
    return tuple(n for n in restricted if n in read)
