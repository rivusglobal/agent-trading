"""Literal ``grid`` arguments of bar-reading calls in user-authored Python source."""

from __future__ import annotations

import ast

# ``get_raw_bar_field[_or_empty](instrument_id, name, grid=DEFAULT_GRID, window=None)``: ``grid``
# is the third positional parameter.
_BAR_READ_CALLS = frozenset({"get_raw_bar_field", "get_raw_bar_field_or_empty"})
_GRID_POSITION = 2


def bar_grid_literals_in_source(source_code: str) -> tuple[tuple[int, str], ...]:
    """``(line, grid)`` for every bar read whose ``grid`` is a string literal, in source order.

    Counted: ``ctx.get_raw_bar_field_or_empty(i, "close", grid="1m")`` and the positional
    spelling ``(i, "close", "1m")``. A computed grid (a variable, ``self.grid``, an f-string) is
    not a literal and is left to the run-time ``UnservedBarGridError``.
    """
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source_code)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _BAR_READ_CALLS
        ):
            continue
        grid_args = [kw.value for kw in node.keywords if kw.arg == "grid"]
        if len(node.args) > _GRID_POSITION:
            grid_args.append(node.args[_GRID_POSITION])
        found.extend(
            (arg.lineno, arg.value)
            for arg in grid_args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        )
    return tuple(sorted(found))
