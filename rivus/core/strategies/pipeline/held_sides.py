"""The names a book already holds long and short."""

from __future__ import annotations

from typing import NamedTuple


class HeldSides(NamedTuple):
    long: frozenset[str]
    short: frozenset[str]
