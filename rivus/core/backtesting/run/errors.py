"""Errors of ``rivus.core.backtesting.run``."""

from __future__ import annotations


class BacktestCheckpointInvalidError(ValueError):
    """The stored checkpoint payload has the wrong type or schema for the field being restored.

    Stored data failing a type or schema check, not a caller bug. It stays a ``ValueError`` so
    every existing ``except ValueError`` around checkpoint restore and every stored failure class
    mapped through ``ErrorClass`` keeps seeing the same owner-facing class.
    """
