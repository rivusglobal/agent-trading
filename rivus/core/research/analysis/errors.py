"""Errors of ``rivus.core.research.analysis``."""

from __future__ import annotations


class DiagnosticInputError(ValueError):
    """Typed so the report writer can mark one block failed without catching every ``ValueError``.

    Raised only for input a run's data can produce. Invariant violations of a builder's own
    dataclasses stay plain ``ValueError`` (a bug), and propagate.
    """


class SignalMetaMalformedError(ValueError):
    """The stored signal meta body is not a JSON object."""


class FormulaNotCheckableError(ValueError):
    """A stored formula does not run on random numbers, so nothing is known about its faults."""
