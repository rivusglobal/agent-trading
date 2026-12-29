"""Errors of ``rivus.core.contracts``."""

from __future__ import annotations


class CandidateContractViolationError(ValueError):
    """Candidate-authored output violated a framework contract gate.

    Subclasses :class:`ValueError` so existing ``except ValueError`` handlers and
    ``pytest.raises(ValueError)`` keep working. Distinct from plain
    ``ValueError`` raised by infrastructure fail-loud paths.
    """


class CandidateContractTypeError(CandidateContractViolationError, TypeError):
    """Candidate-authored output has the wrong type for a framework contract.

    Also a :class:`TypeError`, so handlers and tests that expect one keep working.
    """


class RunnerError(RuntimeError):
    """Raised when the runner encounters a fatal configuration or setup error."""
