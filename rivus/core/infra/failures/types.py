"""Small value types and enums of ``rivus.core.infra.failures``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from rivus.core.infra.failures.errors import CapturedCauseError


@dataclass(frozen=True)
class FailClosedFailure:
    """The failed attempt, reduced to what is safe to carry: a stable site id and the exception
    TYPE NAME. Never the message, never ``__cause__``: either can embed a DSN, SAS or venue
    secret."""

    site: str  # stable id, e.g. "dag_strategy.survivorship_finding"
    error_type: str  # type(exc).__name__ only


@dataclass(frozen=True)
class CapturedFailure:
    """A failed call reduced to what is safe to carry: a stable site id, the exception TYPE
    NAME and the innermost traceback frame.

    ``frame`` is ``"<file>:<line> <function>"`` ("" when the exception has no traceback). Never
    the exception message, never ``__cause__``: either can embed a DSN, SAS, request URL or venue
    secret.
    """

    site: str
    error_type: str
    frame: str

    def as_cause(self) -> CapturedCauseError:
        """A stand-in for ``raise X from <the failure>``: carries only type and frame, so the
        chain never holds the live exception (and its message, traceback or ``__cause__``)."""
        return CapturedCauseError(self.error_type, self.frame)


T = TypeVar("T")


@dataclass(frozen=True)
class Attempted(Generic[T]):
    """Exactly one of ``value`` (the call returned, possibly ``None``) or ``failure``.

    Branch on ``failure is None`` (or :meth:`ok`), never on ``value``: a call that returns
    ``None`` is a success.
    """

    value: T | None
    failure: CapturedFailure | None

    def unwrap(self) -> T:
        """The call's value; raises when the call failed (branch on ``failure`` first)."""
        if self.failure is not None:
            raise ValueError(f"{self.failure.site} failed: {self.failure.error_type}")
        return cast(T, self.value)

    def ok(self) -> bool:
        return self.failure is None


P = TypeVar("P")


@dataclass(frozen=True)
class FailureRecord(Generic[P]):
    """What a ``capture_failure`` boundary hands its ``otherwise`` callback instead of the
    exception.
    ``summary`` is the message after redaction; ``detail`` a pure typed projection of the exception.
    """

    site: str
    error_type: str
    summary: str
    detail: P
