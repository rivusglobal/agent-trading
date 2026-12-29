"""How a ``capture_failure`` boundary reads an exception."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

P = TypeVar("P")


def no_emit(_exc: BaseException) -> None:
    """The ``emit`` of a lens whose site writes nothing of its own."""
    return None


@dataclass(frozen=True)
class FailureLens(Generic[P]):
    """The only code that sees the caught exception.

    ``describe`` redacts its message into ``FailureRecord.summary``. ``project`` maps it to the
    typed ``FailureRecord.detail`` (a pure classification or record shape). ``emit`` writes it to
    the
    site's own sink (the job log on stderr) before ``otherwise`` runs. ``propagate`` names
    the defect types that surface unchanged instead of being captured. Only an ``Exception`` is
    captured unless ``capture_signals`` is set: every other ``BaseException``
    (``KeyboardInterrupt``,
    ``SystemExit``, ``CancelledError``, ``GeneratorExit``) then propagates, exactly as under
    ``except Exception``. The direct-phase envelope sets it to behave like ``except
    BaseException``. ``quiet`` drops the boundary's own ``fail_closed`` record for a site whose
    ``emit`` is its single rate-limited log line (a periodic loop).
    """

    describe: Callable[[BaseException], str]
    project: Callable[[BaseException], P]
    emit: Callable[[BaseException], None]
    propagate: tuple[type[BaseException], ...] = ()
    capture_signals: bool = False
    quiet: bool = False

    def __post_init__(self) -> None:
        if self.quiet and self.emit is no_emit:
            raise ValueError("a quiet lens needs its own emit: it would record nothing")
