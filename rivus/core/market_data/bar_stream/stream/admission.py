"""What the launching (credentialed) worker knows about whether its engine's streams will
be produced.

Parent-side only; the child never reaches an implementation. One per engine, from the
engine row and config, never from anything the child sent.
"""

from __future__ import annotations

from typing import Protocol


class StreamAdmission(Protocol):
    def reconciled(self) -> bool:
        """True once a reconcile pass that started after this engine registered has run, so
        ``refusal`` reflects a decision about this engine. False until then (and while the engine
        is not registered yet)."""
        ...

    def refusal(self) -> str | None:
        """The recorded reason when any stream of THIS engine was excluded, else None. Only
        meaningful after ``reconciled`` returned True."""
        ...

    def silent_feeds(self) -> tuple[str, ...]:
        """The engine's feeds that have no live producer now (heartbeat missing or stale)."""
        ...

    def withdraw(self) -> None:
        """Deregister this engine: its streams no longer need producing."""
        ...
