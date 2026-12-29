"""A per-alpha hold: while an artifact's ``.meta.json`` carries it, no score write lands."""

from __future__ import annotations

#: The ``.meta.json`` key. Its presence holds the artifact; the value says why.
WRITE_HOLD_META_FIELD = "write_hold"


class SignalWriteHeldError(RuntimeError):
    """A score write was refused because the artifact is held."""

    def __init__(self, stem: str, reason: str) -> None:
        super().__init__(f"signal writes for {stem!r} are held: {reason}")
