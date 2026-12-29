"""Optional explicit runtime state persistence contract for strategies and stateful helpers.

Strategies or helper objects that implement both methods control their own restart state
explicitly; strategies that omit them still have their mutated instance attributes persisted
automatically by ``StrategyStateTracker``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.infra.wire_adapter import JsonMapping


@runtime_checkable
class RuntimeStatePersisting(Protocol):
    """Explicit save/restore contract for strategy or helper runtime memory across restarts."""

    def export_runtime_state(self) -> JsonMapping:
        """Return mutable runtime state to persist across paper/live restarts."""
        ...

    def restore_runtime_state(self, state: JsonMapping) -> None:
        """Restore state returned earlier by :meth:`export_runtime_state`."""
        ...
