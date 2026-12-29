"""Crash-safe write ordering for tiered artifact caches: companion deletes, companion
writes, payload, commit marker last.

The marker is a separate sidecar written only by :func:`apply_write_plan`, so a crash
leaves either a miss or a marker over correct data.
"""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.storage.base import StorageBackend

# One canonical commit-marker suffix for every source -- not a per-source
# choice, so a reader never has to know which convention a given source used.
COMMIT_MARKER_SUFFIX = ".committed"


def commit_marker_key(payload_key: str) -> str:
    """The sidecar key whose presence means ``payload_key`` is durably committed."""
    return f"{payload_key}{COMMIT_MARKER_SUFFIX}"


@dataclass(frozen=True)
class CacheWritePlan:
    """One adapter-supplied write; :func:`apply_write_plan` fixes the apply order (deletes,
    companions, payload, marker) regardless of field order.
    """

    companion_deletes: tuple[str, ...]
    companion_writes: tuple[tuple[str, bytes], ...]
    payload_key: str
    payload_bytes: bytes


def apply_write_plan(storage: StorageBackend, plan: CacheWritePlan) -> None:
    """Apply ``plan`` to ``storage`` in the universal crash-safe order."""
    for key in plan.companion_deletes:
        storage.delete(key)
    for key, data in plan.companion_writes:
        storage.write_bytes(key, data)
    storage.write_bytes(plan.payload_key, plan.payload_bytes)
    storage.write_bytes(commit_marker_key(plan.payload_key), b"1")


def read_committed_bytes(storage: StorageBackend, payload_key: str) -> bytes | None:
    """Read ``payload_key`` iff its commit marker is present, else ``None``
    (a miss) -- never trusts a payload whose commit marker is absent, which
    would mean a write in progress or a crash mid-write."""
    if not storage.exists(commit_marker_key(payload_key)):
        return None
    try:
        return storage.read_bytes(payload_key)
    except FileNotFoundError:
        return None
