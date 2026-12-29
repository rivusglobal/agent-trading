"""The coordination-store calls the venue rate-limit cooldown makes."""

from __future__ import annotations

from typing import Protocol


class RateLimitCooldownStore(Protocol):
    """A partition-scoped coordination backend (``PostgresBackend``)."""

    def read_coordination_item(self, key: str) -> dict[str, str | int] | None: ...

    def write_coordination_item(
        self, key: str, item: dict[str, str | int], *, expires_at: int
    ) -> None: ...
