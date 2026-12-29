"""Outcome of one ``resync_ashare_daily_history`` run (SO-13 skip-loudly accounting)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AShareResyncResult:
    """Shards written per resynced instrument, plus every instrument skipped and why.

    ``locked`` names instruments another process held the backfill claim for: not a failure, the
    holder is doing the same work.
    """

    written: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    locked: tuple[str, ...] = ()

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)


class AShareResyncFailedError(RuntimeError):
    """Every requested instrument failed: nothing usable remains, so the run fails loud.

    ``examples`` must already be escaped.
    """

    def __init__(self, skipped_count: int, examples: str) -> None:
        self.skipped_count = skipped_count
        super().__init__(
            f"resync_ashare_daily_history: all {skipped_count} instruments failed; e.g. {examples}"
        )
