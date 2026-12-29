"""Small value types and enums of ``rivus.core.strategies.pipeline.inline``."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class InlineAlphaSource:
    """A hash-verified pool alpha source plus what the parent derived from it statically.

    ``lookback_bars`` and ``required_fields`` come from static reading, never from importing the
    source.
    """

    alpha_id: str
    class_name: str
    code: str
    code_hash: str
    lookback_bars: int
    required_fields: tuple[str, ...]


@dataclass(frozen=True)
class InlineAlphaTiming:
    alpha_id: str
    bars: int
    total_seconds: float
    max_seconds: float

    def with_bar(self, seconds: float) -> InlineAlphaTiming:
        return replace(
            self,
            bars=self.bars + 1,
            total_seconds=self.total_seconds + seconds,
            max_seconds=max(self.max_seconds, seconds),
        )

    def to_row(self) -> dict[str, str | int | float]:
        """The run-summary row (a persisted summary boundary)."""
        return {
            "alpha_id": self.alpha_id,
            "bars": self.bars,
            "total_seconds": self.total_seconds,
            "max_seconds": self.max_seconds,
            "mean_seconds": self.total_seconds / self.bars,
        }
