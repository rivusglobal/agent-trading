"""Model token usage value type."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    user_id: str
    model: str
    operation_id: str
    input_tokens: int
    output_tokens: int
    timestamp: float
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def billable_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_creation_tokens
        )
