"""The owner's model and token budget for an LLM-scored universe filter."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from rivus.core.infra.token_usage import TokenUsage

if TYPE_CHECKING:
    from anthropic.types import Message, MessageParam


class ScoringMessages(Protocol):
    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[MessageParam],
        system: str,
        extra_body: object,
    ) -> Message: ...


class ScoringMessagesClient(Protocol):
    @property
    def messages(self) -> ScoringMessages: ...


class ScoringModel(Protocol):
    """A Messages client, the model id to send and meter, and what every request carries."""

    @property
    def client(self) -> ScoringMessagesClient: ...

    @property
    def model(self) -> str: ...

    @property
    def extra_body(self) -> dict[str, object]: ...


class ScoringTokenBudget(Protocol):
    def model_client(self, user_id: str | None) -> ScoringModel:
        """The model ``user_id``'s tier may use; ``None`` is a run with no owner."""

    def admits(self, user_id: str, model: str, now: datetime) -> bool:
        """False when ``user_id`` has no budget left for ``model``."""

    def charge(self, usage: TokenUsage) -> None:
        """Record a finished, paid-for call against its owner's budget."""
