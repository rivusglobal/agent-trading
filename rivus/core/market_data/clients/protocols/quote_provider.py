"""QuoteProvider Protocol — live quote access."""

from typing import Protocol, runtime_checkable

from rivus.core.market_data.clients.models.types import Quote


@runtime_checkable
class QuoteProvider(Protocol):
    """Protocol for latest-quote providers."""

    def get_latest_quote(self, instrument_id: str) -> Quote:
        """Return the latest top-of-book quote for ``instrument_id``."""
        ...

    @property
    def provider_name(self) -> str:
        """Provider slug."""
        ...
