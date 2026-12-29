"""VenueResolver — series -> instance resolution for the trade-intent outbox.

Resolution never does a fresh venue network lookup.
Implementations are registered by ``instrument_id`` market prefix (text before the first ``:``).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Mapping, Protocol

from rivus.core.contracts.trade_intent import VenueExecutionSpec


class VenueResolver(Protocol):
    """Resolves one ``instrument_id`` to its ``VenueExecutionSpec``.

    ``signed_quantity`` carries the intent's sign (positive buy): a rotating-window resolver picks
    the Up or Down token with it; ``StaticVenueResolver`` ignores it.
    """

    def resolve(self, instrument_id: str, signed_quantity: Decimal) -> VenueExecutionSpec: ...


class StaticVenueResolver:
    """Looks up ``instrument_id -> VenueExecutionSpec`` from a pre-built map."""

    def __init__(self, specs: Mapping[str, VenueExecutionSpec]) -> None:
        self._specs: dict[str, VenueExecutionSpec] = dict(specs)

    def resolve(self, instrument_id: str, signed_quantity: Decimal) -> VenueExecutionSpec:
        try:
            return self._specs[instrument_id]
        except KeyError:
            raise KeyError(
                f"No VenueExecutionSpec registered for instrument_id={instrument_id!r}"
            ) from None

    def __len__(self) -> int:
        return len(self._specs)


class VenueResolverRegistry:
    """Dispatches :meth:`resolve` to the resolver registered for an
    ``instrument_id``'s market prefix (the segment before the first ``:``).

    Raises ``ValueError`` for an unregistered prefix — fail loud, no implicit
    default venue.
    """

    def __init__(self) -> None:
        self._by_prefix: dict[str, VenueResolver] = {}

    def register(self, prefix: str, resolver: VenueResolver) -> None:
        self._by_prefix[prefix] = resolver

    def resolve(self, instrument_id: str, signed_quantity: Decimal) -> VenueExecutionSpec:
        prefix = instrument_id.split(":", 1)[0]
        resolver = self._by_prefix.get(prefix)
        if resolver is None:
            raise ValueError(
                f"No VenueResolver registered for market prefix {prefix!r} "
                f"(instrument_id={instrument_id!r})"
            )
        return resolver.resolve(instrument_id, signed_quantity)
