"""The venue contract and the registry a run finds venues through (design: private-library-return).

A venue is ONE object, :class:`VenueAdapter`, that hands out the framework contracts a run needs
from it: a live feed (``MarketDataClient``), bar history (``BarFetchSource``), order execution
(``ExchangeAdapter``) and fee schedules (``FeeRateSource``). The app implements it once per venue
under ``rivus/adapters/<name>/``; the framework never names a venue.

What a venue can do is declared in ``capabilities``. A run asks the registry
(:meth:`VenueRegistry.supports`) instead of testing a venue name. Every lookup names the
capability the caller is about to use, and the registry refuses a venue that does not declare it
(:class:`VenueCapabilityError`), so no venue member is reached without its capability.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Optional, Protocol

from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import MarketDataClient
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.live.execution_engine import ExchangeAdapter


class VenueCapability(StrEnum):
    """One thing a venue can do; the engine asks for these, never for a venue name."""

    LIVE_FEED = "live_feed"
    BAR_HISTORY = "bar_history"
    EXECUTION = "execution"
    FEE_SCHEDULE = "fee_schedule"
    OWNER_ACCOUNT_EXECUTION = "owner_account_execution"


class UnknownVenueError(LookupError):
    """No registered venue serves this instrument prefix or exchange label."""


class VenueCapabilityError(LookupError):
    """The venue does not declare the capability a caller asked it for."""

    def __init__(self, venue: str, capability: VenueCapability) -> None:
        super().__init__(f"venue {venue!r} does not support {capability.value!r}")
        self.venue = venue
        self.capability = capability


class OwnerAccountExecution(ExchangeAdapter, Protocol):
    """An order adapter bound to the engine owner's single broker account, which also gates
    each order on the owner's authorization and seeds the engine from the account's holdings."""

    @property
    def order_admission(self) -> OrderAdmissionGate: ...

    def reconcile_at_startup(self, engine: TradingEngine) -> None: ...


class VenueAdapter(Protocol):
    """One venue behind one contract. The registry only hands a venue out for a capability it
    declares, so a member whose capability is absent is never called through it."""

    @property
    def name(self) -> str:
        """The ``RivusConfig.exchange`` label this venue serves (stored config value)."""
        ...

    @property
    def instrument_prefixes(self) -> frozenset[str]:
        """The ``<prefix>:`` heads of the instrument ids this venue serves."""
        ...

    @property
    def capabilities(self) -> frozenset[VenueCapability]: ...

    def live_feed(
        self,
        on_reconnect: Optional[Callable[[], None]],
        credentials: Optional[Mapping[str, str]] = None,
    ) -> MarketDataClient:
        """A new streaming / REST market-data client (``LIVE_FEED``).

        ``credentials`` is supplied for venue-routed live/confirm bots when the feed endpoint
        depends on the owner's stored broker connection (for example OKX account region); ``None``
        uses public market data.
        """
        ...

    def bar_history(self, client: MarketDataClient) -> BarFetchSource:
        """Historical bars read through ``client``, a client from :meth:`live_feed`
        (``BAR_HISTORY``)."""
        ...

    def execution(
        self, credentials: Mapping[str, str], http_client: object | None
    ) -> ExchangeAdapter:
        """A live order adapter built from the engine owner's ``credentials`` (``EXECUTION``)."""
        ...

    def owner_account_execution(
        self,
        *,
        user_id: str,
        instrument_ids: list[str],
        declared_account_id: Optional[str],
    ) -> OwnerAccountExecution:
        """The adapter for the one account ``user_id`` has connected at the broker
        (``OWNER_ACCOUNT_EXECUTION``); ``declared_account_id`` is the account the launch named, or
        ``None`` for a row that predates venue declarations."""
        ...

    def fee_rates(self) -> FeeRateSource:
        """Per-instrument fee schedules published by the venue (``FEE_SCHEDULE``)."""
        ...


@dataclass(frozen=True)
class VenueRegistry:
    """The venues one run may reach, keyed by instrument prefix and by exchange label.

    Built by the entry point and passed into the run (no module-level registry): a missing venue
    raises ``UnknownVenueError``, and two venues may not claim one prefix or label.
    """

    venues: tuple[VenueAdapter, ...]

    def __post_init__(self) -> None:
        names = [venue.name for venue in self.venues]
        prefixes = [prefix for venue in self.venues for prefix in venue.instrument_prefixes]
        for kind, keys in (("exchange label", names), ("instrument prefix", prefixes)):
            duplicates = sorted({key for key in keys if keys.count(key) > 1})
            if duplicates:
                raise ValueError(f"venue registry: {kind} claimed twice: {duplicates}")

    def for_instrument(self, instrument_id: str, capability: VenueCapability) -> VenueAdapter:
        """The venue serving ``instrument_id``'s prefix (text before the first ``:``), for
        ``capability``."""
        return self._declaring(self._serving(instrument_id), capability)

    def serves(self, exchange: str) -> bool:
        """Whether a registered venue answers to the ``RivusConfig.exchange`` label ``exchange``."""
        return any(venue.name == exchange for venue in self.venues)

    def named(self, exchange: str, capability: VenueCapability) -> VenueAdapter:
        """The venue answering to the ``RivusConfig.exchange`` label ``exchange``, for
        ``capability``."""
        for venue in self.venues:
            if venue.name == exchange:
                return self._declaring(venue, capability)
        raise UnknownVenueError(
            f"no registered venue for exchange {exchange!r} "
            f"(registered: {sorted(v.name for v in self.venues)})"
        )

    def supports(self, instrument_id: str, capability: VenueCapability) -> bool:
        """Whether the venue serving ``instrument_id`` declares ``capability``."""
        return capability in self._serving(instrument_id).capabilities

    def _serving(self, instrument_id: str) -> VenueAdapter:
        prefix, separator, _ = instrument_id.partition(":")
        if separator:
            for venue in self.venues:
                if prefix in venue.instrument_prefixes:
                    return venue
        registered = sorted(p for v in self.venues for p in v.instrument_prefixes)
        raise UnknownVenueError(
            f"no registered venue serves instrument {instrument_id!r} "
            f"(registered prefixes: {registered})"
        )

    @staticmethod
    def _declaring(venue: VenueAdapter, capability: VenueCapability) -> VenueAdapter:
        """``venue`` if it declares ``capability``; the one place that refuses one that does not."""
        if capability not in venue.capabilities:
            raise VenueCapabilityError(venue.name, capability)
        return venue
