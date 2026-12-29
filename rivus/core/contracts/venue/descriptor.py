"""Venue descriptors and the registry the framework reads them from (private-library-return).

Read with :func:`require_venue_descriptors` at call time, never at import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property

from rivus.core.contracts.confirm_types import ConfirmVenueSpec
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.instrument_convention import InstrumentConvention, InstrumentHeadFamily
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.live_execution_venue import (
    EXCHANGE_ADAPTER,
    ExecutionPathResolver,
    LiveExecutionVenue,
)
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueRoute
from rivus.core.market_data.fetch.request_bucket import RequestBucket, RequestBucketPolicy
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.trading.types import CapabilityName


class UnknownVenueIdError(LookupError):
    """The text names no registered venue, or no registered venue serves the instrument prefix."""


class UnknownFeedIdError(ValueError):
    """The text names no feed a registered venue publishes."""


class UnknownIntentVenueError(ValueError):
    """The text names no venue a trade intent can be routed to."""


@dataclass(frozen=True)
class PredictionMarketTraits:
    """What the framework may ask of a prediction-market venue.

    ``intent_venue``: a trade intent can be routed to it. ``resolutions_ingested``: the process
    has an ingest path for its contract resolutions. ``settles_generic_events_at_payout``: a
    generic event contract settles at its stored venue payout whatever its date.
    ``probability_priced``: its live route quotes binary YES prices on ``(0, 1)``.
    ``thin_flat_bar_min_volume``: the thin flat bar threshold a backtest on its exchange applies
    when the config declares none (``0`` is off). ``wallet_positions_venue``: the wallet positions
    a run follows are positions on it, and their resolutions are read from its store.
    """

    intent_venue: bool
    resolutions_ingested: bool
    settles_generic_events_at_payout: bool
    probability_priced: bool
    thin_flat_bar_min_volume: Decimal
    wallet_positions_venue: bool


@dataclass(frozen=True)
class SourceFeedSpec:
    """A FieldStore ingestion source registered as a backtest delay feed.

    ``client``: canonical FieldStore ingestion client key (e.g. ``"espn_nba_pbp_features"``).
    ``feed_id``: feed identifier accepted in ``RivusConfig.feed_delay_seconds``.
    ``field_names``: field names owned by ``client`` whose staged series respect ``feed_id`` delay.
    ``unlagged_event_time``: when ``True``, stored timestamps reflect raw event wallclock with
    no lag baked in, so omitting ``feed_id`` marks the run's ``feed_delay_basis`` unmodelled.
    """

    client: str
    feed_id: FeedId
    field_names: frozenset[str]
    unlagged_event_time: bool = False


@dataclass(frozen=True)
class VenueDescriptor:
    """One venue's identity and what the framework may ask about it.

    Identity and routing:

    - ``instrument_prefixes``: ``<prefix>:`` heads the venue serves (empty if data-only).
    - ``credential_exchanges``: ``exchange`` labels that can carry its order flow, so need its
      credentials forwarded into an engine (deliberately wider than routing).
    - ``market_data_exchange``: the id is a valid ``reference_exchange`` (crypto market data).
    - ``tick_folded_feed``: the live feed is trade ticks folded into bars by the shard producer.
    - ``live_route``: mapping to the legacy ``exchange`` spelling and runtime path; ``None`` if a
      user cannot declare it for a live engine.
    - ``us_equity_paper_exchange``: exchange for a paper engine of only US-equity ids.
    - ``config_launch_refusal``: refusal text for a valid config ``exchange`` no launch path serves.
    - ``prediction_market``: its offering as a prediction venue (``None`` otherwise).
    - ``execution_resolver``: claims a config's live execution path (``None``: no own path).
    - ``confirm_spec``: what the confirm path needs when confirm-eligible.
    - ``credential_owner``: who holds order-signing credentials (``None``: takes no orders).
    - ``request_buckets``: outbound buckets the venue paces and retries by.
    - ``supports_short``: whether the venue supports opening short positions (``False`` for
      long-only equity, spot-only and data-only venues; ``True`` for perp and binary venues).

    Per-prefix facts (subsets of, or deliberately different from, ``instrument_prefixes``):
    ``bar_fetch_prefixes`` (source-backed bar fetcher), ``spot_instrument_prefixes``,
    ``continuous_calendar_prefixes`` (always open), ``funded_perp_prefixes`` (settled funding),
    ``funding_unloaded_prefixes`` (perps with no funding loader), ``series_prefixes`` (carry the
    venue in bar series identity; ``series_family``, ``None`` when empty),
    ``binary_settlement_prefixes`` (settle 0 or 1, so a short's worst loss per share is
    ``1 - price``), ``contract_unit_prefixes`` (volumes/sizes may be contract counts, not base
    units; ``contract_size_symbols`` are the coins whose contract size is measured),
    ``native_instrument_types`` ((prefix, venue type) pairs), ``shared_coin_prefixes`` (one bot may
    trade several pairs of one coin; a start over coins that no book explains is refused).

    Symbol grammar: ``crypto_venue_slugs`` classify a symbol as crypto (includes bare venue
    slugs, unlike ``instrument_prefixes``); ``concatenated_feedcode_slugs`` use ``BASEQUOTE``
    without a dash, split on ``feedcode_quote_suffixes`` in the listed order;
    ``default_instrument_slug`` is the head for a venue-less symbol.

    Other: ``closure_kind_feeds`` ((closure object kind, feed): the feed whose publication delay
    the parent bakes into that staged object). ``source_feeds``: registered FieldStore ingestion
    sources whose timestamps may be delayed in backtest staging. ``funding_source``: the
    ``source`` a stored funding row must carry to be charged or migrated (``None``: never charged).
    ``parent_held_capabilities``: what the parent must hold for a sandboxed engine child
    (installed by ``set_venue_parent_held_capabilities``). ``bar_fetch_via_market_data_client``:
    an all-this-venue run fetches bars through its market-data client.
    """

    venue_id: VenueId
    instrument_prefixes: frozenset[str]
    credential_exchanges: frozenset[str]
    market_data_exchange: bool
    tick_folded_feed: bool
    live_route: VenueRoute | None
    bar_fetch_prefixes: frozenset[str]
    spot_instrument_prefixes: frozenset[str]
    continuous_calendar_prefixes: frozenset[str]
    funded_perp_prefixes: frozenset[str]
    funding_unloaded_prefixes: frozenset[str]
    series_family: SeriesFamily | None
    series_prefixes: frozenset[str]
    crypto_venue_slugs: frozenset[str]
    concatenated_feedcode_slugs: frozenset[str]
    feedcode_quote_suffixes: tuple[str, ...]
    default_instrument_slug: str | None
    instrument_conventions: tuple[InstrumentConvention, ...]
    instrument_family: InstrumentHeadFamily | None
    us_equity_paper_exchange: bool
    config_launch_refusal: str | None
    closure_kind_feeds: tuple[tuple[str, FeedId], ...]
    native_instrument_types: tuple[tuple[str, str], ...]
    contract_unit_prefixes: frozenset[str]
    contract_size_symbols: frozenset[str]
    prediction_market: PredictionMarketTraits | None
    execution_resolver: ExecutionPathResolver | None
    confirm_spec: ConfirmVenueSpec | None
    request_buckets: tuple[RequestBucketPolicy, ...]
    funding_source: str | None
    parent_held_capabilities: frozenset[CapabilityName]
    bar_fetch_via_market_data_client: bool
    credential_owner: CredentialOwner | None
    binary_settlement_prefixes: frozenset[str]
    supports_short: bool = False
    shared_coin_prefixes: frozenset[str] = frozenset()
    source_feeds: tuple[SourceFeedSpec, ...] = ()


@dataclass(frozen=True)
class VenueDescriptorRegistry:
    """Every venue this process knows, by id and by instrument prefix. No two venues may share
    an id or a prefix. ``config_exchanges`` is the closed set of ``RivusConfig.exchange`` values in
    their stored order (venue ids plus the backtest-only prefix-routed sentinel).
    ``extra_source_feeds`` holds standalone :class:`SourceFeedSpec` entries for non-venue
    FieldStore ingestion feeds."""

    descriptors: tuple[VenueDescriptor, ...]
    config_exchanges: tuple[str, ...]
    extra_source_feeds: tuple[SourceFeedSpec, ...] = ()

    def __post_init__(self) -> None:
        ids: list[str] = [d.venue_id for d in self.descriptors]
        prefixes = [p for d in self.descriptors for p in d.instrument_prefixes]
        heads = [c.head for d in self.descriptors for c in d.instrument_conventions]
        buckets = [p.bucket for d in self.descriptors for p in d.request_buckets]
        closure_kinds = [kind for d in self.descriptors for kind, _ in d.closure_kind_feeds]
        all_source_feeds = self.source_feeds()
        source_clients = [spec.client for spec in all_source_feeds]
        source_feed_ids: list[str] = [spec.feed_id for spec in all_source_feeds]
        source_fields = [name for spec in all_source_feeds for name in spec.field_names]
        declared: tuple[tuple[str, Sequence[str]], ...] = (
            ("venue id", ids),
            ("instrument prefix", prefixes),
            ("instrument convention head", heads),
            ("request bucket", buckets),
            ("closure kind", closure_kinds),
            ("source feed client", source_clients),
            ("source feed id", source_feed_ids),
            ("source feed field", source_fields),
        )
        for kind, keys in declared:
            duplicates = sorted({key for key in keys if keys.count(key) > 1})
            if duplicates:
                raise ValueError(f"venue descriptors: {kind} declared twice: {duplicates}")

    def venue_id(self, text: str) -> VenueId:
        """``text`` as a registered :class:`VenueId`; raises :class:`UnknownVenueIdError`."""
        return self.require(text).venue_id

    def require(self, venue_id: str) -> VenueDescriptor:
        """The descriptor of ``venue_id``; raises :class:`UnknownVenueIdError`."""
        for descriptor in self.descriptors:
            if descriptor.venue_id == venue_id:
                return descriptor
        raise UnknownVenueIdError(f"unknown venue {venue_id!r} (registered: {sorted(self.ids())})")

    def ids(self) -> frozenset[VenueId]:
        return frozenset(d.venue_id for d in self.descriptors)

    def venue_for_prefix(self, prefix: str) -> VenueId | None:
        """The venue serving instrument prefix ``prefix`` (text before ``:``), ``None`` if none."""
        for descriptor in self.descriptors:
            if prefix in descriptor.instrument_prefixes:
                return descriptor.venue_id
        return None

    @cached_property
    def _binary_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.binary_settlement_prefixes)

    def is_binary_settlement(self, instrument_id: str) -> bool:
        """Whether ``instrument_id`` (head before ``:``) settles at 0 or 1 on its venue."""
        head = instrument_id.partition(":")[0].lower()
        return head in self._binary_prefixes

    def declared_prefixes(self) -> frozenset[str]:
        """Every instrument prefix any venue descriptor names, in any of its prefix facts."""
        return frozenset(
            prefix
            for d in self.descriptors
            for prefix in (
                *d.instrument_prefixes,
                *d.bar_fetch_prefixes,
                *d.spot_instrument_prefixes,
                *d.continuous_calendar_prefixes,
                *d.funded_perp_prefixes,
                *d.funding_unloaded_prefixes,
                *d.series_prefixes,
                *d.contract_unit_prefixes,
                *d.binary_settlement_prefixes,
                *(prefix for prefix, _ in d.native_instrument_types),
            )
        )

    def instrument_prefixes(self) -> frozenset[str]:
        """Every routed instrument prefix of every venue."""
        return frozenset(p for d in self.descriptors for p in d.instrument_prefixes)

    def market_data_exchanges(self) -> frozenset[VenueId]:
        """The venue ids that are valid ``reference_exchange`` values."""
        return frozenset(d.venue_id for d in self.descriptors if d.market_data_exchange)

    def declarable(self) -> tuple[VenueId, ...]:
        """The venues a user can declare for a live engine, in registry order."""
        return tuple(d.venue_id for d in self.descriptors if d.live_route is not None)

    def route(self, venue_id: VenueId) -> VenueRoute:
        """The live route of a declarable venue; raises :class:`UnknownVenueIdError` for any
        other."""
        route = self.require(venue_id).live_route
        if route is None:
            raise UnknownVenueIdError(f"venue {venue_id!r} cannot be declared for a live engine")
        return route

    def declarable_venue(self, text: str) -> VenueId:
        """``text`` as a declarable venue id; raises :class:`UnknownVenueIdError` for any other."""
        venue_id = VenueId(text)
        self.route(venue_id)
        return venue_id

    def declarable_for_exchange(self, exchange: str) -> VenueId | None:
        """The declarable venue whose route carries the legacy ``exchange`` value, ``None`` if
        none does."""
        for descriptor in self.descriptors:
            if descriptor.live_route is not None and descriptor.live_route.exchange == exchange:
                return descriptor.venue_id
        return None

    def credential_exchanges(self) -> frozenset[str]:
        """Every ``exchange`` label whose order flow needs some venue's credentials forwarded."""
        return frozenset(label for d in self.descriptors for label in d.credential_exchanges)

    def credential_instrument_prefixes(self) -> tuple[str, ...]:
        """``<prefix>:`` heads of the instruments of every venue with credential exchanges,
        sorted (a ``str.startswith`` argument)."""
        return tuple(
            f"{prefix}:"
            for prefix in sorted(
                p for d in self.descriptors if d.credential_exchanges for p in d.instrument_prefixes
            )
        )

    def bar_fetch_prefixes(self) -> frozenset[str]:
        """Every prefix the source-backed bar fetcher routes to a venue."""
        return frozenset(p for d in self.descriptors for p in d.bar_fetch_prefixes)

    def bar_fetch_venue_for_prefix(self, prefix: str) -> VenueId | None:
        """The venue whose source-backed bar fetch serves ``prefix``, ``None`` if none."""
        for descriptor in self.descriptors:
            if prefix in descriptor.bar_fetch_prefixes:
                return descriptor.venue_id
        return None

    def bar_fetch_venue_of_all(self, prefixes: frozenset[str]) -> VenueId | None:
        """The venue whose source-backed bar fetch serves every one of ``prefixes``, ``None`` if
        no single venue does."""
        for descriptor in self.descriptors:
            if descriptor.bar_fetch_prefixes and prefixes <= descriptor.bar_fetch_prefixes:
                return descriptor.venue_id
        return None

    def spot_instrument_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.spot_instrument_prefixes)

    def continuous_calendar_prefixes(self) -> frozenset[str]:
        """Prefixes whose instruments trade on an always-open calendar."""
        return frozenset(p for d in self.descriptors for p in d.continuous_calendar_prefixes)

    def funded_perp_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.funded_perp_prefixes)

    def funding_unloaded_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.funding_unloaded_prefixes)

    def series_family_for_prefix(self, prefix: str) -> SeriesFamily | None:
        """The series family a venue assigns to ``prefix``, ``None`` if no venue does."""
        for descriptor in self.descriptors:
            if prefix in descriptor.series_prefixes:
                return descriptor.series_family
        return None

    def instrument_prefixes_of(self, asset_class: VenueAssetClass) -> frozenset[str]:
        """Routed prefixes of every declarable venue carrying ``asset_class``."""
        return frozenset(
            p
            for d in self.descriptors
            if d.live_route is not None and asset_class in d.live_route.asset_classes
            for p in d.instrument_prefixes
        )

    def crypto_venue_slugs(self) -> frozenset[str]:
        return frozenset(s for d in self.descriptors for s in d.crypto_venue_slugs)

    def concatenated_feedcode_slugs(self) -> frozenset[str]:
        return frozenset(s for d in self.descriptors for s in d.concatenated_feedcode_slugs)

    def feedcode_quote_suffixes(self) -> tuple[str, ...]:
        """The quote suffixes a concatenated feedcode is split on; at most one venue declares
        them."""
        declared = [
            d.feedcode_quote_suffixes for d in self.descriptors if d.feedcode_quote_suffixes
        ]
        if len(declared) != 1:
            raise ValueError(f"exactly one venue must declare quote suffixes, got {len(declared)}")
        return declared[0]

    def default_instrument_slug(self) -> str:
        """The id head a venue-less symbol composes with; exactly one venue declares it."""
        declared = [
            d.default_instrument_slug for d in self.descriptors if d.default_instrument_slug
        ]
        if len(declared) != 1:
            raise ValueError(
                f"exactly one venue must declare the default slug, got {len(declared)}"
            )
        return declared[0]

    @cached_property
    def _conventions_by_head(self) -> dict[str, InstrumentConvention]:
        return {
            convention.head: convention
            for descriptor in self.descriptors
            for convention in descriptor.instrument_conventions
        }

    def convention_for_head(self, head: str) -> InstrumentConvention | None:
        """The convention of instrument head ``head`` (text before ``:``), ``None`` if none."""
        return self._conventions_by_head.get(head)

    def instrument_families(self) -> tuple[InstrumentHeadFamily, ...]:
        """Every declared head family, in registry order."""
        return tuple(d.instrument_family for d in self.descriptors if d.instrument_family)

    def native_instrument_types(self) -> dict[str, str]:
        """The venue-native instrument type of every prefix a venue declares one for."""
        return {p: t for d in self.descriptors for p, t in d.native_instrument_types}

    def data_only_prefixes(self) -> frozenset[str]:
        """Prefixes that name bars but no order: the venue types its others, not these."""
        prefixes: set[str] = set()
        for descriptor in self.descriptors:
            if descriptor.native_instrument_types:
                typed = {prefix for prefix, _ in descriptor.native_instrument_types}
                prefixes.update(descriptor.instrument_prefixes - typed)
        return frozenset(prefixes)

    def shared_coin_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.shared_coin_prefixes)

    def contract_unit_prefixes(self) -> frozenset[str]:
        return frozenset(p for d in self.descriptors for p in d.contract_unit_prefixes)

    def contract_size_symbols(self) -> frozenset[str]:
        return frozenset(s for d in self.descriptors for s in d.contract_size_symbols)

    def family_exchange(self) -> str:
        """The ``exchange`` label of a universe made only of the instrument family's ids; exactly
        one venue declares the family."""
        families = [d.venue_id for d in self.descriptors if d.instrument_family]
        if len(families) != 1:
            raise ValueError(
                f"exactly one venue must declare the instrument family, got {families}"
            )
        return str(families[0])

    def us_equity_paper_exchange(self) -> str:
        """The ``exchange`` a paper engine of only US-equity ids trades; exactly one venue."""
        venues = [d.venue_id for d in self.descriptors if d.us_equity_paper_exchange]
        if len(venues) != 1:
            raise ValueError(f"exactly one venue must be the US-equity paper venue, got {venues}")
        return str(venues[0])

    def supports_short(self, venue_id: str) -> bool:
        """Whether ``venue_id`` supports opening short positions; raises on unknown venue."""
        return self.require(venue_id).supports_short

    def us_equity_supports_short(self) -> bool:
        """Whether any registered US-equity venue (paper or live equity route) supports shorting."""
        return any(
            d.supports_short
            for d in self.descriptors
            if d.us_equity_paper_exchange
            or (d.live_route is not None and VenueAssetClass.EQUITY in d.live_route.asset_classes)
        )

    def config_launch_refusal(self, exchange: str) -> str | None:
        """The refusal text of a config ``exchange`` no launch path serves, ``None`` if none."""
        for descriptor in self.descriptors:
            if descriptor.venue_id == exchange:
                return descriptor.config_launch_refusal
        return None

    def supported_prediction_heads(self) -> frozenset[str]:
        """Prediction-convention heads that are not refused on every path."""
        return frozenset(
            c.head
            for d in self.descriptors
            for c in d.instrument_conventions
            if not c.is_plain and c.refused_everywhere is None
        )

    def prediction_convention_heads(self) -> frozenset[str]:
        """Every head whose convention carries a prediction-bar fact (not a plain family head)."""
        return frozenset(
            c.head for d in self.descriptors for c in d.instrument_conventions if not c.is_plain
        )

    def closure_kind_feed(self, kind: str) -> FeedId | None:
        """The feed delaying staged objects of closure object kind ``kind``, ``None`` if none."""
        for descriptor in self.descriptors:
            for declared_kind, feed in descriptor.closure_kind_feeds:
                if declared_kind == kind:
                    return feed
        return None

    def registered_feeds(self) -> frozenset[FeedId]:
        """All feed identifiers declared via ``closure_kind_feeds``, venue ``source_feeds``,
        or ``extra_source_feeds``."""
        closure_feeds = {feed for d in self.descriptors for _, feed in d.closure_kind_feeds}
        source_feeds = {spec.feed_id for spec in self.source_feeds()}
        return frozenset(closure_feeds | source_feeds)

    def source_feed(self, client: str) -> SourceFeedSpec | None:
        """The :class:`SourceFeedSpec` for FieldStore ingestion ``client``, ``None`` if none."""
        for spec in self.source_feeds():
            if spec.client == client:
                return spec
        return None

    def field_feed(self, field_name: str) -> SourceFeedSpec | None:
        """The :class:`SourceFeedSpec` owning ``field_name``, ``None`` if none."""
        for spec in self.source_feeds():
            if field_name in spec.field_names:
                return spec
        return None

    def source_feeds(self) -> tuple[SourceFeedSpec, ...]:
        """All registered FieldStore ingestion feeds declared on installed descriptors or
        standalone ``extra_source_feeds``."""
        return (
            *(spec for d in self.descriptors for spec in d.source_feeds),
            *self.extra_source_feeds,
        )

    def event_time_source_feeds(self) -> tuple[SourceFeedSpec, ...]:
        """Source feeds whose stored series carry unlagged event-time timestamps."""
        return tuple(spec for spec in self.source_feeds() if spec.unlagged_event_time)

    def feed_id(self, text: str) -> FeedId:
        """``text`` as a registered feed; raises :class:`UnknownFeedIdError`."""
        feeds = self.registered_feeds()
        if text not in feeds:
            raise UnknownFeedIdError(f"unknown feed {text!r} (registered: {sorted(feeds)})")
        return FeedId(text)

    def intent_venue(self, text: str) -> VenueId:
        """``text`` as a venue a trade intent can be routed to; raises
        :class:`UnknownIntentVenueError` for any other."""
        traits = self._traits(text)
        if traits is None or not traits.intent_venue:
            raise UnknownIntentVenueError(f"{text!r} is not a trade-intent venue")
        return VenueId(text)

    def resolutions_ingested(self, venue_id: str) -> bool:
        """Whether the process ingests contract resolutions of ``venue_id``."""
        traits = self._traits(venue_id)
        return traits is not None and traits.resolutions_ingested

    def settles_generic_events_at_payout(self, venue_id: str) -> bool:
        """Whether a generic event contract of ``venue_id`` settles at its stored venue payout."""
        traits = self._traits(venue_id)
        return traits is not None and traits.settles_generic_events_at_payout

    def probability_priced(self, execution_venue: LiveExecutionVenue) -> bool:
        """Whether the venue whose live route is ``execution_venue`` quotes binary YES prices."""
        return any(
            d.prediction_market is not None
            and d.prediction_market.probability_priced
            and d.live_route is not None
            and d.live_route.execution_venue == execution_venue
            for d in self.descriptors
        )

    def thin_flat_bar_min_volume(self, exchange: str) -> Decimal:
        """The undeclared thin flat bar threshold of the declarable venue on ``exchange``;
        ``0`` (off) when no declarable venue carries it or it has no prediction-market traits."""
        venue_id = self.declarable_for_exchange(exchange)
        traits = None if venue_id is None else self._traits(venue_id)
        return Decimal("0") if traits is None else traits.thin_flat_bar_min_volume

    def wallet_positions_venue(self) -> VenueId:
        """The one venue whose wallet positions a run follows; raises unless exactly one."""
        venues = [
            d.venue_id
            for d in self.descriptors
            if d.prediction_market is not None and d.prediction_market.wallet_positions_venue
        ]
        if len(venues) != 1:
            raise UnknownVenueIdError(f"expected one wallet-positions venue, found {venues!r}")
        return venues[0]

    def _traits(self, venue_id: str) -> PredictionMarketTraits | None:
        for descriptor in self.descriptors:
            if descriptor.venue_id == venue_id:
                return descriptor.prediction_market
        return None

    def live_execution_venues(self) -> frozenset[LiveExecutionVenue]:
        """Every execution path a stored ``selected_execution_venue`` may name."""
        return frozenset(
            {EXCHANGE_ADAPTER}
            | {d.live_route.execution_venue for d in self.descriptors if d.live_route is not None}
        )

    def confirm_venues(self) -> Mapping[LiveExecutionVenue, ConfirmVenueSpec]:
        """The venues a confirm-mode engine may run on, by execution path."""
        return {
            d.confirm_spec.execution_venue: d.confirm_spec
            for d in self.descriptors
            if d.confirm_spec is not None
        }

    def confirm_whole_share_venues(self) -> frozenset[LiveExecutionVenue]:
        """The confirm venues whose order tool takes a whole-share count: equity proposals floor
        fractional quantities >= 1 share toward zero and decline quantities < 1 share with
        ``OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO``."""
        return frozenset(
            venue for venue, spec in self.confirm_venues().items() if spec.whole_share_only
        )

    def execution_venue_serves(
        self, execution_venue: LiveExecutionVenue, asset_class: VenueAssetClass
    ) -> bool:
        """Whether a declarable venue on path ``execution_venue`` serves ``asset_class``."""
        return any(
            d.live_route is not None
            and d.live_route.execution_venue == execution_venue
            and asset_class in d.live_route.asset_classes
            for d in self.descriptors
        )

    def request_buckets(self) -> tuple[RequestBucketPolicy, ...]:
        """Every venue's request bucket policy, in registry order."""
        return tuple(p for d in self.descriptors for p in d.request_buckets)

    def request_bucket(self, text: str) -> RequestBucket:
        """``text`` as a registered bucket; raises ``ValueError`` for any other."""
        for policy in self.request_buckets():
            if policy.bucket == text:
                return policy.bucket
        raise ValueError(f"no request bucket {text!r} is registered by a venue")

    def parent_held_capabilities(self) -> frozenset[CapabilityName]:
        """Every parent-held capability a venue declares."""
        return frozenset(c for d in self.descriptors for c in d.parent_held_capabilities)

    def charged_funding_source(self) -> str:
        """The stored funding ``source`` the charge path accepts; exactly one venue declares it."""
        declared = [d.funding_source for d in self.descriptors if d.funding_source is not None]
        if len(declared) != 1:
            raise ValueError(f"exactly one venue must declare a funding source, got {declared}")
        return declared[0]


_registry: VenueDescriptorRegistry | None = None


def set_venue_descriptors(registry: VenueDescriptorRegistry) -> None:
    """Install the process's venue descriptor registry."""
    global _registry
    _registry = registry


def require_venue_descriptors() -> VenueDescriptorRegistry:
    """The installed registry; raises when this process never installed one."""
    if _registry is None:
        raise RuntimeError(
            "venue descriptors are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _registry
