"""Unified source-backed bar fetcher factory for prefixed instruments."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Mapping, Sequence

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.sources.no_backfill_bar_source import NoBackfillBarSource
from rivus.core.market_data.bars.sources.prefix_routing_bar_source import PrefixRoutingBarSource
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    CredentialGate,
    USEquityBarFetchSource,
    require_us_equity_bar_sources,
    resolve_us_equity_bar_fetch_source_map,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.clients.constant import ASHARE_VENUE
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import VenueHTTPError
from rivus.core.market_data.fetch.governor import bucket_for_instrument, process_pacer_for_bucket
from rivus.core.market_data.hooks.live_fetch_hook import live_fetch_disabled
from rivus.core.market_data.hooks.venue_market_data_hook import (
    require_ashare_bar_sources_factory,
    require_crypto_bar_sources_factory,
    require_us_equity_bar_source_map_factory,
    require_us_equity_credentials_fetcher,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import serving_vendor_ids

# Same frozenset as ashare_bar_source (app/venues); keep the constant here so
# this library data factory does not import that venue module at load time.
ASHARE_INSTRUMENT_PREFIXES = frozenset({ASHARE_VENUE})

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rivus.core.market_data.bars.fetch_source import BarFetchSource
    from rivus.core.market_data.bars.sources.prefix_routing_bar_source import PrefixRoutingBarSource

_AUTO_SOURCE = "auto"


# Every instrument-ID prefix the source-backed router can hydrate without any
# exchange streaming/REST client. A backtest whose whole universe is covered by
# these prefixes reads bars through ``create_source_backed_bar_fetcher`` and must
# NEVER construct a client from ``config.exchange`` (which would parse the
# prefixed instruments against one venue's grammar and raise). Single source of
# truth for the "is this universe prefix-routable?" decision made both at
# fetcher construction (paper_runner) and at exchange derivation (worker/mcp).
# Bare US symbols resolve to this generic prefix. It is prefix-routable (the
# exchange derivation accepts it) but it is not itself a vendor source: the bar
# provider serves it from the vendor its ledger pin names.
def source_backed_instrument_prefixes() -> frozenset[str]:
    """The prefixes of the universe a source-backed fetch serves (read at call time: the crypto
    ones are venue descriptor data)."""

    return (
        require_venue_descriptors().bar_fetch_prefixes()
        | us_equity_instrument_prefixes()
        | ASHARE_INSTRUMENT_PREFIXES
        | frozenset({GENERIC_US_EQUITY_PREFIX})
    )


class BarFetchSourceNotImplementedError(ValueError):
    """Raised when a resolved US-equity bar source is tolerably unavailable.

    This covers two distinct cases, both intentionally raising the SAME type
    because callers should treat them identically (see below): (1) "the
    vendor integration for this source structurally does not exist in this
    runtime" (a source with no
    ``rivus/application/infra/secret_providers/secrets_loader.py`` `_SECRET_MAP` entry at all), and
    (2) "this source has a real adapter and a real provisioning path, but ops
    has deliberately chosen not to configure it" (currently only
    ``polygon_equity``/``massive_equity`` -- see ``_CREDENTIAL_GATED_US_EQUITY_SOURCES``'s
    comment below for the full rationale).

    Distinct from a genuine configuration error (malformed instrument id, bad
    source name, ...) AND distinct from a credential-gated source that
    SHOULD be configured but simply lacks its credential right now (see
    ``_credential_gated_us_equity_sources``) -- a missing credential for one of
    those IS a real, fail-loud-worthy condition (e.g. a Secrets Manager
    rotation bug) and continues to raise a plain ``ValueError``, never this
    type. Callers that fan out across multiple candidate sources
    (:func:`_fetch_live_backfill_bars` in
    ``rivus.core.market_data.bars.provider``) rely on this specific type to
    NOT count as a real per-candidate failure. Subclasses :class:`ValueError`
    so existing callers doing ``except ValueError`` are unaffected.
    """


# Whether a source's missing credential is a real fault is each source's declared
# :class:`CredentialGate` (``set_us_equity_bar_sources``). GATED sources have a real HTTP adapter,
# gated only on a credential being configured (see ``create_us_equity_bar_source_map``): one
# missing from that map's output means its credential is absent RIGHT NOW, a real,
# fail-loud-worthy condition. UNGATED sources have a secrets group ops deliberately did not
# provision; UNIMPLEMENTED ones have no provisioning path at all. The latter two are tolerable
# in the HEAD-depth fan-out and raise ``BarFetchSourceNotImplementedError``. A mix of gated and
# tolerable missing sources still fails loud: another source's non-implementation never
# swallows a credential regression on a source that has a real adapter.
def _credential_gated_us_equity_sources() -> frozenset[USEquityBarFetchSource]:
    return frozenset(
        d.source
        for d in require_us_equity_bar_sources()
        if d.credential_gate is CredentialGate.GATED
    )


def create_source_backed_bar_source(
    instruments: Sequence[str],
    configured_source: str = _AUTO_SOURCE,
    source_by_instrument: Mapping[str, str] | None = None,
) -> "PrefixRoutingBarSource":
    """Build the prefix-routed bar source for any routed bar family.

    The public contract is deliberately instrument-family neutral: callers pass
    prefixed instruments and the factory routes by prefix. Crypto and US equity
    sources therefore share the same fallback behavior at the bar-provider
    boundary.
    """

    prefixes = _instrument_prefixes(instruments)
    crypto_prefixes = prefixes & require_venue_descriptors().bar_fetch_prefixes()
    us_equity_prefixes = prefixes & us_equity_instrument_prefixes()
    ashare_prefixes = prefixes & ASHARE_INSTRUMENT_PREFIXES
    generic_us_equity = GENERIC_US_EQUITY_PREFIX in prefixes
    unsupported_prefixes = (
        prefixes
        - crypto_prefixes
        - us_equity_prefixes
        - ashare_prefixes
        - ({GENERIC_US_EQUITY_PREFIX} if generic_us_equity else set())
    )
    if unsupported_prefixes:
        raise ValueError(
            "Unsupported source-backed bar fetch instrument prefix(es): "
            f"{sorted(unsupported_prefixes)}"
        )
    if not prefixes:
        raise ValueError("source-backed bar fetch requires at least one instrument")

    source_by_prefix = {}
    if crypto_prefixes:
        source_by_prefix.update(
            _create_crypto_source_by_prefix(
                instruments=instruments,
                configured_source=configured_source,
                source_by_instrument=source_by_instrument,
            )
        )
    if us_equity_prefixes:
        source_by_prefix.update(
            _create_us_equity_source_by_prefix(
                instruments=instruments,
                configured_source=configured_source,
                source_by_instrument=source_by_instrument,
            )
        )
    if ashare_prefixes:
        source_by_prefix.update(_create_ashare_source_by_prefix())
    if generic_us_equity:
        if live_fetch_disabled():
            source_by_prefix[GENERIC_US_EQUITY_PREFIX] = NoBackfillBarSource(
                GENERIC_US_EQUITY_PREFIX
            )
        else:
            source_by_prefix[GENERIC_US_EQUITY_PREFIX] = _cataloged_us_equity_source(
                source_by_prefix
            )
    return PrefixRoutingBarSource(source_by_prefix)


class _CatalogedUsEquitySource:
    """Serve ``us_equity:SYM`` from the one vendor its ledger pin names.

    The caller still passes ``us_equity:SYM``; each attempt uses that symbol under a vendor's
    prefix. A pinned series asks its pinned vendor only. A series with no pin walks the vendors in
    live-backfill order. This is a read path and writes no pin (the writer does). Only three
    outcomes fall through to the next vendor: an empty result, an unknown symbol (HTTP 404) and a
    source that is not provisioned (``BarFetchSourceNotImplementedError``). Every other vendor
    error propagates unchanged.
    """

    def __init__(self, available: dict[str, "BarFetchSource"]) -> None:
        self._available = available

    def fetch_window(self, instrument_id: str, start, end, frequency: str, **kwargs):
        series = SeriesId(instrument_id, frequency)
        vendor_ids = serving_vendor_ids(series)
        if not any(vendor_id.partition(":")[0] in self._available for vendor_id in vendor_ids):
            raise BarFetchSourceNotImplementedError(
                f"no vendor of {instrument_id} ({', '.join(vendor_ids)}) has a source in this "
                "runtime"
            )
        for vendor_id in vendor_ids:
            vendor = vendor_id.partition(":")[0]
            source = self._available.get(vendor)
            if source is None:
                continue
            process_pacer_for_bucket(bucket_for_instrument(vendor_id)).wait()
            try:
                bars = source.fetch_window(
                    instrument_id=vendor_id, start=start, end=end, frequency=frequency, **kwargs
                )
            except BarFetchSourceNotImplementedError as exc:
                logger.info(
                    "us_equity_source_not_implemented vendor=%s error_class=%s",
                    vendor,
                    stored_class_name(exc),
                )
                continue
            except VenueHTTPError as exc:
                if exc.http_status != 404:
                    raise
                logger.info("us_equity_source_unknown_symbol vendor=%s", vendor)
                continue
            if bars:
                # The fetcher cache and the instrument-identity check are keyed by the id the
                # caller asked for. Cold-store shards are not written on this path; bar_provider
                # stores a vendor-id fetch under that vendor.
                for bar in bars:
                    bar.instrument_id = instrument_id
                return bars
            logger.info("us_equity_source_empty vendor=%s", vendor)
        return []


def _cataloged_us_equity_source(source_by_prefix: dict) -> _CatalogedUsEquitySource:
    """Register every credentialed vendor source and return the cataloged source over them."""

    # The credential loader and the source map come from hooks the entry point
    # installs at process start (rivus.entry.compose.compose).
    available = {
        str(source): impl
        for source, impl in require_us_equity_bar_source_map_factory()(
            require_us_equity_credentials_fetcher()()
        ).items()
    }
    if not available:
        raise ValueError("no US equity bar source is available for us_equity")
    for prefix, impl in available.items():
        source_by_prefix.setdefault(prefix, impl)
    return _CatalogedUsEquitySource(available)


def _instrument_prefixes(instruments: Sequence[str]) -> set[str]:
    prefixes: set[str] = set()
    for instrument_id in instruments:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            raise ValueError(
                f"source-backed bar fetch requires prefixed instruments; got {instrument_id!r}"
            )
        prefixes.add(prefix)
    return prefixes


def _create_crypto_source_by_prefix(
    instruments: Sequence[str],
    configured_source: str,
    source_by_instrument: Mapping[str, str] | None,
):

    return require_crypto_bar_sources_factory()(
        list(instruments), configured_source, dict(source_by_instrument or {}) or None
    )


def _create_us_equity_source_by_prefix(
    instruments: Sequence[str],
    configured_source: str,
    source_by_instrument: Mapping[str, str] | None,
):
    us_instruments = [
        instrument_id
        for instrument_id in instruments
        if instrument_id.partition(":")[0] in us_equity_instrument_prefixes()
    ]
    source_map = resolve_us_equity_bar_fetch_source_map(
        us_instruments,
        configured_source,
        source_by_instrument=source_by_instrument,
    )
    resolved_sources = frozenset(source_map.values())

    if live_fetch_disabled():
        # Sandbox child (RIVUS_BAR_NO_BACKFILL=1): it holds no vendor credential
        # by design and reads only the parent's pre-materialized bar cache. This
        # branch sits ABOVE credential resolution so the child never even
        # attempts a Secret Manager call for a source it can never call.
        #
        # It substitutes for EVERY resolved source, not only the
        # credential-gated ones: under no-backfill every source is equally
        # uncallable, because historical_data_fetcher's _live_fetch_disabled()
        # guard raises on the miss path BEFORE any source is consulted -- see
        # NoBackfillBarSource's docstring for why its own raise is a backstop
        # rather than the mechanism.

        return {source: NoBackfillBarSource(source) for source in resolved_sources}

    source_by_source = require_us_equity_bar_source_map_factory()(
        require_us_equity_credentials_fetcher()()
    )
    normalized_source_by_source = {
        USEquityBarFetchSource(str(source)): source_impl
        for source, source_impl in source_by_source.items()
    }
    missing_sources = resolved_sources.difference(normalized_source_by_source)
    if missing_sources:
        # A mix of credential-gated and structurally-unimplemented sources
        # still fails loud: we never want another source's genuine
        # non-implementation to silently swallow a credential regression on a
        # source that has a real adapter. Conservative by construction -- any
        # credential-gated member present forces the plain ValueError.
        credential_gated_missing = missing_sources & _credential_gated_us_equity_sources()
        if credential_gated_missing:
            raise ValueError(
                "Missing BarFetchSource implementation for US equity source(s): "
                f"{sorted(missing_sources)}"
            )
        raise BarFetchSourceNotImplementedError(
            "Missing BarFetchSource implementation for US equity source(s): "
            f"{sorted(missing_sources)}"
        )
    return {source: normalized_source_by_source[source] for source in resolved_sources}


def _create_ashare_source_by_prefix() -> dict[str, "BarFetchSource"]:
    """A-share has exactly one source and needs no credentials or resolution."""

    return require_ashare_bar_sources_factory()()
