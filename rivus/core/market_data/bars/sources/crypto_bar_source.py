"""Crypto bar-source selection for source-backed historical hydration."""

from __future__ import annotations

from typing import Mapping, Sequence

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors

BAR_FETCH_AUTO = "auto"


def crypto_exchange_by_prefix() -> dict[str, VenueId]:
    """Each source-backed crypto prefix to its bar-fetch venue (venue descriptor data)."""
    return {
        prefix: descriptor.venue_id
        for descriptor in require_venue_descriptors().descriptors
        for prefix in descriptor.bar_fetch_prefixes
    }


def resolve_crypto_bar_fetch_exchanges(
    instruments: Sequence[str],
    configured_exchange: str,
    exchange_by_instrument: Mapping[str, str] | None = None,
) -> frozenset[VenueId]:
    """Resolve the public crypto bar source set for a group of instruments.

    ``auto`` routes every prefixed instrument to its matching supported venue.
    An explicit venue id remains strict and rejects mismatched prefixes.
    """
    source_map = resolve_crypto_bar_fetch_source_map(
        instruments,
        configured_exchange,
        exchange_by_instrument=exchange_by_instrument,
    )
    return frozenset(source_map.values())


def resolve_crypto_bar_fetch_source_map(
    instruments: Sequence[str],
    configured_exchange: str,
    exchange_by_instrument: Mapping[str, str] | None = None,
) -> dict[str, VenueId]:
    """Resolve each instrument to its own source-backed fetch venue."""
    exchange_by_prefix = crypto_exchange_by_prefix()
    routable = frozenset(exchange_by_prefix.values())
    valid_values = ", ".join([BAR_FETCH_AUTO, *sorted(routable)])
    configured = (configured_exchange or BAR_FETCH_AUTO).strip().lower()
    if configured != BAR_FETCH_AUTO and configured not in routable:
        raise ValueError(
            f"Unsupported bar_fetch_exchange={configured_exchange!r}. Valid values: {valid_values}"
        )

    source_map: dict[str, VenueId] = {}
    explicit_sources = exchange_by_instrument if exchange_by_instrument is not None else {}
    for instrument_id in instruments:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            raise ValueError(
                f"bar_fetch_exchange={configured!r} requires prefixed crypto instruments; "
                f"got unprefixed instrument {instrument_id!r}"
            )

        if prefix not in exchange_by_prefix:
            raise ValueError(
                "Unsupported crypto instrument prefix for source-backed bar fetch: "
                f"{prefix!r}. Supported prefixes: {sorted(exchange_by_prefix)}"
            )

        inferred_exchange = exchange_by_prefix[prefix]
        if instrument_id in explicit_sources:
            raw_source = str(explicit_sources[instrument_id]).strip().lower()
            if raw_source == BAR_FETCH_AUTO:
                resolved_exchange = inferred_exchange
            else:
                if raw_source not in routable:
                    raise ValueError(
                        f"Unsupported bar fetch source {raw_source!r} for {instrument_id!r}. "
                        f"Valid values: {valid_values}"
                    )
                resolved_exchange = VenueId(raw_source)
        elif configured == BAR_FETCH_AUTO:
            resolved_exchange = inferred_exchange
        else:
            resolved_exchange = VenueId(configured)

        if resolved_exchange != inferred_exchange:
            raise ValueError(
                f"bar fetch source {resolved_exchange!r} does not match instrument "
                f"prefix {prefix!r} for {instrument_id!r}"
            )
        source_map[instrument_id] = resolved_exchange

    if not source_map:
        raise ValueError("source-backed crypto bar fetch requires at least one instrument")
    return source_map


def resolve_crypto_bar_fetch_exchange(
    instruments: Sequence[str],
    configured_exchange: str,
) -> VenueId:
    """Resolve the one public crypto bar venue of ``instruments``."""
    exchanges = resolve_crypto_bar_fetch_exchanges(instruments, configured_exchange)
    if len(exchanges) == 1:
        return next(iter(exchanges))
    raise ValueError(
        "Cannot collapse multiple per-instrument crypto bar sources into one "
        f"bar_fetch_exchange: {sorted(exchanges)}"
    )
