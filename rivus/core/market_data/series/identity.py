"""The ONE owner of a bar series' identity and every key derived from it.

A series is ``(family, instrument id, frequency)``. Every bar artifact name (shard prefix,
coverage-manifest key, the source-versioned prediction-market cache identity) and the live-fetch
vendor fan-out come from here, so a writer and a reader cannot spell the same series two ways.

This module reproduces existing stored spellings exactly (it changes no stored name);
``tests/architecture/test_series_identity_single_owner.py`` ratchets the
remaining raw uses down.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.sources.ashare_bar_source import ASHARE_INSTRUMENT_PREFIXES
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.paths import bar_cache_slug
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.prediction_markets.instrument_convention import has_precise_trade_bar_window

_FREQUENCY_TOKEN = re.compile(r"[A-Za-z0-9]+")


def series_family(instrument_id: str) -> SeriesFamily:
    """Classify an instrument id by its prefix (no prefix, or an unknown one, is ``OTHER``)."""
    prefix, separator, _symbol = instrument_id.partition(":")
    if not separator:
        return SeriesFamily.OTHER
    if (venue_family := require_venue_descriptors().series_family_for_prefix(prefix)) is not None:
        return venue_family
    if prefix == GENERIC_US_EQUITY_PREFIX:
        return SeriesFamily.US_EQUITY_GENERIC
    if prefix in us_equity_instrument_prefixes():
        return SeriesFamily.US_EQUITY_PINNED
    if prefix in ASHARE_INSTRUMENT_PREFIXES:
        return SeriesFamily.ASHARE
    return SeriesFamily.OTHER


@dataclass(frozen=True)
class SeriesId:
    """One bar series. ``instrument_id`` is the id as requested (never vendor-rewritten)."""

    instrument_id: str
    frequency: str

    def __post_init__(self) -> None:
        # The frequency is joined into shard names and globs unsanitised (the id goes through the
        # slug); refuse anything that is not a plain token such as "1d" so it cannot carry a path.
        if not _FREQUENCY_TOKEN.fullmatch(self.frequency):
            raise ValueError(
                f"frequency must be an alphanumeric token like '1d', got {self.frequency!r}"
            )

    @property
    def family(self) -> SeriesFamily:
        return series_family(self.instrument_id)

    @property
    def slug(self) -> str:
        """Filesystem-safe id: the ``bar_cache_slug`` every shard and manifest already uses."""
        return bar_cache_slug(self.instrument_id)

    @property
    def shard_prefix(self) -> str:
        """Leading part of every shard filename of this series (the glob stem)."""
        return f"{self.slug}_{self.frequency}_"

    @property
    def coverage_key(self) -> str:
        """Coverage-manifest / prewarm-manifest entry key."""
        return f"{self.slug}_{self.frequency}"

    def cache_identity(self, source_version: str) -> str:
        """Scratch-cache identity: the slug, source-versioned for precise-window ids
        so a baseline-sourced bar and a trade-aggregated bar never share a key."""
        if has_precise_trade_bar_window(self.instrument_id):
            return f"{self.slug}_{source_version}"
        return self.slug
