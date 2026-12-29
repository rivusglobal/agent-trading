"""Deterministic resolution from onboarded derivative ids to US-equity underlying targets.

Maps ``TOKENIZED_EQUITY`` derivatives (and explicitly mapped ETF-backed ``COMMODITY_PERP``
contracts) to pre-existing canonical ``US_EQUITY`` catalog entries without heuristics or
duplicate catalog creation. Private pre-IPO or unmapped derivatives resolve to ``None``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from rivus.core.market_data.catalog.canonical import (
    _US_EQUITY_CRYPTO_COLLISION_ALIASES,
    CanonicalInstrument,
    canonical_us_equity_ticker,
    us_equity_ticker_from_canonical,
)
from rivus.core.market_data.catalog.schema import AssetClass

logger = logging.getLogger(__name__)

DEFAULT_UNDERLYING_FREQUENCIES: Final[tuple[str, ...]] = ("1d", "1h")
_US_EQUITY_FETCH_PREFIX: Final[str] = "us_equity:"

# Ordered longest-first so compound perp suffixes strip before spot quote suffixes.
_DERIVATIVE_CONTRACT_SUFFIXES: Final[tuple[str, ...]] = (
    "-USDT-SWAP",
    "-USD-SWAP",
    "-USDC-SWAP",
    "-USDT-PERP",
    "-USD-PERP",
    "-USDC-PERP",
    "_USDT_PERP",
    "_USD_PERP",
    "_USDC_PERP",
    "-USDT",
    "-USD",
    "-USDC",
    "_USDT",
    "_USD",
    "_USDC",
    "-SWAP",
    "-PERP",
)


class CatalogInstrumentLookup(Protocol):
    """Minimal catalog read surface needed to verify an underlying US-equity row."""

    def get_instrument(self, instrument_id: str) -> CanonicalInstrument | None:
        """Return the canonical instrument for ``instrument_id``, or ``None`` if absent."""
        ...


@dataclass(frozen=True)
class UnderlyingBackfillTarget:
    """Resolved US-equity underlying target for an onboarded derivative contract."""

    derivative_id: str
    canonical_equity_id: str
    fetch_equity_id: str
    frequencies: tuple[str, ...] = DEFAULT_UNDERLYING_FREQUENCIES

    def __post_init__(self) -> None:
        if not self.derivative_id.strip():
            raise ValueError("derivative_id must be non-blank")
        if not self.canonical_equity_id.strip():
            raise ValueError("canonical_equity_id must be non-blank")
        if not self.fetch_equity_id.startswith(_US_EQUITY_FETCH_PREFIX):
            raise ValueError(
                f"fetch_equity_id must start with {_US_EQUITY_FETCH_PREFIX!r}, "
                f"got {self.fetch_equity_id!r}"
            )
        if not self.fetch_equity_id.removeprefix(_US_EQUITY_FETCH_PREFIX).strip():
            raise ValueError("fetch_equity_id ticker must be non-blank")
        if not self.frequencies or any(not freq.strip() for freq in self.frequencies):
            raise ValueError("frequencies must be a non-empty tuple of non-blank strings")


def extract_derivative_bare_ticker(derivative_id: str) -> str:
    """Extract the bare uppercased underlying ticker from a derivative fetch or contract id."""
    _prefix, sep, tail = derivative_id.partition(":")
    raw = (tail if sep else derivative_id).strip().upper()
    if not raw:
        return ""
    for suffix in _DERIVATIVE_CONTRACT_SUFFIXES:
        if raw.endswith(suffix):
            return raw[: -len(suffix)].strip()
    return raw


def resolve_us_equity_canonical_symbol(bare_ticker: str) -> str:
    """Map a bare US-equity ticker to its canonical catalog symbol, applying ``-EQ`` aliases."""
    normalized = canonical_us_equity_ticker(bare_ticker.strip().upper())
    if normalized in _US_EQUITY_CRYPTO_COLLISION_ALIASES:
        return _US_EQUITY_CRYPTO_COLLISION_ALIASES[normalized]
    return normalized


def resolve_derivative_underlying(
    derivative_id: str,
    asset_class: AssetClass,
    catalog: CatalogInstrumentLookup,
    *,
    commodity_etf_map: Mapping[str, str] | None = None,
    frequencies: tuple[str, ...] = DEFAULT_UNDERLYING_FREQUENCIES,
) -> UnderlyingBackfillTarget | None:
    """Resolve an onboarded derivative to its existing US-equity catalog underlying.

    Returns ``None`` for non-derivative asset classes, unmapped commodities, and derivatives
    whose candidate ticker is not present in ``catalog`` as :attr:`AssetClass.US_EQUITY`.
    """
    if asset_class not in (AssetClass.TOKENIZED_EQUITY, AssetClass.COMMODITY_PERP):
        return None
    bare = extract_derivative_bare_ticker(derivative_id)
    if not bare:
        return None
    if asset_class is AssetClass.COMMODITY_PERP:
        if commodity_etf_map is None or bare not in commodity_etf_map:
            return None
        underlying_bare = commodity_etf_map[bare].strip().upper()
        if not underlying_bare:
            return None
    else:
        underlying_bare = bare

    canonical_equity_id = resolve_us_equity_canonical_symbol(underlying_bare)
    existing = catalog.get_instrument(canonical_equity_id)
    if existing is None or existing.asset_class is not AssetClass.US_EQUITY:
        logger.info(
            "derivative_underlying_not_in_us_equity_catalog",
            extra={
                "derivative_id": derivative_id,
                "asset_class": asset_class.value,
                "candidate_canonical_id": canonical_equity_id,
            },
        )
        return None

    fetch_ticker = us_equity_ticker_from_canonical(canonical_equity_id)
    return UnderlyingBackfillTarget(
        derivative_id=derivative_id,
        canonical_equity_id=canonical_equity_id,
        fetch_equity_id=f"{_US_EQUITY_FETCH_PREFIX}{fetch_ticker}",
        frequencies=frequencies,
    )
