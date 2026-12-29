"""Small value types and enums of ``rivus.core.market_data.instruments``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.instruments.crosswalk_types import CusipMappingClientProtocol


@dataclass(frozen=True)
class CusipSource:
    """``provenance`` is stamped on every crosswalk row this source resolves.

    ``chunk_size`` matches the source's request size so a mid-run failure loses at most
    one request. ``make_client`` runs lazily (absent credentials cost nothing until
    needed). ``accepts_isin=False`` keeps ISINs away from a CUSIP-only API, which could
    return an unrelated ticker.
    """

    name: str
    provenance: str
    chunk_size: int
    make_client: Callable[[EnsureDeadline], CusipMappingClientProtocol]
    accepts_isin: bool = True
