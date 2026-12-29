"""Small value types and enums of ``rivus.core.prediction_markets.discovery``."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Dict, List, Tuple

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit


@dataclass(frozen=True)
class BarExtent:
    """Inclusive first and last UTC day of the stored bars."""

    first: date
    last: date


@dataclass(frozen=True)
class BarGap:
    """Why no stored-bar extent exists; the caller decides how to refuse."""

    reason: str


@dataclass(frozen=True)
class ConditionSpecs:
    """Specs Gamma returned for requested conditions, and what it could not use.

    ``undated_conditions`` (lowercased) came back with no ``endDate`` under every
    ``closed`` query; expiry is never fabricated. ``skipped_conditions`` pair a
    condition with ``fee_schedule_malformed``, ``instrument_conflict`` (both dropped) or
    ``inconsistent_contract_life``. A requested condition in none of these sets, nor in
    ``specs``, is the only "Gamma could not map it" hazard.
    """

    specs: tuple[PredictionContractSpec, ...]
    undated_conditions: frozenset[str]
    skipped_conditions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SkippedIntradayDate:
    """One UTC date a windowed intraday backfill skipped (standing order 13), with its reason."""

    date: str
    reason: str


@dataclass(frozen=True)
class IntradayBackfillRange:
    """``start``/``end`` must be timezone-aware. See the venue spec
    discovery's ``backfill_intraday_direction_specs``.
    """

    underlying: str
    duration_minutes: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class SpecDiscoveryConfig:
    """Configuration for a SpecLoader implementation.

    Attributes:
        cache_ttl_hours: Hours before a durable freshness marker is considered
            stale and the API is retried. Governs BOTH ``load()``'s Parquet
            spec cache and ``load_catalog()``'s full-history sweep marker, so
            within this window a FULL_HISTORY catalog refresh serves the
            shared S3 catalog rather than re-sweeping Gamma -- markets listed
            since the last sweep are invisible for up to this long. That is
            the deliberate trade for not having every fan-out backtest window
            re-enumerate every closed market at once.
        min_volume_usd: Minimum reported market volume to keep a spec.
        underlyings: Unused for filtering. Kept for constructor compatibility.
            Discovery accepts any Gamma-derived underlying; rolling up/down
            walks derive ``{symbol}-updown-{duration}m-{ts}`` from the
            worldview symbol rather than a coin allowlist.
        max_markets: Hard cap on returned specs per load.
        include_closed: When True, also fetch already-closed/expired markets so
            that the historical spec catalog can be populated with contracts
            that have since resolved. ``load()`` still returns only non-expired
            specs — use ``load_catalog()`` to read the historical catalog.
    """

    cache_ttl_hours: int = 24
    min_volume_usd: Decimal = Decimal("10000")
    underlyings: Tuple[str, ...] = ()
    max_markets: int = 500
    include_closed: bool = False


class UnresolvedExplicitIdReason(StrEnum):
    """Closed reasons a live Gamma lookup leaves an explicit id without a spec."""

    NOT_SLUG_DERIVED = "not_slug_derived"  # id is not ``<venue>:event:<slug>``: no Gamma key
    NOT_FOUND_IN_GAMMA = "not_found_in_gamma"
    NO_END_DATE = "no_end_date"
    FEE_SCHEDULE_MALFORMED = "fee_schedule_malformed"
    INSTRUMENT_CONFLICT = "instrument_conflict"
    INCONSISTENT_CONTRACT_LIFE = "inconsistent_contract_life"  # Gamma expiry is not after start
    # The venue's closedTime is not after the market's start: a venue data defect.
    CLOSED_TIME_NOT_AFTER_MARKET_START = "closed_time_not_after_market_start"
    NOT_MAPPED = "not_mapped"  # Gamma returned the market but no spec came of it


@dataclass
class UniverseResolveBatchResult:
    """Union of all filters in ``prediction_universes``."""

    instrument_ids: List[str] = field(default_factory=list)
    contract_specs: Dict[str, PredictionContractSpec] = field(default_factory=dict)
    skipped_units: List[SkippedScoreboardUnit] = field(default_factory=list)
    # Game-market games the resolve left out for NO_BARS / ESPN_DAY_UNAVAILABLE (SO-13): counted and
    # surfaced by the parent, never silent. (instrument_id, ExclusionReason name) pairs.
    excluded_games: List[tuple[str, str]] = field(default_factory=list)
