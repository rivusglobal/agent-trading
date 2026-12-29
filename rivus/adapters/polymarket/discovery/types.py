"""Small value types and enums of ``rivus.adapters.polymarket.discovery``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import List

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec


@dataclass(frozen=True)
class GammaMarketTokens:
    """A Gamma market's condition id and its YES/NO CLOB token ids."""

    condition_id: str
    yes_token: str
    no_token: str


@dataclass(frozen=True)
class GammaSeriesWalk:
    """The series slug and ``[start, end]`` expiry window a walk keeps events for."""

    series_slug: str
    start: datetime
    end: datetime
    boundary_pad: timedelta


class GammaSeriesWalkTermination(StrEnum):
    """How the paginated Gamma ``/events?series_slug=...`` walk for one UTC
    date ended. Assigned by the fetch function that ran the walk — never
    re-derived downstream from response shape or prose.
    """

    EXHAUSTED_CLEAN = "exhausted_clean"
    """A genuinely empty page (HTTP 200, ``events=[]``) ended pagination."""

    HTTP_422 = "http_422"
    """Gamma returned 422 mid-walk — NOT yet trustworthy as "series exhausted"."""

    NOT_APPLICABLE = "not_applicable"
    """Series-slug path unused for this date (duration != 15 or no series slug configured)."""


@dataclass(frozen=True)
class GammaDateFetchResult:
    """Structured outcome of one per-date Gamma fetch attempt — what
    ``_backfill_intraday_direction_specs_include_closed`` returns instead of a
    bare ``List[PredictionContractSpec]``, so the walk-completion evidence
    needed to assign a cache disposition survives the call boundary instead of
    being discarded.
    """

    specs: List[PredictionContractSpec]
    series_walk_termination: GammaSeriesWalkTermination
    fallback_walk_ran: bool
