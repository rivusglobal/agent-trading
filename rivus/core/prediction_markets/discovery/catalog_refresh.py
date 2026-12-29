"""Catalog-refresh request contract for windowed Gamma discovery.

When the stored spec catalog does not cover a backtest window, the refresh scope depends on
the family with the gap: fixed-cadence rolling strips use the exact-slug windowed backfill
(``backfill_intraday_direction_specs``, cost scales with the window); threshold/ath and
described-events need the full-history sweep. :class:`CatalogRefreshMode` names which;
:class:`CatalogRefreshRequest` carries it with the window (a rolling backfill fetches exactly
that window).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )


class CatalogRefreshMode(StrEnum):
    """Scope of a Gamma catalog refresh the resolver is requesting."""

    # Full-history sweep of every closed BTC/ETH market — the only correct path
    # for long-lived threshold/ath contracts and described-events gaps, which
    # have no windowed fetch primitive.
    FULL_HISTORY = "full_history"
    # Targeted, exact-slug backfill bounded to the backtest window — used when
    # the gap is confined to fixed-cadence rolling intraday-direction strips.
    ROLLING_WINDOW = "rolling_window"


@dataclass(frozen=True)
class CatalogRefreshRequest:
    """One catalog refresh the resolver is asking the caller to perform."""

    mode: CatalogRefreshMode
    backtest_start_dt: datetime
    backtest_end_dt: datetime


@dataclass(frozen=True)
class CatalogSources:
    """Where :func:`resolve_prediction_universe_filters` reads and refreshes the spec catalog."""

    load_from_store: Callable[[], list[PredictionContractSpec]]
    refresh_from_venue: Callable[[CatalogRefreshRequest], list[PredictionContractSpec]]
