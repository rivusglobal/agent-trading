"""The ONE owner of a generic event's tradeable life against the venue close.

Gamma's ``endDate`` can be stale, null or before ``startDate``. Only a resolved
market's ``closedTime`` extends the life end (``VENUE_CLOSED_TIME``); ``expiry`` is
never rewritten.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Callable, Mapping

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import LifeEndSource
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.prediction_markets.discovery.errors import GenericEventLifeRefusedError
from rivus.core.trading.engine.direction_settlement import is_venue_settled_event_contract


def life_from_venue_close(
    spec: PredictionContractSpec, closed_time: datetime, *, end_date_known: bool
) -> PredictionContractSpec:
    """``spec`` with its life end from ``closedTime`` where later.

    ``end_date_known=False`` means ``expiry`` already is ``closed_time``. Non-generic
    specs are unchanged. Raises :class:`GenericEventLifeRefusedError` when
    ``closed_time`` is not after ``market_start``.
    """
    if not is_venue_settled_event_contract(spec):
        return spec
    if closed_time <= spec.market_start:
        raise GenericEventLifeRefusedError(
            f"{spec.instrument_id}: venue closedTime {closed_time.isoformat()} is not after "
            f"market_start {spec.market_start.isoformat()}"
        )
    if not end_date_known:
        return replace(spec, life_end=closed_time, life_end_source=LifeEndSource.VENUE_CLOSED_TIME)
    if closed_time > spec.expiry:
        return replace(spec, life_end=closed_time, life_end_source=LifeEndSource.VENUE_CLOSED_TIME)
    return spec


def life_from_stored_resolutions(
    specs: Mapping[str, PredictionContractSpec],
    open_store: Callable[[], VenueResolutionStore],
) -> tuple[dict[str, PredictionContractSpec], dict[str, str]]:
    """``(specs with life taken from stored venue closes, {instrument_id: refusal reason})``."""
    out: dict[str, PredictionContractSpec] = {}
    store: VenueResolutionStore | None = None
    refused: dict[str, str] = {}
    for instrument_id, spec in specs.items():
        if not is_venue_settled_event_contract(spec) or (
            spec.life_end_source is not LifeEndSource.GAMMA_END_DATE
        ):
            out[instrument_id] = spec
            continue
        if store is None:
            store = open_store()
        resolution = store.read(
            require_venue_descriptors().venue_id(spec.venue), spec.condition_id.lower()
        )
        if resolution is None:
            out[instrument_id] = spec
            continue
        try:
            out[instrument_id] = life_from_venue_close(
                spec, resolution.resolved_at, end_date_known=True
            )
        except GenericEventLifeRefusedError as exc:
            refused[instrument_id] = exc.reason.value
    return out, refused
