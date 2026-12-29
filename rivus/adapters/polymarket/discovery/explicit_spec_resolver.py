"""Resolve explicit ``polymarket:`` ids the spec catalog lacks from Gamma, then persist.

The online path every data client shares: a miss is fetched live and stored, never a
pre-ingestion step. Persistence is ``merge_new_specs`` (insert-only; a conflicting stored spec
raises), so a second run finds the ids in the catalog and fetches nothing.
"""

from __future__ import annotations

import logging

from rivus.adapters.polymarket.discovery.spec_discovery import (
    EVENT_INSTRUMENT_PREFIX,
    PolymarketSpecDiscovery,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.errors import GammaNoUsableMarketsError
from rivus.core.prediction_markets.discovery.types import (
    ConditionSpecs,
    UnresolvedExplicitIdReason,
)

logger = logging.getLogger(__name__)


def resolve_and_persist_missing_specs(
    discovery: PolymarketSpecDiscovery, missing_ids: tuple[str, ...]
) -> tuple[tuple[PredictionContractSpec, ...], tuple[tuple[str, UnresolvedExplicitIdReason], ...]]:
    """``(resolved specs, (id, reason) for every id left unresolved)`` for ``missing_ids``.

    Resolved specs are warm-persisted into the durable spec catalog when writable (read-only
    durable storage in least-privilege Batch jobs logs a warning and still returns the resolved
    specs); every unresolved id carries a reason, none is dropped.
    """
    event_ids = frozenset(i for i in missing_ids if i.startswith(EVENT_INSTRUMENT_PREFIX))
    conditions = discovery.condition_ids_for_event_instruments(event_ids) if event_ids else {}
    answer = ConditionSpecs(specs=(), undated_conditions=frozenset())
    skipped: dict[str, str] = {}
    if conditions:
        try:
            answer = discovery.fetch_specs_for_conditions(frozenset(conditions.values()))
        except GammaNoUsableMarketsError as exc:
            skipped = dict(exc.skipped_conditions)
    by_instrument = {s.instrument_id: s for s in answer.specs}
    skipped = {**dict(answer.skipped_conditions), **skipped}

    resolved: list[PredictionContractSpec] = []
    unresolved: list[tuple[str, UnresolvedExplicitIdReason]] = []
    for instrument_id in missing_ids:
        condition = conditions.get(instrument_id)
        if instrument_id in by_instrument:
            resolved.append(by_instrument[instrument_id])
        elif instrument_id not in event_ids:
            unresolved.append((instrument_id, UnresolvedExplicitIdReason.NOT_SLUG_DERIVED))
        elif condition is None:
            unresolved.append((instrument_id, UnresolvedExplicitIdReason.NOT_FOUND_IN_GAMMA))
        elif condition in answer.undated_conditions:
            unresolved.append((instrument_id, UnresolvedExplicitIdReason.NO_END_DATE))
        else:
            reason = UnresolvedExplicitIdReason(
                skipped.get(condition, UnresolvedExplicitIdReason.NOT_MAPPED.value)
            )
            unresolved.append((instrument_id, reason))
    if resolved:
        discovery.merge_new_specs(resolved)
    logger.info(
        "explicit_polymarket_specs_fetched_live",
        extra={"n_resolved": len(resolved), "n_unresolved": len(unresolved)},
    )
    return tuple(resolved), tuple(unresolved)
