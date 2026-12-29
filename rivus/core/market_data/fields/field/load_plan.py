"""FieldLoadPlan — the catalog-resolved (field × instrument → client) plan.

Given a declared external field-name set (a strategy's ``required_fields``)
and an instrument universe, the resolver
queries the field catalog once per field and picks, for each covered instrument,
the best-``preference_rank`` :class:`FieldClientAvailability` row. The resulting
:class:`FieldLoadPlan` is the single artifact ``prewarm_field_data``
consumes: each selection already carries the chosen ``client``, the availability
window (``earliest_obs``/``latest_obs``, read from the coverage ledger), and the vendor
``fetch_field_id`` needed to materialize the parquet.

Coverage rule ("fail-loud vs skip"):

- A declared field with **zero** availability across the *entire* universe is a
  config error — a worldview declaring a field no client can serve — and raises
  :class:`FieldCoverageConfigError`.
- **Per-instrument** gaps within an otherwise-covered field (a newly-listed name
  with no fundamentals yet) are normal: that ``(field, instrument)`` cell is
  omitted and the run continues on the fields the instrument does have. Skips are
  logged, never fatal.

The catalog is injected (a :class:`FieldAvailabilityCatalog`) so tests pass a
fake and the load path never reaches for a global store.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Collection, Iterable, List, Mapping, Protocol

from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import FieldClientAvailability
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.ingestion.constant import read_storage_field_name

logger = logging.getLogger(__name__)

_QUERIED_IDS_SHOWN = 5


class FieldCoverageConfigError(ValueError):
    """Raised when a declared field has zero catalog availability over the universe.

    This is a worldview/config error (a declared field no client can serve for
    any instrument), distinct from an ordinary per-instrument gap which is
    skipped. The message names the field and the universe size so the operator
    can fix the declaration or register a serving client.
    """

    def __init__(
        self, field_name: str, universe: Collection[str], given_ids: Collection[str]
    ) -> None:
        queried = sorted(universe)[:_QUERIED_IDS_SHOWN]
        given = sorted(given_ids)[:_QUERIED_IDS_SHOWN]
        message = (
            f"Declared field {field_name!r} has no catalog availability for any of "
            f"the {len(universe)} instrument(s) in the universe (catalog keys queried, "
            f"first {len(queried)}: {queried}; ids as given: {given}). "
            "A strategy must not declare a field no client can serve; register an "
            "availability row or remove the field from the strategy's required_fields."
        )
        super().__init__(message)


class FieldAvailabilityCatalog(Protocol):
    """The single catalog capability the resolver needs (injected for tests).

    Structurally satisfied by :class:`rivus.core.market_data.catalog.field_store.FieldCatalogStore`;
    a test double implements only ``list_availabilities_for_fields``. The catalog MUST return
    only rows for the requested instruments: the resolver does not filter out-of-universe rows
    itself, the stores do.
    """

    def list_availabilities_for_fields(
        self, field_names: Collection[str], instrument_ids: Collection[str]
    ) -> dict[str, list[FieldClientAvailability]]: ...


@dataclass(frozen=True)
class FieldLoadPlan:
    """Catalog-resolved load plan for one run's effective external field set.

    ``effective_field_names`` is the declared set the plan was resolved for (the
    strategy's ``required_fields``). ``selections`` holds exactly one chosen
    :class:`FieldClientAvailability` per covered ``(field_name, instrument_id)``
    — the best-``preference_rank`` client with its availability window and vendor
    ``fetch_field_id``. Instruments with no availability for a field are absent
    from ``selections`` (partial coverage); a field with no covered instrument at
    all fails resolution loudly instead of yielding an empty plan.
    """

    effective_field_names: frozenset[str]
    selections: tuple[FieldClientAvailability, ...]

    def selections_for_field(self, field_name: str) -> tuple[FieldClientAvailability, ...]:
        """Return the chosen availability rows for one field, universe order."""
        return tuple(s for s in self.selections if s.field_name == field_name)

    def selections_for_instrument(self, instrument_id: str) -> tuple[FieldClientAvailability, ...]:
        """Return the chosen availability rows for one instrument across fields."""
        return tuple(s for s in self.selections if s.instrument_id == instrument_id)


def _canonical_broadcast_universes(
    effective: frozenset[str],
    broadcast_instruments_by_field: Mapping[str, Collection[str]] | None,
) -> dict[str, set[str]]:
    if not broadcast_instruments_by_field:
        return {}
    result: dict[str, set[str]] = {}
    for field_name, scoped_ids in broadcast_instruments_by_field.items():
        if field_name not in effective:
            continue
        canonical_scoped = {canonical_field_instrument_id(i) for i in scoped_ids}
        if canonical_scoped:
            result[field_name] = canonical_scoped
    return result


def list_read_availabilities_for_fields(
    catalog: FieldAvailabilityCatalog,
    field_names: Collection[str],
    instrument_ids: Collection[str],
) -> dict[str, list[FieldClientAvailability]]:
    """Query ``catalog`` under each field's active read storage name, re-keyed to public names."""
    unique_public = list(dict.fromkeys(field_names))
    storage_by_public = {name: read_storage_field_name(name) for name in unique_public}
    query_names = list(dict.fromkeys(storage_by_public.values()))
    raw = catalog.list_availabilities_for_fields(query_names, instrument_ids)
    result: dict[str, list[FieldClientAvailability]] = {}
    for public_name in unique_public:
        storage_name = storage_by_public[public_name]
        rows = raw[storage_name] if storage_name in raw else []
        if storage_name == public_name:
            result[public_name] = list(rows)
        else:
            result[public_name] = [
                row.model_copy(update={"field_name": public_name}) for row in rows
            ]
    return result


def select_best_availabilities_for_field(
    rows: Iterable[FieldClientAvailability],
    field_universe: set[str],
) -> dict[str, FieldClientAvailability]:
    """Select the lowest-``preference_rank`` non-``UNAVAILABLE`` row per instrument."""
    best_by_instrument: dict[str, FieldClientAvailability] = {}
    for row in rows:
        if row.instrument_id not in field_universe:
            continue
        # AC7a status-awareness invariant: an UNAVAILABLE row records "asked,
        # nothing there" (a DAILY-mode zero-coverage seed that found nothing)
        # — it must never become the selected serving client for this
        # instrument, or a plan consumer would try to prewarm/read a client
        # already known to have no data.
        if row.status is AvailabilityStatus.UNAVAILABLE:
            continue
        incumbent = best_by_instrument.get(row.instrument_id)
        if incumbent is None or row.preference_rank < incumbent.preference_rank:
            best_by_instrument[row.instrument_id] = row
    return best_by_instrument


def resolve_field_load_plan(
    field_names: Iterable[str],
    instrument_ids: Iterable[str],
    catalog: FieldAvailabilityCatalog,
    *,
    staged_on_demand: frozenset[str] = frozenset(),
    broadcast_instruments_by_field: Mapping[str, Collection[str]] | None = None,
) -> FieldLoadPlan:
    """Resolve the effective field set × universe against the catalog.

    The resolver reads the availability rows of every field for ``instrument_ids`` (plus any
    per-field broadcast ``RequestKey.SOURCE_OWNED`` keys in ``broadcast_instruments_by_field``)
    in one ``catalog.list_availabilities_for_fields`` call, then selects the
    lowest-``preference_rank`` row per instrument (rank 1 = best). A field covered for no
    universe instrument raises :class:`FieldCoverageConfigError`; per-instrument gaps are logged
    and skipped.

    Parameters
    ----------
    field_names:
        The effective external field-name set to resolve.
    instrument_ids:
        The run's instrument universe.
    catalog:
        Injected catalog providing per-field availability rows.
    staged_on_demand:
        Fields the caller fetches itself, so a universe with no row for them is not an error.
    broadcast_instruments_by_field:
        Optional mapping from broadcast ``SOURCE_OWNED`` field name to the source-owned series
        keys (e.g. ``macro_cpi``, ``macro_fomc``) that replace the bar-instrument universe for
        that field.

    Returns
    -------
    FieldLoadPlan
        The resolved plan; ``selections`` is empty only when ``field_names`` is
        empty (a bars-only run), never as a silent coverage degradation.
    """
    effective = frozenset(field_names)
    given_ids = tuple(instrument_ids)
    # Catalog availability rows are keyed by the canonical bare symbol (``AAPL``);
    # a run's universe carries venue-qualified bar ids (``tiingo_iex:AAPL``).
    # Match in the catalog's key space, or every equity field reads as zero
    # coverage. Selections therefore carry canonical ids, which is also what the
    # ingestion jobs and ``FieldStore`` key on.
    universe = {canonical_field_instrument_id(i) for i in given_ids}
    broadcast_universes = _canonical_broadcast_universes(effective, broadcast_instruments_by_field)
    query_instruments = set(universe)
    for scoped_universe in broadcast_universes.values():
        query_instruments.update(scoped_universe)
    selections: List[FieldClientAvailability] = []

    rows_by_field = list_read_availabilities_for_fields(
        catalog, sorted(effective), query_instruments
    )

    for field_name in sorted(effective):
        is_broadcast = field_name in broadcast_universes
        field_universe = broadcast_universes[field_name] if is_broadcast else universe
        best_by_instrument = select_best_availabilities_for_field(
            rows_by_field[field_name], field_universe
        )

        if not best_by_instrument and field_name not in staged_on_demand:
            field_given = (
                tuple(broadcast_instruments_by_field[field_name])
                if is_broadcast and broadcast_instruments_by_field is not None
                else given_ids
            )
            raise FieldCoverageConfigError(field_name, field_universe, field_given)

        skipped = sorted(field_universe - best_by_instrument.keys())
        if skipped:
            logger.info(
                "field_load_plan_partial_coverage",
                extra={
                    "field_name": field_name,
                    "covered": len(best_by_instrument),
                    "skipped": len(skipped),
                    "skipped_instruments": skipped,
                },
            )

        for instrument_id in sorted(best_by_instrument):
            selections.append(best_by_instrument[instrument_id])

    return FieldLoadPlan(effective_field_names=effective, selections=tuple(selections))
