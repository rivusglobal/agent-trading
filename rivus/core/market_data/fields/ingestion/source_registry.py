"""The ingestion-source registry every per-vendor-site derivation reads.

The explicit import list of each vendor module's ``SOURCE`` constant lives in
``rivus.entry.jobs.market_data.field_ingestion.source_catalog`` (never ``pkgutil``
auto-discovery): a source that
is not listed there is not registered, a fail-loud gap and not a silently auto-discovered vendor
job. The entry point installs the validated mapping through :func:`set_ingestion_sources`;
:func:`ingestion_sources` raises until it has.

Every other per-vendor site (``definitions.py``, ``cli.py``, ``field_prewarm.py``, the scheduler
builtin) derives from this module instead of hand-declaring its own vendor list.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.ingestion.constant import SHARED_SERIES_CLIENTS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionSource, SchedulePolicy
from rivus.core.market_data.fields.ingestion.types import IngestionFamily

_sources: Mapping[str, IngestionSource] | None = None


def index_ingestion_sources(sources: Sequence[IngestionSource]) -> Mapping[str, IngestionSource]:
    """Key ``sources`` by client and refuse an inconsistent registry."""
    indexed = {source.client: source for source in sources}
    unpolicied = tuple(
        source.client
        for source in indexed.values()
        if source.schedule is not SchedulePolicy.MANUAL_ONLY and source.refresh is None
    )
    if unpolicied:
        # A scheduled source with no RefreshPolicy would fall back to the observation-date
        # planning that refresh policies replaced, and sort ahead of every policy entry.
        raise ValueError(f"Scheduled ingestion sources without a RefreshPolicy: {unpolicied}")
    for group in SHARED_SERIES_CLIENTS:
        families = {indexed[client].family for client in group if client in indexed}
        if len(families) > 1:
            raise ValueError(
                f"Sources sharing series files span families {sorted(families)}: {sorted(group)}"
            )
    return indexed


def set_ingestion_sources(sources: Mapping[str, IngestionSource]) -> None:
    """Install the registered sources, as ``index_ingestion_sources`` built them."""
    global _sources
    _sources = sources


def known_external_field_names() -> frozenset[str]:
    """External field names declared on installed ingestion sources (empty before ``compose()``)."""
    if _sources is None:
        return frozenset()
    return frozenset(defn.name for source in _sources.values() for defn in source.field_definitions)


def ingestion_sources() -> Mapping[str, IngestionSource]:
    """The registered sources by client; raises when the entry point has not installed them."""
    if _sources is None:
        raise RuntimeError(
            "ingestion sources are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _sources


def scheduled_families() -> tuple[IngestionFamily, ...]:
    """Families with at least one source on the daily cron, in enum order.

    A family with none would submit a job that can only fail ``EmptyIngestionRunError``.
    """
    scheduled = {
        s.family
        for s in ingestion_sources().values()
        if s.schedule is not SchedulePolicy.MANUAL_ONLY
    }
    return tuple(f for f in IngestionFamily if f in scheduled)


def get_source(client: str) -> IngestionSource:
    """Return the registered :class:`IngestionSource` for ``client``.

    Raises ``KeyError`` on a miss — never a default, never a silent skip. A
    caller that needs to tolerate an unregistered client must catch this
    explicitly and say why.
    """
    return ingestion_sources()[client]


def is_source_owned_field(field_name: str) -> bool:
    """True iff ``field_name`` belongs to a ``RequestKey.SOURCE_OWNED`` source.

    Field prewarm never dispatches these; the closure parent verifies their stored
    series instead (``field_prewarm.verify_field_series``).
    """
    return any(
        definition.name == field_name
        for source in ingestion_sources().values()
        if source.request_key is RequestKey.SOURCE_OWNED
        for definition in source.field_definitions
    )


def broadcast_instruments_for_field(field_name: str) -> tuple[str, ...]:
    """Broadcast series keys for ``field_name`` across ``broadcast_scope`` sources, sorted."""
    keys: set[str] = set()
    for source in ingestion_sources().values():
        keys.update(source.broadcast_scope_for_field(field_name))
    return tuple(sorted(keys))


def is_broadcast_source_owned_field(field_name: str) -> bool:
    """True iff ``field_name`` is served under broadcast ``RequestKey.SOURCE_OWNED`` keys."""
    return bool(broadcast_instruments_for_field(field_name))


def broadcast_instruments_by_field(field_names: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each broadcast ``SOURCE_OWNED`` field in ``field_names`` to its sorted series keys."""
    out: dict[str, tuple[str, ...]] = {}
    for name in dict.fromkeys(field_names):
        keys = broadcast_instruments_for_field(name)
        if keys:
            out[name] = keys
    return out


def asset_classes_with_source_for_field(field_name: str) -> frozenset[AssetClass] | None:
    """Asset classes some registered source can produce ``field_name`` for.

    The union of ``coverage.asset_classes`` over every source declaring
    ``field_name`` -- but only over sources whose scope is catalog-derived.
    ``CatalogCoverage(asset_classes=frozenset())`` (declared by
    the ``MANUAL_ONLY`` microstructure and funding jobs) means the source's own instrument
    vocabulary is not catalog-canonical, per ``CatalogCoverage``'s own docstring -- UNKNOWN
    scope, not EMPTY scope. A source like that can still genuinely produce the
    field for any asset class via a manual run; it is simply not
    catalog-schedulable.

    Returns ``None`` when at least one source declaring ``field_name`` has
    this unknown scope -- callers (``compute_field_coverage``) must treat
    ``None`` as "cannot rule any asset class out", never as "supported by
    nothing". Returns the real (possibly empty) union of known scopes only
    when every declaring source's scope is catalog-derived.
    """
    covered: set[AssetClass] = set()
    for source in ingestion_sources().values():
        if not any(defn.name == field_name for defn in source.field_definitions):
            continue
        if not source.coverage.asset_classes:
            return None
        covered |= source.coverage.asset_classes
    return frozenset(covered)
