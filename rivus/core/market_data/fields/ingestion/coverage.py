"""Catalog-derived instrument coverage — the ONE ingestion-scope resolution point.

Scope is resolved from the canonical instrument catalog intersected with each
source's own :class:`~.source_manifest.CatalogCoverage` declaration, NOT from
any worldview's ``universe`` x ``data_fields``: SEC has real data for AAPL whether or not
some worldview lists ``sec_earnings_8k_filing_ordinal``, so worldview-derived
scoping could never ingest an instrument nobody had declared. Every
active worldview's universe is already a subset
of the catalog.

Resolution happens exactly ONCE per run, inside the Batch job
(``rivus.entry.jobs.market_data.field_ingestion.logic.run``). The API-server dispatch path
(``rivus.entry.jobs.market_data.field_ingestion.ingestion_schedule``) writes only the
:class:`CoverageDeclaration`
into job meta and resolves nothing: two resolution sites drift, a fully-expanded
per-source instrument list approaches the item overflow limit on an item
rewritten on every status update, and a queued job would otherwise run against a
scope that went stale while it waited.

Instrument-id form (settled empirically; recorded here because getting it wrong
is silent):
    This module emits the BARE canonical ``CanonicalInstrument.instrument_id``
    (``AAPL``, ``SPY``) — never a ``us_equity:``-prefixed id.
    - It is what the catalog stores, and what real worldview universes carry.
      ``rivus.entry.workers.compute.eval_dispatch._covered_instruments_for_field``
      intersects availability-row ``instrument_id``s with a worldview universe,
      so prefixed rows would make every ingested row invisible to the
      alpha-eval dispatch gate.
    - Every vendor client on the scheduled path accepts the bare form:
      ``sec_xbrl_client.resolve_cik`` and ``sec_submissions_client.resolve_cik``
      document accepting either; ``polygon_reference_client`` and
      ``polygon_financials_client._polygon_ticker`` both ``removeprefix`` it;
      Tiingo/ORATS take bare tickers.
    - The ONE prefixed vocabulary is the ETF basket store (``BasketClient``
      parquet filenames and ``nport_edgar_client``'s ETF->CIK map). That is
      normalized at the basket boundary
      (``basket_client_source.BasketClientBasketSource``), which owns that
      vocabulary — never by prefixing here, which would reintroduce a hidden
      second id vocabulary in the ingestion path.

No ``rivus.entry.api.server`` import in this module or anything it imports (isolation scope:
compute containers are AI-free) — ``rivus.application.market_data.catalog.api`` reaches only
``rivus.core.market_data.catalog.store`` / ``rivus.application.compute.workers.config``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import cached_property
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Sequence

from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.constant import ALLOWED_INGEST_FREQUENCIES
from rivus.core.market_data.catalog.index_membership import IndexMembership
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AccessScope, AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.closure.constant import SKIP_FRACTION_LIMIT
from rivus.core.market_data.fields.ingestion.errors import StaleIngestMarkError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionSource,
)
from rivus.core.market_data.fields.ingestion.types import IndexScope


@dataclass(frozen=True)
class StaleIngestMark:
    instrument_id: str
    marked_at: datetime
    age_days: int


@dataclass(frozen=True)
class MarkedScopeResult:
    admitted: frozenset[str]
    stale: tuple[StaleIngestMark, ...]


logger = logging.getLogger(__name__)

# Resolves every catalog instrument in one asset class. Injected so the
# resolution is testable without a live catalog store and so the call count is
# assertable (see CatalogInstrumentSnapshot).
InstrumentLister = Callable[[AssetClass], Sequence[CanonicalInstrument]]

# Lists every ingest mark; CatalogInstrumentSnapshot scans it once per run.
MarkLister = Callable[[], Sequence[IngestMark]]


@dataclass(frozen=True)
class CoverageDeclaration:
    """A run's scope declaration: the asset-class allowlist and its as-of date.

    ``asset_classes`` is an allowlist that INTERSECTS with each source's own
    :class:`~.source_manifest.CatalogCoverage` — it can only narrow what a
    source declares, never widen it.

    ``as_of`` is passed explicitly (never ``date.today()`` inside this module)
    so the resolver stays pure and its dates are asserted, matching
    ``resolve_ingestion_plan``'s existing ``today`` discipline.

    ``index_scope_by_client`` narrows the named sources (by ``source.client``) to
    members of an index over a window. Defaulted to no scope because almost every
    run and source is unscoped; only the Tiingo statements source is scoped.
    """

    asset_classes: frozenset[AssetClass]
    as_of: date
    index_scope_by_client: tuple[tuple[str, IndexScope], ...] = ()


@dataclass(frozen=True)
class CatalogInstrumentSnapshot:
    """Resolves each :class:`AssetClass` from the catalog at most once per run.

    ``CatalogStore.list_instruments`` is an unfiltered ``query_prefix`` scan of
    every instrument row with a Python-side asset-class filter, so list once per
    distinct asset class, not once per source.

    A ``@dataclass(frozen=True)`` holding a private mutable dict mirrors
    :class:`~.source_manifest.SharedClientPool`: frozen-ness prevents
    reassigning the attribute, not mutating the dict — exactly the semantics
    needed. Construct one per run, never a module-level global: a
    process-lifetime cache would serve a stale universe to a long-lived worker.
    """

    lister: InstrumentLister
    mark_lister: MarkLister
    _cache: dict[AssetClass, tuple[CanonicalInstrument, ...]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def instruments_for(self, asset_class: AssetClass) -> tuple[CanonicalInstrument, ...]:
        if asset_class not in self._cache:
            self._cache[asset_class] = tuple(self.lister(asset_class))
        return self._cache[asset_class]

    @cached_property
    def marks(self) -> tuple[IngestMark, ...]:
        """Every ingest mark, scanned at most once per snapshot."""
        return tuple(self.mark_lister())


def _is_listed(instrument: CanonicalInstrument, as_of: date) -> bool:
    """True when ``instrument`` was still listed on ``as_of`` (inclusive boundary).

    An instrument delisted exactly ON ``as_of`` is still in scope, matching
    ``rivus.core.market_data.catalog.universe_asof``'s inclusive convention.
    """
    return instrument.delisting_date is None or instrument.delisting_date >= as_of


def _admitted_instrument_scopes(
    source_access_scope: AccessScope,
    coverage: CatalogCoverage,
) -> frozenset[AccessScope]:
    """Catalog instrument access scopes a source is permitted to resolve.

    ``AccessScope.PUBLIC`` sources can only ever resolve ``AccessScope.PUBLIC`` instruments.
    Non-public sources resolve over ``coverage.instrument_access_scopes`` intersected with
    ``{AccessScope.PUBLIC, source_access_scope}``.
    """
    return coverage.instrument_access_scopes & frozenset({AccessScope.PUBLIC, source_access_scope})


def marked_scope(
    client: str,
    frequency: IngestFrequency,
    candidate_ids: set[str],
    marks_read: Iterable[IngestMark],
    as_of: date,
) -> MarkedScopeResult:
    """The instruments marked at ``frequency``, checked against ``candidate_ids``.

    ``candidate_ids`` is the source's listed catalog coverage, so a marked id outside it is a mark
    the coverage no longer admits (not in the catalog, delisted, or another asset class). Such a
    stale mark is skipped (Standing Order 13): each is logged at ERROR with its age and returned in
    :attr:`MarkedScopeResult.stale`. Zero marked instruments is an empty scope, not an error
    (marks only choose what the crons pre-warm, so the run is skipped); more
    than ``SKIP_FRACTION_LIMIT`` of the marks being stale (so also all of them) raises
    ``StaleIngestMarkError``.
    """
    marks = {m.instrument_id: m for m in marks_read if frequency in m.frequencies}
    if not marks:
        logger.warning(
            "ingest_marks_none_skipped",
            extra={"client": client, "frequency": frequency.value},
        )
        return MarkedScopeResult(admitted=frozenset(), stale=())
    stale = tuple(
        StaleIngestMark(i, marks[i].marked_at, (as_of - marks[i].marked_at.date()).days)
        for i in sorted(set(marks) - candidate_ids)
    )
    for mark in stale:
        logger.error(
            "ingest_mark_stale_skipped",
            extra={
                "client": client,
                "frequency": frequency.value,
                "instrument_id": mark.instrument_id,
                "marked_at": mark.marked_at.isoformat(),
                "mark_age_days": mark.age_days,
            },
        )
    if len(stale) / len(marks) > SKIP_FRACTION_LIMIT:
        raise StaleIngestMarkError(
            f"{client}: {len(stale)} of {len(marks)} ingest marks at {frequency.value} are not "
            f"admitted by the source's listed catalog coverage, over the {SKIP_FRACTION_LIMIT:.0%} "
            f"limit: {[m.instrument_id for m in stale]}"
        )
    return MarkedScopeResult(admitted=frozenset(marks) & candidate_ids, stale=stale)


def resolve_marked_ids(
    client: str,
    coverage: CatalogCoverage,
    snapshot: CatalogInstrumentSnapshot,
    as_of: date,
    *,
    access_scope: AccessScope = AccessScope.PUBLIC,
) -> MarkedScopeResult:
    """What ``coverage`` admits through its ingest-mark dimension on ``as_of``.

    For callers that already hold an explicit request (the CLI's ``--instruments``) and so skip
    :func:`resolve_instruments_by_source`: same listed-catalog candidates, same
    :func:`marked_scope` checks, so the two paths cannot disagree.
    """
    frequency = coverage.requires_ingest_mark
    if frequency is None:
        raise ValueError(f"{client} coverage declares no ingest mark dimension")
    admitted_scopes = _admitted_instrument_scopes(access_scope, coverage)
    candidates = {
        instrument.instrument_id
        for asset_class in sorted(coverage.asset_classes)
        for instrument in snapshot.instruments_for(asset_class)
        if instrument.access_scope in admitted_scopes
        and (not coverage.listed_only or _is_listed(instrument, as_of))
    }
    excluded_scope_ids = frozenset(
        instrument.instrument_id
        for asset_class in sorted(coverage.asset_classes)
        for instrument in snapshot.instruments_for(asset_class)
        if instrument.access_scope not in admitted_scopes
    )
    # Instruments of another asset class that can carry this frequency (a US-equity 1h mark is
    # no stale mark of the OKX 1h bars).
    others = frozenset(
        instrument.instrument_id
        for asset_class, frequencies in ALLOWED_INGEST_FREQUENCIES.items()
        if frequency in frequencies and asset_class not in coverage.asset_classes
        for instrument in snapshot.instruments_for(asset_class)
    )
    if not coverage.own_marks_only:
        ignored = (others | excluded_scope_ids) - candidates
        own = [m for m in snapshot.marks if m.instrument_id not in ignored]
        return marked_scope(client, frequency, candidates, own, as_of)
    catalog = frozenset(
        instrument.instrument_id
        for asset_class in coverage.asset_classes
        for instrument in snapshot.instruments_for(asset_class)
        if instrument.access_scope in admitted_scopes
    )
    known = catalog | others | excluded_scope_ids
    for mark in snapshot.marks:
        if frequency in mark.frequencies and mark.instrument_id not in known:
            logger.warning(
                "ingest_mark_unknown_skipped",
                extra={"client": client, "instrument_id": mark.instrument_id},
            )
    own = [m for m in snapshot.marks if m.instrument_id in catalog]
    return marked_scope(client, frequency, candidates, own, as_of)


def resolve_admitted_ids(
    client: str,
    coverage: CatalogCoverage,
    snapshot: CatalogInstrumentSnapshot,
    as_of: date,
    *,
    access_scope: AccessScope = AccessScope.PUBLIC,
) -> MarkedScopeResult:
    """The marked instruments plus every listed instrument ``coverage`` admits unmarked."""
    admitted_scopes = _admitted_instrument_scopes(access_scope, coverage)
    marked = resolve_marked_ids(client, coverage, snapshot, as_of, access_scope=access_scope)
    unmarked = {
        instrument.instrument_id
        for asset_class in coverage.unmarked_asset_classes
        for instrument in snapshot.instruments_for(asset_class)
        if instrument.access_scope in admitted_scopes
        and instrument.exchange == coverage.unmarked_exchange
        and (not coverage.listed_only or _is_listed(instrument, as_of))
    }
    return MarkedScopeResult(admitted=marked.admitted | unmarked, stale=marked.stale)


def resolve_instruments_by_source(
    sources: Iterable[IngestionSource],
    declaration: CoverageDeclaration,
    snapshot: CatalogInstrumentSnapshot,
    memberships: Mapping[str, IndexMembership] = MappingProxyType({}),
) -> dict[str, tuple[str, ...]]:
    """Resolve each source's declared coverage into a concrete instrument list.

    Keyed by ``source.client``, matching ``resolve_ingestion_plan``'s
    ``instruments_by_source`` contract. A source whose effective asset-class set
    (its own declaration INTERSECTED with ``declaration.asset_classes``) is
    empty, or which resolves to no listed instrument, contributes NO key —
    matching that function's documented "no key => zero entries" behaviour.

    A source named in ``declaration.index_scope_by_client`` is further
    intersected with ``memberships[scope.etf_instrument_id].members_over(start,
    end)`` (former members included); a declared scope with no membership
    provided raises ``KeyError``, and a scope naming a client that is not among
    ``sources`` raises ``ValueError`` (a misspelled key would silently leave the
    source unscoped). For a scoped source the ``listed_only`` check is made at the
    scope's window start, not ``as_of``: an index member delisted during the
    window is a former member the scope exists to keep (survivorship).

    A source with an ``owned_scope`` resolves to exactly that scope when its coverage intersects
    the declaration, or when its own ``coverage.asset_classes`` is empty (a non-catalog vocabulary
    such as sports/prediction-market scopes) and ``declaration.asset_classes`` is non-empty, and to
    nothing otherwise; it is never expanded over the catalog.

    Ids are returned sorted and deduplicated, in the bare canonical form (see
    the module docstring).
    """
    source_list = list(sources)
    scopes = dict(declaration.index_scope_by_client)
    unknown = sorted(scopes.keys() - {source.client for source in source_list})
    if unknown:
        raise ValueError(
            f"index_scope_by_client names clients that are not registered sources: {unknown}"
        )
    resolved: dict[str, tuple[str, ...]] = {}
    for source in source_list:
        scope = scopes.get(source.client)
        listed_on = declaration.as_of if scope is None else scope.start
        effective = source.coverage.asset_classes & declaration.asset_classes
        if source.owned_scope:
            if effective or (not source.coverage.asset_classes and declaration.asset_classes):
                resolved[source.client] = tuple(sorted(source.owned_scope))
            continue
        admitted_scopes = _admitted_instrument_scopes(source.access_scope, source.coverage)
        instrument_ids: set[str] = set()
        for asset_class in sorted(effective):
            for instrument in snapshot.instruments_for(asset_class):
                if instrument.access_scope not in admitted_scopes:
                    continue
                if source.coverage.listed_only and not _is_listed(instrument, listed_on):
                    continue
                instrument_ids.add(instrument.instrument_id)
        if effective and source.coverage.requires_ingest_mark is not None:
            instrument_ids &= resolve_admitted_ids(
                source.client,
                source.coverage,
                snapshot,
                listed_on,
                access_scope=source.access_scope,
            ).admitted
        if scope is not None:
            members = memberships[scope.etf_instrument_id].members_over(scope.start, scope.end)
            catalog_ids = {
                instrument.instrument_id
                for asset_class in effective
                for instrument in snapshot.instruments_for(asset_class)
                if instrument.access_scope in admitted_scopes
            }
            # Not rivus.application.market_data.catalog.api.resolve_index_members_over: that owner
            # reads the
            # catalog store directly and raises on a member with no catalog row, while
            # this module resolves against the run's single CatalogInstrumentSnapshot
            # (the leaf package imports no rivus.* at module level). The members
            # dropped for lacking a catalog row are logged, never silent.
            without_catalog_row = sorted(members - catalog_ids) if effective else []
            if without_catalog_row:
                logger.info(
                    "field_ingestion_scope_members_without_catalog_row",
                    extra={
                        "client": source.client,
                        "etf_instrument_id": scope.etf_instrument_id,
                        "count": len(without_catalog_row),
                        "instrument_ids": without_catalog_row,
                    },
                )
            instrument_ids &= members
        if instrument_ids:
            resolved[source.client] = tuple(sorted(instrument_ids))
    return resolved
