"""AccessScope isolation invariants for catalog-derived ingestion coverage resolution."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.index_membership import IndexMembership
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AccessScope, AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_admitted_ids,
    resolve_instruments_by_source,
    resolve_marked_ids,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IndexScope, IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_AS_OF = date(2026, 12, 20)
_MARKED_AT = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def _inst(
    instrument_id: str,
    asset_class: AssetClass = AssetClass.A_SHARE,
    *,
    access_scope: AccessScope = AccessScope.PUBLIC,
    exchange: str = "EXCH",
    delisting_date: date | None = None,
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=instrument_id,
        asset_class=asset_class,
        name=instrument_id,
        exchange=exchange,
        currency="USD",
        display_name=instrument_id,
        delisting_date=delisting_date,
        access_scope=access_scope,
    )


def _source(
    client: str,
    *,
    access_scope: AccessScope,
    coverage: CatalogCoverage,
) -> IngestionSource:
    return IngestionSource(
        client=client,
        shape=IngestionShape.WINDOW,
        schedule=SchedulePolicy.BACKFILL_AND_DAILY,
        family=IngestionFamily.FUNDAMENTALS_VENDORS,
        request_key=RequestKey.CATALOG_INSTRUMENT,
        coverage=coverage,
        field_definitions=(
            FieldDefinition(
                name=f"{client}_field",
                cadence=FieldCadence.DAILY,
                alignment_policy=AlignmentPolicy.FFILL,
                carry=UNBOUNDED_CARRY,
                description="Synthetic test field.",
                access_scope=access_scope,
            ),
        ),
        credentials=(),
        shared_client=None,
        seed_lookback_days=30,
        daily_max_window_days=30,
        cli_name=client.replace("_", "-"),
        description="Synthetic test source.",
        refresh=RefreshPolicy(
            cadence=FieldCadence.DAILY,
            safety_sweep_days=1,
            publication_dates=(),
            filing_forms=frozenset(),
        ),
        access_scope=access_scope,
    )


def _mark(instrument_id: str, freq: IngestFrequency = IngestFrequency.HOUR_1) -> IngestMark:
    return IngestMark(
        instrument_id=instrument_id,
        frequencies=frozenset({freq}),
        marked_by="operator",
        marked_at=_MARKED_AT,
        reason="test",
    )


class _StaticMembership(IndexMembership):
    def __init__(self, members: frozenset[str]) -> None:
        self._members = members

    def members_over(self, start: date, end: date) -> frozenset[str]:
        return self._members


def test_public_source_never_receives_internal_research_instruments() -> None:
    instruments = (
        _inst("PUB_A", access_scope=AccessScope.PUBLIC),
        _inst("PUB_B", access_scope=AccessScope.PUBLIC),
        _inst("INT_A", access_scope=AccessScope.INTERNAL_RESEARCH),
        _inst("INT_B", access_scope=AccessScope.INTERNAL_RESEARCH),
    )
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: instruments if ac is AssetClass.A_SHARE else (),
        mark_lister=lambda: (),
    )
    public_source = _source(
        "public_vendor",
        access_scope=AccessScope.PUBLIC,
        coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=True),
    )

    resolved = resolve_instruments_by_source(
        (public_source,),
        CoverageDeclaration(asset_classes=frozenset({AssetClass.A_SHARE}), as_of=_AS_OF),
        snapshot,
    )

    assert resolved == {"public_vendor": ("PUB_A", "PUB_B")}


def test_internal_research_instruments_resolve_only_to_matching_internal_sources() -> None:
    instruments = (
        _inst("PUB_A", access_scope=AccessScope.PUBLIC),
        _inst("INT_A", access_scope=AccessScope.INTERNAL_RESEARCH),
        _inst(
            "INT_DELISTED",
            access_scope=AccessScope.INTERNAL_RESEARCH,
            delisting_date=date(2025, 6, 30),
        ),
    )
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: instruments if ac is AssetClass.A_SHARE else (),
        mark_lister=lambda: (),
    )
    public_source = _source(
        "public_vendor",
        access_scope=AccessScope.PUBLIC,
        coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    )
    internal_over_public = _source(
        "internal_public_catalog_vendor",
        access_scope=AccessScope.INTERNAL_RESEARCH,
        coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    )
    internal_only = _source(
        "internal_only_vendor",
        access_scope=AccessScope.INTERNAL_RESEARCH,
        coverage=CatalogCoverage(
            asset_classes=frozenset({AssetClass.A_SHARE}),
            listed_only=False,
            instrument_access_scopes=frozenset({AccessScope.INTERNAL_RESEARCH}),
        ),
    )
    internal_both = _source(
        "internal_both_vendor",
        access_scope=AccessScope.INTERNAL_RESEARCH,
        coverage=CatalogCoverage(
            asset_classes=frozenset({AssetClass.A_SHARE}),
            listed_only=True,
            instrument_access_scopes=frozenset({AccessScope.PUBLIC, AccessScope.INTERNAL_RESEARCH}),
        ),
    )

    resolved = resolve_instruments_by_source(
        (public_source, internal_over_public, internal_only, internal_both),
        CoverageDeclaration(asset_classes=frozenset({AssetClass.A_SHARE}), as_of=_AS_OF),
        snapshot,
    )

    assert resolved == {
        "public_vendor": ("PUB_A",),
        "internal_public_catalog_vendor": ("PUB_A",),
        "internal_only_vendor": ("INT_A", "INT_DELISTED"),
        "internal_both_vendor": ("INT_A", "PUB_A"),
    }


def test_source_manifest_rejects_public_source_declaring_internal_instrument_scope() -> None:
    with pytest.raises(ValueError, match="instrument_access_scopes"):
        _source(
            "public_leak_probe",
            access_scope=AccessScope.PUBLIC,
            coverage=CatalogCoverage(
                asset_classes=frozenset({AssetClass.A_SHARE}),
                listed_only=True,
                instrument_access_scopes=frozenset({AccessScope.INTERNAL_RESEARCH}),
            ),
        )

    with pytest.raises(ValueError, match="instrument_access_scopes must be non-empty"):
        CatalogCoverage(
            asset_classes=frozenset({AssetClass.A_SHARE}),
            listed_only=True,
            instrument_access_scopes=frozenset(),
        )


@pytest.mark.parametrize("own_marks_only", [False, True])
def test_marked_and_unmarked_resolution_isolates_access_scopes(own_marks_only: bool) -> None:
    instruments = (
        _inst("PUB_MARKED", AssetClass.US_EQUITY, access_scope=AccessScope.PUBLIC, exchange="EX1"),
        _inst(
            "PUB_UNMARKED", AssetClass.US_EQUITY, access_scope=AccessScope.PUBLIC, exchange="EX2"
        ),
        _inst(
            "INT_MARKED",
            AssetClass.US_EQUITY,
            access_scope=AccessScope.INTERNAL_RESEARCH,
            exchange="EX1",
        ),
        _inst(
            "INT_UNMARKED",
            AssetClass.US_EQUITY,
            access_scope=AccessScope.INTERNAL_RESEARCH,
            exchange="EX2",
        ),
    )
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: instruments if ac is AssetClass.US_EQUITY else (),
        mark_lister=lambda: (_mark("PUB_MARKED"), _mark("INT_MARKED")),
    )
    public_coverage = CatalogCoverage(
        asset_classes=frozenset({AssetClass.US_EQUITY}),
        listed_only=True,
        requires_ingest_mark=IngestFrequency.HOUR_1,
        own_marks_only=own_marks_only,
        unmarked_asset_classes=frozenset({AssetClass.US_EQUITY}),
        unmarked_exchange="EX2",
    )
    internal_coverage = CatalogCoverage(
        asset_classes=frozenset({AssetClass.US_EQUITY}),
        listed_only=True,
        requires_ingest_mark=IngestFrequency.HOUR_1,
        own_marks_only=own_marks_only,
        unmarked_asset_classes=frozenset({AssetClass.US_EQUITY}),
        unmarked_exchange="EX2",
        instrument_access_scopes=frozenset({AccessScope.INTERNAL_RESEARCH}),
    )

    public_marked = resolve_marked_ids("pub", public_coverage, snapshot, _AS_OF)
    public_admitted = resolve_admitted_ids("pub", public_coverage, snapshot, _AS_OF)
    internal_admitted = resolve_admitted_ids(
        "int",
        internal_coverage,
        snapshot,
        _AS_OF,
        access_scope=AccessScope.INTERNAL_RESEARCH,
    )
    # Defense in depth: direct PUBLIC calls still block non-public coverage scopes.
    blocked_public = resolve_admitted_ids(
        "blocked",
        internal_coverage,
        snapshot,
        _AS_OF,
        access_scope=AccessScope.PUBLIC,
    )

    assert public_marked.admitted == frozenset({"PUB_MARKED"})
    assert public_marked.stale == ()
    assert public_admitted.admitted == frozenset({"PUB_MARKED", "PUB_UNMARKED"})
    assert internal_admitted.admitted == frozenset({"INT_MARKED", "INT_UNMARKED"})
    assert internal_admitted.stale == ()
    assert blocked_public.admitted == frozenset()


def test_index_scope_excludes_internal_rows_from_public_source() -> None:
    instruments = (
        _inst("PUB_A", AssetClass.US_EQUITY, access_scope=AccessScope.PUBLIC),
        _inst("INT_A", AssetClass.US_EQUITY, access_scope=AccessScope.INTERNAL_RESEARCH),
    )
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: instruments if ac is AssetClass.US_EQUITY else (),
        mark_lister=lambda: (),
    )
    public_source = _source(
        "scoped_public",
        access_scope=AccessScope.PUBLIC,
        coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.US_EQUITY}),
        as_of=_AS_OF,
        index_scope_by_client=(
            ("scoped_public", IndexScope("us_equity:SPY", date(2026, 1, 1), _AS_OF)),
        ),
    )

    resolved = resolve_instruments_by_source(
        (public_source,),
        declaration,
        snapshot,
        memberships={"us_equity:SPY": _StaticMembership(frozenset({"PUB_A", "INT_A"}))},
    )

    assert resolved == {"scoped_public": ("PUB_A",)}
