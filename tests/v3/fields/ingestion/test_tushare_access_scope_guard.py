"""Registry and schema guards for Tushare access scope and internal-research isolation."""

from __future__ import annotations

import pytest

from rivus.adapters.local.ingestion_sources import LOCAL_INGESTION_SOURCES
from rivus.adapters.tushare.constant import (
    DAILY_BASIC_FIELD_NAMES,
    HK_HOLD_FIELD_NAMES,
    MARGIN_DETAIL_FIELD_NAMES,
    STOCK_BASIC_FIELD_NAMES,
)
from rivus.core.market_data.bars.cold_store_prefix_hook import is_mirror_eligible_bar_key
from rivus.core.market_data.bars.market_mirror import (
    INTERNAL_BARS_PREFIX,
    INTERNAL_TUSHARE_BARS_PREFIX,
    INTERNAL_TUSHARE_CLIENT_PREFIX,
    is_mirror_excluded_bar_key,
)
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AccessScope, AssetClass
from rivus.core.market_data.clients.constant import (
    INTERNAL_TUSHARE_INSTRUMENT_PREFIXES,
    INTERNAL_TUSHARE_VENUES,
    TUSHARE_ASHARE_INSTRUMENT_PREFIX,
    TUSHARE_ASHARE_VENUE,
    TUSHARE_INDEX_INSTRUMENT_PREFIX,
    TUSHARE_INDEX_VENUE,
    TUSHARE_INSTRUMENT_PREFIXES,
    TUSHARE_VENUES,
)
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_RESTRICTED_NON_TUSHARE_EXACT_FIELDS = frozenset(
    {
        "ashare_up_limit",
        "ashare_down_limit",
        "ashare_is_suspended",
        "ashare_is_st",
        "ashare_adj_factor",
        "ashare_pre_close",
    }
)
_RESTRICTED_NON_TUSHARE_FIELD_PREFIXES = ("ashare_pit_", "ashare_sw_")
_TUSHARE_EXACT_FIELDS = frozenset(
    {
        *DAILY_BASIC_FIELD_NAMES,
        *MARGIN_DETAIL_FIELD_NAMES,
        *STOCK_BASIC_FIELD_NAMES,
        *HK_HOLD_FIELD_NAMES,
    }
)
_TUSHARE_CLIENT_NAMES = frozenset(
    {
        "tushare_daily_basic",
        "tushare_margin_detail",
        "tushare_stock_basic",
        "tushare_hk_hold",
    }
)
_TUSHARE_CLIENT_PREFIXES = ("tushare_", "tushare_ashare", "tushare_index")


def _is_restricted_non_tushare_field_name(name: str) -> bool:
    return name in _RESTRICTED_NON_TUSHARE_EXACT_FIELDS or name.startswith(
        _RESTRICTED_NON_TUSHARE_FIELD_PREFIXES
    )


def _is_tushare_client_name(client: str) -> bool:
    return client.startswith(_TUSHARE_CLIENT_PREFIXES)


def test_access_scope_defaults_to_public() -> None:
    defn = FieldDefinition(
        name="public_test_field",
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="Public test field.",
    )
    inst = CanonicalInstrument(
        instrument_id="yfinance_equity:AAPL",
        asset_class=AssetClass.US_EQUITY,
        name="AAPL",
        exchange="NASDAQ",
        currency="USD",
        display_name="Apple Inc.",
    )
    assert AccessScope.PUBLIC == "public"
    assert AccessScope.INTERNAL_RESEARCH == "internal_research"
    assert defn.access_scope is AccessScope.PUBLIC
    assert inst.access_scope is AccessScope.PUBLIC


def test_tushare_namespace_and_mirror_exclusion_constants() -> None:
    assert TUSHARE_ASHARE_VENUE == "tushare_ashare"
    assert TUSHARE_INDEX_VENUE == "tushare_index"
    assert TUSHARE_ASHARE_INSTRUMENT_PREFIX == "tushare_ashare:"
    assert TUSHARE_INDEX_INSTRUMENT_PREFIX == "tushare_index:"
    assert TUSHARE_VENUES == frozenset({"tushare_ashare", "tushare_index"})
    assert set(TUSHARE_INSTRUMENT_PREFIXES) == {"tushare_ashare:", "tushare_index:"}
    assert INTERNAL_TUSHARE_VENUES == TUSHARE_VENUES
    assert INTERNAL_TUSHARE_INSTRUMENT_PREFIXES == TUSHARE_INSTRUMENT_PREFIXES
    assert INTERNAL_BARS_PREFIX == "internal_bars/"
    assert INTERNAL_TUSHARE_BARS_PREFIX == "internal_bars/tushare/"
    assert INTERNAL_TUSHARE_CLIENT_PREFIX == "tushare_"

    assert is_mirror_excluded_bar_key("internal_bars/tushare/600519.SH/1d.parquet")
    assert is_mirror_excluded_bar_key("internal_bars/other_vendor/AAA/1d.parquet")
    assert not is_mirror_excluded_bar_key("bar/consolidated/tushare_ashare:600519.SH/1d.parquet")
    assert not is_mirror_excluded_bar_key("bar/compact/tushare_index:000300.SH/1d.parquet")
    assert not is_mirror_excluded_bar_key("tushare_daily_basic/600519.SH")
    assert not is_mirror_excluded_bar_key("bar/consolidated/yfinance_equity:SPY/1d.parquet")

    assert is_mirror_eligible_bar_key("bar/consolidated/tushare_ashare:600519.SH/1d.parquet")
    assert is_mirror_eligible_bar_key("bar/compact/tushare_index:000300.SH/1d.parquet")
    assert not is_mirror_eligible_bar_key("internal_bars/other_vendor/AAA/1d.parquet")
    assert not is_mirror_eligible_bar_key("internal_bars/tushare/600519.SH/1d.parquet")


def test_all_registered_tushare_sources_and_fields_use_public_scope() -> None:
    sources = list(LOCAL_INGESTION_SOURCES.values())
    tushare_sources = [
        source
        for source in sources
        if _is_tushare_client_name(source.client) or source.shared_client is ClientKey.TUSHARE
    ]
    assert {source.client for source in tushare_sources} == _TUSHARE_CLIENT_NAMES

    seen_tushare_fields: set[str] = set()
    for source in tushare_sources:
        assert source.access_scope is AccessScope.PUBLIC, (
            f"Tushare source {source.client!r} must declare AccessScope.PUBLIC"
        )
        for defn in source.field_definitions:
            assert defn.access_scope is AccessScope.PUBLIC, (
                f"Tushare field {defn.name!r} on {source.client!r} must declare AccessScope.PUBLIC"
            )
            seen_tushare_fields.add(defn.name)

    assert seen_tushare_fields == _TUSHARE_EXACT_FIELDS

    for source in sources:
        if source.client in _TUSHARE_CLIENT_NAMES:
            continue
        for defn in source.field_definitions:
            if _is_restricted_non_tushare_field_name(defn.name):
                assert defn.access_scope is AccessScope.INTERNAL_RESEARCH, (
                    f"Restricted non-Tushare field {defn.name!r} on {source.client!r} "
                    "must declare AccessScope.INTERNAL_RESEARCH"
                )


def test_non_tushare_internal_research_source_remains_restricted() -> None:
    restricted_field = FieldDefinition(
        name="internal_vendor_probe",
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="Non-Tushare internal-research probe field.",
        access_scope=AccessScope.INTERNAL_RESEARCH,
    )
    source = IngestionSource(
        client="other_internal_probe",
        shape=IngestionShape.WINDOW,
        schedule=SchedulePolicy.MANUAL_ONLY,
        family=IngestionFamily.FUNDAMENTALS_VENDORS,
        request_key=RequestKey.CATALOG_INSTRUMENT,
        coverage=CatalogCoverage(
            asset_classes=frozenset({AssetClass.US_EQUITY}),
            listed_only=True,
            instrument_access_scopes=frozenset({AccessScope.INTERNAL_RESEARCH}),
        ),
        field_definitions=(restricted_field,),
        credentials=(),
        shared_client=None,
        seed_lookback_days=30,
        daily_max_window_days=30,
        cli_name="other-internal-probe",
        description="Non-Tushare internal-research probe source.",
        refresh=RefreshPolicy(
            cadence=FieldCadence.DAILY,
            safety_sweep_days=7,
            publication_dates=(),
            filing_forms=frozenset(),
        ),
        access_scope=AccessScope.INTERNAL_RESEARCH,
    )
    assert source.access_scope is AccessScope.INTERNAL_RESEARCH
    assert all(
        defn.access_scope is AccessScope.INTERNAL_RESEARCH for defn in source.field_definitions
    )


def test_ingestion_source_rejects_mismatched_field_access_scope() -> None:
    public_field = FieldDefinition(
        name="internal_leak_probe",
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="Should fail when registered on an internal source as PUBLIC.",
        access_scope=AccessScope.PUBLIC,
    )
    with pytest.raises(ValueError, match="mismatched field access_scope"):
        IngestionSource(
            client="internal_probe",
            shape=IngestionShape.WINDOW,
            schedule=SchedulePolicy.BACKFILL_AND_DAILY,
            family=IngestionFamily.FUNDAMENTALS_VENDORS,
            request_key=RequestKey.CATALOG_INSTRUMENT,
            coverage=CatalogCoverage(
                asset_classes=frozenset({AssetClass.A_SHARE}),
                listed_only=True,
            ),
            field_definitions=(public_field,),
            credentials=(),
            shared_client=None,
            seed_lookback_days=30,
            daily_max_window_days=30,
            cli_name="internal-probe",
            description="Probe source.",
            refresh=RefreshPolicy(
                cadence=FieldCadence.DAILY,
                safety_sweep_days=7,
                publication_dates=(),
                filing_forms=frozenset(),
            ),
            access_scope=AccessScope.INTERNAL_RESEARCH,
        )
