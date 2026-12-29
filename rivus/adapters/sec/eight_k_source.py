"""``SOURCE`` manifest of the ``sec_8k_items`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    SEC_8K_ACCESSION_FILER,
    SEC_8K_ACCESSION_SEQUENCE,
    SEC_8K_FIELD_NAMES,
    SEC_8K_ITEM_CODES,
    SEC_8K_ITEM_MASK,
    SEC_REPAIR_MAX_WINDOW_DAYS,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_8K_ITEMS,
    REFRESH_SWEEP_QUARTERLY_DAYS,
    SEC_XBRL_USER_AGENT_ENV,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_STAMP = (
    "One observation per exact-form 8-K (8-K/A excluded) filed by the symbol's registrant or "
    "its predecessors, stamped at the SEC acceptanceDateTime (point-in-time; a second filing "
    "accepted in the same instant is stamped 1 microsecond later). FFILL: a grid slot names the "
    "last 8-K visible at it, so read the stored series to see every filing."
)
_DESCRIPTIONS: dict[str, str] = {
    SEC_8K_ITEM_MASK: (
        "Item codes of the company's most recent SEC 8-K as a bit mask stored as a float: "
        "int(value) has bit i set when the filing carries item code i of "
        f"({', '.join(SEC_8K_ITEM_CODES)}); e.g. 2.02 is bit 6. 0 means the filing lists no "
        f"item. {_STAMP}"
    ),
    SEC_8K_ACCESSION_FILER: (
        "First part of the accession number of the company's most recent SEC 8-K. The accession "
        "is f'{int(sec_8k_accession_filer):010d}-{s // 1000000:02d}-{s % 1000000:06d}' with "
        f"s = int(sec_8k_accession_sequence). {_STAMP}"
    ),
    SEC_8K_ACCESSION_SEQUENCE: (
        "Year and sequence parts of the accession number of the company's most recent SEC 8-K, "
        f"as YY * 1000000 + NNNNNN; see sec_8k_accession_filer. {_STAMP}"
    ),
}


def sec_8k_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_DESCRIPTIONS[name],
        )
        for name in SEC_8K_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_SEC_8K_ITEMS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(sec_8k_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=400,
    daily_max_window_days=120,
    repair_max_window_days=SEC_REPAIR_MAX_WINDOW_DAYS,
    cli_name="sec-8k-items",
    description="SEC EDGAR 8-K item codes and accession numbers, stamped at acceptance time.",
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset({SecFormType.CURRENT_REPORT}),
    ),
)
