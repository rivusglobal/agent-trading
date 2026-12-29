"""``SOURCE`` manifest of the ``sec_form4`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.sec.constant import (
    REFRESH_SWEEP_FORM4_DAYS,
    SEC_FORM4_FIELD_NAMES,
    SEC_FORM4_INSIDER_BUYER_COUNT,
    SEC_FORM4_INSIDER_SELLER_COUNT,
    SEC_FORM4_NET_INSIDER_NOTIONAL,
    SEC_FORM4_OFFICER_NOTIONAL_SHARE,
    SEC_REPAIR_MAX_WINDOW_DAYS,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_FORM4,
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

_SEC_FORM4_SEED_LOOKBACK_DAYS = 400


_SEC_FORM4_DAILY_MAX_WINDOW_DAYS = 120


_SEC_FORM4_FIELD_DESCRIPTIONS: dict[str, str] = {
    SEC_FORM4_NET_INSIDER_NOTIONAL: (
        "Net value in US dollars of insiders' open-market buys minus sales on the latest Form 4 "
        "filing date; positive means net buying. Grants, gifts, tax withholding and option "
        "exercises are excluded. Stamped at the last SEC acceptance of that day and carried "
        "forward; empty before the first such filing."
    ),
    SEC_FORM4_INSIDER_BUYER_COUNT: (
        "Number of insiders who bought on the open market on the latest Form 4 filing date. "
        "Stamped and carried forward like sec_form4_net_insider_notional."
    ),
    SEC_FORM4_INSIDER_SELLER_COUNT: (
        "Number of insiders who sold on the open market on the latest Form 4 filing date. Stamped"
        " and carried forward like sec_form4_net_insider_notional."
    ),
    SEC_FORM4_OFFICER_NOTIONAL_SHARE: (
        "Share, from 0 to 1, of open-market buy and sale value on the latest Form 4 filing date "
        "that came from officers. Empty when that value is zero. Stamped and carried forward like"
        " sec_form4_net_insider_notional."
    ),
}


_SEC_FORM4_FIELD_CADENCE: dict[str, FieldCadence] = {
    name: FieldCadence.EVENT for name in SEC_FORM4_FIELD_NAMES
}


def sec_form4_field_definitions() -> list[FieldDefinition]:
    """Return the four SEC Form 4 :class:`FieldDefinition`s (see module docstring)."""
    return [
        FieldDefinition(
            name=name,
            cadence=_SEC_FORM4_FIELD_CADENCE[name],
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_SEC_FORM4_FIELD_DESCRIPTIONS[name],
        )
        for name in SEC_FORM4_FIELD_NAMES
    ]


SOURCE = IngestionSource(
    client=CLIENT_SEC_FORM4,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.SEC,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(sec_form4_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=SEC_XBRL_USER_AGENT_ENV,
            secret_group="rivus/{env}/sec_xbrl",
            secret_json_field="user_agent",
            is_secret=False,
        ),
    ),
    shared_client=ClientKey.SEC_EDGAR,
    seed_lookback_days=_SEC_FORM4_SEED_LOOKBACK_DAYS,
    daily_max_window_days=_SEC_FORM4_DAILY_MAX_WINDOW_DAYS,
    repair_max_window_days=SEC_REPAIR_MAX_WINDOW_DAYS,
    cli_name="sec-form4",
    description=(
        "SEC EDGAR Form 4 insider-transaction fields, derived from cached "
        "filing artifacts via PeriodCacheCoordinator (sec_form4_net_insider_notional, "
        "sec_form4_insider_buyer_count, sec_form4_insider_seller_count, "
        "sec_form4_officer_notional_share)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_FORM4_DAYS,
        publication_dates=(),
        filing_forms=frozenset({SecFormType.INSIDER_TRANSACTION}),
    ),
)
