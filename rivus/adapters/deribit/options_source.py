"""``SOURCE`` manifest of the ``deribit_options`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.deribit.constant import CLIENT_DERIBIT_OPTIONS
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_DERIBIT_FIELD_DESCRIPTIONS: dict[str, str] = {
    IV_25P_30D: (
        "25-delta put implied vol, 30-day tenor: decimal (e.g. 0.65 for 65% IV), "
        "from Deribit's raw percent mark_iv/100, bilinearly interpolated to the "
        "30-day/25-delta point from the real expiries/strikes in one book-summary "
        "snapshot (crypto rows; ORATS owns the equity rows of this field)."
    ),
    IV_25C_30D: (
        "25-delta call implied vol, 30-day tenor: decimal (e.g. 0.65 for 65% IV), "
        "from Deribit's raw percent mark_iv/100, bilinearly interpolated to the "
        "30-day/25-delta point from the real expiries/strikes in one book-summary "
        "snapshot (crypto rows; ORATS owns the equity rows of this field)."
    ),
}


def deribit_options_field_definitions() -> list[FieldDefinition]:
    """Return the ``IV_25P_30D``/``IV_25C_30D`` :class:`FieldDefinition`s (DAILY / FFILL).

    Must match ORATS's registered cadence/alignment exactly, or
    ``register_definitions`` raises ``ConflictingFieldDefinitionError``.
    """
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_DERIBIT_FIELD_DESCRIPTIONS[name],
        )
        for name in (IV_25P_30D, IV_25C_30D)
    ]


SOURCE = IngestionSource(
    client=CLIENT_DERIBIT_OPTIONS,
    shape=IngestionShape.AS_OF,
    schedule=SchedulePolicy.DAILY_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.CRYPTO_PERP}), listed_only=True),
    field_definitions=tuple(deribit_options_field_definitions()),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=1,
    cli_name="deribit-options",
    description=(
        "Deribit options-IV 30d/25-delta daily fields (crypto rows of IV_25P_30D/IV_25C_30D)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
