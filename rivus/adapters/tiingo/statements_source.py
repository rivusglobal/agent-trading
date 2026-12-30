"""``SOURCE`` manifest of the ``tiingo_statements`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.tiingo.constant import (
    TIINGO_DAILY_MAX_WINDOW_DAYS,
    TIINGO_HISTORY_FLOOR,
    TIINGO_PLAN_UPGRADE_DATE,
    TIINGO_TOKEN_ENV,
)
from rivus.adapters.tiingo.statement_fields import TIINGO_STATEMENT_FIELDS
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import CLIENT_TIINGO_STATEMENTS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily
from rivus.core.market_data.fields.types import AlignmentPolicy


def tiingo_statement_field_definitions() -> list[FieldDefinition]:
    """Return the statement :class:`FieldDefinition`s (QUARTERLY / FFILL)."""
    return [
        FieldDefinition(
            name=spec.field_name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=spec.description,
        )
        for spec in TIINGO_STATEMENT_FIELDS
    ]


SOURCE = IngestionSource(
    client=CLIENT_TIINGO_STATEMENTS,
    shape=IngestionShape.WINDOW,
    # MANUAL_ONLY until a BACKFILL of the intended scope has completed. Changing this
    # also requires a DAILY S&P 500 scope in rivus/entry/jobs/market_data/field_ingestion/logic.py
    # (see the module docstring).
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.US_EQUITY}), listed_only=True),
    field_definitions=tuple(tiingo_statement_field_definitions()),
    credentials=(
        VendorCredential(
            env_var=TIINGO_TOKEN_ENV,
            secret_group="rivus/{env}/tiingo",
            secret_json_field="api_key",
        ),
    ),
    shared_client=None,
    seed_lookback_days=None,
    seed_start=TIINGO_HISTORY_FLOOR,
    daily_max_window_days=TIINGO_DAILY_MAX_WINDOW_DAYS,
    cli_name="tiingo-statements",
    description="Tiingo quarterly statement fields (manual BACKFILL first).",
    measured_after=TIINGO_PLAN_UPGRADE_DATE,
)
