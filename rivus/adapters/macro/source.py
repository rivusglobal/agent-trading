"""``SOURCE`` and ``BLS_SOURCE`` manifests and their ``FieldDefinition`` builders."""

from __future__ import annotations

from dataclasses import replace

from rivus.adapters.macro.constant import (
    CLIENT_MACRO_RELEASE,
    CLIENT_MACRO_RELEASE_BLS,
    MACRO_ACTUAL,
    MACRO_BLS_SCOPE,
    MACRO_DAILY_MAX_WINDOW_DAYS,
    MACRO_FOMC_INSTRUMENT,
    MACRO_IS_UNSCHEDULED,
    MACRO_OWNED_SCOPE,
    MACRO_REF_PERIOD,
    MACRO_RELEASE_BLS_CLI_NAME,
    MACRO_RELEASE_CLI_NAME,
    MACRO_RELEASE_FIELD_NAMES,
    MACRO_SEED_LOOKBACK_DAYS,
    MACRO_SERIES_FIELD_NAMES,
    MACRO_SERIES_OWNED_SCOPE,
    MACRO_SURPRISE_Z,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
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

_STAMP = (
    "First print only, read from the publisher's own release and stamped at its release instant "
    "(UTC) on macro_cpi, macro_ppi, macro_nfp (BLS), macro_gdp, macro_pce (BEA) or "
    "macro_retail_sales (Census). Later revisions are not stored. EVENT / FFILL "
    "(UNBOUNDED_CARRY). No consensus is carried."
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    MACRO_ACTUAL: "Headline first print. Month on month percent, seasonally adjusted: CPI-U, "
    "final demand PPI, PCE price index, retail and food services sales. Real GDP: percent at an "
    "annual rate (advance estimate). macro_nfp: change in nonfarm payrolls, thousands of jobs. "
    + _STAMP,
    MACRO_REF_PERIOD: "Reference period start as YYYYMM (a quarter starts in 01/04/07/10). "
    + _STAMP,
    MACRO_SURPRISE_Z: "macro_actual as a z-score against the previous 12 first prints of the "
    "same series (a trend surprise, not a consensus surprise); NaN under 6 priors. " + _STAMP,
    MACRO_IS_UNSCHEDULED: "On macro_fomc only: 1.0 for the statement of an unscheduled "
    "meeting, 0.0 for a scheduled one, stamped at the statement's release instant (UTC). "
    "EVENT / FFILL (UNBOUNDED_CARRY).",
}


def macro_release_field_definitions(
    names: tuple[str, ...] = MACRO_RELEASE_FIELD_NAMES,
) -> tuple[FieldDefinition, ...]:
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in names
    )


SOURCE = IngestionSource(
    client=CLIENT_MACRO_RELEASE,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=MACRO_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=macro_release_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=MACRO_SEED_LOOKBACK_DAYS,
    daily_max_window_days=MACRO_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=True,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    broadcast_scope=True,
    broadcast_scope_by_field=(
        *((name, MACRO_SERIES_OWNED_SCOPE) for name in MACRO_SERIES_FIELD_NAMES),
        (MACRO_IS_UNSCHEDULED, (MACRO_FOMC_INSTRUMENT,)),
    ),
    cli_name=MACRO_RELEASE_CLI_NAME,
    description=(
        "First-print real GDP and PCE price index (BEA news releases) and advance retail sales "
        "(Census release tables) at their release instants, a first-print-vs-trend surprise "
        "z-score (no consensus), and Fed FOMC "
        "statement instants with unscheduled meetings flagged. No API key."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)

# Its own source: each release is one bls.gov page, so its runs are capped in requests.
BLS_SOURCE = replace(
    SOURCE,
    client=CLIENT_MACRO_RELEASE_BLS,
    owned_scope=MACRO_BLS_SCOPE,
    broadcast_scope_by_field=(),
    field_definitions=macro_release_field_definitions(MACRO_SERIES_FIELD_NAMES),
    cli_name=MACRO_RELEASE_BLS_CLI_NAME,
    description=(
        "First-print CPI, PPI and nonfarm payrolls (BLS news releases) at their release instants "
        "and a first-print-vs-trend surprise z-score (no consensus). A run requests bls.gov once "
        "per release in its window plus the 12 before it: at most 42 requests daily. No API key."
    ),
)
