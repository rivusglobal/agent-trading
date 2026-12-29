"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN NFL schedule fatigue & venue."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
    ESPN_NFL_AWAY_IS_POST_BYE,
    ESPN_NFL_AWAY_IS_SHORT_WEEK,
    ESPN_NFL_AWAY_REST_DAYS,
    ESPN_NFL_HOME_IS_POST_BYE,
    ESPN_NFL_HOME_IS_SHORT_WEEK,
    ESPN_NFL_HOME_REST_DAYS,
    ESPN_NFL_IS_NEUTRAL_SITE,
    ESPN_NFL_ROOF_TYPE,
    ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NFL_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS,
    ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NFL_SCHEDULE_FATIGUE_OWNED_SCOPE,
    ESPN_NFL_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS,
    ESPN_NFL_SURFACE,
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

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_NFL_HOME_REST_DAYS: (
        "Calendar days elapsed since the home NFL team's most recent completed competitive game "
        "(regular/postseason) strictly before kickoff (ET date delta), capped at 14.0 "
        "(season openers and >=14d layoffs = 14.0). Stamped strictly pre-kickoff at "
        "kickoff_utc - 3h on polymarket_sports:nfl-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    ESPN_NFL_AWAY_REST_DAYS: (
        "Calendar days elapsed since the away NFL team's most recent completed competitive game "
        "(regular/postseason) strictly before kickoff (ET date delta), capped at 14.0 "
        "(season openers and >=14d layoffs = 14.0). Stamped strictly pre-kickoff at "
        "kickoff_utc - 3h on polymarket_sports:nfl-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    ESPN_NFL_HOME_IS_SHORT_WEEK: (
        "1.0 if home NFL team completed a prior competitive game within <= 5 calendar days "
        "before target_et_date, else 0.0. Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
    ESPN_NFL_AWAY_IS_SHORT_WEEK: (
        "1.0 if away NFL team completed a prior competitive game within <= 5 calendar days "
        "before target_et_date, else 0.0. Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
    ESPN_NFL_HOME_IS_POST_BYE: (
        "1.0 if home NFL team returns from a bye week (>= 12 calendar days rest or regular-"
        "season week gap >= 2), else 0.0. Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
    ESPN_NFL_AWAY_IS_POST_BYE: (
        "1.0 if away NFL team returns from a bye week (>= 12 calendar days rest or regular-"
        "season week gap >= 2), else 0.0. Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
    ESPN_NFL_IS_NEUTRAL_SITE: (
        "1.0 if ESPN marks neutralSite=true (international / Super Bowl), else 0.0. "
        "Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
    ESPN_NFL_ROOF_TYPE: (
        "Static PIT-safe NFL stadium roof classification: 1.0=outdoors, 2.0=dome, "
        "3.0=retractable_unknown (never post-game open/closed). Stamped at kickoff_utc - 3h. "
        "EVENT / FFILL."
    ),
    ESPN_NFL_SURFACE: (
        "Static PIT-safe NFL stadium surface classification: 1.0=grass, 2.0=turf. "
        "Stamped at kickoff_utc - 3h. EVENT / FFILL."
    ),
}


def nfl_schedule_fatigue_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the nine pre-kickoff NFL schedule fatigue & venue :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_NFL_SCHEDULE_FATIGUE_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nfl_schedule_fatigue_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_NFL_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_NFL_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME,
    description=(
        "Zero-spend ESPN NFL pre-kickoff schedule fatigue (rest_days, is_short_week, "
        "is_post_bye, is_neutral_site) and static PIT-safe venue metadata (nfl_roof_type, "
        "nfl_surface) stamped at kickoff_utc - 3h on polymarket_sports:nfl-<slug>."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
