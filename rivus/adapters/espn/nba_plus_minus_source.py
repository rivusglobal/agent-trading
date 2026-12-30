"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN NBA plus-minus fields."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PLUS_MINUS,
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS,
    ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS,
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS,
    ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS,
    ESPN_NBA_PBP_FEATURES_OWNED_SCOPE,
    ESPN_NBA_PLUS_MINUS_CLI_NAME,
    ESPN_NBA_PLUS_MINUS_FIELD_NAMES,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily
from rivus.core.market_data.fields.types import AlignmentPolicy

_ON_COURT = (
    "mean of the five on-court players' plus-minus in this game so far, from score changes and "
    "tracked substitutions (free throws credited to the lineup at the foul); NaN when the tracked "
    "lineup is not five. Stamped at each play's monotonic ESPN UTC wallclock on "
    "polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
)
_PREV_STARTER = (
    "starters of the previous game of the season: mean of each one's box score plus-minus over "
    "their last 10 completed games; NaN unless all five have at least 5. Stamped at tipoff_utc - "
    "3h on polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS: "Home " + _ON_COURT,
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS: "Away " + _ON_COURT,
    ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS: "Home team, " + _PREV_STARTER,
    ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS: "Away team, " + _PREV_STARTER,
}


def nba_plus_minus_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the four NBA plus-minus EVENT :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_NBA_PLUS_MINUS_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_NBA_PLUS_MINUS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_NBA_PBP_FEATURES_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nba_plus_minus_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=0,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_NBA_PLUS_MINUS_CLI_NAME,
    description=(
        "Backfill-only free ESPN NBA plus-minus: in-game on-court mean from play-by-play and the "
        "pre-tipoff rolling mean of the previous game's starters, keyed via the Polymarket Gamma "
        "+ ESPN scoreboard join with ET-date fallback for pre-Polymarket and unmatched games; "
        "never reads summary.injuries[]."
    ),
)
