"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN NBA in-game PBP features."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PBP_FEATURES,
    ESPN_NBA_AWAY_BLK,
    ESPN_NBA_AWAY_BONUS,
    ESPN_NBA_AWAY_EFG_PCT,
    ESPN_NBA_AWAY_FTR,
    ESPN_NBA_AWAY_MAX_PLAYER_FOULS,
    ESPN_NBA_AWAY_ON_COURT_MAX_FOULS,
    ESPN_NBA_AWAY_ORB_PCT,
    ESPN_NBA_AWAY_QUARTER_FOULS,
    ESPN_NBA_AWAY_STARTERS_ON_COURT,
    ESPN_NBA_AWAY_STL,
    ESPN_NBA_AWAY_TIMEOUTS_REMAINING,
    ESPN_NBA_AWAY_TIMEOUTS_USED,
    ESPN_NBA_AWAY_TOV_PCT,
    ESPN_NBA_HOME_BLK,
    ESPN_NBA_HOME_BONUS,
    ESPN_NBA_HOME_EFG_PCT,
    ESPN_NBA_HOME_FTR,
    ESPN_NBA_HOME_MAX_PLAYER_FOULS,
    ESPN_NBA_HOME_ON_COURT_MAX_FOULS,
    ESPN_NBA_HOME_ORB_PCT,
    ESPN_NBA_HOME_POSSESSION,
    ESPN_NBA_HOME_QUARTER_FOULS,
    ESPN_NBA_HOME_STARTERS_ON_COURT,
    ESPN_NBA_HOME_STL,
    ESPN_NBA_HOME_TIMEOUTS_REMAINING,
    ESPN_NBA_HOME_TIMEOUTS_USED,
    ESPN_NBA_HOME_TOV_PCT,
    ESPN_NBA_PBP_FEATURES_CLI_NAME,
    ESPN_NBA_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
    ESPN_NBA_PBP_FEATURES_OWNED_SCOPE,
    ESPN_NBA_PBP_FEATURES_SEED_LOOKBACK_DAYS,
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
    "Stamped at each play's monotonic ESPN UTC wallclock on polymarket_sports:nba-<slug>. "
    "EVENT / FFILL (UNBOUNDED_CARRY for strict causal 15s BarGrid parity)."
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_NBA_HOME_EFG_PCT: (
        "Home cumulative effective field goal percentage (FGM + 0.5*FG3M) / FGA; NaN before first "
        "FGA. " + _STAMP
    ),
    ESPN_NBA_AWAY_EFG_PCT: (
        "Away cumulative effective field goal percentage (FGM + 0.5*FG3M) / FGA; NaN before first "
        "FGA. " + _STAMP
    ),
    ESPN_NBA_HOME_TOV_PCT: (
        "Home cumulative turnover rate TOV / (FGA + 0.44*FTA + TOV); NaN before first possession "
        "denominator. " + _STAMP
    ),
    ESPN_NBA_AWAY_TOV_PCT: (
        "Away cumulative turnover rate TOV / (FGA + 0.44*FTA + TOV); NaN before first possession "
        "denominator. " + _STAMP
    ),
    ESPN_NBA_HOME_ORB_PCT: (
        "Home cumulative offensive rebound rate OREB_home / (OREB_home + DREB_away) using "
        "individual player rebounds (boxscore-exact); NaN when denominator is 0. " + _STAMP
    ),
    ESPN_NBA_AWAY_ORB_PCT: (
        "Away cumulative offensive rebound rate OREB_away / (OREB_away + DREB_home) using "
        "individual player rebounds (boxscore-exact); NaN when denominator is 0. " + _STAMP
    ),
    ESPN_NBA_HOME_FTR: (
        "Home cumulative free throw attempt rate FTA / FGA; NaN before first FGA. " + _STAMP
    ),
    ESPN_NBA_AWAY_FTR: (
        "Away cumulative free throw attempt rate FTA / FGA; NaN before first FGA. " + _STAMP
    ),
    ESPN_NBA_HOME_STL: (
        "Home cumulative steals parsed from away turnover plays ending in 'steals)'. " + _STAMP
    ),
    ESPN_NBA_AWAY_STL: (
        "Away cumulative steals parsed from home turnover plays ending in 'steals)'. " + _STAMP
    ),
    ESPN_NBA_HOME_BLK: (
        "Home cumulative blocks parsed from missed away field-goal plays containing ' blocks '. "
        + _STAMP
    ),
    ESPN_NBA_AWAY_BLK: (
        "Away cumulative blocks parsed from missed home field-goal plays containing ' blocks '. "
        + _STAMP
    ),
    ESPN_NBA_HOME_QUARTER_FOULS: (
        "Home team penalty fouls in the current period (resets each period; excludes offensive "
        "fouls, Offensive Foul Turnover, technical fouls, and Free Throw - Technical). " + _STAMP
    ),
    ESPN_NBA_AWAY_QUARTER_FOULS: (
        "Away team penalty fouls in the current period (resets each period; excludes offensive "
        "fouls, Offensive Foul Turnover, technical fouls, and Free Throw - Technical). " + _STAMP
    ),
    ESPN_NBA_HOME_BONUS: (
        "1.0 when the home team is in the NBA bonus (away has >=4 penalty fouls in Q1-Q4, >=3 in "
        "OT, or >=1 penalty foul in the final 2:00 of the period), else 0.0. " + _STAMP
    ),
    ESPN_NBA_AWAY_BONUS: (
        "1.0 when the away team is in the NBA bonus (home has >=4 penalty fouls in Q1-Q4, >=3 in "
        "OT, or >=1 penalty foul in the final 2:00 of the period), else 0.0. " + _STAMP
    ),
    ESPN_NBA_HOME_MAX_PLAYER_FOULS: (
        "Maximum cumulative personal fouls among all home players (includes offensive fouls, "
        "excludes Offensive Foul Turnover and technical fouls). " + _STAMP
    ),
    ESPN_NBA_AWAY_MAX_PLAYER_FOULS: (
        "Maximum cumulative personal fouls among all away players (includes offensive fouls, "
        "excludes Offensive Foul Turnover and technical fouls). " + _STAMP
    ),
    ESPN_NBA_HOME_ON_COURT_MAX_FOULS: (
        "Maximum cumulative personal fouls among home players currently on the court (initialized "
        "from boxscore starters, updated on Substitution IN/OUT). " + _STAMP
    ),
    ESPN_NBA_AWAY_ON_COURT_MAX_FOULS: (
        "Maximum cumulative personal fouls among away players currently on the court (initialized "
        "from boxscore starters, updated on Substitution IN/OUT). " + _STAMP
    ),
    ESPN_NBA_HOME_TIMEOUTS_USED: (
        "Cumulative net Full Timeouts charged to the home team (refunded on successful Coach's "
        "Challenge retaining timeout). " + _STAMP
    ),
    ESPN_NBA_AWAY_TIMEOUTS_USED: (
        "Cumulative net Full Timeouts charged to the away team (refunded on successful Coach's "
        "Challenge retaining timeout). " + _STAMP
    ),
    ESPN_NBA_HOME_TIMEOUTS_REMAINING: (
        "NBA-rule home timeouts remaining (start 7, cap 4 entering Q4, cap 2 at Q4 <=3:00, reset "
        "to 2 per OT period, clamped >=0). " + _STAMP
    ),
    ESPN_NBA_AWAY_TIMEOUTS_REMAINING: (
        "NBA-rule away timeouts remaining (start 7, cap 4 entering Q4, cap 2 at Q4 <=3:00, reset "
        "to 2 per OT period, clamped >=0). " + _STAMP
    ),
    ESPN_NBA_HOME_POSSESSION: (
        "Deterministic play-transition possession indicator: 1.0 if home holds possession after "
        "the play, 0.0 if away holds possession, NaN between periods or unknown. " + _STAMP
    ),
    ESPN_NBA_HOME_STARTERS_ON_COURT: (
        "Count of the home team's 5 original starters currently on the court (0.0-5.0; initialized "
        "from boxscore starter==True / causal pre-sub appearances, tracked via Substitution). "
        + _STAMP
    ),
    ESPN_NBA_AWAY_STARTERS_ON_COURT: (
        "Count of the away team's 5 original starters currently on the court (0.0-5.0; initialized "
        "from boxscore starter==True / causal pre-sub appearances, tracked via Substitution). "
        + _STAMP
    ),
}


def nba_pbp_features_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the 27 causal in-game NBA PBP EVENT :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_NBA_PBP_FEATURES_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_NBA_PBP_FEATURES,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_NBA_PBP_FEATURES_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nba_pbp_features_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_NBA_PBP_FEATURES_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_NBA_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_NBA_PBP_FEATURES_CLI_NAME,
    description=(
        "Zero-spend, unauthenticated ESPN NBA play-by-play causal in-game features "
        "(Four Factors, STL/BLK, quarter fouls/bonus, player & on-court max fouls, timeouts, "
        "play-transition possession, and starter/substitution active-lineup tracking) keyed on "
        "polymarket_sports:nba-<slug>; reuses espn/nba/summary/{slug}.json and never reads "
        "summary.injuries[]."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
