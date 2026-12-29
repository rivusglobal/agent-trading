"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN NFL in-game PBP features."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_PBP_FEATURES,
    ESPN_NFL_AWAY_COMPLETIONS,
    ESPN_NFL_AWAY_NET_PASS_YARDS,
    ESPN_NFL_AWAY_PASS_ATTEMPTS,
    ESPN_NFL_AWAY_PENALTY_YARDS,
    ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_AWAY_QB_CHANGED,
    ESPN_NFL_AWAY_QB_STARTED,
    ESPN_NFL_AWAY_RUSH_ATTEMPTS,
    ESPN_NFL_AWAY_RUSH_YARDS,
    ESPN_NFL_AWAY_SACKS_TAKEN,
    ESPN_NFL_AWAY_TIMEOUTS_REMAINING,
    ESPN_NFL_AWAY_TIMEOUTS_USED,
    ESPN_NFL_AWAY_TURNOVERS,
    ESPN_NFL_HOME_COMPLETIONS,
    ESPN_NFL_HOME_NET_PASS_YARDS,
    ESPN_NFL_HOME_PASS_ATTEMPTS,
    ESPN_NFL_HOME_PENALTY_YARDS,
    ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_HOME_QB_CHANGED,
    ESPN_NFL_HOME_QB_STARTED,
    ESPN_NFL_HOME_RUSH_ATTEMPTS,
    ESPN_NFL_HOME_RUSH_YARDS,
    ESPN_NFL_HOME_SACKS_TAKEN,
    ESPN_NFL_HOME_TIMEOUTS_REMAINING,
    ESPN_NFL_HOME_TIMEOUTS_USED,
    ESPN_NFL_HOME_TURNOVERS,
    ESPN_NFL_PBP_FEATURES_CLI_NAME,
    ESPN_NFL_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_NFL_PBP_FEATURES_OWNED_SCOPE,
    ESPN_NFL_PBP_FEATURES_SEED_LOOKBACK_DAYS,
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
    "Stamped at each play's monotonic ESPN UTC wallclock on polymarket_sports:nfl-<slug>. "
    "EVENT / FFILL (UNBOUNDED_CARRY for strict causal 1m BarGrid parity)."
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_NFL_HOME_TIMEOUTS_USED: (
        "Cumulative team timeouts charged to home (includes unsuccessful Coach's Challenge "
        "timeouts). " + _STAMP
    ),
    ESPN_NFL_AWAY_TIMEOUTS_USED: (
        "Cumulative team timeouts charged to away (includes unsuccessful Coach's Challenge "
        "timeouts). " + _STAMP
    ),
    ESPN_NFL_HOME_TIMEOUTS_REMAINING: (
        "NFL-rule home timeouts remaining (3 per half resetting at Q1/Q3; 2 per OT in regular "
        "season, 3 per 2 OT periods in postseason). " + _STAMP
    ),
    ESPN_NFL_AWAY_TIMEOUTS_REMAINING: (
        "NFL-rule away timeouts remaining (3 per half resetting at Q1/Q3; 2 per OT in regular "
        "season, 3 per 2 OT periods in postseason). " + _STAMP
    ),
    ESPN_NFL_HOME_PASS_ATTEMPTS: (
        "Home cumulative causal pass attempts (excludes sacks and No Play penalties). " + _STAMP
    ),
    ESPN_NFL_AWAY_PASS_ATTEMPTS: (
        "Away cumulative causal pass attempts (excludes sacks and No Play penalties). " + _STAMP
    ),
    ESPN_NFL_HOME_COMPLETIONS: (
        "Home cumulative causal completions (includes pass+fumble completions, excludes No Play). "
        + _STAMP
    ),
    ESPN_NFL_AWAY_COMPLETIONS: (
        "Away cumulative causal completions (includes pass+fumble completions, excludes No Play). "
        + _STAMP
    ),
    ESPN_NFL_HOME_NET_PASS_YARDS: (
        "Home cumulative sack- and penalty-corrected net passing yards (scrimmage pass yards minus "
        "sack yards lost; uncorrupted by dead-ball penalty or fumble-return yardage). " + _STAMP
    ),
    ESPN_NFL_AWAY_NET_PASS_YARDS: (
        "Away cumulative sack- and penalty-corrected net passing yards (scrimmage pass yards minus "
        "sack yards lost; uncorrupted by dead-ball penalty or fumble-return yardage). " + _STAMP
    ),
    ESPN_NFL_HOME_RUSH_ATTEMPTS: (
        "Home cumulative causal rush attempts (excludes sacks and No Play penalties). " + _STAMP
    ),
    ESPN_NFL_AWAY_RUSH_ATTEMPTS: (
        "Away cumulative causal rush attempts (excludes sacks and No Play penalties). " + _STAMP
    ),
    ESPN_NFL_HOME_RUSH_YARDS: (
        "Home cumulative sack- and penalty-corrected rushing yards. " + _STAMP
    ),
    ESPN_NFL_AWAY_RUSH_YARDS: (
        "Away cumulative sack- and penalty-corrected rushing yards. " + _STAMP
    ),
    ESPN_NFL_HOME_SACKS_TAKEN: (
        "Home cumulative sacks taken (includes Sack Opp Fumble Recovery plays). " + _STAMP
    ),
    ESPN_NFL_AWAY_SACKS_TAKEN: (
        "Away cumulative sacks taken (includes Sack Opp Fumble Recovery plays). " + _STAMP
    ),
    ESPN_NFL_HOME_TURNOVERS: (
        "Home cumulative offensive & special-teams fumble/INT turnovers lost. " + _STAMP
    ),
    ESPN_NFL_AWAY_TURNOVERS: (
        "Away cumulative offensive & special-teams fumble/INT turnovers lost. " + _STAMP
    ),
    ESPN_NFL_HOME_PENALTY_YARDS: (
        "Home cumulative accepted penalty yards committed by home. " + _STAMP
    ),
    ESPN_NFL_AWAY_PENALTY_YARDS: (
        "Away cumulative accepted penalty yards committed by away. " + _STAMP
    ),
    ESPN_NFL_HOME_QB_STARTED: (
        "1.0 once home's first Core /plays QB participant is observed, else 0.0. " + _STAMP
    ),
    ESPN_NFL_AWAY_QB_STARTED: (
        "1.0 once away's first Core /plays QB participant is observed, else 0.0. " + _STAMP
    ),
    ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED: (
        "1.0 once Q1 elapsed >= 3:00 (clock <= 12:00 or Q2+) and home's starting Core /plays QB "
        "has been observed and remains unchanged, else 0.0. " + _STAMP
    ),
    ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED: (
        "1.0 once Q1 elapsed >= 3:00 (clock <= 12:00 or Q2+) and away's starting Core /plays QB "
        "has been observed and remains unchanged, else 0.0. " + _STAMP
    ),
    ESPN_NFL_HOME_QB_CHANGED: (
        "1.0 once Core /plays observes a second home QB after home's starter, else 0.0. " + _STAMP
    ),
    ESPN_NFL_AWAY_QB_CHANGED: (
        "1.0 once Core /plays observes a second away QB after away's starter, else 0.0. " + _STAMP
    ),
}


def nfl_pbp_features_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the 26 causal in-game NFL PBP EVENT :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_NFL_PBP_FEATURES,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_NFL_PBP_FEATURES_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nfl_pbp_features_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_NFL_PBP_FEATURES_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_NFL_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_NFL_PBP_FEATURES_CLI_NAME,
    description=(
        "Zero-spend, unauthenticated ESPN NFL play-by-play causal in-game features "
        "(timeouts remaining, sack/fumble/penalty-corrected box stats, and Core /plays Q1+3m "
        "QB confirmation & starting-QB tracking) keyed on polymarket_sports:nfl-<slug>; "
        "strictly never reads summary.injuries[]."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
