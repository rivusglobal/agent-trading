"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN Core API v2 open/close odds."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_CORE_ODDS,
    ESPN_CORE_ODDS_CLI_NAME,
    ESPN_CORE_ODDS_DAILY_MAX_WINDOW_DAYS,
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_CORE_ODDS_OWNED_SCOPE,
    ESPN_CORE_ODDS_SEED_LOOKBACK_DAYS,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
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
    ESPN_ODDS_OPEN_HOME_SPREAD: (
        "ESPN Core Odds opening home point spread in points (negative = home favored, "
        "positive = home underdog, 0.0 = pick'em). EVENT / FFILL; stamped at observed_at "
        "during pre-game capture or kickoff_utc - league.pre_game_window on backfill."
    ),
    ESPN_ODDS_OPEN_TOTAL: (
        "ESPN Core Odds opening over/under total points (strictly positive). EVENT / FFILL; "
        "stamped at observed_at during pre-game capture or kickoff_utc - league.pre_game_window "
        "on backfill."
    ),
    ESPN_ODDS_OPEN_HOME_MONEYLINE: (
        "ESPN Core Odds opening home team American moneyline (|ml| >= 100). EVENT / FFILL; "
        "stamped at observed_at during pre-game capture or kickoff_utc - league.pre_game_window "
        "on backfill."
    ),
    ESPN_ODDS_OPEN_AWAY_MONEYLINE: (
        "ESPN Core Odds opening away team American moneyline (|ml| >= 100). EVENT / FFILL; "
        "stamped at observed_at during pre-game capture or kickoff_utc - league.pre_game_window "
        "on backfill."
    ),
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB: (
        "ESPN Core Odds opening vig-removed home win probability in (0, 1), derived from paired "
        "opening home and away American moneylines. EVENT / FFILL; absent when either side lacks "
        "a moneyline."
    ),
    ESPN_ODDS_CLOSE_HOME_SPREAD: (
        "ESPN Core Odds closing home point spread in points (negative = home favored, "
        "positive = home underdog, 0.0 = pick'em). EVENT / FFILL; stamped strictly at "
        "kickoff_utc (never pre-game)."
    ),
    ESPN_ODDS_CLOSE_TOTAL: (
        "ESPN Core Odds closing over/under total points (strictly positive). EVENT / FFILL; "
        "stamped strictly at kickoff_utc (never pre-game)."
    ),
    ESPN_ODDS_CLOSE_HOME_MONEYLINE: (
        "ESPN Core Odds closing home team American moneyline (|ml| >= 100). EVENT / FFILL; "
        "stamped strictly at kickoff_utc (never pre-game)."
    ),
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE: (
        "ESPN Core Odds closing away team American moneyline (|ml| >= 100). EVENT / FFILL; "
        "stamped strictly at kickoff_utc (never pre-game)."
    ),
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB: (
        "ESPN Core Odds closing vig-removed home win probability in (0, 1), derived from paired "
        "closing home and away American moneylines. EVENT / FFILL; stamped strictly at "
        "kickoff_utc (never pre-game) and absent when either side lacks a moneyline."
    ),
}


def espn_core_odds_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the ten ESPN Core Odds opening and closing :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_CORE_ODDS_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_CORE_ODDS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_CORE_ODDS_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=espn_core_odds_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_CORE_ODDS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_CORE_ODDS_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    always_dry_run_manual=True,
    lists_own_instruments=True,
    cli_name=ESPN_CORE_ODDS_CLI_NAME,
    description=(
        "Free, zero-key ESPN Core API v2 opening and closing sportsbook odds (spread, total, "
        "home/away moneylines, devigged home win probability) for CBB, NFL, NBA, and NHL games, "
        "keyed by Rivus game instrument id (polymarket_sports:<slug>, polymarket_nba:<slug>) or "
        "espn:<league>:<event_id>. Dry-run by default; --execute writes."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
