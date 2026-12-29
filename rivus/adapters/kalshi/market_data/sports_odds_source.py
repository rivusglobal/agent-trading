"""Shared ``FieldDefinition`` and ``IngestionSource`` builders for Kalshi sports odds sources."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_PREGAME_T2M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T30M_HOME_PROB,
    KALSHI_SPORTS_BAR_FIELD_NAMES,
    KALSHI_SPORTS_EVENT_FIELD_NAMES,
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
    KALSHI_HOME_MID: (
        "Kalshi sports (NFL, NBA, NHL, CBB & Tennis) 1-minute home-team/player YES midpoint "
        "probability (yes_bid.close + yes_ask.close)/2 in [0, 1], keyed on "
        "polymarket_sports:<slug> and stamped strictly at candlestick end_period_ts (UTC). BAR / "
        "FFILL (UNBOUNDED_CARRY for 1m & 15s BarGrid compatibility); emits NaN when bid or ask "
        "is missing or crossed."
    ),
    KALSHI_HOME_BID: (
        "Kalshi sports (NFL, NBA, NHL, CBB & Tennis) 1-minute home-team/player YES closing bid "
        "in [0, 1], keyed on polymarket_sports:<slug> and stamped strictly at end_period_ts "
        "(UTC). BAR / FFILL (UNBOUNDED_CARRY); emits NaN when bid or ask is missing or crossed."
    ),
    KALSHI_HOME_ASK: (
        "Kalshi sports (NFL, NBA, NHL, CBB & Tennis) 1-minute home-team/player YES closing ask "
        "in [0, 1], keyed on polymarket_sports:<slug> and stamped strictly at end_period_ts "
        "(UTC). BAR / FFILL (UNBOUNDED_CARRY); emits NaN when bid or ask is missing or crossed."
    ),
    KALSHI_HOME_VOLUME: (
        "Kalshi sports (NFL, NBA, NHL, CBB & Tennis) 1-minute home-team/player contract volume "
        "flow, keyed on polymarket_sports:<slug> and stamped strictly at end_period_ts (UTC). "
        "BAR / LAST_IN_GRID (avoids 4x duplication on 15s BarGrids)."
    ),
    KALSHI_HOME_OPEN_INTEREST: (
        "Kalshi sports (NFL, NBA, NHL, CBB & Tennis) 1-minute home-team/player contract open "
        "interest level, keyed on polymarket_sports:<slug> and stamped strictly at end_period_ts "
        "(UTC). BAR / FFILL (UNBOUNDED_CARRY)."
    ),
    KALSHI_PREGAME_T30M_HOME_PROB: (
        "Uncontaminated Kalshi pre-start (pre-kickoff / pre-tipoff / pre-match) home-team/player "
        "YES midpoint probability stamped strictly at start_utc - 30m (latest valid 1m bar with "
        "end_period_ts <= start_utc - 30m within 180m lookback). EVENT / FFILL."
    ),
    KALSHI_PREGAME_T10M_HOME_PROB: (
        "Uncontaminated Kalshi pre-start (pre-kickoff / pre-tipoff / pre-match) home-team/player "
        "YES midpoint probability stamped strictly at start_utc - 10m (latest valid 1m bar with "
        "end_period_ts <= start_utc - 10m within 180m lookback). EVENT / FFILL."
    ),
    KALSHI_PREGAME_T2M_HOME_PROB: (
        "Uncontaminated Kalshi pre-start (pre-kickoff / pre-tipoff / pre-match) home-team/player "
        "YES midpoint probability stamped strictly at start_utc - 2m (latest valid 1m bar with "
        "end_period_ts <= start_utc - 2m within 180m lookback). EVENT / FFILL."
    ),
}

_BAR_ALIGNMENT_BY_FIELD: dict[str, AlignmentPolicy] = {
    KALSHI_HOME_MID: AlignmentPolicy.FFILL,
    KALSHI_HOME_BID: AlignmentPolicy.FFILL,
    KALSHI_HOME_ASK: AlignmentPolicy.FFILL,
    KALSHI_HOME_VOLUME: AlignmentPolicy.LAST_IN_GRID,
    KALSHI_HOME_OPEN_INTEREST: AlignmentPolicy.FFILL,
}


@dataclass(frozen=True)
class KalshiSportsSourceConfig:
    """Per-league manifest attributes for building a Kalshi sports ``IngestionSource``."""

    client: str
    cli_name: str
    owned_scope: tuple[str, ...]
    seed_lookback_days: int
    daily_max_window_days: int
    description: str
    always_dry_run_manual: bool = False


def kalshi_sports_odds_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the shared five 1m BAR and three pre-start EVENT :class:`FieldDefinition`s."""
    bar_defs = tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.BAR,
            alignment_policy=_BAR_ALIGNMENT_BY_FIELD[name],
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in KALSHI_SPORTS_BAR_FIELD_NAMES
    )
    event_defs = tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in KALSHI_SPORTS_EVENT_FIELD_NAMES
    )
    return (*bar_defs, *event_defs)


def build_kalshi_sports_source(config: KalshiSportsSourceConfig) -> IngestionSource:
    """Build a scheduled zero-spend Kalshi sports ``IngestionSource`` sharing the 8 odds fields."""
    return IngestionSource(
        client=config.client,
        shape=IngestionShape.WINDOW,
        schedule=SchedulePolicy.BACKFILL_AND_DAILY,
        family=IngestionFamily.MARKET_DERIVED,
        request_key=RequestKey.SOURCE_OWNED,
        owned_scope=config.owned_scope,
        coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
        field_definitions=kalshi_sports_odds_field_definitions(),
        credentials=(),
        shared_client=None,
        seed_lookback_days=config.seed_lookback_days,
        daily_max_window_days=config.daily_max_window_days,
        serves_older_rows=False,
        intraday=False,
        dry_run_backfill=True,
        always_dry_run_manual=config.always_dry_run_manual,
        lists_own_instruments=True,
        cli_name=config.cli_name,
        description=config.description,
        refresh=RefreshPolicy(
            cadence=FieldCadence.BAR,
            safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
            publication_dates=(),
            filing_forms=frozenset(),
        ),
    )
