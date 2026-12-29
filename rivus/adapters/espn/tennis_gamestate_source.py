"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN tennis game/set state."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_TENNIS_GAMESTATE,
    ESPN_TENNIS_DAILY_MAX_WINDOW_DAYS,
    ESPN_TENNIS_FEED_DELAY_S,
    ESPN_TENNIS_GAMES_P1,
    ESPN_TENNIS_GAMES_P2,
    ESPN_TENNIS_GAMESTATE_CLI_NAME,
    ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
    ESPN_TENNIS_IN_TIEBREAK,
    ESPN_TENNIS_IS_BACKFILL,
    ESPN_TENNIS_OWNED_SCOPE,
    ESPN_TENNIS_SEED_LOOKBACK_DAYS,
    ESPN_TENNIS_SERVER,
    ESPN_TENNIS_SET_NO,
    ESPN_TENNIS_SETS_WON_P1,
    ESPN_TENNIS_SETS_WON_P2,
    ESPN_TENNIS_STATUS,
    ESPN_TENNIS_TIEBREAK_P1,
    ESPN_TENNIS_TIEBREAK_P2,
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
    "Stamped at the time this client observed the ESPN scoreboard (ESPN publishes no event "
    "time), on polymarket_sports:(atp|wta)-<slug>; player 1 is the slug's first surname. "
    "EVENT / FFILL (UNBOUNDED_CARRY). Rows from the final-linescore backfill are not "
    "bar-aligned in-match state (see tennis_is_backfill)."
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_TENNIS_STATUS: "Match status: 0 = pre-match, 1 = in play, 2 = final. " + _STAMP,
    ESPN_TENNIS_SET_NO: "Current set number (sets ESPN lists; final set once finished). " + _STAMP,
    ESPN_TENNIS_GAMES_P1: "Games won by player 1 in the current set. " + _STAMP,
    ESPN_TENNIS_GAMES_P2: "Games won by player 2 in the current set. " + _STAMP,
    ESPN_TENNIS_SETS_WON_P1: "Completed sets won by player 1. " + _STAMP,
    ESPN_TENNIS_SETS_WON_P2: "Completed sets won by player 2. " + _STAMP,
    ESPN_TENNIS_IN_TIEBREAK: (
        "1.0 while the current set is in a tiebreak (ESPN lists tiebreak points, or games are "
        "6-6), else 0.0. " + _STAMP
    ),
    ESPN_TENNIS_TIEBREAK_P1: "Player 1 tiebreak points in the current set; NaN if none. " + _STAMP,
    ESPN_TENNIS_TIEBREAK_P2: "Player 2 tiebreak points in the current set; NaN if none. " + _STAMP,
    ESPN_TENNIS_SERVER: (
        "Serving player (1.0 = player 1, 2.0 = player 2); NaN when ESPN lists no server "
        "(live-only flag). " + _STAMP
    ),
    ESPN_TENNIS_FEED_DELAY_S: (
        "Seconds since this client's previous poll of the match, written when the state "
        "changed: the longest the new state can have existed before it was observed. ESPN "
        "publishes no event time, so its own publication lag is not measured. Live rows only."
    ),
    ESPN_TENNIS_IS_BACKFILL: (
        "1.0 on the final linescore written by the dated-scoreboard backfill (stamped when "
        "fetched, a post-match state, not bar-aligned in-match state); 0.0 on live polls."
    ),
}


def espn_tennis_gamestate_field_definitions() -> tuple[FieldDefinition, ...]:
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_TENNIS_GAMESTATE_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_TENNIS_GAMESTATE,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_TENNIS_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=espn_tennis_gamestate_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_TENNIS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_TENNIS_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_TENNIS_GAMESTATE_CLI_NAME,
    description=(
        "Zero-spend, unauthenticated ESPN ATP/WTA singles scoreboard game/set state (set "
        "number, games, sets won, tiebreak, server, status) joined by surname and date to "
        "polymarket_sports:(atp|wta)-<slug>. The scheduled run backfills final linescores; "
        "a live poll is the dedicated mode of an explicit slug dated today or later, or the "
        "scheduled live job (run_espn_tennis_live_job) over every slug within a day of today."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
