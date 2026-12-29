"""``SOURCE`` manifest and ``FieldDefinition`` builders for tennis pre-match enrichment."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_TENNIS_PREMATCH,
    ESPN_TENNIS_BEST_OF,
    ESPN_TENNIS_DAILY_MAX_WINDOW_DAYS,
    ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS,
    ESPN_TENNIS_IS_INDOOR,
    ESPN_TENNIS_IS_QUALIFYING,
    ESPN_TENNIS_OWNED_SCOPE,
    ESPN_TENNIS_P1_LAST_MATCH_GAMES,
    ESPN_TENNIS_P1_LAST_MATCH_SETS,
    ESPN_TENNIS_P1_PRIOR_GAMES_7D,
    ESPN_TENNIS_P1_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P1_SEED,
    ESPN_TENNIS_P2_LAST_MATCH_GAMES,
    ESPN_TENNIS_P2_LAST_MATCH_SETS,
    ESPN_TENNIS_P2_PRIOR_GAMES_7D,
    ESPN_TENNIS_P2_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P2_SEED,
    ESPN_TENNIS_PREMATCH_CLI_NAME,
    ESPN_TENNIS_PREMATCH_FIELD_NAMES,
    ESPN_TENNIS_ROUND_TO_FINAL,
    ESPN_TENNIS_SEED_LOOKBACK_DAYS,
    ESPN_TENNIS_SURFACE,
    ESPN_TENNIS_TIER,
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
    "Known before the match: stamped 2 h before the Gamma gameStartTime on "
    "polymarket_sports:(atp|wta)-<slug>; player 1 is the slug's first surname. EVENT / FFILL "
    "(UNBOUNDED_CARRY). No observation where the value is unknown."
)
_TOURNAMENT = "From the Gamma title's tournament via the checked-in table (never ESPN). "
_ESPN = "ESPN ATP/WTA scoreboard (Tour and WTA 125 only; no ATP Challengers). "
_WORKLOAD = (
    "completed singles matches of the ESPN scoreboard that started over 8 h before the stamp, "
    "within the 7 days before the match; walkovers excluded. "
)

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_TENNIS_TIER: (
        _TOURNAMENT
        + "Tier: 1 Grand Slam, 2 Masters 1000 / WTA 1000, 3 Tour 500, 4 Tour 250, 5 Tour "
        "Finals, 6 Challenger / WTA 125, 7 Slam juniors, 8 exhibition (Laver Cup, Next Gen). "
        + _STAMP
    ),
    ESPN_TENNIS_SURFACE: (
        _TOURNAMENT + "Surface: 1 hard, 2 clay, 3 grass; no observation where unverified. " + _STAMP
    ),
    ESPN_TENNIS_IS_INDOOR: (
        _TOURNAMENT + "1.0 indoor, 0.0 outdoor; no observation where unverified. " + _STAMP
    ),
    ESPN_TENNIS_IS_QUALIFYING: _TOURNAMENT + "1.0 for a qualifying draw, else 0.0. " + _STAMP,
    ESPN_TENNIS_BEST_OF: (
        _TOURNAMENT + "Sets to play: 5 for ATP Slam main draws and Next Gen, else 3. " + _STAMP
    ),
    ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS: (
        _TOURNAMENT
        + "Points of the tiebreak that ends the final set at 6-6: 10 at the Slams and the Laver "
        "Cup match tiebreak, 7 elsewhere; no observation for juniors. " + _STAMP
    ),
    ESPN_TENNIS_ROUND_TO_FINAL: (
        _ESPN
        + "Rounds before the final (0 final, 1 semifinal, ... 6 round of 128); no observation "
        "for qualifying, group or unlisted rounds. " + _STAMP
    ),
    ESPN_TENNIS_P1_SEED: (
        _ESPN + "Player 1 TOURNAMENT SEED (ESPN curatedRank.current, 1-32), NOT the world rank; "
        "no observation when unseeded. " + _STAMP
    ),
    ESPN_TENNIS_P2_SEED: (
        _ESPN + "Player 2 TOURNAMENT SEED (ESPN curatedRank.current, 1-32), NOT the world rank; "
        "no observation when unseeded. " + _STAMP
    ),
    ESPN_TENNIS_P1_PRIOR_MATCHES_7D: _ESPN + "Player 1 " + _WORKLOAD + _STAMP,
    ESPN_TENNIS_P2_PRIOR_MATCHES_7D: _ESPN + "Player 2 " + _WORKLOAD + _STAMP,
    ESPN_TENNIS_P1_PRIOR_GAMES_7D: (
        _ESPN + "Games played (both sides) by player 1 in " + _WORKLOAD + _STAMP
    ),
    ESPN_TENNIS_P2_PRIOR_GAMES_7D: (
        _ESPN + "Games played (both sides) by player 2 in " + _WORKLOAD + _STAMP
    ),
    ESPN_TENNIS_P1_LAST_MATCH_GAMES: (
        _ESPN + "Games played in player 1's latest such match; no observation if none. " + _STAMP
    ),
    ESPN_TENNIS_P2_LAST_MATCH_GAMES: (
        _ESPN + "Games played in player 2's latest such match; no observation if none. " + _STAMP
    ),
    ESPN_TENNIS_P1_LAST_MATCH_SETS: (
        _ESPN + "Sets played in player 1's latest such match; no observation if none. " + _STAMP
    ),
    ESPN_TENNIS_P2_LAST_MATCH_SETS: (
        _ESPN + "Sets played in player 2's latest such match; no observation if none. " + _STAMP
    ),
}


def espn_tennis_prematch_field_definitions() -> tuple[FieldDefinition, ...]:
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_TENNIS_PREMATCH_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_TENNIS_PREMATCH,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_TENNIS_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=espn_tennis_prematch_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_TENNIS_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_TENNIS_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_TENNIS_PREMATCH_CLI_NAME,
    description=(
        "Zero-spend pre-match tennis enrichment for polymarket_sports:(atp|wta)-<slug>: tier, "
        "surface, indoor, qualifying and format from the Gamma-title tournament table (every "
        "match), plus ESPN round, tournament seed and prior-match workload for Tour and WTA 125 "
        "matches. Fails on an unmapped tournament."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
