"""One sports game-state ingestion run: writes the ESPN play-row object of finished games.

The twin of
:func:`~rivus.adapters.polymarket.game_markets.sports_bar_ingest.run_sports_bar_ingest`. For each
planned slug the game-market join (Gamma + the ESPN scoreboard) yields the game's ESPN event id,
the real ESPN ``summary`` is fetched, and the plays are parsed by the league's play parser (its
guards: no plays, a duplicate sequence or a runaway wallclock raise) into ONE per-game parquet at
the key the closure reads (``SPORTS_GAME_GAMESTATE``). Nothing is synthesised: a game that is not
final or lists no play is a typed :class:`SportsBarDrop` and nothing is written. The ESPN play-row
object carries no bar convention marker (``closure_object._stage_one_object``).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rivus.adapters.espn.cbb_summary_cache import (
    load_cached_cbb_summary,
    store_cached_cbb_summary,
)
from rivus.adapters.espn.nfl_summary_parser import (
    espn_game_state,
    parse_nfl_summary,
    summary_has_plays,
)
from rivus.adapters.espn.play_row_frame import rows_to_frame
from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    conflicting_object_drop,
    object_key,
    parquet_bytes,
    slug_day,
    unmatched_drops,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarIngestResult,
    SportsBarPlan,
)
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.prediction_markets.game_market.game_slug_league import league_of_slug
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

# ESPN's ``status.type.state`` of a finished game.
_STATE_FINAL = "post"
_CBB_LEAGUE_CODE = "cbb"

FetchSummary = Callable[[LeagueSpec, str], EspnSummary]


@dataclass(frozen=True)
class _GamestateProduceContext:
    league: LeagueSpec
    fetch_summary: FetchSummary
    backend: StorageBackend
    tolerate_readonly_summary_cache: bool = False


def run_sports_gamestate_ingest(
    plans: Sequence[SportsBarPlan],
    *,
    get_json: JsonGet,
    fetch_summary: FetchSummary,
    backend: StorageBackend,
    tolerate_readonly_summary_cache: bool = False,
) -> SportsBarIngestResult:
    """Produce the planned games' play-row objects; every game is produced or a typed drop.

    ``bars`` in the result counts the play rows written.
    """
    by_league: dict[str, list[SportsBarPlan]] = {}
    for plan in plans:
        by_league.setdefault(league_of_slug(plan.slug).code, []).append(plan)
    dropped: list[SportsBarDrop] = []
    produced: list[str] = []
    total_rows = 0
    for league_plans in by_league.values():
        league = league_of_slug(league_plans[0].slug)
        if isinstance(league, VenueOnlyLeagueSpec):
            raise TypeError(f"{league.code!r} is a venue-only league with no ESPN gamestate")
        days = [slug_day(p.slug) for p in league_plans]
        joined, _ = join_league_window(league, min(days), max(days), get_json)
        event_by_slug = {g.slug: g.espn_event_id for g in joined.matched}
        dropped.extend(unmatched_drops([p.slug for p in league_plans], joined))
        ctx = _GamestateProduceContext(
            league=league,
            fetch_summary=fetch_summary,
            backend=backend,
            tolerate_readonly_summary_cache=tolerate_readonly_summary_cache,
        )
        for plan in league_plans:
            if plan.slug not in event_by_slug:
                continue
            outcome = _produce_one(plan, event_by_slug[plan.slug], ctx)
            if isinstance(outcome, SportsBarDrop):
                dropped.append(outcome)
            else:
                produced.append(plan.slug)
                total_rows += outcome
    logger.info(
        "sports_game_gamestate_ingest_finished",
        extra={
            "produced": len(produced),
            "rows": total_rows,
            "dropped": len(dropped),
            "dropped_by_reason": dict(Counter(d.reason.value for d in dropped)),
        },
    )
    return SportsBarIngestResult(tuple(produced), total_rows, tuple(dropped))


def _produce_one(
    plan: SportsBarPlan,
    event_id: str,
    ctx: _GamestateProduceContext,
) -> SportsBarDrop | int:
    """The drop for one game, or the number of play rows written."""
    league = ctx.league
    backend = ctx.backend
    summary: EspnSummary | None = None
    from_cache = False
    if league.code == _CBB_LEAGUE_CODE:
        cached = load_cached_cbb_summary(plan.slug, backend)
        if cached is not None and espn_game_state(cached) == _STATE_FINAL:
            summary = cached
            from_cache = True
    if summary is None:
        summary = ctx.fetch_summary(league, event_id)
    state = espn_game_state(summary)
    if state != _STATE_FINAL:
        return SportsBarDrop(
            plan.slug, SportsBarDropReason.NOT_FINAL, f"ESPN event {event_id} state is {state!r}"
        )
    if not summary_has_plays(summary, league.parser_key):
        return SportsBarDrop(
            plan.slug, SportsBarDropReason.NO_PLAYS, f"ESPN event {event_id} lists no play"
        )
    try:  # boundary: one game's malformed vendor JSON must drop that game, not abort the resolve
        rows = parse_nfl_summary(summary, league.parser_key)
    except ValueError as exc:
        return SportsBarDrop(
            plan.slug,
            SportsBarDropReason.MALFORMED_SUMMARY,
            f"ESPN event {event_id}: {exc}",
        )
    if not rows[-1].ended:
        return SportsBarDrop(
            plan.slug,
            SportsBarDropReason.NOT_FINAL,
            f"ESPN event {event_id} is post but not completed",
        )
    frame = rows_to_frame(rows)
    kind = ClosureObjectKind.SPORTS_GAME_GAMESTATE
    key = object_key(plan, kind, frame["timestamp"].min(), frame["timestamp"].max())
    drop = conflicting_object_drop(plan, kind, key, backend)
    if drop is not None:
        return drop
    if league.code == _CBB_LEAGUE_CODE and not from_cache:
        store_cached_cbb_summary(
            plan.slug,
            summary,
            backend,
            tolerate_readonly=ctx.tolerate_readonly_summary_cache,
        )
    backend.write_bytes(key, parquet_bytes(frame))
    return len(rows)
