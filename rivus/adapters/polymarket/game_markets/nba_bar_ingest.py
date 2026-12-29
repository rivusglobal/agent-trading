"""One NBA bar ingestion run: ESPN scoreboard -> Polymarket prices + trade tapes -> bars.

Stale output of denylisted games is reported, never deleted (deletion is an operator decision).
A game without play-by-play is a typed ``missing_pbp`` drop.
Trade tapes are fetched into a scratch directory (a Batch container's disk is ephemeral) and are
also the price series; only the produced bars reach the durable store.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from rivus.adapters.espn.market_data import nba_data_client
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_bar_production import failing_drops, run_produce
from rivus.adapters.polymarket.game_markets.nba_game_denylist import load_system_denylist
from rivus.adapters.polymarket.game_markets.nba_game_fee_capture import capture_game_fee_schedules
from rivus.adapters.polymarket.game_markets.nba_price_fetch import (
    discover_games_and_events,
)
from rivus.adapters.polymarket.game_markets.nba_trade_fetch import fetch_trade_tapes_with_reasons
from rivus.adapters.polymarket.game_markets.nba_trade_tape import tape_prices
from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaBarDrop,
    NbaBarIngestRequest,
    NbaBarProductionRequest,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.constant import (
    NBA_DROP_LOG_MAX_CHARS,
    NBA_INGEST_TAPE_WORKERS,
    NBA_SEASON_START_MONTH,
    NbaBarDropReason,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_ID_PREFIX_BY_GAME_TYPE,
    NbaGameType,
)

logger = logging.getLogger(__name__)


def season_of(day: date) -> str:
    """The NBA season string ("2025-26") a calendar date belongs to."""
    start_year = day.year if day.month >= NBA_SEASON_START_MONTH else day.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def seasons_in_window(start: date, end: date) -> Tuple[str, ...]:
    first, last = int(season_of(start)[:4]), int(season_of(end)[:4])
    return tuple(f"{year}-{(year + 1) % 100:02d}" for year in range(first, last + 1))


def _explain_drops(
    dropped: Tuple[NbaBarDrop, ...], tape_failures: Dict[str, str]
) -> Tuple[NbaBarDrop, ...]:
    """Append why the tape was not fetched to the drop that caused."""
    caused = (
        NbaBarDropReason.SCHEDULED_WITHOUT_PRICES,
        NbaBarDropReason.NO_PRICES,
        NbaBarDropReason.MISSING_TRADE_TAPE,
    )
    return tuple(
        dataclasses.replace(
            drop, detail=f"{drop.detail}; tape fetch failed: {tape_failures[drop.game_id]}"
        )
        if drop.reason in caused and drop.game_id in tape_failures
        else drop
        for drop in dropped
    )


def _restrict_to_requested_games(
    request: NbaBarIngestRequest, games: List[Dict], start: str, end: str
) -> Tuple[List[Dict], Tuple[NbaBarDrop, ...]]:
    """Keep only the named game ids; a named id absent from the window is a NOT_IN_SCHEDULE drop."""
    if not request.game_ids:
        return games, ()
    wanted = set(request.game_ids)
    games = [g for g in games if g["game_id"] in wanted]
    missing = sorted(wanted - {g["game_id"] for g in games})
    if missing and not games:
        raise LookupError(f"requested game ids not in the {start}..{end} schedule: {missing}")
    unscheduled = tuple(
        NbaBarDrop(
            game_id,
            NbaBarDropReason.NOT_IN_SCHEDULE,
            f"not in the {start}..{end} schedule",
            (),
        )
        for game_id in missing
    )
    if unscheduled:
        logger.warning(
            "%s games dropped, requested but not in the schedule: {%s}",
            NbaBarDropReason.NOT_IN_SCHEDULE.value,
            ", ".join(safe_log_text(d.game_id, NBA_DROP_LOG_MAX_CHARS) for d in unscheduled),
        )
    return games, unscheduled


def run_nba_bar_ingest(
    request: NbaBarIngestRequest,
    *,
    tolerate_readonly_fee_cache: bool = False,
) -> NbaBarIngestResult:
    """Fetch the window's trade tapes, then produce bars; every game is produced or
    typed-dropped.

    Raises (fails loudly, before any bar is written): ``LookupError`` when the window holds no
    game of the requested types or NONE of the named game ids is in it (a named id that is not in
    it, while others are, is a typed ``NOT_IN_SCHEDULE`` drop); ``RuntimeError`` when no game
    has a Polymarket trade; ``NbaGameFeeScheduleError`` when NO priced game's market has a
    usable fee schedule. A priced game whose market has none is a typed ``NO_FEE_SCHEDULE`` drop
    (SO-13): it is excluded from the tape fetch and the producer, the rest of the window is
    produced.
    """
    start, end = request.start.isoformat(), request.end.isoformat()
    end_exclusive = (request.end + timedelta(days=1)).isoformat()
    present = {
        str(row["game_type"])
        for row in nba_data_client.games_for_window(start, end_exclusive, refresh=False)
    }
    games: List[Dict] = []
    slug_map: Dict[str, dict] = {}
    types_with_games: set[NbaGameType] = set()
    for game_type in request.game_types:
        if game_type.value not in present:
            continue
        prefix = NBA_ID_PREFIX_BY_GAME_TYPE[game_type.value]
        found, events = discover_games_and_events(season_of(request.start), prefix, start, end)
        types_with_games.add(game_type)
        games.extend(found)
        slug_map.update(events)
    without = tuple(t.value for t in request.game_types if t not in types_with_games)
    if not games:
        raise LookupError(
            f"the ESPN scoreboard lists no {[t.value for t in request.game_types]} game between "
            f"{start} and {end}"
        )
    games, unscheduled = _restrict_to_requested_games(request, games, start, end)

    with tempfile.TemporaryDirectory(prefix="nba_bar_ingest_") as scratch:
        price_path = Path(scratch) / "prices.parquet"
        tape_dir = Path(scratch) / "tapes"
        tape_dir.mkdir()
        no_tape: Dict[str, str] = asyncio.run(
            fetch_trade_tapes_with_reasons(games, slug_map, tape_dir, NBA_INGEST_TAPE_WORKERS)
        )
        if no_tape:
            logger.warning(
                "games without a complete trade tape: {%s}",
                ", ".join(
                    f"{safe_log_text(game_id, NBA_DROP_LOG_MAX_CHARS)}: "
                    f"{safe_log_text(reason, NBA_DROP_LOG_MAX_CHARS)}"
                    for game_id, reason in no_tape.items()
                ),
            )
        frame = tape_prices(tape_dir, [g["game_id"] for g in games if g["game_id"] not in no_tape])
        if frame.empty:
            raise RuntimeError(
                f"no Polymarket trades for any of {len(games)} games between {start} and {end}: "
                f"{sorted({f'tape fetch failed: {reason}' for reason in no_tape.values()})}"
            )

        priced = set(frame["game_id"])
        # Before any bar is written: a priced game whose market has no recognisable fee schedule
        # is dropped (NO_FEE_SCHEDULE) instead of producing bars no venue_schedule run can price;
        # the run fails (NbaGameFeeScheduleError) only when no priced game has one.
        fee_schedules, fee_drops = capture_game_fee_schedules(
            [g for g in games if g["game_id"] in priced],
            slug_map,
            datetime.now(timezone.utc),
            get_storage_backend(),
            tolerate_readonly_cache=tolerate_readonly_fee_cache,
        )
        fee_dropped_ids = {d.game_id for d in fee_drops}
        frame = frame[~frame["game_id"].isin(fee_dropped_ids)]
        unscheduled_ids = {d.game_id for d in unscheduled}
        produce_game_ids = tuple(
            g for g in request.game_ids if g not in fee_dropped_ids and g not in unscheduled_ids
        )
        frame.to_parquet(price_path, index=False)
        report = run_produce(
            NbaBarProductionRequest(
                price_data_path=str(price_path),
                trade_tape_dir=tape_dir,
                frequency_seconds=request.frequency_seconds,
                denylist=load_system_denylist(),
                explicit_game_ids=produce_game_ids,
                purge_denylisted=False,
            )
        )
    # The producer sees a fee-dropped game as "on the scoreboard, absent from prices" and reports
    # (and
    # counts) it as scheduled_without_prices: replace that with its real NO_FEE_SCHEDULE drop, once.
    kept = tuple(d for d in report.dropped if d.game_id not in fee_dropped_ids)
    already_counted = len(report.dropped) - len(kept)
    report = dataclasses.replace(
        report,
        requested=report.requested - already_counted + len(fee_drops) + len(unscheduled),
        dropped=_explain_drops(kept, no_tape) + fee_drops + unscheduled,
    )
    failing = failing_drops(report, request.game_ids)
    logger.info(
        "nba bar ingest finished",
        extra={
            "start": start,
            "end": end,
            "requested": report.requested,
            "produced": report.produced,
            "dropped": len(report.dropped),
            "failing": len(failing),
        },
    )
    return NbaBarIngestResult(request, report, failing, without, fee_schedules)
