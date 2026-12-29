"""Capture the fee schedule of each NBA game's moneyline market into the fee-schedule store.

Runs inside ``run_nba_bar_ingest``: the schedule is read from the game's raw
Gamma market row, resolved from the ingest's ``slug_map`` (no request) or, for an event the map
lacks, fetched by slug (one request, retried by the fetcher on 429/5xx). Rows go
to ``VenueFeeScheduleStore``, which is append-only and adds nothing when a condition's terms
are unchanged, so a re-run keeps the first capture date. A game whose market cannot be parsed is a
typed ``NO_FEE_SCHEDULE`` drop (SO-13: one game never aborts the window); the others are stored.
Nothing is written, and the run fails, only when no game's market parsed.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Tuple

from rivus.adapters.polymarket.discovery.fee_schedule_parser import parse_gamma_fee_schedule
from rivus.adapters.polymarket.discovery.spec_discovery import GAMMA_API_HOST
from rivus.adapters.polymarket.game_markets.nba_price_fetch import (
    GameMarketSkipError,
    resolve_game_gamma_market,
)
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarDrop, NbaGameFeeSchedule
from rivus.adapters.polymarket.resolution_stage import warm_durable_fee_schedules
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.constant import NBA_FEE_DETAIL_MAX_CHARS, NbaBarDropReason
from rivus.core.market_data.errors.code import stored_repr
from rivus.core.prediction_markets.data.constant import GameMarketSkipReason
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore


class NbaGameFeeScheduleError(RuntimeError):
    """Names the game, its Gamma slug and condition id and what the payload lacked.

    There is no default rate: a market without a parseable ``feesEnabled`` / ``feeType`` /
    ``feeSchedule`` fails the ingest.
    """


logger = logging.getLogger(__name__)

_REQUIRED_KEYS = ("conditionId", "feesEnabled", "feeType")
_REQUIRED_GAME_KEYS = ("game_id", "home_team", "away_team", "date")
_NO_GAME_ID = "<missing game_id>"


def capture_game_fee_schedules(
    games: List[Dict],
    slug_map: Dict[str, dict],
    captured_at: datetime,
    storage: StorageBackend,
    *,
    tolerate_readonly_cache: bool = False,
) -> Tuple[Tuple[NbaGameFeeSchedule, ...], Tuple[NbaBarDrop, ...]]:
    """Parse and store the moneyline market's schedule of every game: ``(schedules, drops)``.

    ``schedules`` are the stored ones by game id; ``drops`` has one ``NO_FEE_SCHEDULE``
    (``FEE_FETCH_ERROR`` for a failed Gamma request) drop per game
    whose market has no ``conditionId`` / ``feesEnabled`` / ``feeType``, has a schedule the parser
    refuses, or cannot
    be resolved (``GameMarketSkipError``, including a slug the ingest's ``slug_map`` lacks and
    that a lookup then fails). Raises one ``NbaGameFeeScheduleError`` listing every such game,
    before anything is stored, only when NO game has a usable schedule.
    A connection error or timeout of the by-slug fetch (after the fetcher's retries) is a
    ``FEE_FETCH_ERROR`` drop of that game, like an HTTP error; any other exception propagates.
    """
    parsed = []
    failures: List[NbaBarDrop] = []

    def untrusted(value: object) -> str:
        # Gamma-derived text reaches logs and error messages: escape quotes/newlines, mask secrets.
        return safe_log_text(value, NBA_FEE_DETAIL_MAX_CHARS)

    def fail(
        game: Dict, detail: str, reason: NbaBarDropReason = NbaBarDropReason.NO_FEE_SCHEDULE
    ) -> None:
        failures.append(NbaBarDrop(game.get("game_id", _NO_GAME_ID), reason, detail, ()))

    for game in games:
        absent = [k for k in _REQUIRED_GAME_KEYS if k not in game]
        if absent:
            fail(game, f"schedule row lacks {absent}")
            continue
        try:
            slug, _, market = resolve_game_gamma_market(game, slug_map)
        except GameMarketSkipError as skip:
            reason = (
                NbaBarDropReason.FEE_FETCH_ERROR
                if skip.reason is GameMarketSkipReason.EVENT_FETCH_ERROR
                else NbaBarDropReason.NO_FEE_SCHEDULE
            )
            detail = f" {untrusted(skip.detail)}" if skip.detail else ""
            fail(game, f"({untrusted(skip.slug)}): {skip.reason.value}{detail}", reason)
            continue
        missing = [k for k in _REQUIRED_KEYS if k not in market]
        if missing:
            fail(game, f"({untrusted(slug)}): Gamma market lacks {missing}")
            continue
        condition_id = market["conditionId"]
        try:
            schedule = parse_gamma_fee_schedule(market, captured_at, GAMMA_API_HOST)
        except (KeyError, ValueError) as exc:
            fail(
                game,
                f"({untrusted(slug)}) condition {untrusted(condition_id)}: "
                f"{untrusted(stored_repr(exc))}",
            )
            continue
        parsed.append((game, schedule))
    if failures and not parsed:
        raise NbaGameFeeScheduleError(
            f"{len(failures)} of {len(games)} games have no usable fee schedule: "
            + "; ".join(f"game {untrusted(d.game_id)} {d.detail}" for d in failures)
        )
    for drop in failures:
        logger.warning(
            "nba_game_fee_schedule_unusable", extra={"game_id": drop.game_id, "detail": drop.detail}
        )
    store = VenueFeeScheduleStore(storage)
    parsed_schedules = [s for _, s in parsed]
    if tolerate_readonly_cache:
        appended = warm_durable_fee_schedules(storage, parsed_schedules)
    else:
        appended = store.append(parsed_schedules)
    in_force = store.load_latest()
    logger.info(
        "nba_game_fee_schedules_captured",
        extra={"n_games": len(parsed), "n_appended": appended},
    )
    schedules = tuple(
        NbaGameFeeSchedule(g["game_id"], g["date"], in_force.get(s.condition_id, s))
        for g, s in sorted(parsed, key=lambda p: p[0]["game_id"])
    )
    return schedules, tuple(failures)
