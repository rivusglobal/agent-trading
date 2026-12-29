r"""Fetch the complete Polymarket combined (YES + NO) taker-trade tape for NBA moneylines.

Shared by ``scripts/fetch_polymarket_nba_trades.py`` and ``nba_bar_ingest``. Needed because
Polymarket price history has no volume, so bars built from it are unfillable; source is the
public Data API ``/trades``. Use the SAME season / prefix / date arguments as the price fetch.

Per game, the ``[tipoff - 2h, tipoff + 4h)`` window is written to ``<out-dir>/<game_id>.parquet``
plus ``<game_id>.complete.json`` (layout: ``nba_trade_tape.py``). Completeness is cursor paging
until ``has_more`` is false; a failed game writes nothing and the run exits non-zero. Games
with a current-schema complete record are skipped; a legacy YES-only tape is refetched and
overwritten, so migrate into a NEW root (``scripts/migrate_nba_trade_tapes.py``).
``--workers`` 1-4 concurrent games (default 3).

Usage:
    python scripts/fetch_polymarket_nba_trades.py --season 2025-26 --game-id-prefix 002 \
        --game-date-min <YYYY-MM-DD> --game-date-max <YYYY-MM-DD>
    python scripts/fetch_polymarket_nba_trades.py --game-ids 0022500001,0022500002
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from rivus.adapters.polymarket.game_markets.nba_price_fetch import (
    GameMarketSkipError,
    ResolvedGameMarket,
    report_dropped_games,
    resolve_game_market,
)
from rivus.adapters.polymarket.game_markets.nba_tape_types import (
    NbaTapeMarket,
    NbaTradeTapeOutcome,
    NbaTradeTapeStatus,
)
from rivus.adapters.polymarket.game_markets.nba_trade_tape import (
    tape_is_complete,
    write_trade_tape,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.errors import PolymarketFeedHorizonError
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.constant import NBA_TRADE_FETCH_MAX_WORKERS
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError

logger = logging.getLogger(__name__)


async def _fetch_one(
    client: PolymarketDataClient,
    semaphore: asyncio.Semaphore,
    out_dir: Path,
    game_id: str,
    market: ResolvedGameMarket,
) -> Optional[NbaTradeTapeOutcome]:
    """Fetch + persist one game's tape; return None on success, else the non-success outcome.

    Caught per game (one game's failure must not abort the others):
    - PolymarketFeedHorizonError: window older than the feed horizon.
    - DataApiRetriesExhaustedError: bounded retries exhausted (429 / 5xx / transport).
    - requests.RequestException: including a non-retryable 4xx such as 410.
    Anything else propagates.
    """
    async with semaphore:
        try:
            trades = await client.get_trades_combined(
                market.condition_id,
                market.yes_token_id,
                market.no_token_id,
                market.start_ts,
                market.end_ts,
            )
        except PolymarketFeedHorizonError as exc:
            logger.warning(
                "nba_trade_tape_outside_feed_horizon",
                extra={
                    "game_id": game_id,
                    "slug": market.slug,
                    "condition_id": exc.condition_id,
                    "start_ts": exc.start_ts,
                    "horizon_start_ts": exc.horizon_start_ts,
                },
            )
            return NbaTradeTapeOutcome(NbaTradeTapeStatus.OUTSIDE_FEED_HORIZON, str(exc))
        except (
            DataApiRetriesExhaustedError,
            requests.RequestException,
        ) as exc:
            logger.exception(
                "nba_trade_tape_fetch_failed",
                extra={"game_id": game_id, "slug": market.slug, "error": str(exc)},
            )
            return NbaTradeTapeOutcome(
                NbaTradeTapeStatus.FETCH_FAILED, f"{stored_class_name(exc)}: {exc}"
            )
    record = write_trade_tape(
        out_dir,
        game_id,
        NbaTapeMarket(
            condition_id=market.condition_id,
            yes_token_id=market.yes_token_id,
            no_token_id=market.no_token_id,
            start_ts=market.start_ts,
            end_ts=market.end_ts,
        ),
        trades,
    )
    logger.info(
        "nba_trade_tape_written",
        extra={
            "game_id": game_id,
            "slug": market.slug,
            "trades": record.trade_count,
            "total_size": record.total_size,
            "start_ts": record.start_ts,
            "end_ts": record.end_ts,
        },
    )
    if record.trade_count == 0:
        logger.warning("nba_trade_tape_empty", extra={"game_id": game_id, "slug": market.slug})
    return None


async def fetch_trade_tapes(
    games: List[Dict],
    slug_map: Dict[str, dict],
    out_dir: Path,
    workers: int,
) -> List[str]:
    """Fetch every not-yet-complete game's tape; return the game ids that failed."""
    return list(await fetch_trade_tapes_with_reasons(games, slug_map, out_dir, workers))


async def fetch_trade_tapes_with_reasons(
    games: List[Dict],
    slug_map: Dict[str, dict],
    out_dir: Path,
    workers: int,
) -> Dict[str, str]:
    """Fetch every not-yet-complete game's tape; return ``{game_id: reason}`` for those without
    one."""
    outcomes = await fetch_trade_tape_outcomes(games, slug_map, out_dir, workers)
    return {game_id: outcome.reason for game_id, outcome in outcomes.items()}


async def fetch_trade_tape_outcomes(
    games: List[Dict],
    slug_map: Dict[str, dict],
    out_dir: Path,
    workers: int,
) -> Dict[str, NbaTradeTapeOutcome]:
    """Fetch every not-yet-complete game's tape; return the typed outcome of each game without
    one."""
    if not 1 <= workers <= NBA_TRADE_FETCH_MAX_WORKERS:
        raise ValueError(f"workers must be in [1, {NBA_TRADE_FETCH_MAX_WORKERS}], got {workers}")
    client = PolymarketDataClient()
    await client.connect()
    semaphore = asyncio.Semaphore(workers)
    failed: Dict[str, NbaTradeTapeOutcome] = {}
    dropped: List[Tuple[str, GameMarketSkipError]] = []
    tasks = []
    ids: List[str] = []
    try:
        for game in games:
            game_id = game["game_id"]
            if tape_is_complete(out_dir, game_id):
                logger.info("nba_trade_tape_skip_complete", extra={"game_id": game_id})
                continue
            try:
                market = resolve_game_market(game, slug_map)
            except GameMarketSkipError as skip:
                logger.exception(
                    "nba_trade_tape_unresolved",
                    extra={
                        "game_id": game_id,
                        "slug": skip.slug,
                        "reason": skip.reason.value,
                    },
                )
                dropped.append((game_id, skip))
                failed[game_id] = NbaTradeTapeOutcome(
                    NbaTradeTapeStatus.MARKET_UNRESOLVED,
                    f"market unresolved: {skip.reason.value} {skip.detail}",
                )
                continue
            ids.append(game_id)
            tasks.append(_fetch_one(client, semaphore, out_dir, game_id, market))
        results = await asyncio.gather(*tasks)
    finally:
        await client.disconnect()
    report_dropped_games(dropped)
    failed.update(
        {gid: outcome for gid, outcome in zip(ids, results, strict=False) if outcome is not None}
    )
    return failed
