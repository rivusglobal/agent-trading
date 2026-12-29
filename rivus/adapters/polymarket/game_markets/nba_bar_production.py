"""Library owner of NBA bar production: bars + game-state sidecars for a price parquet.

A PREP / ingestion step, not a backtest path. Reads the cached PBP with REAL event times
(``load_cached_pbp``) and the real price parquet; never calls nba_api. Bar volume is real
traded volume from the per-game combined YES+NO trade tape.

Every requested game either produces bars or is reported DROPPED with a typed reason (missing
or stale PBP, no real event times, missing/incomplete tape, no prices, zero bars, already stored,
``NbaGameDataQualityError``, denylisted); callers exit nonzero on any drop except a
denylisted game nobody named (:func:`failing_drops`).

``nba_game_denylist.tsv`` is applied by ET date before producing; a denied game writes no
files. Stored outputs of denylisted games are reported (``stale_denylisted_keys``;
undatable keys: ``unresolvable_keys``) and deleted only with ``purge_denylisted``.

``game_date`` is the Eastern date in the slug (``nba_game_date.et_game_date``), never the UTC
date of the first price. Output names follow the tiered loader:
``polymarket_nba_<game_id>_15s_<start>_<end>.parquet``.
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from typing import Dict, List, Sequence, Tuple

from rivus.adapters.espn.market_data import nba_data_client
from rivus.adapters.espn.market_data.nba_data_client import window_score
from rivus.adapters.polymarket.game_markets.nba_errors import NbaGameDataQualityError
from rivus.adapters.polymarket.game_markets.nba_game_denylist import (
    NbaDenylistUnresolvedError,
    match_denylist,
    require_game_id,
)
from rivus.adapters.polymarket.game_markets.nba_game_tick_bar_producer import (
    NbaBarLoaders,
    ProducedBars,
    produce_bars,
)
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import (
    NbaPbpCacheSchemaError,
    NbaPbpLiveShapeError,
    NbaRealTimeUnavailableError,
)
from rivus.adapters.polymarket.game_markets.nba_tape_types import NbaScheduledGame
from rivus.adapters.polymarket.game_markets.nba_trade_volume_loader import NbaTradeVolumeLoader
from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaBarDrop,
    NbaBarProductionReport,
    NbaBarProductionRequest,
    NbaQualityInvariant,
)
from rivus.adapters.polymarket.game_markets.trade_tape_errors import MissingTradeTapeError
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.constant import (
    NBA_DROP_LOG_MAX_CHARS,
    NbaBarDropReason,
    NbaDenyKind,
    NbaQualityPolicy,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.nba_game_date import et_game_date
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameStatus, NbaGameType
from rivus.core.prediction_markets.game_market.bar_manifest import (
    GameBarManifestKind,
    batch_game_bar_manifest_updates,
    remove_game_bar_keys,
)
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistEntry

logger = logging.getLogger(__name__)

_BAR_FILE_GAME_ID = re.compile(
    r"bar/polymarket_nba_(\d{10}|nba-[a-z]{2,5}-[a-z]{2,5}-\d{4}-\d{2}-\d{2})_"
)


def denylisted_drop(game_id: str, entry: NbaDenylistEntry) -> NbaBarDrop:
    """The typed drop for a game a denylist row denies (no bar files are written for it)."""
    detail = (
        f"denylisted by a {entry.kind.value} row (rule {entry.rule}, ET date {entry.et_date}): "
        f"{entry.reason}"
    )
    return NbaBarDrop(game_id, NbaBarDropReason.DENYLISTED, detail, ())


def scan_denylisted_keys(
    denylist: Sequence[NbaDenylistEntry],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """``(stale, unresolvable)`` keys in the output store (bar, gamestate, markers).

    ``stale`` are keys of games the denylist denies: files written before a game was denylisted
    stay loadable (no marker bump), so they must be found and purged by hand. A DATE row
    is matched through the Eastern date in a slug filename. ``unresolvable`` are keys whose id is
    not a slug, so a DATE row cannot be checked; they are reported as that, never as a missing
    season file. A 10-digit GAME row still matches its own id.
    """
    keys = get_storage_backend().list_keys("bar/polymarket_nba_")
    ids = sorted({m.group(1) for k in keys if (m := _BAR_FILE_GAME_ID.match(k))})
    game_rows = {e.game_id for e in denylist if e.kind is NbaDenyKind.GAME}
    denied: set[str] = set()
    unresolvable: set[str] = set()
    for game_id in ids:
        if game_id in game_rows:
            denied.add(game_id)
            continue
        try:
            et_date = et_game_date(game_id)
        except ValueError:
            unresolvable.add(game_id)
            continue
        try:
            denied_row = match_denylist(denylist, game_id, et_date) is not None
        except NbaDenylistUnresolvedError:
            denied_row = True
        if denied_row:
            denied.add(game_id)

    def keys_of(game_ids: set[str]) -> Tuple[str, ...]:
        return tuple(
            sorted(k for k in keys if (m := _BAR_FILE_GAME_ID.match(k)) and m.group(1) in game_ids)
        )

    return keys_of(denied), keys_of(unresolvable)


def failing_drops(
    report: NbaBarProductionReport, explicit_game_ids: Sequence[str]
) -> Tuple[NbaBarDrop, ...]:
    """Drops that make the run exit nonzero: every drop except a denylisted or already stored
    game nobody asked for."""
    unnamed_ok = (NbaBarDropReason.DENYLISTED, NbaBarDropReason.ALREADY_STORED)
    return tuple(
        d for d in report.dropped if d.reason not in unnamed_ok or d.game_id in explicit_game_ids
    )


def _safe_key_list(keys: Sequence[str]) -> str:
    """Store keys (file names) for a log line: escaped, capped, shaped like ``['a', 'b']``."""
    return "[" + ", ".join(safe_log_text(k, NBA_DROP_LOG_MAX_CHARS) for k in keys) + "]"


def report_dropped_bar_games(dropped: Sequence[NbaBarDrop]) -> Dict[str, List[str]]:
    """Make every requested-but-missing game visible; returns game ids by reason value."""
    by_reason: Dict[str, List[str]] = {}
    for drop in dropped:
        # game_id (a price-file name for NOT_A_SLUG) and detail (exception text, API text) are
        # untrusted: escaped and capped, never logged raw.
        logger.warning(
            "game dropped: %s reason=%s %s",
            safe_log_text(drop.game_id, NBA_DROP_LOG_MAX_CHARS),
            drop.reason.value,
            safe_log_text(drop.detail, NBA_DROP_LOG_MAX_CHARS),
        )
        # A data-quality drop is listed under each violated rule (a game can break several).
        keys = [f"{drop.reason.value}:{rule.value}" for rule in drop.invariants] or [
            drop.reason.value
        ]
        for key in keys:
            by_reason.setdefault(key, []).append(drop.game_id)
    if dropped:
        parts = [
            f"{reason} -> [{', '.join(safe_log_text(i, NBA_DROP_LOG_MAX_CHARS) for i in ids)}]"
            for reason, ids in by_reason.items()
        ]
        logger.warning("%d games DROPPED: %s", len(dropped), "; ".join(parts))
    return by_reason


def scheduled_games(
    start: date, end: date, game_types: Sequence[NbaGameType], game_ids: Sequence[str]
) -> Tuple[NbaScheduledGame, ...]:
    """ESPN scoreboard games of the inclusive ET window (``game_ids`` narrows when given)."""
    wanted = {game_type.value for game_type in game_types}
    named = set(game_ids)
    rows = nba_data_client.games_for_window(
        start.isoformat(), (end + timedelta(days=1)).isoformat(), refresh=False
    )
    return tuple(
        NbaScheduledGame(
            game_id=str(row["game_id"]),
            date=str(row["date"]),
            home_team=str(row["home_team"]),
            away_team=str(row["away_team"]),
            home_score=window_score(row, "home_score"),
            away_score=window_score(row, "away_score"),
            tipoff_utc=row["tipoff_utc"],
            status=NbaGameStatus(row["status"]),
            game_type_name=str(row["game_type"]),
        )
        for row in rows
        if row["game_type"] in wanted and (not named or row["game_id"] in named)
    )


def scheduled_without_prices(
    game_dates: Dict[str, str], denylist: Sequence[NbaDenylistEntry]
) -> List[NbaBarDrop]:
    """Scoreboard games inside the requested games' ET date span that have no prices."""
    if not game_dates:
        return []
    first = date.fromisoformat(min(game_dates.values()))
    last = date.fromisoformat(max(game_dates.values()))
    drops: List[NbaBarDrop] = []
    for game in scheduled_games(first, last, tuple(NbaGameType), ()):
        if not game.home_team or game.game_id in game_dates:
            continue
        try:
            entry = match_denylist(denylist, game.game_id, game.date)
        except NbaDenylistUnresolvedError as exc:
            drops.append(
                NbaBarDrop(
                    game.game_id,
                    NbaBarDropReason.DENYLISTED,
                    str(exc),
                    (),
                )
            )
            continue
        if entry is not None:
            drops.append(denylisted_drop(game.game_id, entry))
            continue
        drops.append(
            NbaBarDrop(
                game.game_id,
                NbaBarDropReason.SCHEDULED_WITHOUT_PRICES,
                f"{game.away_team} @ {game.home_team} on {game.date} is "
                "on the scoreboard but absent from the price parquet",
                (),
            )
        )
    return drops


def _resolve_game_dates(requested: Sequence[str]) -> Tuple[Dict[str, str], List[NbaBarDrop]]:
    """ET date per game id, plus a ``NOT_A_SLUG`` drop for each id that is not a game slug."""
    game_dates: Dict[str, str] = {}
    dropped: List[NbaBarDrop] = []
    for game_id in requested:
        try:
            game_dates[game_id] = et_game_date(game_id)
        except ValueError as exc:
            dropped.append(NbaBarDrop(game_id, NbaBarDropReason.NOT_A_SLUG, str(exc), ()))
    return game_dates, dropped


def _produce_or_drop(
    game_id: str,
    request: NbaBarProductionRequest,
    loader: PolymarketPriceLoader,
    trade_loader: NbaTradeVolumeLoader,
    dropped: List[NbaBarDrop],
) -> ProducedBars | None:
    """``produce_bars`` for one game; an expected failure appends its typed drop and gives None."""
    try:
        return produce_bars(
            game_id,
            et_game_date(game_id),
            frequency_seconds=request.frequency_seconds,
            loaders=NbaBarLoaders(loader, trade_loader),
            quality_policy=NbaQualityPolicy.RAISE,
        )
    except MissingTradeTapeError as exc:
        dropped.append(NbaBarDrop(game_id, NbaBarDropReason.MISSING_TRADE_TAPE, str(exc), ()))
    except (FileNotFoundError, NbaPbpCacheSchemaError, NbaPbpLiveShapeError) as exc:
        dropped.append(NbaBarDrop(game_id, NbaBarDropReason.MISSING_PBP, str(exc), ()))
    except NbaRealTimeUnavailableError as exc:
        dropped.append(NbaBarDrop(game_id, NbaBarDropReason.REAL_TIME_UNAVAILABLE, str(exc), ()))
    except NbaGameDataQualityError as exc:
        dropped.append(
            NbaBarDrop(
                game_id,
                NbaBarDropReason.DATA_QUALITY,
                str(exc),
                tuple(violation.invariant for violation in exc.violations),
            )
        )
    return None


def _report_denylisted_outputs(
    request: NbaBarProductionRequest,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Log unresolvable/stale denylisted output files; purge the stale ones when asked."""
    stale, unresolvable = scan_denylisted_keys(request.denylist)
    if unresolvable:
        logger.warning(
            "%d output files are not an NBA game slug and were NOT checked against the "
            "denylist DATE rows: %s",
            len(unresolvable),
            _safe_key_list(unresolvable),
        )
    if stale:
        logger.warning(
            "%d STALE output files of denylisted games (still loadable; a purge is required): %s",
            len(stale),
            _safe_key_list(stale),
        )
        if request.purge_denylisted:
            backend = get_storage_backend()
            for key in stale:
                backend.delete(key)
            remove_game_bar_keys(backend, GameBarManifestKind.NBA, stale)
            logger.warning("purged %d stale denylisted output files", len(stale))
    return stale, unresolvable


def run_produce(request: NbaBarProductionRequest) -> NbaBarProductionReport:
    """Produce bars + sidecars for every game covered by the price parquet.

    Every requested game (priced games plus scheduled games with no prices) either produces
    bars or lands in ``report.dropped`` with a typed reason (scheduled without prices, no
    prices, missing/stale PBP, real time unavailable, missing trade tape, zero bars, data-quality
    violation);
    a drop never aborts the batch but is reported, and ``main`` exits nonzero on any drop except a
    denylisted game the caller did not name in ``explicit_game_ids``.

    ``denylist`` is applied BEFORE a game is produced (by its ET date, never the UTC price date):
    a denied game is a ``DENYLISTED`` drop and writes nothing. ``explicit_game_ids`` restricts the
    run to those games; a named game absent from the price parquet is a ``NO_PRICES`` drop, never
    a batch abort. Existing output files of denylisted
    games are reported, and deleted only when ``purge_denylisted``.
    """
    loader = PolymarketPriceLoader(request.price_data_path)
    trade_loader = NbaTradeVolumeLoader(request.trade_tape_dir)
    for game_id in request.explicit_game_ids:
        require_game_id(game_id, "--game-id")
    requested = sorted(request.explicit_game_ids or loader.covered_game_ids)

    produced_ids: List[str] = []
    total_bars = 0
    game_dates, dropped = _resolve_game_dates(requested)
    dated = [game_id for game_id in requested if game_id in game_dates]
    scheduled_drops = (
        () if request.explicit_game_ids else scheduled_without_prices(game_dates, request.denylist)
    )
    dropped.extend(scheduled_drops)
    requested_total = len(requested) + len(scheduled_drops)

    def drop(
        game_id: str,
        reason: NbaBarDropReason,
        detail: str,
        invariants: Tuple[NbaQualityInvariant, ...],
    ) -> None:
        dropped.append(NbaBarDrop(game_id, reason, detail, invariants))

    with batch_game_bar_manifest_updates(get_storage_backend(), GameBarManifestKind.NBA):
        for game_id in dated:
            try:
                entry = match_denylist(request.denylist, game_id, game_dates[game_id])
            except NbaDenylistUnresolvedError as exc:
                drop(game_id, NbaBarDropReason.DENYLISTED, str(exc), ())
                continue
            if entry is not None:
                dropped.append(denylisted_drop(game_id, entry))
                continue
            if loader.earliest_timestamp(game_id) is None:
                drop(game_id, NbaBarDropReason.NO_PRICES, "no price rows in the price parquet", ())
                continue
            game_date = game_dates[game_id]
            result = _produce_or_drop(game_id, request, loader, trade_loader, dropped)
            if result is None:
                continue
            if result.kept_stored:
                drop(
                    game_id,
                    NbaBarDropReason.ALREADY_STORED,
                    f"{result.bar_key} or its sidecar is already stored and is never overwritten; "
                    "delete them to re-produce",
                    (),
                )
                continue
            n = len(result.bars)
            if n == 0:
                drop(
                    game_id,
                    NbaBarDropReason.NO_BARS,
                    "no live PBP events or no price coverage",
                    (),
                )
                continue
            produced_ids.append(game_id)
            total_bars += n
            logger.info(
                "nba bar production progress",
                extra={
                    "game_id": game_id,
                    "game_date": game_date,
                    "bars": n,
                    "produced": len(produced_ids),
                    "dropped": len(dropped),
                    "requested": requested_total,
                },
            )

    report_dropped_bar_games(dropped)
    stale, unresolvable = _report_denylisted_outputs(request)
    logger.info(
        "nba bar production complete",
        extra={
            "requested": requested_total,
            "produced": len(produced_ids),
            "dropped": len(dropped),
            "bars": total_bars,
            "frequency_seconds": request.frequency_seconds,
            "denylist_rows": len(request.denylist),
        },
    )
    return NbaBarProductionReport(
        requested=requested_total,
        produced=len(produced_ids),
        produced_game_ids=tuple(produced_ids),
        bars=total_bars,
        dropped=tuple(dropped),
        stale_denylisted_keys=stale,
        unresolvable_keys=unresolvable,
        purged=bool(stale) and request.purge_denylisted,
    )
