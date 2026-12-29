"""NBA game-tick bar producer: cached PBP + Polymarket YES price -> bars and a game-state
sidecar per contract. No strategy or alpha.

Outputs, keyed ``bar/polymarket_nba_<contract_id>_<freq>s_<YYYYMMDD>_<YYYYMMDD>``:

- ``.parquet``: EXACTLY ``instrument_id, timestamp, open, high, low, close, volume``, numerics
  STRING-serialized like ``HistoricalDataFetcher._save_to_cache_key``.
- ``_gamestate.parquet``: ``timestamp`` (UTC join key), home/away score, period,
  game_clock_seconds, fg/ft pct (floats), ftm/fta (cumulative) and ast (ints).

Volume is real traded volume: taker-trade sizes of BOTH tokens (``NbaTradeVolumeLoader``; a
YES-only tape is refused) in ``[bar_start, bar_close)``; no trades means 0, and so does the
synthetic settlement bar. An all-zero series is refused (it could not fill).

OHLC comes from the price snapshots in ``[bar_start, bar_close)`` (open = first in-window,
not the carried price). A live-PBP window with no snapshot is a FLAT bar at the
nearest-prior price; a bar is skipped only when no price exists before ``bar_close``.

Time: a bar's ``timestamp`` is its bucket START; its sidecar row is stamped at the CLOSE and
holds exactly the events whose REAL time (ESPN wallclock) is <= close, so
``sidecar.get(context.timestamp)`` never sees the future. No publication delay is applied
(feed lag is a backtest parameter). A bar with no event so far gets no row and is dropped.
The settlement bar is stamped ``last_bar_close``; its period=99 row ``last_bar_close + step``.

Bars are keyed ``polymarket_nba:<game_id>`` (one moneyline per game). ``frequency_seconds``
(default 30) is a producer sampling parameter, not a ``Frequency`` value; it appears only in
the filename.
Stored bars are never overwritten (delete them to re-produce).
Deterministic: the grid comes only from PBP timestamps and cadence (no ``datetime.now()``), so the
same inputs give identical bars.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import List, Mapping, Optional, Protocol, Sequence, Tuple

import pandas as pd

from rivus.adapters.espn.nba_pbp_class_consistency import pbp_class_check_applies
from rivus.adapters.polymarket.game_markets.nba_errors import NbaGameDataQualityError
from rivus.adapters.polymarket.game_markets.nba_game_quality_validator import (
    NbaGameEvidence,
    find_real_time_violations,
    find_series_coverage_violations,
    find_violations,
)
from rivus.adapters.polymarket.game_markets.nba_pbp_cache import (
    load_cached_pbp,
    require_cached_feed_shape,
)
from rivus.adapters.polymarket.game_markets.nba_types import NbaQualityViolation
from rivus.adapters.polymarket.game_markets.trade_tape_errors import MissingTradeTapeError
from rivus.core.infra.storage.base import ABSENT_VERSION, StorageWriteConflictError
from rivus.core.market_data.bars.sources.trade_volume_source import TradeVolumeSource
from rivus.core.market_data.constant import (
    NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS,
    NBA_SETTLEMENT_PERIOD,
    NbaQualityPolicy,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.market_data.settlement_context import BarRecord, GameStateRecord, SettlementContext
from rivus.core.prediction_markets.data.pbp_gamestate_parser import (
    ASSIST_TOKEN,
    GameStateSnapshot,
    parse_pbp_to_gamestate,
)
from rivus.core.prediction_markets.discovery.historical_spec_catalog import require_cas_backend
from rivus.core.prediction_markets.game_market.bar_manifest import (
    GameBarManifestKind,
    record_game_bar_keys,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_convention import (
    nba_parquet_bytes,
)

logger = logging.getLogger(__name__)

# Volume of a bar that is NOT a traded bucket: the synthetic settlement bar (the realized
# outcome, not a trade), and live/paper snapshot bars (``trade_loader=None``). Offline
# bars with a trade loader take their volume from the tape and never use this constant.
_UNTRADED_VOLUME = "0.0"

# NBA EVENTMSGTYPE of a made field goal (the rows that can carry the assist token).
_NBA_EVENTMSGTYPE_MADE_FG = 1

# Settlement is the realized game result. For a COMPLETED game (regulation end
# reached, decided score) the settlement price is the TRUE binary contract
# resolution derived from the final score (yes_price -> 1 if home won else 0) and
# is ALWAYS emitted — see ``_append_settlement_bar``. This is settlement (the
# realized outcome of a held position), NOT look-ahead (which concerns the entry
# decision). The post-game price scan below is retained ONLY as the AC-2 fallback
# for games that did NOT reach a decided regulation end (incomplete PBP / tied
# final state): we then look forward up to 240 grid steps (= 1 hour at 15s
# cadence, 2 hours at 30s cadence, 4 hours at 60s cadence) for the FIRST
# Polymarket resolution snapshot and emit a single flat settlement bar; if none
# exists, nothing is appended. The resolution price is read from whatever the
# loader holds after the last play.
_SETTLEMENT_SCAN_STEPS = 240


@dataclass(frozen=True)
class ProducedBars:
    """Result of producing bars for one game.

    ``bars`` holds the emitted main-bar records (``BarRecord`` dicts with
    string-serialized numerics) — a convenience for in-memory inspection; the
    on-disk parquet is the real P2 contract. We deliberately do NOT wrap these in
    a ``bar_builder.Bar`` (whose ``Frequency`` enum has no 30s tier) — the cadence
    lives in the filename, not the bar object.

    ``violations`` is empty for a clean game; under ``NbaQualityPolicy.REPORT`` it carries the
    data-quality violations the caller must log (under RAISE they raise instead).

    ``kept_stored`` means a stored file of these keys was kept and no bar was
    written; ``bars`` are the freshly computed ones, not the stored ones.
    """

    instrument_id: str
    bar_key: str
    gamestate_key: str
    bars: List[BarRecord]
    violations: Tuple[NbaQualityViolation, ...]
    kept_stored: bool = False


def _pct(made: int, attempt: int) -> float:
    """FG%/FT% with an explicit zero-attempt guard."""
    return 0.0 if attempt == 0 else made / attempt


def _floor_to_grid(ts: datetime, frequency_seconds: int) -> datetime:
    """Floor a UTC timestamp to the epoch-aligned cadence boundary."""
    epoch = int(ts.timestamp())
    floored = epoch - (epoch % frequency_seconds)
    return datetime.fromtimestamp(floored, tz=timezone.utc)


class NbaPriceSource(Protocol):
    """The price tape ``produce_bars`` reads: a ``PolymarketPriceLoader`` over the real price
    parquet, or the live producer's in-memory loader that implements the same four calls."""

    def source_version(self, game_id: str) -> Optional[str]: ...

    def earliest_timestamp(self, game_id: str) -> Optional[datetime]: ...

    def latest_timestamp(self, game_id: str) -> Optional[datetime]: ...

    def __call__(self, game_id: str, timestamp: datetime) -> Optional[Decimal]: ...

    def prices_in_window(
        self, game_id: str, start: datetime, end: datetime
    ) -> List[Tuple[datetime, Decimal]]: ...


@dataclass(frozen=True)
class NbaBarLoaders:
    """The tapes ``produce_bars`` reads: ``price_loader`` over the real price parquet and
    ``trade_loader`` over the game's complete combined trade tape (``None`` = price-only
    snapshots carry no traded volume)."""

    price_loader: NbaPriceSource
    trade_loader: Optional[TradeVolumeSource]


def produce_bars(
    game_id: str,
    game_date: str,
    *,
    frequency_seconds: int = 30,
    loaders: NbaBarLoaders,
    quality_policy: NbaQualityPolicy,
) -> ProducedBars:
    """Produce + persist main bars and a game-state sidecar for one game.

    Args:
        game_id: NBA game id (also the PBP cache key and price-parquet key).
        game_date: the game's EASTERN calendar date ("YYYY-MM-DD") — from
            ``nba_game_date.et_game_date`` for offline callers, never the UTC date of
            a price (an evening game whose first price is after 00:00 UTC has the
            previous ET date). REQUIRED POSITIONAL: the data-quality validator checks every
            event's real time falls on this ET date or the next.
        frequency_seconds: sampling cadence in seconds (default 30).
        loaders: ``loaders.price_loader`` is a ``PolymarketPriceLoader`` over the real price
            parquet. ``loaders.trade_loader`` is an ``NbaTradeVolumeLoader`` over the game's
            complete combined (YES + NO token) trade tape; the single owner of each bar's traded
            volume. REQUIRED keyword (no
            default). ``None`` is reserved for the live/paper path
            (``NbaLiveBarProducer`` and the paper/live ``NbaBarSource``; a backtest
            ``NbaBarSource`` without a loader raises before reaching here),
            whose price-only snapshots carry no volume and whose behavior is
            unchanged: every bar then has volume "0.0". Offline backtest bars must
            always pass a loader.

    Raises:
        FileNotFoundError: if the PBP cache is missing for ``game_id`` (the
            error propagates from ``load_cached_pbp``; nba_api is never called).
        NbaRealTimeUnavailableError: the game is flagged without real event times.
        NbaPbpCacheSchemaError: the cached PBP predates the real-time columns.
        NbaPbpLiveShapeError: (``RAISE``) the file was written by the live producer.
        MissingTradeTapeError: if the game has no complete trade tape, a bar window
            lies outside the tape's proven-complete window, or the tape holds no
            trade in ANY emitted bar window (an all-zero-volume series is never
            written; it could not fill).
        NbaGameDataQualityError: (``quality_policy=RAISE``) if the bars/gamestate violate a
            data-quality invariant (see ``nba_game_quality_validator``); raised BEFORE
            anything is written; with a ``trade_loader`` this includes the per-game audit rules
            over the complete price series and tape (Q3 gaps, series coverage, post-game junk;
            not evaluated without a tape: live/paper hold a growing prefix of the series).
            ``quality_policy=REPORT`` (paper/live, which must not
            halt a running engine on a feed glitch) writes anyway and returns the violations
            on ``ProducedBars.violations`` for the caller to log.
    A game with no live PBP event returns ``bars=[]`` and writes NOTHING.
    """
    price_loader = loaders.price_loader
    trade_loader = loaders.trade_loader
    pbp_df = load_cached_pbp(game_id)
    if quality_policy is NbaQualityPolicy.RAISE:
        require_cached_feed_shape(game_id, pbp_df)
    snapshots = parse_pbp_to_gamestate(pbp_df.to_dict("records"))

    instrument_id = f"polymarket_nba:{game_id}"

    if not snapshots:
        logger.warning("empty PBP or no live events for game", extra={"game_id": game_id})
        return _empty_result(instrument_id, game_id, frequency_seconds)

    # Live snapshots = real game events (period >= 1). Pre-tipoff / inter-quarter
    # / halftime gaps simply have no snapshots, so their windows are empty and
    # get skipped by the active-period gate below.
    live = [s for s in snapshots if s.period >= 1]
    if not live:
        logger.warning("empty PBP or no live events for game", extra={"game_id": game_id})
        return _empty_result(instrument_id, game_id, frequency_seconds)

    if quality_policy is NbaQualityPolicy.RAISE:
        # Corrupt event times (a play dated a day late, out of order, off the NBA's own period
        # minutes) are refused before any price or tape read: they would otherwise surface as a
        # misleading missing-tape error. REPORT callers get the same findings from the final pass.
        early = find_real_time_violations(
            pbp_df, game_date, _latest_price_timestamp(price_loader, game_id)
        )
        if early:
            raise NbaGameDataQualityError(game_id, tuple(early))

    # Per-game audit rules over the COMPLETE offline price series and trade tape. Not
    # applicable without a tape: the live and paper path holds a
    # growing prefix of the series, whose "gaps" and "missing end" are just the present.
    series_violations: Tuple[NbaQualityViolation, ...] = ()
    if trade_loader is not None:
        series_violations = tuple(
            find_series_coverage_violations(
                pbp_df, _all_prices(price_loader, game_id), trade_loader.trade_times(game_id)
            )
        )
        if series_violations and quality_policy is NbaQualityPolicy.RAISE:
            raise NbaGameDataQualityError(game_id, series_violations)

    sorted_snaps = sorted(live, key=lambda s: s.timestamp)
    first_ts = sorted_snaps[0].timestamp
    last_ts = sorted_snaps[-1].timestamp

    main_records, side_records = _sample_bars(
        sorted_snaps, game_id, frequency_seconds, price_loader, trade_loader
    )

    if (
        trade_loader is not None
        and main_records
        and all(Decimal(r["volume"]) == 0 for r in main_records)
    ):
        raise MissingTradeTapeError(
            game_id, f"no trade falls in any of the {len(main_records)} emitted bar windows"
        )

    _append_settlement_bar(
        price_loader=price_loader,
        game_id=game_id,
        last_ts=last_ts,
        frequency_seconds=frequency_seconds,
        settlement=SettlementContext(
            instrument_id=instrument_id,
            last_state=sorted_snaps[-1],
            main_records=main_records,
            side_records=side_records,
        ),
    )

    assisted_made_fgs = int(
        (
            (pbp_df["event_type"] == _NBA_EVENTMSGTYPE_MADE_FG)
            & pbp_df["event_description"]
            .fillna("")
            .str.rstrip()
            .str.extract(ASSIST_TOKEN)[0]
            .notna()
        ).sum()
    )
    raise_policy = quality_policy is NbaQualityPolicy.RAISE
    cached_nba_rows = raise_policy and pbp_class_check_applies(pbp_df)
    violations = series_violations + find_violations(
        NbaGameEvidence(
            bars=pd.DataFrame(main_records, columns=_MAIN_COLUMNS),
            gamestate=pd.DataFrame(side_records, columns=_SIDECAR_COLUMNS),
            credited_assists=int(sorted_snaps[-1].home_ast + sorted_snaps[-1].away_ast),
            assisted_made_fgs=assisted_made_fgs,
            winner_side_settlement_price=_winner_side_settlement_price(
                price_loader, game_id, last_ts, sorted_snaps[-1], frequency_seconds
            ),
            span_start=first_ts,
            span_end=last_ts,
            frequency_seconds=frequency_seconds,
            pbp=pbp_df,
            game_date=game_date,
            latest_price_timestamp=_latest_price_timestamp(price_loader, game_id),
            # Live/paper rows (REPORT) carry ESPN's running score and edit order: see
            # nba_pbp_class_consistency. The offline RAISE path reads the cached feed shape.
            # ESPN-only rows (forward games) take their class from ESPN's flags, so the class
            # check is replaced by the final-score reconciliation (pbp_class_check_applies).
            check_pbp_class=cached_nba_rows,
            reconcile_espn_only_score=raise_policy and not cached_nba_rows,
        )
    )
    if violations and quality_policy is NbaQualityPolicy.RAISE:
        raise NbaGameDataQualityError(game_id, violations)

    bar_key, gamestate_key = _build_keys(game_id, frequency_seconds, main_records)

    kept_stored = not _create_bar_files(
        (gamestate_key, _parquet_bytes(side_records, _SIDECAR_COLUMNS, None)),
        (
            bar_key,
            _parquet_bytes(main_records, _MAIN_COLUMNS, price_loader.source_version(game_id)),
        ),
    )

    logger.info(
        "nba bars already stored, not overwritten" if kept_stored else "nba bars produced",
        extra={
            "game_id": game_id,
            "instrument_id": instrument_id,
            "bars": len(main_records),
            "bar_key": bar_key,
            "gamestate_key": gamestate_key,
        },
    )
    return ProducedBars(
        instrument_id=instrument_id,
        bar_key=bar_key,
        gamestate_key=gamestate_key,
        bars=main_records,
        violations=violations,
        kept_stored=kept_stored,
    )


def _sample_bars(
    sorted_snaps: List[GameStateSnapshot],
    game_id: str,
    frequency_seconds: int,
    price_loader: NbaPriceSource,
    trade_loader: Optional[TradeVolumeSource],
) -> Tuple[List[BarRecord], List[GameStateRecord]]:
    """Walk the epoch-aligned grid over the live events; one main row and one state row per
    window that has an event, a price and a visible state (the rest are skipped)."""
    instrument_id = f"polymarket_nba:{game_id}"
    first_ts = sorted_snaps[0].timestamp
    last_ts = sorted_snaps[-1].timestamp
    grid_start = _floor_to_grid(first_ts, frequency_seconds)
    step = timedelta(seconds=frequency_seconds)

    main_records: List[BarRecord] = []
    side_records: List[GameStateRecord] = []

    bar_start = grid_start
    while bar_start <= last_ts:
        bar_close = bar_start + step

        # Active-period gate: emit only when >= 1 live snapshot falls in the
        # window (skips pre-tip, inter-quarter, halftime, post-game windows).
        in_window = [s for s in sorted_snaps if bar_start <= s.timestamp < bar_close]
        if not in_window:
            bar_start = bar_close
            continue

        ohlc = _window_ohlc(price_loader, game_id, bar_start, bar_close)
        if ohlc is None:
            # No prior price anywhere before bar_close -> genuine pre-price gap,
            # no bar emitted.
            bar_start = bar_close
            continue
        open_p, high_p, low_p, close_p = ohlc
        if trade_loader is None:
            volume = buy_volume = sell_volume = Decimal(_UNTRADED_VOLUME)
        else:
            volume = trade_loader.volume_in_window(game_id, bar_start, bar_close)
            buy_volume, sell_volume = trade_loader.taker_split_in_window(
                game_id, bar_start, bar_close
            )

        # Aux game state: only events that had happened by the close.
        state = _latest_state_at(sorted_snaps, bar_close)
        if state is None:
            # No event is visible yet: a bar without a state is dropped, never given a default.
            bar_start = bar_close
            continue

        # Bar at bucket START; its state row at the CLOSE (state known then).
        bar_ts = pd.Timestamp(bar_start).tz_convert("UTC")
        state_ts = pd.Timestamp(bar_close).tz_convert("UTC")
        main_records.append(
            {
                "instrument_id": instrument_id,
                "timestamp": bar_ts,
                "open": str(open_p),
                "high": str(high_p),
                "low": str(low_p),
                "close": str(close_p),
                "volume": str(volume),
                "buy_volume": str(buy_volume),
                "sell_volume": str(sell_volume),
            }
        )
        side_records.append(
            {
                "timestamp": state_ts,
                "home_score": int(state.home_score),
                "away_score": int(state.away_score),
                "period": int(state.period),
                "game_clock_seconds": state.game_clock_seconds,
                "home_fg_pct": _pct(state.home_fgm, state.home_fga),
                "away_fg_pct": _pct(state.away_fgm, state.away_fga),
                "home_ft_pct": _pct(state.home_ftm, state.home_fta),
                "away_ft_pct": _pct(state.away_ftm, state.away_fta),
                "home_ftm": int(state.home_ftm),
                "away_ftm": int(state.away_ftm),
                "home_fta": int(state.home_fta),
                "away_fta": int(state.away_fta),
                "home_ast": int(state.home_ast),
                "away_ast": int(state.away_ast),
            }
        )

        bar_start = bar_close
    return main_records, side_records


_MAIN_COLUMNS = [
    "instrument_id",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "buy_volume",
    "sell_volume",
]
_SIDECAR_COLUMNS = [
    "timestamp",
    "home_score",
    "away_score",
    "period",
    "game_clock_seconds",
    "home_fg_pct",
    "away_fg_pct",
    "home_ft_pct",
    "away_ft_pct",
    "home_ftm",
    "away_ftm",
    "home_fta",
    "away_fta",
    "home_ast",
    "away_ast",
]


def _window_ohlc(
    price_loader: NbaPriceSource,
    game_id: str,
    bar_start: datetime,
    bar_close: datetime,
) -> Optional[Tuple[Decimal, Decimal, Decimal, Decimal]]:
    """Compute (open, high, low, close) from the in-window price snapshots."""
    snaps = price_loader.prices_in_window(game_id, bar_start, bar_close)
    if snaps:
        prices = [price for _ts, price in snaps]
        return (prices[0], max(prices), min(prices), prices[-1])

    # No in-window snapshot -> carry the nearest-prior price as a flat bar.
    carried = price_loader(game_id, bar_close)
    if carried is None:
        return None
    logger.debug(
        "no in-window price snapshot; carrying nearest-prior price as flat bar",
        extra={"game_id": game_id, "bar_start": bar_start, "bar_close": bar_close},
    )
    return (carried, carried, carried, carried)


def _append_settlement_bar(
    *,
    price_loader: NbaPriceSource,
    game_id: str,
    last_ts: datetime,
    frequency_seconds: int,
    settlement: SettlementContext,
) -> None:
    """Append one post-game settlement bar in place.

    For a COMPLETED game the settlement price is the binary contract resolution derived from the
    final score, not a noisy post-game traded price: the moneyline YES token resolves to "home
    wins", so ``yes_price`` settles to ``Decimal("1")`` if ``home_score > away_score`` else
    ``Decimal("0")``. A single flat bar (open=high=low=close=settle_price) is ALWAYS appended at the
    grid step immediately AFTER the last live bar's close (stamped ``last_bar_close``, its bucket
    start), with the matching sidecar row (stamped ``last_bar_close + frequency_seconds``) carrying
    the post-game sentinel (period=99, clock=0) and the final box score.

    A game that did NOT reach a decided regulation end (incomplete PBP / tied final state) never
    gets a fabricated binary outcome: ``nba_settlement_incomplete_game`` is warned and it settles at
    the real post-game Polymarket resolution price if one exists in the scan window, else nothing is
    appended.
    """
    instrument_id, last_state = settlement.instrument_id, settlement.last_state
    home_score = int(last_state.home_score)
    away_score = int(last_state.away_score)
    # Known limitation: this guard trusts that the chronologically last PBP row
    # carries the true final score. A truncated/sparse OT feed (period >= 4 with a
    # decided score, but the game not actually final) would be mis-settled at the
    # binary outcome and would NOT trigger the nba_settlement_incomplete_game
    # warning. This is an upstream data-quality assumption about PBP completeness;
    # the guard itself is intentionally left unchanged.
    reached_regulation_end = _decided_home_win(last_state) is not None

    if reached_regulation_end:
        home_won = home_score > away_score
        settle_price = Decimal("1") if home_won else Decimal("0")
        settle_ts = _settlement_timestamp(last_ts, frequency_seconds)
        _emit_settlement_records(
            settlement=settlement,
            settle_ts=settle_ts,
            step=timedelta(seconds=frequency_seconds),
            settle_price=settle_price,
        )
        logger.info(
            "nba_settlement_bar_appended",
            extra={
                "game_id": game_id,
                "instrument_id": instrument_id,
                "settlement_price": str(settle_price),
                "winner": "home" if home_won else "away",
                "settlement_timestamp": settle_ts.isoformat(),
            },
        )
        return

    logger.warning(
        "nba_settlement_incomplete_game",
        extra={
            "game_id": game_id,
            "period": int(last_state.period),
            "home_score": home_score,
            "away_score": away_score,
        },
    )

    # +1s: ensures scan is strictly after last_ts. Polymarket resolution occurs
    # minutes-to-hours after game end, never within 1s of the final PBP event.
    scan_start = last_ts + timedelta(seconds=1)
    scan_end = last_ts + timedelta(seconds=frequency_seconds * _SETTLEMENT_SCAN_STEPS)
    post_game = price_loader.prices_in_window(game_id, scan_start, scan_end)
    if not post_game:
        return

    settle_price = post_game[0][1]
    settle_ts = _settlement_timestamp(last_ts, frequency_seconds)
    _emit_settlement_records(
        settlement=settlement,
        settle_ts=settle_ts,
        step=timedelta(seconds=frequency_seconds),
        settle_price=settle_price,
    )
    logger.info(
        "nba_settlement_bar_appended",
        extra={
            "game_id": game_id,
            "instrument_id": instrument_id,
            "settlement_price": str(settle_price),
            "settlement_timestamp": settle_ts.isoformat(),
        },
    )


def _decided_home_win(last_state: GameStateSnapshot) -> Optional[bool]:
    """Home-win flag when the game reached a decided regulation end, else ``None``."""
    if int(last_state.period) >= 4 and last_state.home_score != last_state.away_score:
        return last_state.home_score > last_state.away_score
    return None


def _winner_side_settlement_price(
    price_loader: NbaPriceSource,
    game_id: str,
    last_ts: datetime,
    last_state: GameStateSnapshot,
    frequency_seconds: int,
) -> Optional[Decimal]:
    """The market's resolved yes price read on the home winner's side, or ``None`` to skip.

    Skips (None) when the game is not decided, or the loader holds no snapshot at least
    ``NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS`` after the final PBP event (a live game never
    does, so live polling never judges a price that has not resolved). The LAST snapshot in
    the settlement scan window is used: the first post-game snapshot can still sit mid-game.
    """
    home_won = _decided_home_win(last_state)
    if home_won is None:
        return None
    step = timedelta(seconds=frequency_seconds)
    post_game = price_loader.prices_in_window(
        game_id, last_ts + timedelta(seconds=1), last_ts + step * _SETTLEMENT_SCAN_STEPS
    )
    if not post_game:
        return None
    final_ts, final_price = post_game[-1]
    if final_ts - last_ts < timedelta(seconds=NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS):
        return None
    return final_price if home_won else Decimal(1) - final_price


def _settlement_timestamp(last_ts: datetime, frequency_seconds: int) -> pd.Timestamp:
    """The settlement bar timestamp (bucket START): ``last_bar_close``."""
    step = timedelta(seconds=frequency_seconds)
    return pd.Timestamp(_floor_to_grid(last_ts, frequency_seconds) + step).tz_convert("UTC")


def _emit_settlement_records(
    *,
    settlement: SettlementContext,
    settle_ts: pd.Timestamp,
    step: timedelta,
    settle_price: Decimal,
) -> None:
    """Append the flat settlement main bar (at ``settle_ts``) and the period=99 sidecar
    row (at ``settle_ts + step``) in place."""
    instrument_id, last_state = settlement.instrument_id, settlement.last_state
    price_str = str(settle_price)
    settlement.main_records.append(
        {
            "instrument_id": instrument_id,
            "timestamp": settle_ts,
            "open": price_str,
            "high": price_str,
            "low": price_str,
            "close": price_str,
            "volume": _UNTRADED_VOLUME,
            "buy_volume": _UNTRADED_VOLUME,
            "sell_volume": _UNTRADED_VOLUME,
        }
    )
    settlement.side_records.append(
        {
            "timestamp": settle_ts + step,
            "home_score": int(last_state.home_score),
            "away_score": int(last_state.away_score),
            "period": NBA_SETTLEMENT_PERIOD,
            "game_clock_seconds": 0,
            "home_fg_pct": _pct(last_state.home_fgm, last_state.home_fga),
            "away_fg_pct": _pct(last_state.away_fgm, last_state.away_fga),
            "home_ft_pct": _pct(last_state.home_ftm, last_state.home_fta),
            "away_ft_pct": _pct(last_state.away_ftm, last_state.away_fta),
            "home_ftm": int(last_state.home_ftm),
            "away_ftm": int(last_state.away_ftm),
            "home_fta": int(last_state.home_fta),
            "away_fta": int(last_state.away_fta),
            "home_ast": int(last_state.home_ast),
            "away_ast": int(last_state.away_ast),
        }
    )


def _latest_state_at(
    sorted_snaps: List[GameStateSnapshot], cutoff: datetime
) -> Optional[GameStateSnapshot]:
    """Return the latest snapshot with real time <= ``cutoff`` (the visibility rule), or
    ``None`` when no event is that old.

    Inclusive at the boundary: we only stop once a timestamp is STRICTLY greater than
    ``cutoff`` so repeated timestamps landing exactly on it are all considered (the LAST wins).
    """
    chosen: Optional[GameStateSnapshot] = None
    for s in sorted_snaps:
        if s.timestamp <= cutoff:
            chosen = s
        else:
            break
    return chosen


def _all_prices(price_loader: NbaPriceSource, game_id: str) -> List[Tuple[datetime, Decimal]]:
    """Every (timestamp, price) the loader holds for the game, in order."""
    return price_loader.prices_in_window(
        game_id,
        _earliest_price_timestamp(price_loader, game_id),
        _latest_price_timestamp(price_loader, game_id) + timedelta(seconds=1),
    )


def _earliest_price_timestamp(price_loader: NbaPriceSource, game_id: str) -> datetime:
    """The oldest price the loader holds for the game (loaders hold at least one here)."""
    earliest = price_loader.earliest_timestamp(game_id)
    if earliest is None:
        raise RuntimeError(f"price loader holds no price for game {game_id}")
    return earliest


def _latest_price_timestamp(price_loader: NbaPriceSource, game_id: str) -> datetime:
    """The newest price the loader holds for the game (loaders hold at least one here)."""
    latest = price_loader.latest_timestamp(game_id)
    if latest is None:
        raise RuntimeError(f"price loader holds no price for game {game_id}")
    return latest


def _build_keys(
    game_id: str, frequency_seconds: int, main_records: List[BarRecord]
) -> Tuple[str, str]:
    """Build the main + sidecar storage keys from emitted timestamps."""
    if main_records:
        first_date = main_records[0]["timestamp"].strftime("%Y%m%d")
        last_date = main_records[-1]["timestamp"].strftime("%Y%m%d")
    else:
        first_date = last_date = "00000000"
    stem = f"polymarket_nba_{game_id}_{frequency_seconds}s_{first_date}_{last_date}"
    return f"bar/{stem}.parquet", f"bar/{stem}_gamestate.parquet"


def _parquet_bytes(
    records: Sequence[Mapping[str, object]],
    columns: List[str],
    source_version: Optional[str],
) -> bytes:
    """Deterministic parquet bytes of ``records``."""
    # The convention marker is stamped in the same bytes: readers refuse an NBA file without
    # it, so a file written by the older producer (bars at bucket close) is never read one
    # step off.
    return nba_parquet_bytes(pd.DataFrame(records, columns=columns), source_version)


def _create_bar_files(sidecar: Tuple[str, bytes], bar: Tuple[str, bytes]) -> bool:
    """Create-only writes of one game's sidecar then bar; False when stored files were kept."""
    backend = get_storage_backend()
    cas = require_cas_backend(backend, "the NBA bar producer")
    if backend.exists(bar[0]):
        return False
    created = True
    try:
        cas.write_bytes_if_match(*sidecar, ABSENT_VERSION)
    except StorageWriteConflictError:
        # An identical sidecar is a crashed or concurrent run of these bars: finish it.
        created = cas.read_bytes_with_version(sidecar[0])[0] == sidecar[1]
    if created:
        try:
            cas.write_bytes_if_match(*bar, ABSENT_VERSION)
        except StorageWriteConflictError:
            created = False
    if created:
        record_game_bar_keys(backend, GameBarManifestKind.NBA, (bar[0],))
    return created


def _empty_result(instrument_id: str, game_id: str, frequency_seconds: int) -> ProducedBars:
    """Return an empty result for a zero-bar game WITHOUT touching storage.

    A game with no live PBP events produces no bars, and no ``..._00000000_00000000.parquet``
    sentinel is written: ``BacktestExecutor.fetch_nba_bars`` reads a cache miss as ``[]``. The keys
    are still computed (``00000000`` date span) so the result is well-formed, but nothing is
    persisted.
    """
    bar_key, gamestate_key = _build_keys(game_id, frequency_seconds, [])
    return ProducedBars(
        instrument_id=instrument_id,
        bar_key=bar_key,
        gamestate_key=gamestate_key,
        bars=[],
        violations=(),
    )
