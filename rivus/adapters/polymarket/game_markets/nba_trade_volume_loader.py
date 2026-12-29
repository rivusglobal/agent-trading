"""Per-game NBA traded volume from the Polymarket combined (YES + NO token) trade tape.

A window with no trades is exactly ``Decimal("0")`` (no carry-forward, no smoothing). A game
with no complete tape raises :class:`MissingTradeTapeError`; a window the tape is not proven
complete for raises too, so an uncovered window can never silently read as "no trades".
Volume of a bar is the sum of taker trade sizes of BOTH tokens with ``bar_start <= ts < bar_close``.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from rivus.adapters.polymarket.game_markets.nba_trade_tape import (
    TradeTapeRecord,
    read_tape_record,
    tape_files_exist,
    tape_path,
)
from rivus.adapters.polymarket.game_markets.trade_tape_errors import MissingTradeTapeError
from rivus.core.prediction_markets.data.constant import TAKER_BUY, TAKER_SELL


@dataclass(frozen=True)
class NbaGameTradeTape:
    record: TradeTapeRecord
    times: List[datetime]  # UTC-aware, sorted
    sizes: List[Decimal]  # aligned with ``times``
    # Aligned with ``times``; each row's size sits in exactly one of the two lists (the other
    # holds 0), by the taker side of YES after normalisation ("buy" or "sell").
    buy_sizes: List[Decimal]
    sell_sizes: List[Decimal]


class NbaTradeVolumeLoader:
    """Reads ``<root>/<game_id>.parquet`` + completeness record (see ``nba_trade_tape``)."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise FileNotFoundError(f"NBA trade tape directory not found: {root}")
        self._root = root
        self._games: Dict[str, NbaGameTradeTape] = {}

    def _tape(self, game_id: str) -> NbaGameTradeTape:
        cached = self._games.get(game_id)
        if cached is not None:
            return cached
        if not tape_files_exist(self._root, game_id):
            raise MissingTradeTapeError(
                game_id, f"missing parquet or completeness record under {self._root}"
            )
        record = read_tape_record(self._root, game_id)
        frame = pd.read_parquet(tape_path(self._root, game_id))
        if len(frame) != record.trade_count:
            raise MissingTradeTapeError(
                game_id, f"parquet has {len(frame)} rows but record says {record.trade_count}"
            )
        # Never localize: a naive timestamp has no stated zone, so it is not evidence of UTC.
        if frame["timestamp"].dt.tz is None:
            raise MissingTradeTapeError(game_id, "tape timestamps are timezone-naive")
        foreign = set(frame["asset_id"]) - {record.yes_token_id, record.no_token_id}
        if foreign:
            raise MissingTradeTapeError(game_id, f"tape rows on foreign tokens {foreign}")
        bad_sides = set(frame["side"]) - {TAKER_BUY, TAKER_SELL}
        if bad_sides:
            raise MissingTradeTapeError(game_id, f"tape rows with unknown side {bad_sides}")
        frame = frame.sort_values("timestamp", kind="stable")
        sizes = [Decimal(s) for s in frame["size"]]
        is_buy = [side == TAKER_BUY for side in frame["side"]]
        tape = NbaGameTradeTape(
            record,
            [ts.to_pydatetime() for ts in frame["timestamp"]],
            sizes,
            [size if buy else Decimal("0") for size, buy in zip(sizes, is_buy, strict=False)],
            [Decimal("0") if buy else size for size, buy in zip(sizes, is_buy, strict=False)],
        )
        self._games[game_id] = tape
        return tape

    def trade_times(self, game_id: str) -> List[datetime]:
        """Every trade timestamp (both tokens) of the game's complete tape, ascending
        (UTC-aware)."""
        return list(self._tape(game_id).times)

    def volume_in_window(self, game_id: str, start: datetime, end: datetime) -> Decimal:
        """Sum of taker trade sizes (both tokens) with ``start <= timestamp < end`` (UTC-aware
        bounds)."""
        tape, lo, hi = self._window(game_id, start, end)
        return sum(tape.sizes[lo:hi], Decimal("0"))

    def taker_split_in_window(
        self, game_id: str, start: datetime, end: datetime
    ) -> Tuple[Decimal, Decimal]:
        """``(buy_volume, sell_volume)`` over the same window as :meth:`volume_in_window`.

        YES-equivalent shares by the taker side of YES (a NO-token BUY is a YES sell), so buy + sell
        equals the window volume exactly.
        """
        tape, lo, hi = self._window(game_id, start, end)
        return (
            sum(tape.buy_sizes[lo:hi], Decimal("0")),
            sum(tape.sell_sizes[lo:hi], Decimal("0")),
        )

    def _window(
        self, game_id: str, start: datetime, end: datetime
    ) -> Tuple[NbaGameTradeTape, int, int]:
        tape = self._tape(game_id)
        rec = tape.record
        if start < datetime.fromtimestamp(rec.start_ts, tz=timezone.utc) or end > (
            datetime.fromtimestamp(rec.end_ts, tz=timezone.utc)
        ):
            raise MissingTradeTapeError(
                game_id,
                f"window [{start.isoformat()}, {end.isoformat()}) is outside the tape's "
                f"proven-complete window [{rec.start_ts}, {rec.end_ts})",
            )
        lo = bisect.bisect_left(tape.times, start)
        hi = bisect.bisect_left(tape.times, end)
        return tape, lo, hi
