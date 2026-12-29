"""
Polymarket historical price loader for game backtests.

Reads a parquet or CSV file with columns: game_id, timestamp, yes_price.
Returns the YES price nearest to (but not after) the requested timestamp.
"""

import bisect
import logging
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class PolymarketPriceLoader:
    """Loads real Polymarket YES prices from a historical price file.

    Expected file schema:
        game_id   (str)      — NBA game ID, e.g. "0022400890"
        timestamp (datetime) — UTC timestamp of the price snapshot
        yes_price (float)    — Polymarket YES price in [0, 1]
    """

    def __init__(
        self,
        path: str | None = None,
        *,
        game_id: str | None = None,
        points: List[Tuple[datetime, Decimal]] | None = None,
        source_version: str | None = None,
    ) -> None:
        self._sources: Dict[str, str] = {}
        if points is not None:
            if path is not None or not game_id:
                raise ValueError("an in-memory price series takes game_id and points, not a path")
            ordered = sorted(points, key=lambda item: item[0])
            self._covered: frozenset[str] = frozenset({game_id})
            if source_version is not None:
                self._sources[game_id] = source_version
            self._series: Dict[str, List[Tuple[datetime, Decimal]]] = {game_id: ordered}
            self._timestamps: Dict[str, List[datetime]] = {game_id: [ts for ts, _ in ordered]}
            return
        if path is None:
            raise ValueError("PolymarketPriceLoader requires a price file path")
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Price data file not found: {path}")

        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix in (".csv", ".tsv"):
            df = pd.read_csv(p)
        else:
            raise ValueError(f"Unsupported price file format: {p.suffix} (use .parquet or .csv)")

        required = {"game_id", "timestamp", "yes_price"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Price file missing required columns: {missing}")

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp", kind="stable")
        self._covered = frozenset(df["game_id"].unique())

        # Pre-split into per-game (timestamp, price) series ONCE so per-window
        # AND nearest-prior (__call__) lookups are O(log N) on a small per-game
        # array instead of an O(N) full-DataFrame scan per query. ``_timestamps``
        # mirrors the keys of ``_series`` as a standalone sorted list per game so
        # bisect never rebuilds it per call. ``self._df`` is intentionally NOT
        # retained — nothing reads it after init (``covered_game_ids`` uses
        # ``self._covered``; ``__call__`` and ``prices_in_window`` use the series).
        self._series = {}
        self._timestamps = {}
        for game_id, group in df.groupby("game_id", sort=False):
            # A game is marked only when every one of its rows names the same source.
            if "price_source" in group.columns:
                named = group["price_source"]
                if named.notna().all() and named.nunique() == 1:
                    self._sources[str(game_id)] = str(named.iloc[0])
            # group is already timestamp-sorted (df was sorted above).
            series = [
                (ts.to_pydatetime(), Decimal(str(price)))
                for ts, price in zip(group["timestamp"], group["yes_price"], strict=False)
            ]
            gid = str(game_id)
            self._series[gid] = series
            self._timestamps[gid] = [ts for ts, _ in series]

    @classmethod
    def from_points(
        cls,
        game_id: str,
        points: List[Tuple[datetime, Decimal]],
        *,
        source_version: str | None = None,
    ) -> "PolymarketPriceLoader":
        """A loader over one game's ``(timestamp, yes_price)`` points, already in memory."""
        return cls(game_id=game_id, points=points, source_version=source_version)

    def source_version(self, game_id: str) -> Optional[str]:
        """What built ``game_id``'s prices, or None when the series does not say."""
        return self._sources.get(game_id)

    @property
    def covered_game_ids(self) -> frozenset[str]:
        return self._covered

    def earliest_timestamp(self, game_id: str) -> Optional[datetime]:
        """Return the earliest snapshot timestamp for ``game_id``, or None.

        Public accessor so callers (e.g. the NBA bar producer) can derive a
        game's first observed price time without reaching into the private
        ``_timestamps`` index.
        """
        ts = self._timestamps.get(game_id)
        return ts[0] if ts else None

    def latest_timestamp(self, game_id: str) -> Optional[datetime]:
        """Return the newest snapshot timestamp for ``game_id``, or None."""
        ts = self._timestamps.get(game_id)
        return ts[-1] if ts else None

    def __call__(self, game_id: str, timestamp: datetime) -> Optional[Decimal]:
        """Return the YES price for game_id at or before timestamp, or None.

        Nearest-prior (``<= timestamp``) lookup via ``bisect`` on the pre-built
        per-game sorted timestamp list — O(log N). Semantically identical to the
        prior O(N) full-DataFrame ``timestamp <= ts`` mask + ``iloc[-1]``.
        """
        series = self._series.get(game_id)
        if not series:
            return None

        ts_n = self._normalize_ts(timestamp)
        idx = bisect.bisect_right(self._timestamps[game_id], ts_n) - 1
        if idx < 0:
            return None
        return series[idx][1]

    @staticmethod
    def _normalize_ts(timestamp: datetime) -> datetime:
        return (
            pd.Timestamp(timestamp, tz="UTC").to_pydatetime()
            if timestamp.tzinfo is None
            else pd.Timestamp(timestamp).tz_convert("UTC").to_pydatetime()
        )

    def prices_in_window(
        self, game_id: str, start: datetime, end: datetime
    ) -> List[Tuple[datetime, Decimal]]:
        """Return the (timestamp, price) snapshots in ``[start, end)``, in order.

        Uses the per-game pre-split series and a bisect on the pre-built sorted
        timestamps, so this is O(log N + k) for k in-window snapshots — not an
        O(N) full-frame scan. Returns an empty list if the game is unknown or
        no snapshot falls in the window.
        """
        series = self._series.get(game_id)
        if not series:
            return []

        timestamps = self._timestamps[game_id]
        start_n = self._normalize_ts(start)
        end_n = self._normalize_ts(end)
        lo = bisect.bisect_left(timestamps, start_n)
        hi = bisect.bisect_left(timestamps, end_n)
        return series[lo:hi]
