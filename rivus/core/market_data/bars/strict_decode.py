"""The one strict decode of a bar frame's columns.

A bar frame must carry ``timestamp`` and the OHLCV columns; an absent one raises
:class:`MissingBarColumnsError` (the frame is corrupt or not a bar frame) instead of being filled
from ``close`` or zero. The four volume splits (``quote_volume``, ``base_volume``, ``buy_volume``,
``sell_volume``) are optional by data: a file written before the column existed reads NaN (the
reader maps NaN to ``None``), never 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REQUIRED_BAR_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
OPTIONAL_VOLUME_COLUMNS = ("quote_volume", "base_volume", "buy_volume", "sell_volume")


class MissingBarColumnsError(ValueError):
    """A bar frame lacks required columns."""

    def __init__(self, missing: tuple[str, ...], present: tuple[str, ...]) -> None:
        super().__init__(f"bar frame lacks required columns {missing}; has {present}")
        self.missing = missing


@dataclass(frozen=True)
class BarColumns:
    """Decoded columns of one bar frame, rows as stored; an absent optional column is all NaN."""

    timestamps: list[datetime]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    quote_volume: np.ndarray
    base_volume: np.ndarray
    buy_volume: np.ndarray
    sell_volume: np.ndarray
    split_factor: np.ndarray
    vwap: np.ndarray
    price_scale_factor: np.ndarray


def _optional_column(df: pd.DataFrame, name: str) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").values
    return np.full(len(df), np.nan)


_UTC_NS_DTYPE = pd.DatetimeTZDtype("ns", "UTC")


def _utc_timestamps(raw: pd.Series) -> list[datetime]:
    utc_ts = raw if raw.dtype == _UTC_NS_DTYPE else pd.to_datetime(raw, utc=True)
    if utc_ts.empty:
        return []
    if utc_ts.isna().any():
        timestamps = [
            ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts for ts in utc_ts.to_list()
        ]
        return [ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts for ts in timestamps]
    ts_ns = utc_ts.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    fromtimestamp = datetime.fromtimestamp
    utc = timezone.utc
    if (ts_ns % 1_000_000_000 == 0).all():
        return [fromtimestamp(sec, utc) for sec in (ts_ns // 1_000_000_000).tolist()]
    ts_us = ts_ns // 1_000
    return [
        fromtimestamp(sec, utc).replace(microsecond=us)
        for sec, us in (divmod(val, 1_000_000) for val in ts_us.tolist())
    ]


def decode_bar_columns(df: pd.DataFrame) -> BarColumns:
    missing = tuple(c for c in REQUIRED_BAR_COLUMNS if c not in df.columns)
    if missing:
        raise MissingBarColumnsError(missing, tuple(str(c) for c in df.columns))
    return BarColumns(
        timestamps=_utc_timestamps(df["timestamp"]),
        open=df["open"].values,
        high=df["high"].values,
        low=df["low"].values,
        close=df["close"].values,
        volume=df["volume"].values,
        quote_volume=_optional_column(df, "quote_volume"),
        base_volume=_optional_column(df, "base_volume"),
        buy_volume=_optional_column(df, "buy_volume"),
        sell_volume=_optional_column(df, "sell_volume"),
        split_factor=_optional_column(df, "split_factor"),
        vwap=_optional_column(df, "vwap"),
        price_scale_factor=_optional_column(df, "price_scale_factor"),
    )
