"""The bar-file DataFrame -> ``Bar`` list conversion shared by every bar-file reader."""

from __future__ import annotations

from typing import List, cast

import numpy as np
import pandas as pd

from rivus.core.market_data.bars.instrument_integrity import assert_frame_matches_instrument
from rivus.core.market_data.bars.strict_decode import BarColumns, decode_bar_columns
from rivus.core.market_data.client import Bar


def _required(values: np.ndarray) -> list[float]:
    # Not astype(float) on object arrays: that turns a stored None into NaN instead of raising.
    if np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer):
        return cast(list[float], values.astype(np.float64, copy=False).tolist())
    return list(map(float, values.tolist()))


def _optional(values: np.ndarray) -> list[float | None]:
    n = len(values)
    if n == 0:
        return []
    if np.issubdtype(values.dtype, np.floating):
        missing_mask = np.isnan(values)
        if missing_mask.all():
            return [None] * n
        as_floats = cast(list[float], values.astype(np.float64, copy=False).tolist())
        if not missing_mask.any():
            return cast(list[float | None], as_floats)
        missing_flags = cast(list[bool], missing_mask.tolist())
        return [
            None if missing else value
            for value, missing in zip(as_floats, missing_flags, strict=True)
        ]
    return [
        None if missing else float(value)
        for value, missing in zip(values.tolist(), pd.isna(values).tolist(), strict=True)
    ]


def columns_to_bars(cols: BarColumns, instrument_id: str) -> List[Bar]:
    """Construct ``Bar`` objects from already-decoded, identity-checked :class:`BarColumns`."""
    if not cols.timestamps:
        return []
    # Whole columns at once: indexing the arrays row by row cost more than reading the file.
    bar_cls = Bar
    return [
        bar_cls(
            instrument_id,
            timestamp,
            open_,
            high,
            low,
            close,
            volume,
            quote_volume,
            base_volume,
            buy_volume,
            sell_volume,
            split_factor,
            vwap,
            price_scale_factor,
        )
        for (
            timestamp,
            open_,
            high,
            low,
            close,
            volume,
            quote_volume,
            base_volume,
            buy_volume,
            sell_volume,
            split_factor,
            vwap,
            price_scale_factor,
        ) in zip(
            cols.timestamps,
            _required(cols.open),
            _required(cols.high),
            _required(cols.low),
            _required(cols.close),
            _required(cols.volume),
            _optional(cols.quote_volume),
            _optional(cols.base_volume),
            _optional(cols.buy_volume),
            _optional(cols.sell_volume),
            _optional(cols.split_factor),
            _optional(cols.vwap),
            _optional(cols.price_scale_factor),
            strict=True,
        )
    ]


def df_to_bars(df: pd.DataFrame, instrument_id: str) -> List[Bar]:
    """Bulk conversion of DataFrame to Bar objects (no iterrows).

    The per-row ``instrument_id`` column is a stored identity claim about
    data written under ``instrument_id``'s cache address. It is verified
    rather than trusted, so an already-corrupt cache entry fails here
    instead of being handed to the caller as this instrument's price
    history. The frame goes to the check unconditionally: an absent column
    makes no claim and cannot conflict, but it is reported rather than
    skipped, and that decision belongs to the check, not here.

    Raises:
        ValueError: A row's ``instrument_id`` differs from ``instrument_id``, or the frame lacks
            a required column (:class:`MissingBarColumnsError`).
    """
    if df.empty:
        return []

    assert_frame_matches_instrument(df, instrument_id, "_df_to_bars cache read")
    return columns_to_bars(decode_bar_columns(df), instrument_id)
